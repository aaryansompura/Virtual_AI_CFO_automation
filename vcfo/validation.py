"""Data validation and preprocessing: turns raw loaded rows into a clean, classified transaction table."""
from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .classification import NON_FLOW, OPEX, OPENING, REVENUE, classify
from .loader import LoadResult, parse_dates
from .utils import fmt_money, md_table, month_label

CLEAN_COLUMNS = ["date", "month", "description", "counterparty", "category", "std_category", "flow",
                 "amount", "balance", "source", "source_row", "granularity", "classified_by"]


class DataValidationError(Exception):
    """The input data cannot support an analysis."""


@dataclass
class Issue:
    level: str          # error | warning | info
    code: str
    message: str
    count: int = 0
    examples: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    files_read: list[str] = field(default_factory=list)
    layouts: dict[str, str] = field(default_factory=dict)
    rows_loaded: int = 0
    rows_valid: int = 0
    date_start: str | None = None
    date_end: str | None = None
    months: list[str] = field(default_factory=list)
    full_months: list[str] = field(default_factory=list)
    partial_months: list[str] = field(default_factory=list)
    empty_months: list[str] = field(default_factory=list)
    classification_methods: dict[str, int] = field(default_factory=dict)
    data_quality_score: int = 0
    issues: list[Issue] = field(default_factory=list)

    def add(self, level: str, code: str, message: str, count: int = 0, examples: list[str] | None = None):
        self.issues.append(Issue(level, code, message, count, (examples or [])[:5]))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["error_count"] = len(self.errors)
        d["warning_count"] = len(self.warnings)
        return d


def _examples(df: pd.DataFrame, n: int = 5) -> list[str]:
    return [f"{r.source} row {r.source_row}" for r in df.head(n).itertuples()]


def preprocess(load: LoadResult, today: _dt.date | None = None,
               date_format: str = "auto") -> tuple[pd.DataFrame, ValidationReport]:
    rep = ValidationReport(files_read=list(load.files_read), layouts=dict(load.layouts))
    for li in load.issues:
        rep.add(li.level, "load", f"[{li.source}] {li.message}")

    if not load.frames:
        raise DataValidationError("No readable financial data was found. " +
                                  "; ".join(i.message for i in rep.errors) if rep.errors else
                                  "No readable financial data was found in the input folder.")

    df = pd.concat(load.frames, ignore_index=True)
    rep.rows_loaded = len(df)

    # ---- dates (parsed per source so each file can use its own convention)
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for src, idx in df.groupby("source").groups.items():
        values, method = parse_dates(df.loc[idx, "date_raw"], date_format)
        parsed.loc[idx] = values
        if method == "day-first":
            rep.add("info", "date_format", f"[{src}] dates read as day-first (DD/MM/YYYY).")
        elif method == "ambiguous-month-first":
            rep.add("warning", "ambiguous_dates", f"[{src}] every date could be read as DD/MM or MM/DD; assumed "
                    "MM/DD (US). If that is wrong set \"date_format\": \"day-first\" in company_profile.json.")
    df["date"] = parsed
    bad = df["date"].isna()
    if bad.any():
        rep.add("warning", "invalid_date", "Rows with a missing or unreadable date were removed.",
                int(bad.sum()), _examples(df[bad]))
    df = df[~bad]

    # ---- amounts
    bad = df["amount"].isna()
    if bad.any():
        rep.add("warning", "invalid_amount", "Rows with a missing or non-numeric amount were removed.",
                int(bad.sum()), _examples(df[bad]))
    df = df[~bad]
    zero = df["amount"] == 0
    if zero.any():
        rep.add("info", "zero_amount", "Zero-amount rows were removed.", int(zero.sum()))
    df = df[~zero]

    # ---- implausible dates
    today = today or _dt.date.today()
    future = df["date"].dt.date > today
    if future.any():
        rep.add("warning", "future_date", f"Rows dated after today ({today}) were treated as scheduled, "
                "not actual, and removed.", int(future.sum()), _examples(df[future]))
    df = df[~future]
    ancient = df["date"].dt.year < 1990
    if ancient.any():
        rep.add("warning", "implausible_date", "Rows dated before 1990 were removed as implausible.",
                int(ancient.sum()), _examples(df[ancient]))
    df = df[~ancient]

    if df.empty:
        raise DataValidationError("All rows failed validation (dates/amounts). See the validation report.")

    # ---- classification
    cls = [classify(c, d, a) for c, d, a in zip(df["category_raw"], df["description"], df["amount"])]
    df = df.assign(category=[c[0] for c in cls], std_category=[c[1] for c in cls],
                   flow=[c[2] for c in cls], classified_by=[c[3] for c in cls])

    # ---- sign sanity: a signed-amount file with no negatives probably lists expenses as positives
    for src, g in df.groupby("source"):
        if g["sign_mode"].iloc[0] == "signed" and len(g) >= 5 and (g["amount"] < 0).sum() == 0:
            flip = g.index[g["flow"].isin([OPEX]) | (g["flow"] == "investing") | (g["flow"] == "financing_outflow")]
            df.loc[flip, "amount"] = -df.loc[flip, "amount"].abs()
            rep.add("warning", "sign_inferred", f"[{src}] has no negative amounts, so direction was inferred "
                    "from the category: expense-type rows were made negative (money out). Check this is right.",
                    len(flip))

    # ---- duplicates
    key = ["date", "amount", "description", "category"]
    dup_any = df.duplicated(key, keep=False)
    if dup_any.any():
        groups = df[dup_any].groupby(key)
        cross = []
        within = 0
        for _, g in groups:
            if g["source"].nunique() > 1:
                first_src = g["source"].iloc[0]
                cross.extend(g.index[g["source"] != first_src].tolist())
            else:
                within += len(g) - 1
        if cross:
            rep.add("warning", "duplicate_across_files", "Identical transactions (same date, amount, description, "
                    "category) appeared in more than one file; the extra copies were removed as double imports.",
                    len(cross), _examples(df.loc[cross]))
            df = df.drop(index=cross)
        if within:
            rep.add("warning", "possible_duplicate", "Identical transactions within the same file were kept but "
                    "flagged as possible duplicates (see Unusual Transactions).", within)

    df = df.sort_values(["date", "source", "source_row"], kind="stable").reset_index(drop=True)
    df["month"] = df["date"].dt.to_period("M")
    df["duplicate_flag"] = df.duplicated(key, keep="first")

    # ---- coverage
    flows = df[~df["flow"].isin(NON_FLOW)]
    if flows.empty:
        raise DataValidationError("No revenue, expense or financing transactions remain after validation.")
    months = pd.period_range(flows["month"].min(), flows["month"].max(), freq="M")
    rep.months = [str(m) for m in months]
    counts = flows.groupby("month").size().reindex(months, fill_value=0)
    rep.empty_months = [str(m) for m, c in counts.items() if c == 0]
    if rep.empty_months:
        rep.add("warning", "missing_months", "Months with no transactions inside the data range (treated as zero "
                "activity - check for missing exports): " + ", ".join(month_label(m) for m in rep.empty_months),
                len(rep.empty_months))

    partial = set()
    txn = flows[flows["granularity"] == "transaction"]
    if not txn.empty and len(months) > 1 and (flows["granularity"] == "transaction").all():
        median_count = counts[counts > 0].median()
        first_m, last_m = months[0], months[-1]
        start, end = txn["date"].min(), txn["date"].max()
        if start.day > 7 and counts[first_m] < 0.6 * median_count:
            partial.add(str(first_m))
        if end.day < last_m.days_in_month - 6 and counts[last_m] < 0.6 * median_count:
            partial.add(str(last_m))
    rep.partial_months = sorted(partial)
    rep.full_months = [m for m in rep.months if m not in partial]
    if partial:
        rep.add("info", "partial_month", "Partial months detected (data starts late / ends early): "
                + ", ".join(month_label(m) for m in sorted(partial))
                + ". They count toward totals but are excluded from trends, burn-rate averages and forecast "
                "training so they do not distort run-rates.")

    rep.date_start = str(df["date"].min().date())
    rep.date_end = str(df["date"].max().date())
    if len(rep.full_months) < 3:
        rep.add("warning", "short_history", f"Only {len(rep.full_months)} full month(s) of data: trends and "
                "forecasts will be low-confidence. 6-12+ months is recommended.")

    # ---- classification quality
    rep.classification_methods = {k: int(v) for k, v in df["classified_by"].value_counts().items()}
    fallback = df["classified_by"] == "sign-fallback"
    if fallback.any():
        share = fallback.mean()
        level = "warning" if share > 0.10 else "info"
        rep.add(level, "unclassified", f"{fallback.sum()} rows ({share:.0%}) matched no category rule and were "
                "classified by sign only (inflow = income, outflow = expense). Adding a Category column improves "
                "accuracy.", int(fallback.sum()), [f"{r.description[:40]} ({r.amount:,.2f})"
                                                   for r in df[fallback].head(5).itertuples()])

    opening = df[df["flow"] == OPENING]
    if not opening.empty:
        rep.add("info", "opening_balance", f"Opening balance line(s) found: {fmt_money(opening['amount'].sum())}. "
                "Used as starting cash, not as income.")
    if (df["flow"] == REVENUE).sum() == 0:
        rep.add("warning", "no_revenue", "No revenue transactions were identified.")

    rep.rows_valid = len(df)

    # ---- data quality score (transparent formula, also printed in the report)
    completeness = rep.rows_valid / rep.rows_loaded if rep.rows_loaded else 0
    penalty = 20 * float(fallback.mean()) + 5 * min(len(rep.empty_months), 4) \
        + (10 if len(rep.full_months) < 6 else 0) + 2 * min(len(rep.warnings), 5)
    rep.data_quality_score = int(max(0, min(100, round(100 * completeness - penalty))))

    return df[CLEAN_COLUMNS + ["duplicate_flag"]], rep


def render_validation_report(rep: ValidationReport, tx: pd.DataFrame, sym: str) -> str:
    lines = ["# Data Validation & Preprocessing Report", "",
             f"- **Files read:** {', '.join(rep.files_read) or 'none'}",
             f"- **Rows loaded / valid:** {rep.rows_loaded:,} / {rep.rows_valid:,}",
             f"- **Date range:** {rep.date_start} to {rep.date_end} ({len(rep.months)} months, "
             f"{len(rep.full_months)} full)",
             f"- **Data quality score:** {rep.data_quality_score}/100", "",
             "## Detected layouts", "",
             md_table(["Source", "Layout"], rep.layouts.items(), "ll"), "",
             "## Classification", "",
             "Each row is mapped to a standard category and a cash-flow class (revenue, operating expense, "
             "investing, financing, transfer) using keyword rules on the Category column first, then the "
             "Description. Rows matching no rule fall back to their sign.", "",
             md_table(["Method", "Rows"], rep.classification_methods.items()), "",
             md_table(["Flow class", "Rows", "Net amount"],
                      [(f, int(len(g)), fmt_money(g["amount"].sum(), sym, 2))
                       for f, g in tx.groupby("flow")]), "",
             "## Issues", ""]
    if not rep.issues:
        lines.append("No issues found.")
    for i in rep.issues:
        icon = {"error": "ERROR", "warning": "WARNING", "info": "INFO"}[i.level]
        cnt = f" ({i.count} rows)" if i.count else ""
        lines.append(f"- **{icon}** `{i.code}`{cnt}: {i.message}")
        if i.examples:
            lines.append(f"  - Examples: {'; '.join(i.examples)}")
    lines += ["", "## Data quality score formula", "",
              "`score = 100 x (valid rows / loaded rows) - 20 x (share of rows classified by sign only) "
              "- 5 x (empty months, max 4) - 10 if fewer than 6 full months - 2 x (warnings, max 5)`", ""]
    return "\n".join(lines)

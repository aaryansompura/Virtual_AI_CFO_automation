"""Data validation and preprocessing: turns raw loaded rows into a clean, classified transaction table."""
from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .classification import NON_FLOW, OPENING, OPERATING_REVENUE, Rules, classify, flag_one_offs
from .loader import LoadResult, parse_dates
from .subledgers import apply_pattern_labels, label_linked
from .utils import fmt_money, md_table, month_label

CLEAN_COLUMNS = ["date", "month", "description", "counterparty", "reference_id", "payment_method", "category",
                 "sub_category", "std_category",
                 "flow", "amount", "balance", "source", "source_row", "granularity", "classified_by", "one_off",
                 "linked_file", "link_method"]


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
    files_excluded: dict[str, str] = field(default_factory=dict)
    settings: dict = field(default_factory=dict)       # what was taken from company_profile.json
    rows_loaded: int = 0
    rows_valid: int = 0
    date_start: str | None = None
    date_end: str | None = None
    data_first_date: str | None = None                 # first / last transaction actually in the data
    data_last_date: str | None = None
    months: list[str] = field(default_factory=list)
    full_months: list[str] = field(default_factory=list)
    partial_months: list[str] = field(default_factory=list)
    empty_months: list[str] = field(default_factory=list)
    classification_methods: dict[str, int] = field(default_factory=dict)
    data_quality_score: int = 0
    data_quality: dict = field(default_factory=dict)     # evidence behind the score (see vcfo/reconciliation.py)
    issues: list[Issue] = field(default_factory=list)
    pattern_labels: list[dict] = field(default_factory=list)   # rows labelled from their narration pattern
    document_payments: Any = None                        # ledger rows with a document reference (not serialised)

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
        d.pop("document_payments", None)
        d["error_count"] = len(self.errors)
        d["warning_count"] = len(self.warnings)
        return d


def _examples(df: pd.DataFrame, n: int = 5) -> list[str]:
    return [f"{r.source} row {r.source_row}" for r in df.head(n).itertuples()]


def preprocess(load: LoadResult, today: _dt.date | None = None, date_format: str = "auto",
               period: tuple[str, str] | None = None,
               rules: Rules | None = None,
               one_off: dict | None = None,
               label_pattern: tuple[float, int] | None = None) -> tuple[pd.DataFrame, ValidationReport]:
    """Clean and classify the loaded rows. period: (start, end) ISO dates from the settings file; rows
    outside it are removed and every month of it is reported, including months with no data."""
    rep = ValidationReport(files_read=list(load.files_read), layouts=dict(load.layouts),
                           files_excluded=dict(load.files_excluded))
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

    # Ledger rows that point at a document (invoice / bill ID), kept before the period filter: settling an
    # invoice issued before the period, or receipts before it, decide the opening receivables.
    if "reference_id" in df.columns:
        refs = df["reference_id"].fillna("").astype(str).str.strip()
        rep.document_payments = df.loc[refs != "", ["date", "amount", "source", "source_row"]].assign(
            reference_id=refs[refs != ""])

    # ---- analysis period from the settings file
    if period is not None:
        p_start, p_end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
        outside = (df["date"] < p_start) | (df["date"] > p_end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
        if outside.any():
            rep.add("info", "outside_period", f"Rows dated outside the analysis period {period[0]} to {period[1]} "
                    "(company_profile.json data_period) were left out.", int(outside.sum()), _examples(df[outside]))
        df = df[~outside]
        if df.empty:
            raise DataValidationError(f"No rows fall inside the analysis period {period[0]} to {period[1]} set in "
                                      "company_profile.json data_period.")

    if df.empty:
        raise DataValidationError("All rows failed validation (dates/amounts). See the validation report.")

    # ---- direction and classification
    # Direction (money in / out) is the amount's sign, which the loader set from the type or debit/credit
    # columns, or the signed amount itself. Nothing below changes it, and descriptions are never read.
    for col in ("account_code", "sub_category", "reference_id", "payment_method", "linked_file", "link_method"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    df["direction"] = np.where(df["amount"] > 0, 1, -1)
    cls = [classify(c, d, a, sc, rules, dt) for c, d, a, sc, dt in
           zip(df["category_raw"], df["direction"], df["account_code"], df["sub_category"], df["date"])]
    df = df.assign(category=[c[0] for c in cls], std_category=[c[1] for c in cls],
                   flow=[c[2] for c in cls], classified_by=[c[3] for c in cls])

    # an unlabelled row that settles a known document takes the label of the other rows linked to that file
    labelled = label_linked(df)
    if labelled:
        rep.add("info", "labelled_by_link", f"{labelled} row(s) had no category but are linked to an invoice, bill, "
                "settlement or employee; they take the category of the other rows linked to the same file.", labelled)

    # then: a row with no label takes the one its narration pattern consistently carries in the company's own rows
    if label_pattern and label_pattern[1]:
        rep.pattern_labels = apply_pattern_labels(df, *label_pattern)
        if rep.pattern_labels:
            rep.add("info", "labelled_by_pattern", f"{len(rep.pattern_labels)} row(s) had no category; each took the label "
                    "that other rows with the same narration carry (listed under Classification).", len(rep.pattern_labels))

    # ---- a signed-amount file with no negatives and no type column: report it, do not guess
    for src, g in df.groupby("source"):
        if g["sign_mode"].iloc[0] == "signed" and len(g) >= 5 and (g["amount"] < 0).sum() == 0:
            rep.add("warning", "no_direction", f"[{src}] has no negative amounts and no type or debit/credit column, "
                    "so every row was read as money in. If some rows are costs, add a type column (income / "
                    "expense) or sign the amounts.", len(g))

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
    o = one_off or {}
    df["one_off"] = flag_one_offs(df, o.get("max_months", 1), o.get("one_off_categories"),
                                  o.get("recurring_categories"))

    # ---- coverage
    flows = df[~df["flow"].isin(NON_FLOW)]
    if flows.empty:
        raise DataValidationError("No revenue, expense or financing transactions remain after validation.")
    if period is not None:
        months = pd.period_range(pd.Timestamp(period[0]).to_period("M"), pd.Timestamp(period[1]).to_period("M"),
                                 freq="M")
    else:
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
        start, end = txn["date"].min(), txn["date"].max()
        start_m, end_m = start.to_period("M"), end.to_period("M")
        # months of the settings period before the data starts / after it ends hold no data at all
        partial.update(str(m) for m in months if m < start_m or m > end_m)
        if start.day > 7 and counts[start_m] < 0.6 * median_count:
            partial.add(str(start_m))
        if end.day < end_m.days_in_month - 6 and counts[end_m] < 0.6 * median_count:
            partial.add(str(end_m))
    rep.partial_months = sorted(partial)
    rep.full_months = [m for m in rep.months if m not in partial]
    if partial:
        rep.add("info", "partial_month", "Partial months detected (data starts late / ends early): "
                + ", ".join(month_label(m) for m in sorted(partial))
                + ". They count toward totals but are excluded from trends, burn-rate averages and forecast "
                "training so they do not distort run-rates.")

    rep.data_first_date = str(df["date"].min().date())
    rep.data_last_date = str(df["date"].max().date())
    # the reporting period is the settings period, not the first / last transaction
    rep.date_start = period[0] if period is not None else rep.data_first_date
    rep.date_end = period[1] if period is not None else rep.data_last_date
    if len(rep.full_months) < 3:
        rep.add("warning", "short_history", f"Only {len(rep.full_months)} full month(s) of data: trends and "
                "forecasts will be low-confidence. 6-12+ months is recommended.")

    # ---- classification quality
    rep.classification_methods = {k: int(v) for k, v in df["classified_by"].value_counts().items()}
    fallback = df["classified_by"] == "direction-fallback"
    if fallback.any():
        share = fallback.mean()
        level = "warning" if share > 0.10 else "info"
        rep.add(level, "unclassified", f"{fallback.sum()} rows ({share:.0%}) matched no category rule and were "
                "classified by direction only (money in = other_income, money out = operating_expense). Add a Category or "
                "account code column, or classification_rules / chart_of_accounts in company_profile.json to "
                "improve "
                "accuracy.", int(fallback.sum()), [f"{r.description[:40]} ({fmt_money(r.amount, '', 2)})"
                                                   for r in df[fallback].head(5).itertuples()])

    opening = df[df["flow"] == OPENING]
    if not opening.empty:
        rep.add("info", "opening_balance", f"Opening balance line(s) found: {fmt_money(opening['amount'].sum())}. "
                "Used as starting cash, not as income.")
    if (df["flow"] == OPERATING_REVENUE).sum() == 0:
        rep.add("warning", "no_revenue", "No operating revenue entries were identified.")

    rep.rows_valid = len(df)

    # The data quality score is set by the orchestrator from evidence (vcfo/reconciliation.py): summary figures
    # the ledger reproduces, unclassified money and component differences.

    return df[CLEAN_COLUMNS + ["duplicate_flag"]], rep


def render_validation_report(rep: ValidationReport, tx: pd.DataFrame, sym: str) -> str:
    lines = ["# Data Validation & Preprocessing Report", "",
             f"- **Files read:** {', '.join(rep.files_read) or 'none'}",
             *([f"- **Settings file:** {st['file']}: currency {st['currency']} ({st['currency_symbol']}), "
                f"period {st['period_start']} to {st['period_end']}, opening cash "
                f"{fmt_money(st['opening_cash'], st['currency_symbol'], 2)} ({st['opening_cash_source']})"]
               if (st := rep.settings) else []),
             f"- **Rows loaded / valid:** {rep.rows_loaded:,} / {rep.rows_valid:,}",
             f"- **Reporting period (settings):** {rep.date_start} to {rep.date_end} ({len(rep.months)} months, "
             f"{len(rep.full_months)} full); transactions in the data run from {rep.data_first_date} to "
             f"{rep.data_last_date}",
             f"- **Data quality score:** {rep.data_quality_score}/100", "",
             "## Files not added to the money table", "",
             (md_table(["File", "Reason"], rep.files_excluded.items(), "ll") if rep.files_excluded else
              "None: every file was used."), "",
             "Each file's role (TRANSACTIONAL, AGGREGATE, MASTER, BALANCE) and the evidence for it is in "
             "`output/data/file_roles.json`.", "",
             "## Detected layouts", "",
             md_table(["Source", "Layout"], rep.layouts.items(), "ll"), "",
             "## Classification", "",
             "Each entry gets exactly one class: operating_revenue, other_income, operating_expense, investing, "
             "financing or transfer. Only structured fields are used, in this order: rules on the sub-category "
             "then the category label (configured classification_rules first, then the built-in generic rules; "
             "only a class that agrees with the entry's direction), the chart_of_accounts mapping (account code, "
             "sub-category, category), and finally the direction alone (money out = operating_expense, money in = "
             "other_income). Vendor names and keywords in descriptions are never used; a row with no category takes a "
             "label only through a document it settles, or from the label its narration pattern consistently carries in "
             "this company's own rows (thresholds in company_profile.json). The direction comes from the type or "
             "debit/credit column, or the amount's sign, and is never changed.", "",
             md_table(["Method", "Rows"], rep.classification_methods.items()), "",
             md_table(["Flow class", "Rows", "Net amount"],
                      [(f, int(len(g)), fmt_money(g["amount"].sum(), sym, 2))
                       for f, g in tx.groupby("flow")]), "",
             *render_pattern_labels(rep.pattern_labels, rep.settings, sym),
             "## Issues", ""]
    if not rep.issues:
        lines.append("No issues found.")
    for i in rep.issues:
        icon = {"error": "ERROR", "warning": "WARNING", "info": "INFO"}[i.level]
        cnt = f" ({i.count} rows)" if i.count else ""
        lines.append(f"- **{icon}** `{i.code}`{cnt}: {i.message}")
        if i.examples:
            lines.append(f"  - Examples: {'; '.join(i.examples)}")
    lines += ["", *render_data_quality(rep.data_quality, sym)]
    return "\n".join(lines)


def render_pattern_labels(rows: list[dict], settings: dict, sym: str,
                          heading: str = "### Labels applied from matching narrations") -> list[str]:
    if not rows:
        return []
    rule = (f"at least {settings['label_pattern_min_count']} rows and {settings['label_pattern_min_share']:.0%} of those "
            "with the same narration and direction agree") if settings.get("label_pattern_min_count") else "see settings"
    return [heading, "", f"{len(rows)} rows had no category. Rule: {rule}.", "",
            md_table(["Date", "Narration", "Amount", "Was", "Label applied", "Class", "Evidence"],
                     [(r["date"], r["description"][:44], fmt_money(r["amount"], sym), r["current_class"],
                       r["suggested_category"], r["suggested_class"], r["evidence"]) for r in rows], "llrllll"), ""]


def render_data_quality(dq: dict, sym: str, heading: str = "## Data quality score", max_rows: int = 40) -> list[str]:
    """Evidence behind the score: summary figures reproduced, unclassified money, component differences."""
    if not dq:
        return [heading, "", "Not computed.", ""]
    c, rec = dq["components"], dq["reconciliation"]
    rs = c["reproduced_share"]
    L = [heading, "",
         f"**{dq['score']}/100.** Formula: `{dq['formula']}`.", "",
         md_table(["Evidence", "Value", "Penalty"], [
             ("Summary figures reproduced from the ledger / invoices",
              f"{c['summary_figures_reproduced']} of {c['summary_figures_checked']}"
              + (f" ({rs:.1%})" if rs is not None else " (no summary files)"),
              f"-{dq['penalties']['summary figures not reproduced']:g}"),
             ("Money classified by direction only (no category rule)",
              f"{c['unclassified_share_of_money']:.1%} ({c['unclassified_rows']} rows)",
              f"-{dq['penalties']['unclassified money']:g}"),
             ("Component differences (total agrees, breakdown does not)", c["component_differences"],
              f"-{dq['penalties']['component differences']:g}"),
             ("Rows valid after validation", f"{c['valid_row_share']:.1%}",
              f"-{dq['penalties']['rows rejected in validation']:g}"),
         ], "lrr"), ""]
    for f in rec["files"]:
        if f["status"] != "checked":
            L.append(f"- {f['file']}: {f['status']}")
            continue
        L += [f"**{f['file']}**: {f['reproduced']} of {f['cells']} figures reproduced", "",
              md_table(["Column", "Reproduced", "Matched by"],
                       [(col["column"], f"{col['reproduced']}/{col['cells']}", col["matched_by"] or "nothing matched")
                        for col in f["columns"]], "lrl"), ""]
    if rec["unreproduced_count"]:
        L += [f"**Figures that could not be reproduced** ({rec['unreproduced_count']}"
              + (f", first {max_rows} shown" if rec["unreproduced_count"] > max_rows else "") + "):", "",
              md_table(["File", "Column", "Period", "Summary value", "Closest ledger value", "Ledger figure"],
                       [(u["file"], u["column"], u["period"], fmt_money(u["summary_value"], sym, 2),
                         fmt_money(u["ledger_value"], sym, 2) if u["ledger_value"] is not None else "-",
                         u["closest_ledger_figure"]) for u in rec["unreproduced"][:max_rows]], "lllrrl"), ""]
    elif rec["figures_checked"]:
        L += ["Every summary figure was reproduced.", ""]
    if rec["component_differences"]:
        L += ["**Component differences:**", ""] + [
            f"- {x['file']} {x['period']}: {x['total']} agrees, but not {', '.join(x['parts_not_reproduced'])}"
            for x in rec["component_differences"][:max_rows]] + [""]
    return L

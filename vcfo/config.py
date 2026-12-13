"""Run configuration.

input/company_profile.json is required on every run. From it come the currency, the analysis period and the
opening cash balance (plus optional tuning keys). CLI flags override it."""
from __future__ import annotations

import datetime as _dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .workdays import CURRENCY_COUNTRY, SALES_TAX_NAMES, WorkCalendar, find_country

PROFILE_FILENAME = "company_profile.json"

# ISO currency code -> symbol used in reports. Unknown codes are shown as "CODE ".
CURRENCY_SYMBOLS: dict[str, str] = {
    "INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CNY": "¥", "AUD": "A$", "CAD": "C$",
    "SGD": "S$", "NZD": "NZ$", "HKD": "HK$", "CHF": "CHF ", "AED": "AED ", "ZAR": "R", "BRL": "R$",
}


# Currencies whose locale groups digits in lakhs and crores (8,80,96,554; 8.81 Cr; 17.4 L).
INDIAN_GROUPING_CURRENCIES = {"INR", "NPR", "PKR", "BDT"}


class SettingsError(ValueError):
    """company_profile.json is missing, unreadable, or lacks a required setting."""

# Heuristic spend ceilings as a share of revenue, used only to flag possible overspending.
# They are rough reference points for venture-stage startups, not authoritative benchmarks;
# override them in company_profile.json -> "benchmarks" to match your industry and stage.
DEFAULT_BENCHMARKS: dict[str, float] = {
    "Payroll": 0.60,
    "Contractors": 0.10,
    "Marketing & Advertising": 0.15,
    "Software & SaaS": 0.06,
    "Cloud & Hosting": 0.10,
    "Rent & Facilities": 0.08,
    "Travel & Meals": 0.03,
    "Professional Services": 0.05,
    "Office & Equipment": 0.02,
    "Bank & Payment Fees": 0.03,
}


# Sub-category / category label keywords for planned, periodic spend (matched on the structured labels only,
# never on descriptions or vendor names). Such items are expected unless they exceed their own history.
DEFAULT_PLANNED_SUBCATEGORIES: tuple[str, ...] = (
    "event", "conference", "sponsorship", "annual", "licence", "license", "renewal", "insurance", "audit",
)
DEFAULT_ROUND_NORMAL = ["rent", "event", "insurance", "salar"]   # word starts: rent, events, insurance, salaries


def _leaves(obj: Any, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Any]]:
    if not isinstance(obj, dict):
        return [(path, obj)]
    return [x for k, v in obj.items() for x in _leaves(v, (*path, str(k).strip().lower()))]


def _with_nested_settings(data: dict[str, Any]) -> dict[str, Any]:
    """Fill settings not given at the top level from nested sections of the profile (e.g. books.currency,
    books.from / to, banking.balance_on_<date>, banking.sanctioned_od_limit). A top-level key always wins."""
    nested = [(p, v) for p, v in _leaves(data) if len(p) > 1 and v is not None]
    out = dict(data)

    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def find(pattern: str, ok=lambda v: True) -> Any:
        return next((v for p, v in nested if re.fullmatch(pattern, p[-1]) and ok(v)), None)

    def fill(key: str, value: Any) -> None:
        if value is not None and out.get(key) is None:
            out[key] = value

    fill("company_name", next((v for p, v in nested if p[-1] == "name"
                               and p[-2] in ("entity", "company", "business", "organisation", "organization")), None))
    fill("currency", find("currency", lambda v: isinstance(v, str)))
    if not isinstance(out.get("data_period"), dict) and not (out.get("period_start") and out.get("period_end")):
        sections: dict[tuple, dict] = {}
        for p, v in nested:
            if p[-1] in ("from", "to", "start", "end", "period_start", "period_end") \
                    and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
                sections.setdefault(p[:-1], {})["start" if p[-1] in ("from", "start", "period_start") else "end"] = v
        whole = next((s for s in sections.values() if len(s) == 2), None)
        if whole:
            out["data_period"] = whole
    start = (out.get("data_period") or {}).get("start") if isinstance(out.get("data_period"), dict) \
        else out.get("period_start")
    if start and out.get("opening_cash") is None and out.get("opening_balance") is None \
            and not isinstance(out.get("starting_capital"), dict):
        fill("opening_cash", find(r"(?:\w+_)?balance_(?:on|as_on|as_of)_" + re.escape(str(start)), number))
    fill("credit_limit", find(r"(?:\w+_)?(?:od|overdraft|cash_credit|credit_line)_limit", number))
    fill("sales_tax_rate", find(r"(?:gst|vat|tax|sales_tax)_rate(?:_on_sales)?", number))
    # the tax is called what the profile calls it: gst_rate_on_sales -> GST, vat_rate -> VAT
    named = next((m.group(1) for p, v in nested + [((k,), v) for k, v in data.items()] if number(v)
                  and (m := re.fullmatch(r"(gst|hst|vat|sales_tax)_rate(?:_on_sales)?", p[-1]))), None)
    fill("sales_tax_name", {"sales_tax": "sales tax"}.get(named, named.upper()) if named else None)
    fill("country", find("country", lambda v: isinstance(v, str)))
    for key, names in (("weekend_days", r"weekend_days|weekly_off(?:s|_days)?"), ("holidays", r"holidays|public_holidays")):
        fill(key, find(names, lambda v: isinstance(v, list)))
    # due dates of taxes and other statutory payments: any <name>_due_day / <name>_due_dates in a tax or
    # compliance section, or in any section when <name> is a tax
    due = {}
    for p, v in nested:
        m = re.fullmatch(r"(\w+?)_due_(?:day|days|date|dates)", p[-1])
        if m and (number(v) or isinstance(v, list)) and (
                re.search(r"tax|statutory|compliance", " ".join(p[:-1]))
                or re.fullmatch(r"gst|vat|hst|pf|epf|esi|tds|tcs|sales_tax|income_tax|advance_tax|payroll_tax", m[1])):
            due[m[1].replace("_", " ").upper() if len(m[1]) <= 4 else m[1].replace("_", " ")] = v
    if due:
        out["statutory_due_days"] = {**due, **(out.get("statutory_due_days") or {})}
    fill("approval_limit", find(r"(?:\w+_)?approval_limit", number))
    fill("opening_stock", find(r"opening_(?:stock|inventory)[\w-]*", number))
    return out


@dataclass
class Config:
    input_dir: Path
    output_dir: Path
    company_name: str = "Your Company"
    currency: str | None = None                # ISO code from the profile, e.g. "INR"
    currency_symbol: str = "$"                 # derived from currency unless the profile sets it
    number_format: str | None = None           # "indian" | "western"; derived from currency unless set
    period_start: str | None = None            # analysis period from the profile (YYYY-MM-DD, inclusive)
    period_end: str | None = None
    opening_cash: float | None = None          # cash on period_start
    opening_cash_source: str | None = None     # where opening_cash came from
    closing_cash_reference: dict[str, Any] | None = None   # closing balance stated in an input summary
    forecast_horizon: int = 12                 # months
    cash_buffer_months: float = 3.0            # minimum cash cushion, in months of gross burn
    anomaly_z_threshold: float = 3.5           # robust z-score cut-off for unusual transactions
    large_txn_share: float = 0.15              # one-off txn > this share of the month's expenses
    planned_subcategories: list[str] = field(default_factory=lambda: list(DEFAULT_PLANNED_SUBCATEGORIES))
                                               # sub-category / category label keywords for planned periodic
                                               # spend: expected unless above the item's own history
    planned_growth_tolerance: float = 0.5      # a periodic item is expected up to this much above the largest
                                               # earlier payment to the same payee / sub-category
    revenue_drop_z_threshold: float = 3.0      # robust z-score of a stream's month-on-month change marking a drop
    extreme_z_threshold: float = 10.0          # a size outlier this extreme is HIGH on its own
    round_amount_min: float = 50000.0          # round amount = a multiple of this, for every payee
    round_normal_categories: list = field(default_factory=lambda: list(DEFAULT_ROUND_NORMAL))
                                               # category / sub-category words where round amounts are normal
    customer_loss_share: float = 0.05          # flag a single customer's monthly revenue loss above this share
                                               # of the previous month's recurring revenue
    monte_carlo_paths: int = 5000
    random_seed: int = 42
    date_format: str = "auto"                  # auto | day-first | month-first (for dates like 03/04/2025)
    benchmarks: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_BENCHMARKS))
    profile_source: str | None = None
    chart_of_accounts: dict[str, Any] = field(default_factory=dict)   # account code / name -> category or class
    classification_rules: list[dict[str, Any]] = field(default_factory=list)  # label keyword -> class
    one_off_max_months: int = 1                # a category / sub-category occurring in at most this many months
                                               # of the period is one-off; anything that recurs is run-rate
    one_off_categories: list[str] = field(default_factory=list)       # always one-off (category / sub-category)
    recurring_categories: list[str] = field(default_factory=list)     # never one-off
    reporting_basis: str | None = None         # "accrual" | "cash" for profit, margin and growth; default:
                                               # accrual when document files (invoices / bills) exist, else cash
    receivables_overdue_risk_share: float = 0.25   # overdue receivables above this share of monthly operating
                                                   # revenue raise a receivables risk (high above 2x)
    stopped_paying_days: int = 60              # customer with overdue invoices and no payment for this long
    late_payer_median_days: float = 30.0       # chronic late payer: median days late above this ...
    late_payer_min_invoices: int = 3           # ... across at least this many paid invoices
    recommendation_materiality_share: float = 0.10   # an evidence-based impact worth this share of average
                                               # monthly operating expenses (cash) is material
    revenue_channels: list[str] = field(default_factory=list)  # counterparties / payment methods that are
                                               # sales channels (many customers), not customers
    volatility_min_mean_to_std: float = 1.0    # coefficient of variation only when |mean| >= this x std
    volatility_std_share_of_opex: float = 0.25  # otherwise volatile when std > this share of average opex
    credit_limit: float = 0.0                  # overdraft / cash-credit limit: cash may go down to minus this
    sales_tax_rate: float | None = None        # GST / VAT on sales, to take tax out of tax-inclusive files
    approval_limit: float | None = None        # single-payment approval limit, for the split-payment test
    label_pattern_min_share: float = 0.90      # a row with no category takes the label that at least this share of
                                               # the labelled rows with the same narration pattern carry ...
    label_pattern_min_count: int = 3           # ... when at least this many of them do (0 = rule off)
    stream_drop_share: float = 0.25            # a stream or channel this far below its last 3 months, when the
                                               # rest of the business is not, is a revenue drop
    opening_stock: float | None = None         # stock at cost on period_start, for cost of goods sold
    country: str | None = None                 # ISO code or name; else read from the address, else from the currency
    weekend_days: list | None = None           # e.g. ["Sunday", "2nd Saturday"]; default: the country's weekend
    holidays: list | None = None               # "YYYY-MM-DD", "MM-DD" (every year) or {"date", "name"}; default: the
                                               # country's fixed-date national holidays
    reversal_window_days: int = 30             # a receipt taken back within this many days bounced (0 = test off)
    statutory_due_days: dict = field(default_factory=dict)     # tax name -> day of the month, or a list of MM-DD
    statutory_next_working_day: bool = True    # a due date on a day off is met on the next working day
    sales_tax_name: str | None = None          # GST, VAT ...: the name used in every report
    working_capital_tolerance: float = 0.20    # receivable / stock / payable days this far from their usual level
                                               # for the time of year are outside the normal range

    @classmethod
    def load(cls, input_dir: Path, output_dir: Path, overrides: dict[str, Any] | None = None) -> "Config":
        cfg = cls(input_dir=Path(input_dir), output_dir=Path(output_dir))
        profile = Path(input_dir) / PROFILE_FILENAME
        if not profile.exists():
            raise SettingsError(f"{profile} is required on every run: it sets the currency, the analysis period "
                                "and the opening cash balance. See input/README.md for the format.")
        try:
            data = json.loads(profile.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise SettingsError(f"{profile} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise SettingsError(f"{profile} must be a JSON object")
        if "counterparty_rules" in data:
            raise SettingsError(f"{PROFILE_FILENAME}: counterparty_rules is not supported - classification never "
                                "uses vendor names. Use classification_rules on the category / sub-category "
                                "labels, or chart_of_accounts.")
        data = _with_nested_settings(data)
        cfg._apply(data)
        cfg._apply_profile(data)
        cfg.profile_source = str(profile)
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        cfg._apply(overrides)
        if "opening_cash" in overrides:
            cfg.opening_cash_source = "--opening-cash (command line)"
        cfg._check_required()
        cfg._locate(data)
        cfg._check()
        return cfg

    def _apply(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if key == "benchmarks" and isinstance(value, dict):
                self.benchmarks.update({str(k): float(v) for k, v in value.items()})
            elif hasattr(self, key) and key not in {"input_dir", "output_dir", "opening_cash_source",
                                                     "closing_cash_reference", "profile_source"}:
                current = getattr(self, key)
                if isinstance(current, (int, float)) and not isinstance(current, bool) and value is not None:
                    value = type(current)(value)
                elif key == "opening_cash" and value is not None:
                    value = float(value)
                setattr(self, key, value)

    def _apply_profile(self, data: dict[str, Any]) -> None:
        """Read the settings that live under other names or nested keys in company_profile.json."""
        # currency: "currency": "INR"; the symbol follows unless "currency_symbol" is given explicitly
        if self.currency:
            self.currency = str(self.currency).strip().upper()
            if "currency_symbol" not in data:
                self.currency_symbol = CURRENCY_SYMBOLS.get(self.currency, f"{self.currency} ")
        if self.number_format is None and self.currency:
            self.number_format = "indian" if self.currency in INDIAN_GROUPING_CURRENCIES else "western"
        # period: "data_period": {"start", "end"}, or flat "period_start" / "period_end"
        dp = data.get("data_period")
        if isinstance(dp, dict):
            self.period_start = dp.get("start", self.period_start)
            self.period_end = dp.get("end", self.period_end)
        # opening cash: "opening_cash", "opening_balance", or starting_capital.cash_balance_on_<period start>
        if self.opening_cash is not None:
            self.opening_cash_source = f"{PROFILE_FILENAME} opening_cash"
        elif data.get("opening_balance") is not None:
            self.opening_cash = float(data["opening_balance"])
            self.opening_cash_source = f"{PROFILE_FILENAME} opening_balance"
        else:
            sc = data.get("starting_capital")
            dated = {m.group(1): v for k, v in (sc.items() if isinstance(sc, dict) else [])
                     if (m := re.fullmatch(r"cash_balance_on_(\d{4}-\d{2}-\d{2})", str(k))) and v is not None}
            self._dated_balances = dated   # matched to the period start once the period is validated

    def _check_required(self) -> None:
        missing = []
        if not self.currency:
            missing.append('"currency" (ISO code, e.g. "INR")')
        if not self.period_start or not self.period_end:
            missing.append('"data_period": {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}')
        dated = getattr(self, "_dated_balances", {})
        if self.opening_cash is None and not dated:
            missing.append('opening balance ("opening_cash", or starting_capital.cash_balance_on_<period start>)')
        if missing:
            raise SettingsError(f"{PROFILE_FILENAME} is missing required setting(s): " + "; ".join(missing))
        for name in ("period_start", "period_end"):
            value = str(getattr(self, name))
            try:
                _dt.date.fromisoformat(value)
            except ValueError as exc:
                raise SettingsError(f"{PROFILE_FILENAME}: data_period {name[7:]} '{value}' is not a "
                                    "YYYY-MM-DD date") from exc
            setattr(self, name, value)
        if self.period_start > self.period_end:
            raise SettingsError(f"{PROFILE_FILENAME}: data_period start {self.period_start} is after end "
                                f"{self.period_end}")
        if self.opening_cash is None:
            if self.period_start not in dated:
                raise SettingsError(
                    f"{PROFILE_FILENAME}: starting_capital has a cash balance for {', '.join(sorted(dated))}, "
                    f"but the analysis period starts {self.period_start}. Give the balance on the period start "
                    "date, or set opening_cash.")
            self.opening_cash = float(dated[self.period_start])
            self.opening_cash_source = f"{PROFILE_FILENAME} starting_capital.cash_balance_on_{self.period_start}"

    def calendar(self) -> WorkCalendar:
        if getattr(self, "_calendar", None) is None:
            self._calendar = WorkCalendar(self.country, self.weekend_days, self.holidays)
        return self._calendar

    @property
    def tax_name(self) -> str:
        return self.sales_tax_name or "sales tax"

    def _locate(self, data: dict[str, Any]) -> None:
        """Country: the profile's, else the one its address names, else the one that uses its currency."""
        if self.country:
            found = find_country(self.country)
            if not found:
                raise SettingsError(f"{PROFILE_FILENAME}: country '{self.country}' is not known; use a two-letter "
                                    "ISO code, e.g. \"IN\"")
            self.country = found
        else:
            places = [v for p, v in _leaves(data) if isinstance(v, str)
                      and re.search(r"headquarters|address|registered_office|location|^city$", p[-1])]
            self.country = next((c for v in places if (c := find_country(v))), None) or CURRENCY_COUNTRY.get(self.currency)
        if not self.sales_tax_name:
            self.sales_tax_name = SALES_TAX_NAMES.get(self.country)

    def build_rules(self) -> "Rules":
        from .classification import Rules
        return Rules(self.chart_of_accounts, self.classification_rules)

    def settings_summary(self) -> dict[str, Any]:
        """What the run took from the settings file, for reports."""
        return {"file": PROFILE_FILENAME, "currency": self.currency, "currency_symbol": self.currency_symbol,
                "number_format": self.number_format,
                "chart_of_accounts_entries": len(self.chart_of_accounts or {}),
                "classification_rules": len(self.classification_rules or []),
                "period_start": self.period_start, "period_end": self.period_end,
                "reporting_basis": self.reporting_basis or "auto",
                "opening_cash": self.opening_cash, "opening_cash_source": self.opening_cash_source,
                "credit_limit": self.credit_limit, "label_pattern_min_share": self.label_pattern_min_share,
                "label_pattern_min_count": self.label_pattern_min_count,
                "calendar": self.calendar().summary(), "sales_tax_name": self.tax_name,
                "reversal_window_days": self.reversal_window_days,
                "statutory_due_days": dict(self.statutory_due_days or {}),
                "working_capital_tolerance": self.working_capital_tolerance}

    def _check(self) -> None:
        if not 1 <= self.forecast_horizon <= 36:
            raise ValueError("forecast_horizon must be between 1 and 36 months")
        if self.cash_buffer_months < 0:
            raise ValueError("cash_buffer_months cannot be negative")
        if self.date_format not in {"auto", "day-first", "month-first"}:
            raise ValueError("date_format must be 'auto', 'day-first' or 'month-first'")
        if self.credit_limit < 0:
            raise SettingsError("credit_limit cannot be negative (give the overdraft limit as a positive amount)")
        if not 0.5 < self.label_pattern_min_share <= 1:
            raise SettingsError("label_pattern_min_share must be above 0.5 and at most 1, e.g. 0.90")
        if self.label_pattern_min_count < 0:
            raise SettingsError("label_pattern_min_count must be 0 (rule off) or a positive number of rows")
        if not 0 < self.stream_drop_share < 1:
            raise SettingsError("stream_drop_share must be a share between 0 and 1, e.g. 0.25")
        for name in ("weekend_days", "holidays"):
            if not isinstance(getattr(self, name) or [], list):
                raise SettingsError(f"{name} must be a list")
        try:
            self.calendar()
        except ValueError as exc:
            raise SettingsError(f"{PROFILE_FILENAME}: weekend_days / holidays: {exc}") from exc
        if not 0 <= self.reversal_window_days <= 365:
            raise SettingsError("reversal_window_days must be between 0 (test off) and 365")
        if not 0 < self.working_capital_tolerance < 1:
            raise SettingsError("working_capital_tolerance must be a share between 0 and 1, e.g. 0.20")
        if not isinstance(self.statutory_due_days or {}, dict):
            raise SettingsError('statutory_due_days must be an object, e.g. {"GST": 20, "advance tax": ["06-15", "09-15"]}')
        for name, rule in (self.statutory_due_days or {}).items():
            ok = (all(re.fullmatch(r"(?:\d{4}-)?(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])", str(d)) for d in rule)
                  if isinstance(rule, list) and rule else
                  isinstance(rule, int) and not isinstance(rule, bool) and 1 <= rule <= 31)
            if not ok:
                raise SettingsError(f"statutory_due_days: {name} must be a day of the month (1-31) or a list of MM-DD dates")
        if self.sales_tax_rate is not None and not 0 <= self.sales_tax_rate < 1:
            raise SettingsError("sales_tax_rate must be a share, e.g. 0.12 for 12%")
        if self.monte_carlo_paths < 100:
            raise ValueError("monte_carlo_paths must be at least 100")
        if self.number_format not in ("indian", "western"):
            raise SettingsError("number_format must be 'indian' or 'western'")
        if self.reporting_basis is not None and self.reporting_basis not in ("accrual", "cash"):
            raise SettingsError("reporting_basis must be 'accrual' or 'cash' (or left out for automatic)")
        if not 0 < self.receivables_overdue_risk_share <= 5:
            raise SettingsError("receivables_overdue_risk_share must be a share of monthly revenue, e.g. 0.25")
        if self.late_payer_median_days < 0 or self.late_payer_min_invoices < 1:
            raise SettingsError("late_payer_median_days must be >= 0 and late_payer_min_invoices at least 1")
        if not 0 < self.recommendation_materiality_share <= 10:
            raise SettingsError("recommendation_materiality_share must be a share of monthly expenses, e.g. 0.10")
        if self.stopped_paying_days < 1:
            raise SettingsError("stopped_paying_days must be at least 1")
        if not isinstance(self.revenue_channels or [], list):
            raise SettingsError("revenue_channels must be a list of counterparty or payment-method names")
        if not isinstance(self.planned_subcategories or [], list):
            raise SettingsError("planned_subcategories must be a list of sub-category / category keywords")
        if self.planned_growth_tolerance < 0:
            raise SettingsError("planned_growth_tolerance cannot be negative (0.5 = up to 50% above history)")
        if self.revenue_drop_z_threshold <= 0:
            raise SettingsError("revenue_drop_z_threshold must be positive")
        if self.extreme_z_threshold <= self.anomaly_z_threshold:
            raise SettingsError("extreme_z_threshold must be above anomaly_z_threshold")
        if not isinstance(self.round_normal_categories, list):
            raise SettingsError("round_normal_categories must be a list of words")
        if self.round_amount_min <= 0:
            raise SettingsError("round_amount_min must be positive")
        if not 0 < self.customer_loss_share < 1:
            raise SettingsError("customer_loss_share must be between 0 and 1")
        if self.one_off_max_months < 1:
            raise SettingsError("one_off_max_months must be at least 1")
        if not isinstance(self.classification_rules or [], list):
            raise SettingsError("classification_rules must be a list of {\"match\": ..., \"class\": ...} rules")
        if not isinstance(self.chart_of_accounts or {}, dict):
            raise SettingsError("chart_of_accounts must be an object: {\"account code or name\": category or class}")
        try:
            self.build_rules()
        except ValueError as exc:
            raise SettingsError(f"{PROFILE_FILENAME}: {exc}") from exc

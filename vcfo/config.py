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
        cfg._apply(data)
        cfg._apply_profile(data)
        cfg.profile_source = str(profile)
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        cfg._apply(overrides)
        if "opening_cash" in overrides:
            cfg.opening_cash_source = "--opening-cash (command line)"
        cfg._check_required()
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
                "opening_cash": self.opening_cash, "opening_cash_source": self.opening_cash_source}

    def _check(self) -> None:
        if not 1 <= self.forecast_horizon <= 36:
            raise ValueError("forecast_horizon must be between 1 and 36 months")
        if self.cash_buffer_months < 0:
            raise ValueError("cash_buffer_months cannot be negative")
        if self.date_format not in {"auto", "day-first", "month-first"}:
            raise ValueError("date_format must be 'auto', 'day-first' or 'month-first'")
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

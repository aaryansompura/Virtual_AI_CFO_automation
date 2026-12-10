"""Run configuration. Optional overrides come from input/company_profile.json and CLI flags."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROFILE_FILENAME = "company_profile.json"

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


@dataclass
class Config:
    input_dir: Path
    output_dir: Path
    company_name: str = "Your Company"
    currency_symbol: str = "$"
    opening_cash: float | None = None          # cash at the start of the data, if known
    forecast_horizon: int = 12                 # months
    cash_buffer_months: float = 3.0            # minimum cash cushion, in months of gross burn
    anomaly_z_threshold: float = 3.5           # robust z-score cut-off for unusual transactions
    large_txn_share: float = 0.15              # one-off txn > this share of the month's expenses
    monte_carlo_paths: int = 5000
    random_seed: int = 42
    date_format: str = "auto"                  # auto | day-first | month-first (for dates like 03/04/2025)
    benchmarks: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_BENCHMARKS))
    profile_source: str | None = None

    @classmethod
    def load(cls, input_dir: Path, output_dir: Path, overrides: dict[str, Any] | None = None) -> "Config":
        cfg = cls(input_dir=Path(input_dir), output_dir=Path(output_dir))
        profile = Path(input_dir) / PROFILE_FILENAME
        if profile.exists():
            try:
                data = json.loads(profile.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{profile} is not valid JSON: {exc}") from exc
            cfg._apply(data)
            cfg.profile_source = str(profile)
        cfg._apply({k: v for k, v in (overrides or {}).items() if v is not None})
        cfg._check()
        return cfg

    def _apply(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if key == "benchmarks" and isinstance(value, dict):
                self.benchmarks.update({str(k): float(v) for k, v in value.items()})
            elif hasattr(self, key) and key not in {"input_dir", "output_dir"}:
                current = getattr(self, key)
                if isinstance(current, (int, float)) and not isinstance(current, bool) and value is not None:
                    value = type(current)(value)
                elif key == "opening_cash" and value is not None:
                    value = float(value)
                setattr(self, key, value)

    def _check(self) -> None:
        if not 1 <= self.forecast_horizon <= 36:
            raise ValueError("forecast_horizon must be between 1 and 36 months")
        if self.cash_buffer_months < 0:
            raise ValueError("cash_buffer_months cannot be negative")
        if self.date_format not in {"auto", "day-first", "month-first"}:
            raise ValueError("date_format must be 'auto', 'day-first' or 'month-first'")
        if self.monte_carlo_paths < 100:
            raise ValueError("monte_carlo_paths must be at least 100")

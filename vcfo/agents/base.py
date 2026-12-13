"""Agent base class and the shared pipeline context passed between agents."""
from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import Config
from ..utils import fmt_number
from ..validation import ValidationReport


@dataclass
class Check:
    """One integrity check on an agent's output (reconciliations, schema, sanity bounds)."""
    agent: str
    name: str
    passed: bool
    detail: str = ""
    critical: bool = True


class HandoffValidationError(Exception):
    """An agent produced output that failed a critical integrity check; downstream agents must not use it."""


@dataclass
class PipelineContext:
    config: Config
    transactions: pd.DataFrame
    validation: ValidationReport
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    documents: dict[str, Any] = field(default_factory=dict)   # invoices / bills analysis (vcfo/documents.py)
    outputs: dict[str, str] = field(default_factory=dict)   # artefact name -> path

    @property
    def months(self) -> pd.PeriodIndex:
        return pd.PeriodIndex(self.validation.months, freq="M")

    @property
    def full_months(self) -> pd.PeriodIndex:
        return pd.PeriodIndex(self.validation.full_months, freq="M")

    @property
    def tax_name(self) -> str:
        return (self.documents.get("sales_tax") or {}).get("name", "sales tax")

    @property
    def incl(self) -> str:
        """' incl. GST' when ledger, invoice and bill amounts include the sales tax, else ''."""
        return (self.documents.get("sales_tax") or {}).get("cash", "")

    @property
    def rep(self) -> str:
        """The same label for figures on the reporting basis: ' excl. GST', ' incl. GST' or ''."""
        return (self.documents.get("sales_tax") or {}).get("reporting" if self.documents.get("reporting_basis") == "accrual"
                                                           else "cash", "")

    @property
    def sym(self) -> str:
        return self.config.currency_symbol


class Agent(ABC):
    key: str = ""                 # handoff key, e.g. "financial_summary"
    name: str = ""                # human name
    output_file: str = ""         # relative to output dir; "" if the agent writes no markdown
    requires: tuple[str, ...] = ()

    def __init__(self, logger: logging.Logger | None = None):
        self.log = logger or logging.getLogger(f"vcfo.{self.key}")

    # -- lifecycle -------------------------------------------------------------------------------
    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        missing = [r for r in self.requires if r not in ctx.results]
        if missing:
            raise HandoffValidationError(f"{self.name} needs outputs from: {', '.join(missing)}")
        self.log.info("%s: analysing", self.name)
        data = self.analyze(ctx)
        checks = self.verify(data, ctx)
        ctx.checks.extend(checks)
        failed = [c for c in checks if not c.passed and c.critical]
        for c in checks:
            (self.log.info if c.passed else self.log.error)("  check %-40s %s %s", c.name,
                                                             "PASS" if c.passed else "FAIL", c.detail)
        if failed:
            raise HandoffValidationError(f"{self.name} output failed integrity checks: "
                                         + "; ".join(f"{c.name} ({c.detail})" for c in failed))
        data["_agent"] = {"name": self.name, "checks_passed": sum(c.passed for c in checks),
                          "checks_total": len(checks)}
        ctx.results[self.key] = data
        if self.output_file:
            path = Path(ctx.config.output_dir) / self.output_file
            path.parent.mkdir(parents=True, exist_ok=True)
            self.write(path, data, ctx)
            ctx.outputs[self.name] = str(path)
            self.log.info("%s: wrote %s", self.name, path)
        return data

    @abstractmethod
    def analyze(self, ctx: PipelineContext) -> dict[str, Any]:
        ...

    def verify(self, data: dict[str, Any], ctx: PipelineContext) -> list[Check]:
        return []

    def write(self, path: Path, data: dict[str, Any], ctx: PipelineContext) -> None:
        path.write_text(self.render(data, ctx), encoding="utf-8")

    def render(self, data: dict[str, Any], ctx: PipelineContext) -> str:  # pragma: no cover
        raise NotImplementedError

    # -- check helpers ---------------------------------------------------------------------------
    def check_close(self, name: str, a: float, b: float, tol: float = 0.01, critical: bool = True) -> Check:
        ok = a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)) * 1e-6)
        return Check(self.key, name, bool(ok), f"{fmt_number(a, 2)} vs {fmt_number(b, 2)}" if ok or (a is not None and b is not None)
                     else "missing value", critical)

    def check_finite(self, name: str, values: dict[str, Any], critical: bool = True) -> Check:
        bad = [k for k, v in values.items()
               if v is not None and isinstance(v, (int, float)) and math.isnan(float(v))]
        return Check(self.key, name, not bad, "NaN in: " + ", ".join(bad) if bad else "all finite", critical)

    def check_true(self, name: str, cond: bool, detail: str = "", critical: bool = True) -> Check:
        return Check(self.key, name, bool(cond), detail, critical)

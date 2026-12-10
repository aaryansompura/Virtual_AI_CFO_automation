"""Pipeline orchestrator: load -> validate -> Agent 1 -> 2 -> 3 -> 4 -> 5, with validated hand-offs."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from .agents.base import Check, HandoffValidationError, PipelineContext
from .agents.cash_flow import CashFlowAnalystAgent
from .agents.cfo_report import CFOReportingAgent
from .agents.data_analyst import FinancialDataAnalystAgent
from .agents.forecasting import FinancialForecastingAgent
from .agents.strategy import FinancialStrategyAgent
from .config import Config
from .loader import LoaderError, load_input
from .utils import write_json, write_text
from .validation import DataValidationError, preprocess, render_validation_report

AGENT_CLASSES = [FinancialDataAnalystAgent, CashFlowAnalystAgent, FinancialForecastingAgent,
                 FinancialStrategyAgent, CFOReportingAgent]
STAGES = {"analyst": 0, "cashflow": 1, "forecast": 2, "strategy": 3, "report": 4}


def setup_logging(output_dir: Path, verbose: bool = False) -> logging.Logger:
    log = logging.getLogger("vcfo")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    log.addHandler(console)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(output_dir / "logs" / "pipeline.log", mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


def run_pipeline(config: Config, stage: str = "all", log: logging.Logger | None = None) -> PipelineContext:
    """Run the full pipeline, or a single agent stage (earlier stages are reloaded from output/data)."""
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = log or logging.getLogger("vcfo")
    data_dir = out / "data"

    # ---- 1-2. read and validate
    log.info("Reading financial files from %s", config.input_dir)
    load = load_input(Path(config.input_dir))
    tx, report = preprocess(load, date_format=config.date_format)
    log.info("Validated %d of %d rows from %d file(s); %d months (%s to %s); data quality %d/100",
             report.rows_valid, report.rows_loaded, len(report.files_read), len(report.months),
             report.date_start, report.date_end, report.data_quality_score)
    for issue in report.issues:
        if issue.level != "info":
            log.warning("validation: %s", issue.message)
    data_dir.mkdir(parents=True, exist_ok=True)
    tx.to_csv(data_dir / "clean_transactions.csv", index=False)
    ctx = PipelineContext(config=config, transactions=tx, validation=report)

    # ---- 3-5. agents
    agents = [cls(logging.getLogger(f"vcfo.{cls.key}")) for cls in AGENT_CLASSES]
    if stage == "all":
        to_run = agents
    elif stage == "validate":
        to_run = []
    else:
        idx = STAGES[stage]
        for prev in agents[:idx]:
            path = data_dir / f"{prev.key}.json"
            if not path.exists():
                raise HandoffValidationError(f"Stage '{stage}' needs {path}; run the earlier stages first "
                                             "(or run the full pipeline).")
            ctx.results[prev.key] = json.loads(path.read_text(encoding="utf-8"))
        checks_path = data_dir / "checks.json"
        if checks_path.exists():
            ctx.checks = [Check(**c) for c in json.loads(checks_path.read_text(encoding="utf-8"))
                          if c["agent"] in {a.key for a in agents[:idx]}]
        to_run = [agents[idx]]

    for agent in to_run:
        data = agent.run(ctx)
        write_json(data_dir / f"{agent.key}.json", data)   # validated hand-off for the next agent
        write_json(data_dir / "checks.json", [c.__dict__ for c in ctx.checks])

    write_text(out / "validation" / "data_validation_report.md", render_validation_report(report, tx, config.currency_symbol))
    write_json(data_dir / "validation.json", report.to_dict())
    ctx.outputs["Validation report"] = str(out / "validation" / "data_validation_report.md")
    passed = sum(c.passed for c in ctx.checks)
    log.info("Integrity checks: %d/%d passed", passed, len(ctx.checks))
    return ctx


__all__ = ["run_pipeline", "setup_logging", "STAGES", "LoaderError", "DataValidationError", "HandoffValidationError"]

"""Pipeline orchestrator: load -> validate -> Agent 1 -> 2 -> 3 -> 4 -> 5, with validated hand-offs."""
from __future__ import annotations

import re

import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .accrual import build_pnl, sales_tax_labels
from .cash_commitments import build_cash_plan
from .agents.base import Check, HandoffValidationError, PipelineContext
from .agents.cash_flow import CashFlowAnalystAgent
from .agents.cfo_report import CFOReportingAgent
from .agents.data_analyst import FinancialDataAnalystAgent
from .agents.forecasting import FinancialForecastingAgent
from .agents.strategy import FinancialStrategyAgent
from .config import Config
from .crosscheck import findings, loan_position
from .data_roles import assign_roles, select_money_sources
from .documents import analyse_all, load_documents, read_documents
from .loader import LoaderError, LoadIssue, load_input
from .payment_checks import late_statutory, pair_bounced
from .reconciliation import load_profiles, quality_score, reconcile
from .subledgers import USED_FOR, link_ledger, load_subledgers
from .utils import fmt_money, fmt_number, set_number_format, write_json, write_text
from .working_capital import measure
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


def _files_used(load, docs: list[dict], subs: dict, rec: dict, config: Config) -> dict[str, str]:
    """What each input file was used for."""
    used = {name: "the cash ledger (every cash figure)" for name in load.layouts}
    for d in docs:
        used[d["file"]] = ("accrual revenue and receivables" if d["kind"] == "receivable"
                           else "purchases, payables and overpayment checks")
    for kind, x in subs.items():
        for name in x["file"].split(", "):
            used[name] = USED_FOR[kind]
    for f in rec["files"]:
        if f.get("status") == "checked" and f["file"] not in used:
            used[f["file"]] = "a cross-check: each figure is compared with the same figure rebuilt from the other files"
    used[Path(config.profile_source or "company_profile.json").name] = "settings"
    return used


def run_pipeline(config: Config, stage: str = "all", log: logging.Logger | None = None) -> PipelineContext:
    """Run the full pipeline, or a single agent stage (earlier stages are reloaded from output/data)."""
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = log or logging.getLogger("vcfo")
    set_number_format(config.number_format)   # money is grouped by the settings currency's locale
    data_dir = out / "data"

    # ---- 0. give every input file a data role (output/data/file_roles.json, data_profile.json)
    roles = assign_roles(Path(config.input_dir), data_dir)
    for entry in roles["files"]:
        log.info("data role: %-24s %-13s confidence %.2f", entry["file"], entry["role"], entry["confidence"])
    for rel in roles["relationships"]:
        log.info("data relationship: %s", rel)
    for name in roles["needs_review"]:
        log.warning("data role: %s needs review (evidence below the confidence threshold)", name)

    # ---- 1-2. read and validate
    log.info("Reading financial files from %s", config.input_dir)
    log.info("Settings from %s: currency %s, period %s to %s, opening cash %s (%s)", config.profile_source,
             config.currency, config.period_start, config.period_end, fmt_money(config.opening_cash, config.currency_symbol, 2),
             config.opening_cash_source)
    load = load_input(Path(config.input_dir), roles)

    # A cash summary in the input (left out of the money table) is a cross-check of the settings file's
    # opening cash; when the two agree, its last closing balance becomes an integrity check on our cash.
    op = select_money_sources(roles)["opening_cash"]
    if op and op["period"] == config.period_start[:7]:
        if abs(op["value"] - config.opening_cash) <= 1.0:
            if op.get("closing_reference"):
                config.closing_cash_reference = {**op["closing_reference"], "file": op["file"]}
        else:
            load.issues.append(LoadIssue(
                "warning", op["file"],
                f"{op['column']} for {op['period']} is {fmt_number(op['value'], 2)} but company_profile.json gives opening "
                f"cash {fmt_number(config.opening_cash, 2)}; the settings file is used. Check which is right."))
    # ---- link ledger rows to the documents they settle (invoices, bills, settlements, employees)
    subs = load_subledgers(Path(config.input_dir), set(load.layouts), config.date_format)
    doc_files = [d for d in read_documents(Path(config.input_dir), roles, config.date_format)
                 if d["file"] not in load.layouts]
    load.frames = [link_ledger(fr, doc_files, subs, config.date_format, config.reversal_window_days) for fr in load.frames]
    for kind, x in subs.items():
        log.info("supporting file: %s read as %s (%d rows)", x["file"], kind, len(x["frame"]))
    tx, report = preprocess(load, date_format=config.date_format, period=(config.period_start, config.period_end),
                            rules=config.build_rules(),
                            one_off={"max_months": config.one_off_max_months,
                                     "one_off_categories": config.one_off_categories,
                                     "recurring_categories": config.recurring_categories},
                            label_pattern=(config.label_pattern_min_share, config.label_pattern_min_count))
    report.settings = config.settings_summary()
    bounced = pair_bounced(tx, config.reversal_window_days)
    if bounced:                                # an unlabelled reversal took the class of the receipt it cancels
        report.classification_methods = {str(k): int(v) for k, v in tx["classified_by"].value_counts().items()}
    log.info("Validated %d of %d rows from %d file(s); %d months (%s to %s)",
             report.rows_valid, report.rows_loaded, len(report.files_read), len(report.months),
             report.date_start, report.date_end)
    for issue in report.issues:
        if issue.level != "info":
            log.warning("validation: %s", issue.message)
    data_dir.mkdir(parents=True, exist_ok=True)
    tx.to_csv(data_dir / "clean_transactions.csv", index=False)
    # ---- invoices / bills: accrual figures and receivables (not added to the money table)
    docs = load_documents(Path(config.input_dir), roles, report.document_payments, config.date_format)
    documents = analyse_all(docs, report.document_payments, tx, (config.period_start, config.period_end),
                            config.stopped_paying_days, config.late_payer_median_days,
                            config.late_payer_min_invoices)
    has_docs = bool(documents["receivables"] or documents["payables"])
    documents["reporting_basis_requested"] = config.reporting_basis or "auto"
    documents["reporting_basis"] = ("accrual" if has_docs else "cash") if config.reporting_basis in (None, "accrual") \
        else "cash"
    has_links = tx["linked_file"] != ""
    documents["links"] = {"rows": int(has_links.sum()),
                          "by_file": {str(k): {str(m): int(n) for m, n in g["link_method"].value_counts().items()}
                                      for k, g in tx[has_links].groupby("linked_file")}}
    documents["pnl"] = (build_pnl(docs, subs, tx, (config.period_start, config.period_end), config)
                        if documents["reporting_basis"] == "accrual" else None)
    documents["sales_tax"] = sales_tax_labels(tx, documents["pnl"], config)
    documents["working_capital"] = measure(documents, config.working_capital_tolerance)
    documents["pattern_labels"] = report.pattern_labels
    documents["cash_plan"] = build_cash_plan(docs, subs, tx, report.document_payments, documents["pnl"], config,
                                             report.months)
    documents["bounced"] = bounced
    documents["late_statutory"] = late_statutory(tx, config, (config.period_start, config.period_end))
    documents["loan"] = loan_position(subs, pd.Timestamp(config.period_end))
    for f in documents["files"]:
        log.info("documents: %s holds %d %s document(s) (%s)", f["file"], f["documents"], f["kind"], f["basis"])
    log.info("Reporting basis for profit, margin and growth: %s (requested: %s)", documents["reporting_basis"],
             documents["reporting_basis_requested"])

    # ---- data quality from evidence: summary figures reproduced, unclassified money, component differences
    frames = {}
    for d in sorted(docs, key=lambda x: len(x["frame"])):
        frames[d["kind"]] = d["frame"]
    rec = reconcile(Path(config.input_dir), roles, load_profiles(data_dir), tx,
                    pd.PeriodIndex(report.months, freq="M"), config.opening_cash, documents, frames)
    documents["findings"] = findings(documents, subs, tx, (config.period_start, config.period_end), config, rec)
    log.info("Cross-file checks: %d finding(s), %d ledger row(s) linked to documents", len(documents["findings"]),
             documents["links"]["rows"])
    documents["files_used"] = _files_used(load, docs, subs, rec, config)
    for name, use in documents["files_used"].items():
        if name in report.files_excluded:
            report.files_excluded[name] = (f"USED for {use}. Not added to the money table, so its money is counted "
                                           "once")
    write_json(data_dir / "documents.json", documents)
    dq = quality_score(rec, tx, report.rows_loaded, report.rows_valid)
    report.data_quality_score, report.data_quality = dq["score"], dq
    # the role stage only samples a summary file's columns; state the cell-by-cell reconciliation result instead
    checked = {f["file"]: f for f in rec["files"] if f.get("status") == "checked"}
    for name, reason in list(report.files_excluded.items()):
        if name in checked and not reason.startswith("USED for"):
            f = checked[name]
            report.files_excluded[name] = re.sub(r"\(\d+% of its figures reproduced\)",
                                                 f"({f['reproduced']} of {f['cells']} figures reproduced cell by cell)",
                                                 reason)
    log.info("Data quality %d/100: %d of %d summary figures reproduced, %.1f%% of money unclassified, "
             "%d component difference(s)", dq["score"], rec["figures_reproduced"], rec["figures_checked"],
             100 * dq["components"]["unclassified_share_of_money"], rec["component_difference_count"])
    ctx = PipelineContext(config=config, transactions=tx, validation=report, documents=documents)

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

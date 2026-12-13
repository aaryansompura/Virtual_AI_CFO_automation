"""Score the pipeline on every test dataset, and accept a change only when no dataset's score drops.

    python tests/score_datasets.py                  score the working copy and compare with the accepted scores
    python tests/score_datasets.py --accept         ... and store the new scores, refused when any score drops
    python tests/score_datasets.py --code <folder>  score another copy of the code (a folder holding vcfo/)

A score is the share of a dataset's expectations that hold. Expectations are facts known about the data (planted
problems, right answers, things that must not be reported) and rules every report must keep. Datasets: the companies the
tests generate, plus any folder in tests/local_datasets/ (git-ignored) holding input files and an expected.json."""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "local_datasets"
ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def generated() -> dict:
    import test_anomaly_judgement as a
    import test_payments_ranking_forecast as p
    import test_profile_rules as q
    import test_receivables_quality as r

    def receivables(inp: Path) -> None:
        r.write_invoice_company(inp)
        (inp / "company_profile.json").write_text(json.dumps(
            {"company_name": "Example Co", "currency": "INR", "opening_cash": 1000000,
             "data_period": {"start": "2025-01-01", "end": f"2025-{max(r.MONTHS):02d}-28"}}), encoding="utf-8")

    def anomalies(inp: Path) -> None:
        a.write_ledger(inp)
        a._profile(inp)

    return {"anomalies": (anomalies, [
                ["planted multi-sign payment is HIGH", "anomaly", "2025-11-22", "Misc payment", "high"],
                ["ad spike found", "anomaly", "2026-07-14", "Search ads 2026-07", None],
                ["yearly insurance not flagged", "no_anomaly", "2026-04-10", "Group health insurance"],
                ["seasonal power bill not flagged", "no_anomaly", "2026-07-13", "Power bill"],
                ["customer loss found as a drop", "drop", "Subscription Revenue", "2026-06"],
                ["seasonal channel fall not flagged", "no_drop", "Self-serve Sales", "2026-09"]]),
            "late_payers": (p.write_company, [
                ["customer who stopped paying found", "text", "Stopped Co"],
                ["overdue invoices recommended", "recommendation", "Collect overdue invoices"]]),
            "invoices": (receivables, [
                ["customer who stopped paying found", "text", "Beta Ltd"],
                ["overdue invoices recommended", "recommendation", "Collect overdue invoices"]]),
            "bounced_and_late_tax": (q.write_company, q.EXPECTED)}


class Result:
    def __init__(self, folder: Path, ctx):
        self.data = {k: json.loads((folder / "data" / f"{k}.json").read_text(encoding="utf-8"))
                     for k in ("financial_summary", "cash_flow", "forecast", "strategy", "documents", "validation")}
        self.texts = {p.name: p.read_text(encoding="utf-8") for p in folder.rglob("*.md")}
        self.report = self.texts["cfo_report.md"]
        self.all = "\n".join(self.texts.values())
        self.ctx = ctx

    # ---- expectations: [name, kind, *arguments]
    def holds(self, kind: str, *args) -> bool:
        return bool(getattr(self, "is_" + kind)(*args))

    def is_text(self, pattern: str) -> bool:
        return bool(re.search(pattern, self.report))

    def is_no_text(self, pattern: str) -> bool:
        return not re.search(pattern, self.all)

    def _anomaly(self, date: str, text: str) -> list[dict]:
        return [x for x in self.data["financial_summary"]["anomalies"] if x["date"] == date and text in x["description"]]

    def is_anomaly(self, date: str, text: str, severity: str | None = None) -> bool:
        return any(severity in (None, x["severity"]) for x in self._anomaly(date, text))

    def is_no_anomaly(self, date: str, text: str) -> bool:
        return not self._anomaly(date, text)

    def is_no_signal(self, date: str, text: str, signal: str) -> bool:
        return not any(signal in x["signals"] for x in self._anomaly(date, text))

    def _drops(self, stream: str) -> list[str]:
        return [x["month"] for x in self.data["financial_summary"]["revenue_drops"] if stream in x["stream"]]

    def is_drop(self, stream: str, month: str) -> bool:
        return month in self._drops(stream)

    def is_no_drop(self, stream: str, month: str | None = None) -> bool:
        return month not in self._drops(stream) if month else not self._drops(stream)

    def is_risk(self, pattern: str) -> bool:
        return any(re.search(pattern, r["risk"]) for r in self.data["strategy"]["risks"])

    def is_no_risk(self, pattern: str) -> bool:
        return not self.is_risk(pattern)

    def is_recommendation(self, pattern: str) -> bool:
        return any(re.search(pattern, r["title"]) for r in self.data["strategy"]["recommendations"])

    def is_first(self, pattern: str) -> bool:
        return bool(re.search(pattern, self.data["strategy"]["recommendations"][0]["title"]))

    def is_value(self, file: str, path: str, expected: float, tolerance: float = 0.01) -> bool:
        v = self.data[file]
        for k in path.split("."):
            v = v[int(k)] if isinstance(v, list) else v[k]
        return abs(float(v) - expected) <= tolerance * max(1.0, abs(expected))

    # ---- rules every dataset's report must keep
    def common(self) -> list[tuple[str, bool]]:
        st, docs = self.data["strategy"], self.data["documents"]
        sev = {r["risk"]: r["severity"] for r in st["risks"]}
        measured = [r for r in st["recommendations"] if r.get("evidence_impact") and r["fired_risks"]]
        worst = min((ORDER[sev[x]] for r in measured for x in r["fired_risks"]), default=None)
        top = st["recommendations"][0]
        files = " ".join(docs.get("files_used") or {}).lower()
        funded = self.data["cash_flow"]["funding"]["credit_limit"] > 0
        own = {str(c).lower() for c in self.ctx.transactions["category"]} | {str(c).lower() for c in
                                                                            self.ctx.transactions["description"]}
        own_text = files + " " + " ".join(own)
        checks = [c.passed for c in self.ctx.checks]
        return [
            ("every integrity check passes", all(checks)),
            ("first recommendation answers the most severe risk, with a measured impact",
             worst is None or (bool(top.get("evidence_impact")) and any(ORDER[sev[x]] == worst for x in top["fired_risks"]))),
            ("no advice on a marketplace the company does not have",
             "marketplace" in own_text or not re.search(r"marketplace|suspended listing", self.all, re.I)),
            ("no overdraft talk without an overdraft", funded or "overdraft" in own_text
             or not re.search(r"overdraft", re.sub(r"\*?Critical: cash below zero[^\n]*", "", self.all), re.I)),
            ("no owner drawings unless there are some", "drawing" in own_text
             or not re.search(r"owner (?:drawings|payments)", self.all, re.I)),
            ("no stock advice without stock data", "stock" in own_text
             or not re.search(r"stock-outs?|closing stock", self.all, re.I)),
            ("sales tax carries one name", not (re.search(r"\bsales tax\b", self.all, re.I)
                                                and re.search(r"\b(?:GST|VAT)\b", self.report))),
            ("only known drops of severity text: no lower-cased units", not re.search(r"\d l\b|\d cr\b", self.all)),
        ]


def score(code: Path) -> dict[str, dict]:
    sys.path[:0] = [str(code), str(HERE)]
    from vcfo.config import Config
    from vcfo.orchestrator import run_pipeline
    datasets = dict(generated())
    for d in sorted(p for p in LOCAL.glob("*") if (p / "expected.json").exists()) if LOCAL.exists() else []:
        datasets[d.name] = (d, json.loads((d / "expected.json").read_text(encoding="utf-8")))
    logging.disable(logging.CRITICAL)
    out = {}
    for name, (source, expected) in datasets.items():
        with tempfile.TemporaryDirectory() as tmp:
            inp = source if isinstance(source, Path) else Path(tmp) / "input"
            if not isinstance(source, Path):
                inp.mkdir()
                source(inp)
            kept = [x for x in expected]
            try:
                ctx = run_pipeline(Config.load(inp, Path(tmp) / "output"))
                r = Result(Path(tmp) / "output", ctx)
                met = {n: bool(v) for n, v in r.common()}
                for n, kind, *args in kept:
                    try:
                        met[n] = r.holds(kind, *args)
                    except (KeyError, IndexError, TypeError):
                        met[n] = False
                quality = ctx.validation.data_quality_score
            except Exception as exc:                                        # a crash fails every expectation
                met, quality = {"runs": False, **{n: False for n, *_ in kept}}, 0
                print(f"{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        out[name] = {"score": round(100 * sum(met.values()) / len(met), 1), "met": sum(met.values()), "of": len(met),
                     "data_quality": quality, "expectations": met}
    return out


def compare(old: dict, new: dict) -> list[str]:
    """Everything that got worse: a lower score, lower data quality, or an expectation that used to hold."""
    worse = []
    for name, o in old.items():
        n = new.get(name)
        if n is None:
            worse.append(f"{name}: not scored")
            continue
        if n["score"] < o["score"] and len(n["expectations"]) == len(o["expectations"]):
            worse.append(f"{name}: score {o['score']} -> {n['score']}")
        if n["data_quality"] < o["data_quality"]:
            worse.append(f"{name}: data quality {o['data_quality']} -> {n['data_quality']}")
        worse += [f"{name}: no longer holds: {k}" for k, v in o["expectations"].items()
                  if v and n["expectations"].get(k) is False]
    return worse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=str(HERE.parent))
    ap.add_argument("--accept", action="store_true")
    ap.add_argument("--out", help="write the scores to this file")
    a = ap.parse_args()
    new = score(Path(a.code).resolve())
    for name, x in new.items():
        print(f"{name:22s} {x['met']:>3}/{x['of']:<3} = {x['score']:5.1f}   data quality {x['data_quality']}")
        for k, v in x["expectations"].items():
            if not v:
                print(f"    not met: {k}")
    if a.out:
        Path(a.out).write_text(json.dumps(new, indent=1), encoding="utf-8")
    # local datasets keep their scores beside the data, so nothing about them is committed
    stores = {HERE / "dataset_scores.json": {k: v for k, v in new.items() if not (LOCAL / k).exists()},
              LOCAL / "scores.json": {k: v for k, v in new.items() if (LOCAL / k).exists()}}
    worse = [w for f, part in stores.items() if f.exists() for w in compare(json.loads(f.read_text(encoding="utf-8")), part)]
    print("\n".join(["WORSE than the accepted scores:", *worse]) if worse else "No dataset's score dropped.")
    if a.accept and not worse:
        for f, part in stores.items():
            if part:
                f.write_text(json.dumps(part, indent=1), encoding="utf-8")
        print("Scores accepted.")
    return 1 if worse else 0


if __name__ == "__main__":
    raise SystemExit(main())

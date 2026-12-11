"""Unit tests for vcfo.data_roles on small synthetic files.

Run:  python -m unittest discover -s tests -v      (pytest also collects these)
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcfo.data_roles import (AGGREGATE, BALANCE, MASTER, NEEDS_REVIEW, TRANSACTIONAL,  # noqa: E402
                             assign_roles)

MONTHS = ["2025-01", "2025-02", "2025-03", "2025-04"]


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def ledger_rows() -> list[list[object]]:
    """~10 transactions a month: revenue, salaries, rent, software, plus a few smaller items."""
    rows, n = [], 0
    for m_i, m in enumerate(MONTHS):
        items = [
            (2, "Customer payment ACME", "Revenue", "income", 50000 + 1000 * m_i),
            (5, "Customer payment Globex", "Revenue", "income", 20000 + 500 * m_i),
            (12, "Customer payment Initech", "Revenue", "income", 8000),
            (1, "Office rent", "Rent", "expense", 12000),
            (25, "Payroll", "Salaries", "expense", 30000 + 2000 * m_i),
            (25, "Payroll bonus", "Salaries", "expense", 1500),
            (8, "Cloud hosting", "Software", "expense", 2100 + 37 * m_i),
            (15, "CRM licence", "Software", "expense", 900),
            (18, "Team lunch", "Other", "expense", 450 + 10 * m_i),
            (21, "Stationery", "Other", "expense", 130),
        ]
        for day, desc, cat, typ, amt in items:
            n += 1
            rows.append([f"TXN{n:05d}", f"{m}-{day:02d}", desc, cat, typ, amt])
    return rows


LEDGER_HEADER = ["txn_id", "date", "description", "category", "type", "amount"]


def summary_from(rows: list[list[object]], scale: float = 1.0) -> list[list[object]]:
    """Monthly summary computed from the ledger rows (the test's own expected figures)."""
    out = []
    for m in MONTHS:
        mrows = [r for r in rows if str(r[1]).startswith(m)]
        cat = lambda c: sum(r[5] for r in mrows if r[3] == c)  # noqa: E731
        sal, rent, soft = cat("Salaries") * scale, cat("Rent"), cat("Software")
        total = sum(r[5] for r in mrows if r[4] == "expense") - cat("Salaries") + sal
        out.append([m, sal, rent, soft, total, cat("Revenue")])
    return out


SUMMARY_HEADER = ["month", "salaries", "rent", "software", "total_expenses", "revenue"]


class TempInputCase(unittest.TestCase):
    """Fresh input/ and out/ folders per test."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.inp = self.root / "input"
        self.out = self.root / "out"
        self.inp.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_roles(self) -> dict[str, dict]:
        doc = assign_roles(self.inp, self.out)
        return {e["file"]: e for e in doc["files"]} | {"__doc__": doc}


class DataRolesTest(TempInputCase):

    # ------------------------------------------------------------ ledger + summary derived from it
    def test_ledger_and_derived_monthly_summary(self) -> None:
        rows = ledger_rows()
        write_csv(self.inp / "ledger.csv", LEDGER_HEADER, rows)
        write_csv(self.inp / "expenses_summary.csv", SUMMARY_HEADER, summary_from(rows))
        r = self.run_roles()

        led = r["ledger.csv"]
        self.assertEqual(led["role"], TRANSACTIONAL)
        self.assertEqual(led["grain"], "event")
        self.assertEqual(led["time_key"], "date")
        self.assertEqual(led["id_column"], "txn_id")
        self.assertEqual(led["amount_columns"], ["amount"])
        self.assertGreaterEqual(led["confidence"], 0.7)

        summ = r["expenses_summary.csv"]
        self.assertEqual(summ["role"], AGGREGATE)
        self.assertEqual(summ["grain"], "month")
        self.assertEqual(summ["time_key"], "month")
        self.assertIsNone(summ["id_column"])
        self.assertEqual(len(summ["derived_from"]), 1)
        d = summ["derived_from"][0]
        self.assertEqual(d["source"], "ledger.csv")
        self.assertEqual(d["coverage"], 1.0)
        self.assertIn("category = 'Salaries'", d["matched_columns"]["salaries"])
        self.assertIn("type = 'expense'", d["matched_columns"]["total_expenses"])
        self.assertIn("expenses_summary.csv is derived from ledger.csv",
                      " ".join(r["__doc__"]["relationships"]))

    def test_derivation_respects_one_percent_tolerance(self) -> None:
        rows = ledger_rows()
        write_csv(self.inp / "ledger.csv", LEDGER_HEADER, rows)
        write_csv(self.inp / "close.csv", SUMMARY_HEADER, summary_from(rows, scale=1.005))   # 0.5% off
        write_csv(self.inp / "far.csv", SUMMARY_HEADER, summary_from(rows, scale=1.05))      # 5% off
        r = self.run_roles()
        self.assertIn("salaries", r["close.csv"]["derived_from"][0]["matched_columns"])
        far = r["far.csv"]["derived_from"][0]
        self.assertNotIn("salaries", far["matched_columns"])
        self.assertIn("salaries", far["unmatched_columns"])

    # ------------------------------------------------------------ two ledgers describing the same money
    def test_invoices_and_payments_are_both_transactional_and_overlap(self) -> None:
        inv, pay = [], []
        n = 0
        for m_i, m in enumerate(MONTHS[:3]):
            for k in range(5):
                n += 1
                amount = 1000 * (k + 1) + 250 * m_i
                inv.append([f"INV-{n:04d}", f"Customer {k}", f"{m}-{3 + k * 4:02d}", f"{m}-28", amount])
                if n % 7 != 0:   # most invoices paid, a few still open
                    pay.append([f"PAY-{n:04d}", f"{m}-{6 + k * 4:02d}", f"INV-{n:04d}", amount, "bank transfer"])
        write_csv(self.inp / "invoices.csv", ["invoice_id", "customer", "invoice_date", "due_date", "amount"], inv)
        write_csv(self.inp / "payments.csv", ["payment_id", "payment_date", "invoice_ref", "amount", "method"], pay)
        r = self.run_roles()

        for name, id_col, tk in (("invoices.csv", "invoice_id", "invoice_date"),
                                 ("payments.csv", "payment_id", "payment_date")):
            self.assertEqual(r[name]["role"], TRANSACTIONAL, name)
            self.assertEqual(r[name]["grain"], "event", name)
            self.assertEqual(r[name]["id_column"], id_col, name)
            self.assertEqual(r[name]["time_key"], tk, name)   # due_date is not the event date

        ov = r["invoices.csv"]["overlaps_with"]
        self.assertEqual(len(ov), 1)
        self.assertEqual(ov[0]["file"], "payments.csv")
        self.assertEqual(ov[0]["type"], "same_money_linked_by_key")
        self.assertEqual(ov[0]["link"], "payments.csv.invoice_ref -> invoices.csv.invoice_id")
        self.assertEqual(ov[0]["amount_match_ratio"], 1.0)
        self.assertEqual(r["payments.csv"]["overlaps_with"][0]["file"], "invoices.csv")
        self.assertTrue(any("describe the same money" in s for s in r["__doc__"]["relationships"]))

    # ------------------------------------------------------------ config JSON
    def test_config_json_is_master(self) -> None:
        (self.inp / "company.json").write_text(json.dumps({
            "company_name": "Example Co", "currency": "USD", "fiscal_year": "Jan-Dec",
            "data_period": {"start": "2025-01-01", "end": "2025-04-30"}}), encoding="utf-8")
        r = self.run_roles()
        e = r["company.json"]
        self.assertEqual(e["role"], MASTER)
        self.assertGreaterEqual(e["confidence"], 0.9)
        self.assertIsNone(e["grain"])
        self.assertTrue(any("configuration object" in s for s in e["evidence"]))

    # ------------------------------------------------------------ ambiguous file
    def test_ambiguous_file_needs_review(self) -> None:
        write_csv(self.inp / "notes.csv", ["label", "x", "y"], [
            ["north plan", 12.5, 3400.25], ["Widget B", 7.75, 120.4],
            ["misc adj", 1.25, 98.6], ["carry fwd", 44.1, 15.9]])
        r = self.run_roles()
        e = r["notes.csv"]
        self.assertEqual(e["role"], NEEDS_REVIEW)
        self.assertTrue(e["needs_review"])
        self.assertLess(e["confidence"], 0.7)
        self.assertIn("notes.csv", r["__doc__"]["needs_review"])

    # ------------------------------------------------------------ further roles
    def test_customer_list_is_master(self) -> None:
        write_csv(self.inp / "customers.csv", ["customer_id", "name", "segment", "signup_date"], [
            [f"C{i:03d}", f"Customer number {i}", ["SMB", "Mid", "Ent"][i % 3], f"2024-{1 + i % 12:02d}-{1 + i:02d}"]
            for i in range(20)])
        e = self.run_roles()["customers.csv"]
        self.assertEqual(e["role"], MASTER)

    def test_bank_statement_is_balance(self) -> None:
        bal, rows = 10000.0, []
        for i in range(12):
            flow = [2500, -800, -120.5, 4000, -3100, -60][i % 6]
            bal += flow
            rows.append([f"2025-01-{1 + i * 2:02d}", f"Item {i}", flow, round(bal, 2)])
        write_csv(self.inp / "statement.csv", ["date", "description", "amount", "balance"], rows)
        e = self.run_roles()["statement.csv"]
        self.assertEqual(e["role"], BALANCE)
        self.assertTrue(any("running balance" in s for s in e["evidence"]))

    # ------------------------------------------------------------ profile cache
    def test_profile_written_and_reused(self) -> None:
        write_csv(self.inp / "ledger.csv", LEDGER_HEADER, ledger_rows())
        self.run_roles()
        prof = json.loads((self.out / "data_profile.json").read_text(encoding="utf-8"))["files"]["ledger.csv"]
        for key in ("rows", "columns", "dtypes", "null_pct", "date_range", "sample_rows", "sha256"):
            self.assertIn(key, prof)
        self.assertEqual(prof["rows"], 40)
        self.assertEqual(prof["date_range"]["start"], "2025-01-01")
        self.assertEqual(len(prof["sample_rows"]), 5)
        self.assertTrue((self.out / "file_roles.json").exists())

        from vcfo.data_roles import build_profiles
        _, profiles, frames = build_profiles(self.inp, self.out / "data_profile.json")
        self.assertTrue(profiles["ledger.csv"]["from_cache"])
        self.assertNotIn("ledger.csv", frames)          # not re-read
        write_csv(self.inp / "ledger.csv", LEDGER_HEADER, ledger_rows()[:-1])
        _, profiles, _ = build_profiles(self.inp, self.out / "data_profile.json")
        self.assertFalse(profiles["ledger.csv"]["from_cache"])   # content changed -> re-profiled


class MoneySourceSelectionTest(TempInputCase):
    """Which files feed the money table, so each amount is counted once."""

    def write_company(self) -> None:
        (self.inp / "company.json").write_text(json.dumps({"company_name": "Example Co"}), encoding="utf-8")

    def test_summary_of_ledger_is_not_counted_again(self) -> None:
        from vcfo.data_roles import select_money_sources
        from vcfo.loader import load_input
        rows = ledger_rows()
        write_csv(self.inp / "ledger.csv", LEDGER_HEADER, rows)
        write_csv(self.inp / "expenses_summary.csv", SUMMARY_HEADER, summary_from(rows))
        self.write_company()
        doc = assign_roles(self.inp, self.out)
        sel = select_money_sources(doc)
        self.assertEqual(sel["use"], ["ledger.csv"])
        self.assertIn("summary of money already in ledger.csv", sel["excluded"]["expenses_summary.csv"])
        self.assertIn("MASTER", sel["excluded"]["company.json"])

        load = load_input(self.inp, doc)
        self.assertEqual(load.files_read, ["ledger.csv"])
        self.assertIn("expenses_summary.csv", load.files_excluded)
        loaded = sum(len(f) for f in load.frames)
        self.assertEqual(loaded, len(rows))                      # each transaction once
        self.assertEqual(len(load_input(self.inp).frames), 2)    # without roles both files are read

    def test_referenced_invoices_dropped_in_favour_of_payments(self) -> None:
        from vcfo.data_roles import select_money_sources
        inv, pay = [], []
        for n in range(1, 13):
            m = MONTHS[(n - 1) // 4]
            inv.append([f"INV-{n:04d}", f"{m}-{n % 4 * 5 + 2:02d}", 1000 * n])
            pay.append([f"PAY-{n:04d}", f"{m}-{n % 4 * 5 + 6:02d}", f"INV-{n:04d}", 1000 * n])
        write_csv(self.inp / "invoices.csv", ["invoice_id", "invoice_date", "amount"], inv)
        write_csv(self.inp / "payments.csv", ["payment_id", "payment_date", "invoice_ref", "amount"], pay)
        sel = select_money_sources(assign_roles(self.inp, self.out))
        self.assertEqual(sel["use"], ["payments.csv"])
        self.assertIn("same money as payments.csv", sel["excluded"]["invoices.csv"])

    def test_opening_cash_taken_from_excluded_cash_summary(self) -> None:
        from vcfo.data_roles import select_money_sources
        rows = ledger_rows()
        write_csv(self.inp / "ledger.csv", LEDGER_HEADER, rows)
        cash, opening = [], 5000.0
        for m in MONTHS:
            mrows = [r for r in rows if str(r[1]).startswith(m)]
            inflow = sum(r[5] for r in mrows if r[4] == "income")
            outflow = sum(r[5] for r in mrows if r[4] == "expense")
            closing = opening + inflow - outflow
            cash.append([m, opening, inflow, outflow, inflow - outflow, closing])
            opening = closing
        write_csv(self.inp / "cash_summary.csv", ["month", "opening_balance", "total_inflows", "total_outflows",
                                                  "net_cash_flow", "closing_balance"], cash)
        sel = select_money_sources(assign_roles(self.inp, self.out))
        self.assertEqual(sel["use"], ["ledger.csv"])
        self.assertIn("cash_summary.csv", sel["excluded"])
        oc = sel["opening_cash"]
        self.assertEqual((oc["file"], oc["column"], oc["period"], oc["value"]),
                         ("cash_summary.csv", "opening_balance", "2025-01", 5000.0))
        self.assertEqual(oc["closing_reference"]["value"], cash[-1][-1])

    def test_unclear_file_left_out_unless_it_is_all_there_is(self) -> None:
        from vcfo.data_roles import select_money_sources
        write_csv(self.inp / "notes.csv", ["label", "x", "y"], [
            ["north plan", 12.5, 3400.25], ["Widget B", 7.75, 120.4], ["misc adj", 1.25, 98.6]])
        sel = select_money_sources(assign_roles(self.inp, self.out))
        self.assertEqual(sel["use"], ["notes.csv"])
        self.assertTrue(any("only usable data" in w for w in sel["warnings"]))

        write_csv(self.inp / "ledger.csv", LEDGER_HEADER, ledger_rows())
        sel = select_money_sources(assign_roles(self.inp, self.out))
        self.assertEqual(sel["use"], ["ledger.csv"])
        self.assertIn("left out rather than guessed", sel["excluded"]["notes.csv"])


if __name__ == "__main__":
    unittest.main()

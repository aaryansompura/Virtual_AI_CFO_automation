"""Classification uses structured fields only and never changes direction; the report period is the
settings period; money follows the currency's locale.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcfo.classification import (FINANCING, INVESTING, OPERATING_REVENUE, OPEX, OTHER_INCOME, Rules,  # noqa: E402
                                 classify)
from vcfo.config import Config, SettingsError  # noqa: E402
from vcfo.loader import load_input  # noqa: E402
from vcfo.orchestrator import run_pipeline  # noqa: E402
from vcfo.utils import fmt_money, fmt_money_short, get_number_format, set_number_format  # noqa: E402
from vcfo.validation import preprocess  # noqa: E402

OUTFLOW_CLASSES = {OPEX, INVESTING, FINANCING}
INFLOW_CLASSES = {OPERATING_REVENUE, OTHER_INCOME, FINANCING, INVESTING}

PROFILE = {"company_name": "Example Co", "currency": "INR",
           "data_period": {"start": "2025-01-01", "end": "2025-06-30"}, "opening_cash": 1500000}


def write_profile(folder: Path, **extra) -> None:
    (folder / "company_profile.json").write_text(json.dumps({**PROFILE, **extra}), encoding="utf-8")


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.inp = Path(self._tmp.name) / "input"
        self.out = Path(self._tmp.name) / "output"
        self.inp.mkdir()
        self._fmt = get_number_format()

    def tearDown(self) -> None:
        set_number_format(self._fmt)
        self._tmp.cleanup()

    def preprocess_csv(self, text: str, **profile_extra):
        (self.inp / "ledger.csv").write_text(text, encoding="utf-8")
        write_profile(self.inp, **profile_extra)
        cfg = Config.load(self.inp, self.out)
        tx, rep = preprocess(load_input(self.inp), period=(cfg.period_start, cfg.period_end),
                             rules=cfg.build_rules())
        return tx.set_index("description"), rep


class DescriptionsNeverClassifyTest(TempDirCase):
    COST_TEXTS = ["Sales team offsite", "Revenue ops software seat", "Income tax filing consultant",
                  "Equity research subscription", "Payment received - courier charges", "Consulting income report"]
    INCOME_TEXTS = ["Consulting fee received", "Expense reimbursement from client", "Setup fee - new customer",
                    "Bank fee refund", "Payroll processing service income"]

    def test_cost_with_revenue_words_in_description_stays_a_cost(self) -> None:
        rows = "\n".join(f"2025-01-{i + 2:02d},{d},{cat},expense,{1000 + i}"
                         for i, d in enumerate(self.COST_TEXTS) for cat in ("",))
        rows += "\n" + "\n".join(f"2025-02-{i + 2:02d},{d} (other),Other,expense,{2000 + i}"
                                 for i, d in enumerate(self.COST_TEXTS))
        tx, _ = self.preprocess_csv("date,description,category,type,amount\n" + rows + "\n")
        self.assertEqual(len(tx), 2 * len(self.COST_TEXTS))
        for desc, r in tx.iterrows():
            with self.subTest(desc=desc):
                self.assertLess(r["amount"], 0)
                self.assertIn(r["flow"], OUTFLOW_CLASSES)
                self.assertNotIn(r["std_category"], {"Revenue", "Other Income", "Equity Financing"})
                self.assertNotEqual(r["classified_by"], "description-keyword")

    def test_income_with_cost_words_in_description_stays_income(self) -> None:
        rows = "\n".join(f"2025-01-{i + 2:02d},{d},,income,{5000 + i}" for i, d in enumerate(self.INCOME_TEXTS))
        tx, _ = self.preprocess_csv("date,description,category,type,amount\n" + rows + "\n")
        for desc, r in tx.iterrows():
            with self.subTest(desc=desc):
                self.assertGreater(r["amount"], 0)
                self.assertIn(r["flow"], INFLOW_CLASSES)
                # an unrecognised receipt stays income, but never operating revenue
                self.assertEqual(r["flow"], OTHER_INCOME)

    def test_direction_from_debit_credit_columns_ignores_text(self) -> None:
        tx, _ = self.preprocess_csv(
            "date,description,debit,credit\n"
            "2025-01-03,Sales revenue income,750,\n"          # money out despite the words
            "2025-01-04,Bank fee expense charge,,320\n")      # money in despite the words
        self.assertLess(tx.loc["Sales revenue income", "amount"], 0)
        self.assertIn(tx.loc["Sales revenue income", "flow"], OUTFLOW_CLASSES)
        self.assertGreater(tx.loc["Bank fee expense charge", "amount"], 0)
        self.assertIn(tx.loc["Bank fee expense charge", "flow"], INFLOW_CLASSES)

    def test_category_rule_that_disagrees_with_direction_is_not_applied(self) -> None:
        # a category label is structured, but its built-in class still cannot flip the row's direction
        self.assertEqual(classify("Bank Fees", +1)[2], OTHER_INCOME)
        self.assertEqual(classify("Sales", -1)[2], OPEX)
        self.assertEqual(classify("Subscription Revenue", +1)[:3],
                         ("Subscription Revenue", "Revenue", OPERATING_REVENUE))
        self.assertEqual(classify("Salaries", -1)[1:], ("Payroll", OPEX, "category rule"))

    def test_classify_takes_no_description(self) -> None:
        import inspect
        self.assertNotIn("description", inspect.signature(classify).parameters)


class ConfiguredRulesTest(TempDirCase):
    def test_order_rules_then_chart_of_accounts_then_direction(self) -> None:
        rules = Rules({"6100": "Cloud & Hosting", "Grants received": {"category": "Govt grant", "class": "other_income"}},
                      [{"match": "legal fees", "class": "financing", "category": "Fundraising costs",
                        "applies_to": "sub_category"}])
        # configured rule on the sub-category beats the built-in "legal" -> Professional Services
        self.assertEqual(classify("Other", -1, "", "Legal fees", rules)[1:],
                         ("Fundraising Costs", FINANCING, "configured rule (sub_category)"))
        # built-in rules: sub-category first, then category
        self.assertEqual(classify("Rent", -1, "", "Security deposit", rules)[1:],
                         ("Security Deposits", INVESTING, "sub_category rule"))
        self.assertEqual(classify("Salaries", -1, "6100", "", rules)[3], "category rule")
        # chart of accounts when no rule matches the labels
        self.assertEqual(classify("", -1, "6100", "", rules)[1:], ("Cloud & Hosting", OPEX, "chart-of-accounts"))
        self.assertEqual(classify("XYZ", +1, "", "Grants received", rules)[2], OTHER_INCOME)
        self.assertEqual(classify("", -1, "", "", rules)[1:], ("Other Expenses", OPEX, "direction-fallback"))

    def test_vendor_names_never_classify(self) -> None:
        # brand names are not in the built-in rules and there is no counterparty mapping
        for label in ("AWS", "Slack", "Google", "Uber", "Gusto", "Razorpay"):
            with self.subTest(label=label):
                self.assertEqual(classify(label, -1)[2:], (OPEX, "direction-fallback"))
        tx, _ = self.preprocess_csv("date,description,category,vendor,type,amount\n"
                                    "2025-01-03,Invoice 42,,Amazon Web Services,expense,4000\n"
                                    "2025-01-04,Payout,,Stripe,income,9000\n")
        self.assertEqual(tx.loc["Invoice 42", "std_category"], "Other Expenses")
        self.assertEqual(tx.loc["Payout", "flow"], OTHER_INCOME)
        write_profile(self.inp, counterparty_rules={"Stripe": "Revenue"})
        with self.assertRaisesRegex(SettingsError, "never uses vendor names"):
            Config.load(self.inp, self.out)

    def test_rules_come_from_settings_and_bad_rules_are_refused(self) -> None:
        tx, rep = self.preprocess_csv(
            "date,description,category,sub category,account code,type,amount\n"
            "2025-01-03,Round lawyers,Other,Legal fees,,expense,90000\n"
            "2025-01-04,Monthly,,,6100,expense,4000\n",
            chart_of_accounts={"6100": "Cloud & Hosting"},
            classification_rules=[{"match": "legal fees", "class": "financing", "category": "Fundraising costs"}])
        self.assertEqual(tx.loc["Round lawyers", "flow"], FINANCING)
        self.assertEqual(tx.loc["Monthly", "std_category"], "Cloud & Hosting")
        self.assertEqual(rep.classification_methods, {"configured rule (sub_category)": 1, "chart-of-accounts": 1})
        write_profile(self.inp, chart_of_accounts={"6100": "Mystery class"})
        with self.assertRaisesRegex(SettingsError, "neither a standard category"):
            Config.load(self.inp, self.out)
        write_profile(self.inp, classification_rules=[{"match": "x", "class": "profit"}])
        with self.assertRaisesRegex(SettingsError, "class 'profit'"):
            Config.load(self.inp, self.out)


class NumberFormatTest(unittest.TestCase):
    def test_indian_grouping_and_short_forms(self) -> None:
        self.assertEqual(fmt_money(88096554, "₹", style="indian"), "₹8,80,96,554")
        self.assertEqual(fmt_money(-5854346.5, "₹", 2, style="indian"), "-₹58,54,346.50")
        self.assertEqual(fmt_money(999, "₹", style="indian"), "₹999")
        self.assertEqual(fmt_money_short(88096554, "₹", "indian"), "₹8.81 Cr")
        self.assertEqual(fmt_money_short(1740000, "₹", "indian"), "₹17.4 L")
        self.assertEqual(fmt_money_short(-5854346, "₹", "indian"), "-₹58.5 L")
        self.assertEqual(fmt_money_short(45000, "₹", "indian"), "₹45,000")

    def test_western_grouping_and_short_forms(self) -> None:
        self.assertEqual(fmt_money(88096554, "$", style="western"), "$88,096,554")
        self.assertEqual(fmt_money_short(88096554, "$", "western"), "$88.10M")
        self.assertEqual(fmt_money_short(17400, "$", "western"), "$17.4K")

    def test_format_follows_settings_currency(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for cur, style, sym in (("INR", "indian", "₹"), ("USD", "western", "$"), ("EUR", "western", "€")):
                write_profile(Path(d), currency=cur)
                cfg = Config.load(Path(d), Path(d))
                self.assertEqual((cfg.number_format, cfg.currency_symbol), (style, sym), cur)
            write_profile(Path(d), currency="INR", number_format="western")
            self.assertEqual(Config.load(Path(d), Path(d)).number_format, "western")


class ReportPeriodTest(TempDirCase):
    def test_report_period_is_settings_period_when_data_starts_later(self) -> None:
        lines = ["date,txn_id,description,category,type,amount"]
        n = 0
        for m in range(2, 7):                                   # data runs Feb 10 .. Jun 2025
            for day, cat, typ, amt in ((10, "Subscription Revenue", "income", 300000 + 5000 * m),
                                       (12, "Subscription Revenue", "income", 120000),
                                       (15, "Salaries", "expense", 250000), (16, "Rent", "expense", 60000),
                                       (20, "Software", "expense", 18000), (25, "Marketing", "expense", 40000)):
                n += 1
                lines.append(f"2025-{m:02d}-{day},T{n:04d},Item {n},{cat},{typ},{amt}")
        (self.inp / "ledger.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_profile(self.inp)
        cfg = Config.load(self.inp, self.out)
        logging.getLogger("vcfo").disabled = True
        try:
            ctx = run_pipeline(cfg)
        finally:
            logging.getLogger("vcfo").disabled = False

        v = ctx.validation
        self.assertEqual((v.date_start, v.date_end), ("2025-01-01", "2025-06-30"))
        self.assertEqual(v.data_first_date, "2025-02-10")
        self.assertEqual(v.months[0], "2025-01")
        self.assertIn("2025-01", v.partial_months)              # no data yet: kept out of run-rates
        fs = ctx.results["financial_summary"]
        self.assertEqual((fs["period"]["start"], fs["period"]["end"], fs["period"]["months"]),
                         ("2025-01-01", "2025-06-30", 6))
        self.assertEqual([m["month"] for m in fs["monthly"]][0], "2025-01")
        report = (self.out / "reports" / "cfo_report.md").read_text(encoding="utf-8")
        self.assertIn("**Reporting period:** 2025-01-01 to 2025-06-30", report)
        self.assertIn("₹", report)
        self.assertNotIn("$", report)
        self.assertRegex(report, r"₹\d{1,2},\d{2},\d{3}")         # lakh grouping, e.g. ₹23,10,000


if __name__ == "__main__":
    unittest.main()

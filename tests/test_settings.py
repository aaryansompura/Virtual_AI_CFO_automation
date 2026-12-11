"""company_profile.json is required on every run and supplies currency, period and opening cash.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcfo.config import Config, SettingsError  # noqa: E402
from vcfo.loader import load_input  # noqa: E402
from vcfo.validation import preprocess  # noqa: E402

PROFILE = {
    "company_name": "Example Co",
    "currency": "INR",
    "data_period": {"start": "2025-01-01", "end": "2025-03-31", "months": 3},
    "starting_capital": {"founders_capital": 100000, "cash_balance_on_2025-01-01": 250000},
}


class SettingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.inp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_profile(self, data: dict) -> None:
        (self.inp / "company_profile.json").write_text(json.dumps(data), encoding="utf-8")

    def load(self, **overrides) -> Config:
        return Config.load(self.inp, self.inp / "out", overrides)

    def test_missing_profile_stops_the_run(self) -> None:
        with self.assertRaisesRegex(SettingsError, "required on every run"):
            self.load()

    def test_currency_period_and_opening_cash_come_from_profile(self) -> None:
        self.write_profile(PROFILE)
        cfg = self.load()
        self.assertEqual(cfg.currency, "INR")
        self.assertEqual(cfg.currency_symbol, "₹")
        self.assertEqual((cfg.period_start, cfg.period_end), ("2025-01-01", "2025-03-31"))
        self.assertEqual(cfg.opening_cash, 250000.0)
        self.assertEqual(cfg.opening_cash_source, "company_profile.json starting_capital.cash_balance_on_2025-01-01")
        self.assertEqual(cfg.company_name, "Example Co")

    def test_explicit_keys_and_cli_override(self) -> None:
        self.write_profile({**PROFILE, "currency": "usd", "currency_symbol": "US$ ", "opening_cash": 1000})
        cfg = self.load()
        self.assertEqual((cfg.currency, cfg.currency_symbol, cfg.opening_cash), ("USD", "US$ ", 1000.0))
        self.assertEqual(cfg.opening_cash_source, "company_profile.json opening_cash")
        cfg = self.load(opening_cash=5.0)
        self.assertEqual((cfg.opening_cash, cfg.opening_cash_source), (5.0, "--opening-cash (command line)"))

    def test_unknown_currency_code_is_shown_as_code(self) -> None:
        self.write_profile({**PROFILE, "currency": "KES"})
        self.assertEqual(self.load().currency_symbol, "KES ")

    def test_each_required_setting_is_enforced(self) -> None:
        for drop, expect in (("currency", "currency"), ("data_period", "data_period"),
                             ("starting_capital", "opening balance")):
            with self.subTest(missing=drop):
                self.write_profile({k: v for k, v in PROFILE.items() if k != drop})
                with self.assertRaisesRegex(SettingsError, expect):
                    self.load()

    def test_balance_dated_off_the_period_start_is_refused(self) -> None:
        self.write_profile({**PROFILE, "starting_capital": {"cash_balance_on_2024-12-01": 9}})
        with self.assertRaisesRegex(SettingsError, "period starts 2025-01-01"):
            self.load()

    def test_bad_period_is_refused(self) -> None:
        self.write_profile({**PROFILE, "data_period": {"start": "2025-03-31", "end": "2025-01-01"}})
        with self.assertRaisesRegex(SettingsError, "is after end"):
            self.load()
        self.write_profile({**PROFILE, "data_period": {"start": "Jan 2025", "end": "2025-03-31"}})
        with self.assertRaisesRegex(SettingsError, "not a YYYY-MM-DD date"):
            self.load()

    def test_rows_outside_period_are_left_out_and_every_period_month_is_reported(self) -> None:
        self.write_profile(PROFILE)
        (self.inp / "ledger.csv").write_text(
            "date,description,category,amount\n"
            "2024-12-20,Old sale,Revenue,999\n"           # before the period
            "2025-01-05,Sale,Revenue,1000\n"
            "2025-01-09,Rent,Rent,-400\n"
            "2025-02-05,Sale,Revenue,1100\n"
            "2025-04-02,Later sale,Revenue,777\n",        # after the period
            encoding="utf-8")
        cfg = self.load()
        tx, rep = preprocess(load_input(self.inp), period=(cfg.period_start, cfg.period_end))
        self.assertEqual(sorted(tx["amount"].tolist()), [-400, 1000, 1100])
        self.assertEqual(rep.months, ["2025-01", "2025-02", "2025-03"])   # March is in the period, with no data
        self.assertIn("2025-03", rep.empty_months)
        self.assertTrue(any(i.code == "outside_period" and i.count == 2 for i in rep.issues))


if __name__ == "__main__":
    unittest.main()

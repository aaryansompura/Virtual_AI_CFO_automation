"""The company's working calendar: weekly days off and holidays.

Both come from company_profile.json (weekend_days, holidays). Without them the default for the company's country is used:
its usual (bank) weekend and its fixed-date national holidays. Festivals whose date moves every year are not built in;
list them in the profile."""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any

import pandas as pd

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
SAT_SUN = ("saturday", "sunday")
FRI_SAT = ("friday", "saturday")
# ISO country -> days off. Only countries that differ from Saturday and Sunday are listed.
WEEKENDS: dict[str, tuple[str, ...]] = {
    "IN": ("2nd saturday", "4th saturday", "sunday"),              # bank weekend
    "NP": ("saturday",), "IR": ("friday",), "BN": ("friday", "sunday"),
    **dict.fromkeys(("SA", "QA", "KW", "BH", "OM", "JO", "EG", "BD", "IQ", "LY", "DZ", "SD", "SY", "YE", "MV", "IL"), FRI_SAT)}
HOLIDAYS: dict[str, dict[str, str]] = {                             # fixed dates only, MM-DD
    "IN": {"01-26": "Republic Day", "08-15": "Independence Day", "10-02": "Gandhi Jayanti"},
    "US": {"01-01": "New Year's Day", "06-19": "Juneteenth", "07-04": "Independence Day", "11-11": "Veterans Day",
           "12-25": "Christmas Day"},
    "GB": {"01-01": "New Year's Day", "12-25": "Christmas Day", "12-26": "Boxing Day"},
    "AE": {"01-01": "New Year's Day", "12-02": "National Day", "12-03": "National Day"},
    "SA": {"02-22": "Founding Day", "09-23": "National Day"},
    "SG": {"01-01": "New Year's Day", "05-01": "Labour Day", "08-09": "National Day", "12-25": "Christmas Day"},
    "AU": {"01-01": "New Year's Day", "01-26": "Australia Day", "04-25": "Anzac Day", "12-25": "Christmas Day",
           "12-26": "Boxing Day"},
    "CA": {"01-01": "New Year's Day", "07-01": "Canada Day", "12-25": "Christmas Day"},
    "DE": {"01-01": "New Year's Day", "05-01": "Labour Day", "10-03": "Unity Day", "12-25": "Christmas Day",
           "12-26": "Second Christmas Day"},
    "FR": {"01-01": "New Year's Day", "05-01": "Labour Day", "07-14": "Bastille Day", "12-25": "Christmas Day"},
    "ZA": {"01-01": "New Year's Day", "04-27": "Freedom Day", "09-24": "Heritage Day", "12-25": "Christmas Day"},
}
COUNTRY_NAMES = {
    "india": "IN", "united states": "US", "usa": "US", "united kingdom": "GB", "uk": "GB", "england": "GB",
    "united arab emirates": "AE", "uae": "AE", "saudi arabia": "SA", "singapore": "SG", "australia": "AU", "canada": "CA",
    "germany": "DE", "france": "FR", "south africa": "ZA", "bangladesh": "BD", "nepal": "NP", "pakistan": "PK",
    "qatar": "QA", "kuwait": "KW", "bahrain": "BH", "oman": "OM", "egypt": "EG", "jordan": "JO", "israel": "IL",
    "new zealand": "NZ", "ireland": "IE", "japan": "JP", "malaysia": "MY", "sri lanka": "LK", "hong kong": "HK"}
CURRENCY_COUNTRY = {"INR": "IN", "USD": "US", "GBP": "GB", "AED": "AE", "SAR": "SA", "SGD": "SG", "AUD": "AU", "CAD": "CA",
                    "ZAR": "ZA", "BDT": "BD", "NPR": "NP", "PKR": "PK", "QAR": "QA", "KWD": "KW", "BHD": "BH", "OMR": "OM",
                    "EGP": "EG", "JOD": "JO", "ILS": "IL", "NZD": "NZ", "JPY": "JP", "MYR": "MY", "LKR": "LK", "HKD": "HK"}
SALES_TAX_NAMES = {**dict.fromkeys(("IN", "AU", "NZ", "SG", "CA", "PK", "MY"), "GST"),
                   **dict.fromkeys(("GB", "AE", "SA", "DE", "FR", "IE", "ZA", "BD", "NP", "LK", "BH", "OM", "EG", "IL"), "VAT"),
                   "JP": "consumption tax"}


def find_country(value: Any) -> str | None:
    """ISO code from a code, a country name, or an address that mentions one."""
    text = str(value or "").strip()
    if re.fullmatch(r"[A-Z]{2}", text):
        return "GB" if text == "UK" else text
    low = text.lower()
    return next((c for n, c in COUNTRY_NAMES.items() if re.search(rf"\b{re.escape(n)}\b", low)), None)


def _rule(text: Any) -> tuple[int | None, int]:
    """'Sunday' -> (None, 6); '2nd Saturday' -> (2, 5). Raises ValueError for anything else."""
    m = re.fullmatch(r"(?:([1-5])(?:st|nd|rd|th)\s+)?([a-z]+)", str(text).strip().lower())
    day = next((i for i, d in enumerate(DAYS) if m and len(m[2]) >= 3 and d.startswith(m[2].rstrip("s"))), None) if m else None
    if day is None:
        raise ValueError(f"'{text}' is not a day of the week (use e.g. \"Sunday\" or \"2nd Saturday\")")
    return (int(m[1]) if m[1] else None), day


class WorkCalendar:
    def __init__(self, country: str | None = None, weekend_days: list | None = None, holidays: list | None = None):
        self.country = country
        self.weekend_names = list(weekend_days) if weekend_days is not None else list(WEEKENDS.get(country or "", SAT_SUN))
        self.weekend_source = "company_profile.json" if weekend_days is not None else (
            f"default for {country}" if country else "general default")
        self.rules = {_rule(d) for d in self.weekend_names}
        self.holiday_source = "company_profile.json" if holidays is not None else (
            f"fixed national holidays of {country}" if country in HOLIDAYS else "none")
        self.yearly: dict[str, str] = {} if holidays is not None else dict(HOLIDAYS.get(country or "", {}))
        self.dated: dict[str, str] = {}
        for h in holidays or []:
            when, name = (str(h.get("date", "")), str(h.get("name") or "holiday")) if isinstance(h, dict) else (str(h), "holiday")
            if re.fullmatch(r"\d{2}-\d{2}", when):
                _dt.date.fromisoformat("2024-" + when)
                self.yearly[when] = name
            else:
                self.dated[_dt.date.fromisoformat(when).isoformat()] = name

    def day_off(self, when) -> tuple[str, str] | None:
        """('holiday', name) or ('weekend', day name), or None on a working day."""
        d = pd.Timestamp(when)
        name = self.dated.get(str(d.date())) or self.yearly.get(d.strftime("%m-%d"))
        if name:
            return "holiday", name
        nth = (d.day - 1) // 7 + 1
        if (None, d.dayofweek) in self.rules or (nth, d.dayofweek) in self.rules:
            return "weekend", d.day_name()
        return None

    def working_day(self, when) -> pd.Timestamp:
        """The date itself, or the next working day after it."""
        d = pd.Timestamp(when).normalize()
        for _ in range(31):
            if self.day_off(d) is None:
                return d
            d += pd.Timedelta(days=1)
        return pd.Timestamp(when).normalize()

    def summary(self) -> dict[str, Any]:
        return {"country": self.country, "weekend_days": [str(x).title().replace("Nd ", "nd ").replace("Th ", "th ").replace("St ", "st ").replace("Rd ", "rd ") for x in self.weekend_names],
                "weekend_source": self.weekend_source, "holidays": len(self.yearly) + len(self.dated),
                "holiday_source": self.holiday_source}


__all__ = ["WorkCalendar", "find_country", "CURRENCY_COUNTRY", "SALES_TAX_NAMES"]

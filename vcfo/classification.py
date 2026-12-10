"""Give every ledger entry exactly one class, from structured metadata only.

Classes
-------
operating_revenue   money earned from the business's customers (subscriptions, sales, services)
other_income        interest, refunds, reversals, write-backs and other non-operating income
operating_expense   costs of running the business (payroll, rent, software, marketing, fees, taxes...)
investing           equipment, office fit-out, security deposits paid or refunded, other capital expenditure
financing           equity raised, debt drawn or repaid, interest on debt, dividends, costs of raising capital
transfer            moves between the company's own accounts (excluded from every total)

An opening-balance line in a statement is not a ledger entry: it is marked opening_balance, sets the starting
cash, and is never counted as a flow.

How a class is chosen
---------------------
Only structured fields are read: the sub-category and category labels, an account code, and the entry's
direction. Descriptions and vendor / counterparty names are never used.

1. rules, on the sub-category label first, then the category label: the configured classification_rules
   (company_profile.json) first, then the built-in generic rules below. The first rule whose keyword occurs
   in the label and whose class is allowed for the entry's direction wins.
2. the chart_of_accounts mapping (company_profile.json): account code, then sub-category, then category.
3. the direction alone: money out -> operating_expense, money in -> other_income (never operating revenue:
   an unrecognised receipt must not inflate operating profit).

The direction (money in / out) comes from the type or debit/credit column or the amount's sign and is never
changed. Built-in rules must agree with it (e.g. a "Bank fees" label on a receipt cannot make it a cost).
"""
from __future__ import annotations

import datetime as _dt
import re

import pandas as pd

OPERATING_REVENUE = "operating_revenue"
OTHER_INCOME = "other_income"
OPEX = "operating_expense"
INVESTING = "investing"
FINANCING = "financing"
TRANSFER = "transfer"
OPENING = "opening_balance"          # marker for statement opening-balance lines; not a ledger class

LEDGER_CLASSES = (OPERATING_REVENUE, OTHER_INCOME, OPEX, INVESTING, FINANCING, TRANSFER)
FLOW_CLASSES = LEDGER_CLASSES + (OPENING,)
OPERATING_CLASSES = {OPERATING_REVENUE, OPEX}               # operating profit, margin and growth
OPERATING_CASH_CLASSES = {OPERATING_REVENUE, OTHER_INCOME, OPEX}   # operating activities in the cash flow
NON_FLOW = {TRANSFER, OPENING}

# Classes an entry may take given its direction (+1 money in, -1 money out).
_ALLOWED = {1: {OPERATING_REVENUE, OTHER_INCOME, INVESTING, FINANCING, TRANSFER, OPENING},
            -1: {OPEX, INVESTING, FINANCING, TRANSFER, OPENING}}

# Ordered: for each label the first matching rule allowed for the direction wins, so specific rules come
# before generic ones. Generic accounting vocabulary only: no vendor or brand names.
_RULES: list[tuple[str, str, list[str]]] = [
    ("Opening Balance", OPENING, ["opening balance", "beginning balance", "starting balance",
                                  "balance brought forward", "balance b/f", "opening cash"]),
    ("Internal Transfer", TRANSFER, ["internal transfer", "transfer between accounts", "transfer to savings",
                                     "transfer from savings", "intercompany", "inter-company", "own account",
                                     "account transfer"]),
    # investing: deposits and capex, before rent / refunds / equipment-like operating words
    ("Security Deposits", INVESTING, ["security deposit", "deposit refund", "refund of deposit", "rental deposit",
                                      "lease deposit", "deposit paid", "deposit returned", "deposits"]),
    ("Capital Expenditure", INVESTING, ["capex", "capital expenditure", "fit-out", "fitout", "fit out",
                                        "leasehold improvement", "leasehold improvements", "renovation",
                                        "equipment", "fixed asset", "fixed assets", "asset purchase",
                                        "asset purchases", "furniture", "machinery", "vehicle", "vehicles",
                                        "computer hardware", "hardware", "laptops", "laptop", "property purchase",
                                        "acquisition", "capital work in progress", "intangible asset"]),
    # refunds / write-backs (money in only) before debt words: "bad debt write-back" is income, not financing
    ("Refunds & Write-backs", OTHER_INCOME, ["refund", "refunds", "reversal", "reversals", "write-back",
                                             "write back", "writeback", "written back", "rebate", "cashback",
                                             "chargeback reversal", "reimbursement", "credit note"]),
    ("Bad Debts", OPEX, ["bad debt", "bad debts", "doubtful debts", "write-off", "write off", "written off"]),
    # financing: equity, debt, interest on debt, distributions, costs of raising capital
    ("Fundraising Costs", FINANCING, ["fundraising", "fund raising", "capital raising", "share issue",
                                      "issue costs", "placement fee", "deal fees", "transaction costs on raise"]),
    ("Equity Financing", FINANCING, ["equity", "share capital", "seed round", "pre-seed", "seed",
                                     "series a", "series b", "series c", "series d", "pre-series", "funding round",
                                     "funding", "safe note", "convertible note", "capital injection",
                                     "capital contribution", "owner contribution"]),
    ("Debt Financing", FINANCING, ["loan", "loans", "borrowing", "borrowings", "debt", "credit line",
                                   "line of credit", "overdraft facility", "principal", "repayment", "emi"]),
    ("Interest & Dividends Paid", FINANCING, ["interest expense", "interest paid", "loan interest",
                                              "finance cost", "finance costs", "dividend paid", "dividends paid",
                                              "share buyback", "owner draw", "owner's draw", "dividend distribution",
                                              "distribution to shareholders"]),
    # other income: interest, refunds, reversals, write-backs
    ("Interest Income", OTHER_INCOME, ["interest income", "interest received", "bank interest", "interest on fd",
                                       "fixed deposit interest", "interest", "dividend income",
                                       "dividend received"]),
    ("Interest & Dividends Paid", FINANCING, ["interest", "dividend", "dividends"]),   # same words, money out
    ("Other Income", OTHER_INCOME, ["other income", "miscellaneous income", "sundry income", "grant",
                                    "gain on", "foreign exchange gain", "forex gain", "insurance claim",
                                    "scrap sale", "sale of asset", "sale of assets"]),
    # taxes before revenue words ("income tax", "sales tax" are costs)
    ("Taxes", OPEX, ["income tax", "sales tax", "payroll tax", "corporate tax", "tax payment", "advance tax",
                     "gst", "vat", "tds", "professional tax", "franchise tax", "taxes", "tax", "duty", "duties"]),
    # operating revenue
    ("Revenue", OPERATING_REVENUE, ["revenue", "revenues", "sales", "sale", "subscription", "subscriptions",
                                    "customer collection", "customer collections", "collection", "collections",
                                    "customer payment", "customer receipt", "receipts from customers",
                                    "implementation", "onboarding", "service income", "services income",
                                    "consulting income", "fees earned", "licence revenue", "license revenue",
                                    "mrr", "arr", "turnover", "income from operations", "professional fees earned"]),
    # operating expenses
    ("Payroll", OPEX, ["payroll", "salary", "salaries", "wages", "bonus", "bonuses", "incentive", "incentives",
                       "statutory contributions", "provident fund", "esi", "gratuity", "pension", "benefits",
                       "employee benefits", "staff costs", "staff welfare", "compensation", "commission",
                       "commissions", "stipend", "leave encashment", "contributions"]),
    ("Bank & Payment Fees", OPEX, ["bank charges", "bank charge", "bank fee", "bank fees", "payment gateway",
                                   "gateway fees", "gateway charges", "processing fee", "processing fees",
                                   "transaction fee", "transaction fees", "merchant fee", "wire fee", "fx fee",
                                   "service charge"]),
    ("Marketing & Advertising", OPEX, ["marketing", "advertising", "advert", "ads", "paid search", "paid social",
                                       "social media", "search ads", "display ads", "content", "events", "event",
                                       "campaign", "campaigns", "sponsorship", "seo", "pr agency",
                                       "public relations", "influencer", "promotion", "trade show",
                                       "conference", "branding", "lead generation"]),
    ("Cost of Revenue", OPEX, ["cogs", "cost of goods", "cost of sales", "cost of revenue", "inventory",
                               "raw materials", "materials", "manufacturing", "fulfilment", "fulfillment",
                               "shipping", "freight", "merchandise", "purchases"]),
    ("Contractors", OPEX, ["contractor", "contractors", "freelance", "freelancer", "outsourcing",
                           "outsourced"]),
    ("Cloud & Hosting", OPEX, ["cloud", "hosting", "server", "servers", "infrastructure", "data centre",
                               "data center", "cdn", "storage"]),
    ("Software & SaaS", OPEX, ["software", "saas", "licence", "license", "licences", "licenses", "crm",
                               "dev tools", "developer tools", "collaboration", "productivity", "tools",
                               "app subscription", "subscription", "subscriptions", "it services"]),
    ("Rent & Facilities", OPEX, ["rent", "lease", "office space", "coworking", "co-working", "utilities",
                                 "electricity", "power", "water", "internet", "broadband", "facility",
                                 "facilities", "facility services", "maintenance", "repairs", "cleaning",
                                 "housekeeping", "security services"]),
    ("Professional Services", OPEX, ["legal", "lawyer", "attorney", "law firm", "accounting", "accountant",
                                     "bookkeeping", "audit", "auditor", "consulting", "consultant", "advisory",
                                     "recruitment", "recruiting", "recruiter", "hiring", "compliance",
                                     "professional services", "professional fees", "secretarial"]),
    ("Insurance", OPEX, ["insurance", "d&o", "liability cover"]),
    ("Travel & Meals", OPEX, ["travel", "flight", "flights", "airfare", "hotel", "hotels", "lodging", "taxi",
                              "cab", "cabs", "conveyance", "meal", "meals", "food", "per diem", "accommodation"]),
    ("Office Expenses", OPEX, ["office supplies", "supplies", "stationery", "printing", "postage", "courier",
                               "pantry", "office expenses"]),
    ("Telecom", OPEX, ["telephone", "phone", "mobile", "telecom", "communication"]),
    ("Training & Education", OPEX, ["training", "course", "courses", "education", "learning", "books"]),
    ("Other Expenses", OPEX, ["miscellaneous", "misc", "sundry", "general expenses", "other expenses"]),
]


def _compile(keywords: list[str]) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(k.lower()) for k in keywords) + r")(?![a-z0-9])")


_COMPILED = [(name, cls, _compile(kws)) for name, cls, kws in _RULES]
STANDARD_CATEGORIES = [name for name, _, _ in _RULES]
_STD_BY_NAME = {name.lower(): (name, cls) for name, cls, _ in _RULES}
_FALLBACK = {1: ("Unclassified Receipts", OTHER_INCOME), -1: ("Other Expenses", OPEX)}
_LEGACY_CLASS = {"revenue": OPERATING_REVENUE, "financing_inflow": FINANCING, "financing_outflow": FINANCING}


def _norm_class(value: object, where: str) -> str:
    cls = str(value).strip().lower()
    cls = _LEGACY_CLASS.get(cls, cls)
    if cls not in FLOW_CLASSES:
        raise ValueError(f"{where}: class '{value}' is not one of {', '.join(LEDGER_CLASSES)}")
    return cls


def match_rule(text: str, direction: int | None = None) -> tuple[str, str] | None:
    """(standard_category, class) of the first built-in rule whose keyword occurs in the label and (when a
    direction is given) whose class is allowed for it. For structured labels only, never descriptions."""
    if not text:
        return None
    t = str(text).lower()
    allowed = _ALLOWED[1 if direction >= 0 else -1] if direction is not None else None
    for name, cls, rx in _COMPILED:
        if (allowed is None or cls in allowed) and rx.search(t):
            return name, cls
    return None


def resolve_mapping(value: object, where: str) -> tuple[str | None, str | None, str]:
    """A configured mapping value -> (display_category, standard_category, class).

    Accepted: a standard category name ("Payroll"), a class ("investing"), or
    {"category": "Deposit refund", "class": "investing"} (class optional when category is standard)."""
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _STD_BY_NAME:
            name, cls = _STD_BY_NAME[key]
            return name, name, cls
        if _LEGACY_CLASS.get(key, key) in FLOW_CLASSES:
            return None, None, _LEGACY_CLASS.get(key, key)
        raise ValueError(f"{where}: '{value}' is neither a standard category ({', '.join(STANDARD_CATEGORIES)}) "
                         f"nor a class ({', '.join(LEDGER_CLASSES)})")
    if isinstance(value, dict):
        cat = value.get("category")
        std = _STD_BY_NAME.get(str(cat).strip().lower()) if cat else None
        if value.get("class") is None:
            if std is None:
                raise ValueError(f"{where}: give a \"class\" ({', '.join(LEDGER_CLASSES)}) for category '{cat}'")
            cls = std[1]
        else:
            cls = _norm_class(value["class"], where)
        return (str(cat) if cat else None), (std[0] if std else (str(cat) if cat else None)), cls
    raise ValueError(f"{where}: expected a category name, a class, or an object with category/class")


class Rules:
    """Configured classification sources from company_profile.json. No vendor names: rules apply to the
    category / sub-category labels and account codes only.

    classification_rules: [{"match": "legal fees", "class": "financing", "category": "Fundraising costs",
                            "applies_to": "sub_category", "date_from": "2026-03-01", "date_to": "2026-03-31"}]
                          ("applies_to": sub_category | category | any; the optional date range limits the
                          rule to entries dated inside it). Checked before the built-in rules.
    chart_of_accounts:    {"6100": "Cloud & Hosting", "Security Deposit Refund": {"category": "...",
                           "class": "investing"}}  keys are account codes or category / sub-category names
    """

    def __init__(self, chart_of_accounts: dict | None = None, classification_rules: list | None = None):
        self.coa: dict[str, tuple[str | None, str | None, str]] = {}
        for k, v in (chart_of_accounts or {}).items():
            self.coa[str(k).strip().lower()] = resolve_mapping(v, f"chart_of_accounts['{k}']")
        self.rules: list[tuple[str, re.Pattern, tuple[str | None, str | None, str]]] = []
        for i, r in enumerate(classification_rules or []):
            where = f"classification_rules[{i}]"
            if not isinstance(r, dict) or not r.get("match"):
                raise ValueError(f"{where}: each rule needs \"match\" (a word or phrase in the label) and a class "
                                 "or category")
            applies = str(r.get("applies_to", "any")).lower().replace("-", "_")
            if applies not in ("any", "category", "sub_category"):
                raise ValueError(f"{where}: applies_to must be sub_category, category or any")
            words = r["match"] if isinstance(r["match"], list) else [r["match"]]
            target = {k: v for k, v in r.items() if k in ("category", "class")}
            window = []
            for key in ("date_from", "date_to"):
                if r.get(key) is None:
                    window.append(None)
                    continue
                try:
                    window.append(pd.Timestamp(_dt.date.fromisoformat(str(r[key]))))
                except ValueError as exc:
                    raise ValueError(f"{where}: {key} '{r[key]}' is not a YYYY-MM-DD date") from exc
            if window[0] is not None and window[1] is not None and window[0] > window[1]:
                raise ValueError(f"{where}: date_from is after date_to")
            self.rules.append((applies, _compile([str(w) for w in words]), resolve_mapping(target, where),
                               window[0], window[1]))

    def match(self, label: str, field: str, direction: int,
              date: pd.Timestamp | None = None) -> tuple[str | None, str | None, str] | None:
        t = label.lower()
        allowed = _ALLOWED[1 if direction >= 0 else -1]
        for applies, rx, result, start, end in self.rules:
            if start is not None or end is not None:
                if date is None or pd.isna(date):
                    continue
                if (start is not None and date < start) or (end is not None and date > end):
                    continue
            if applies in ("any", field) and result[2] in allowed and rx.search(t):
                return result
        return None


def classify(category_raw: str, direction: int, account_code: str = "", sub_category: str = "",
             rules: Rules | None = None, date: pd.Timestamp | None = None) -> tuple[str, str, str, str]:
    """Classify one ledger entry from its structured fields. The description is not an input.

    Returns (display_category, standard_category, class, method)."""
    rules = rules or Rules()
    d = 1 if direction >= 0 else -1
    cat = " ".join(str(category_raw or "").split())
    sub = " ".join(str(sub_category or "").split())
    display = _title(cat) if cat else (_title(sub) if sub else "")

    for label, field in ((sub, "sub_category"), (cat, "category")):
        if not label:
            continue
        hit = rules.match(label, field, d, date)
        if hit:
            disp, std, cls = hit
            return display or disp or std or cls, std or _FALLBACK[d][0], cls, f"configured rule ({field})"
        built_in = match_rule(label, d)
        if built_in:
            return display or built_in[0], built_in[0], built_in[1], f"{field} rule"

    for key in (str(account_code or "").strip().lower(), sub.lower(), cat.lower()):
        if key and key in rules.coa:
            disp, std, cls = rules.coa[key]
            # an explicit mapping is the user's decision (e.g. a refund mapped to a cost class nets it off);
            # the entry's direction is still kept
            return display or disp or std or cls, std or _FALLBACK[d][0], cls, "chart-of-accounts"

    name, cls = _FALLBACK[d]
    return display or name, name, cls, "direction-fallback"


def looks_like_revenue(text: str) -> bool:
    """For statement line-item headers (structured): is this an income line?"""
    hit = match_rule(text)
    return bool(hit and hit[1] in (OPERATING_REVENUE, OTHER_INCOME))


def flag_one_offs(df: pd.DataFrame, max_active_months: int = 1,
                  one_off: list[str] | None = None, recurring: list[str] | None = None) -> pd.Series:
    """Mark operating expense / other income entries that are genuinely one-off (non-recurring).

    An entry is one-off when its (category, sub-category) group occurs in at most `max_active_months` months
    of the period (default 1: it happened once). Costs that come back, even only once a year (festival bonus,
    audit, insurance, annual licences, events), are recurring and stay in the run-rate. Labels in `one_off`
    are always one-off; labels in `recurring` never are (category or sub-category, case-insensitive).
    Investing and financing are left out of burn separately and are not marked here."""
    forced_on = {str(x).strip().lower() for x in (one_off or [])}
    forced_off = {str(x).strip().lower() for x in (recurring or [])}
    eligible = df["flow"].isin([OPEX, OTHER_INCOME])
    sub = df["sub_category"].fillna("") if "sub_category" in df else pd.Series("", index=df.index)
    key = df["category"].astype(str) + " / " + sub.astype(str)
    active = df[eligible].groupby(key[eligible])["month"].nunique()
    rare = key.map(active).fillna(0) <= max_active_months
    labels_on = df["category"].str.lower().isin(forced_on) | sub.str.lower().isin(forced_on)
    labels_off = df["category"].str.lower().isin(forced_off) | sub.str.lower().isin(forced_off)
    return eligible & ((rare & ~labels_off) | labels_on)


_TOTAL_RX = re.compile(r"\b(total|subtotal|sub-total|net income|net profit|net loss|gross profit|gross margin|"
                       r"operating income|operating profit|ebitda|ebit|margin|net cash|closing balance|"
                       r"opening balance|cash at|balance)\b", re.I)


def is_total_line(label: str) -> bool:
    """Lines like 'Total Expenses' or 'Net Income' in a statement are derived; skip them to avoid double counting."""
    return bool(_TOTAL_RX.search(str(label)))


def _title(s: str) -> str:
    s = " ".join(str(s).split())
    return s if any(c.isupper() for c in s) else s.title()


__all__ = ["OPERATING_REVENUE", "OTHER_INCOME", "OPEX", "INVESTING", "FINANCING", "TRANSFER", "OPENING",
           "LEDGER_CLASSES", "FLOW_CLASSES", "OPERATING_CLASSES", "OPERATING_CASH_CLASSES", "NON_FLOW",
           "STANDARD_CATEGORIES", "Rules", "classify", "match_rule", "resolve_mapping", "looks_like_revenue",
           "flag_one_offs", "is_total_line"]

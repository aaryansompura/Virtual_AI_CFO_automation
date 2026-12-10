"""Keyword rules that map a transaction to a standard category and a cash-flow class.

Flow classes
------------
revenue             operating inflow (sales, subscriptions, other income)
operating_expense   operating outflow (payroll, rent, software, COGS, taxes...)
investing           capital expenditure / asset purchases
financing_inflow    equity raised, loan proceeds
financing_outflow   loan repayments, dividends, owner draws
transfer            moves between the company's own accounts (excluded from all totals)
opening_balance     a starting balance line (sets cash, is not a flow)
"""
from __future__ import annotations

import re

REVENUE = "revenue"
OPEX = "operating_expense"
INVESTING = "investing"
FIN_IN = "financing_inflow"
FIN_OUT = "financing_outflow"
TRANSFER = "transfer"
OPENING = "opening_balance"

OPERATING_FLOWS = {REVENUE, OPEX}
NON_FLOW = {TRANSFER, OPENING}

# Ordered: the first matching rule wins, so specific rules come before generic ones.
_RULES: list[tuple[str, str, list[str]]] = [
    ("Opening Balance", OPENING, ["opening balance", "beginning balance", "starting balance",
                                  "balance brought forward", "balance b/f", "opening cash"]),
    ("Internal Transfer", TRANSFER, ["internal transfer", "transfer between accounts", "transfer to savings",
                                     "transfer from savings", "intercompany", "own account transfer",
                                     "account transfer"]),
    ("Equity Financing", FIN_IN, ["equity", "investor", "investment from", "seed round", "pre-seed",
                                  "series a", "series b", "series c", "funding round", "safe note", "safe investment",
                                  "convertible note", "capital injection", "capital contribution",
                                  "owner contribution", "share capital", "venture capital"]),
    ("Debt Financing", FIN_IN, ["loan proceeds", "loan disbursement", "venture debt", "credit line draw",
                                "line of credit draw", "loan received"]),
    ("Debt Repayment", FIN_OUT, ["loan repayment", "loan payment", "principal payment", "debt repayment",
                                 "credit line repayment"]),
    ("Owner Distributions", FIN_OUT, ["dividend", "owner draw", "owner's draw", "distribution to",
                                      "share buyback"]),
    ("Capital Expenditure", INVESTING, ["capex", "capital expenditure", "asset purchase", "equipment purchase",
                                        "property purchase", "vehicle purchase", "fixed asset", "acquisition of"]),
    ("Taxes", OPEX, ["income tax", "sales tax", "payroll tax", "corporate tax", "tax payment", "irs", "hmrc",
                     "vat", "gst", "franchise tax", "estimated tax", "taxes", "tax"]),
    ("Bank & Payment Fees", OPEX, ["bank fee", "bank charge", "service charge", "wire fee", "stripe fee",
                                   "processing fee", "transaction fee", "merchant fee", "interest expense",
                                   "overdraft", "monthly fee", "fx fee", "bank fees"]),
    ("Payroll", OPEX, ["payroll", "salary", "salaries", "wages", "gusto", "adp", "rippling", "deel payroll",
                       "bonus", "employee benefits", "benefits", "health insurance premium", "401k", "pension",
                       "staff costs", "compensation", "commission", "commissions"]),
    ("Marketing & Advertising", OPEX, ["marketing", "advertising", "advert", "google ads", "adwords",
                                       "facebook ads", "meta ads", "facebook", "meta platforms", "linkedin ads",
                                       "twitter ads", "tiktok ads", "campaign", "sponsorship", "seo", "pr agency",
                                       "influencer", "promotion", "conference booth", "trade show", "ads"]),
    ("Revenue", REVENUE, ["revenue", "sales", "sale", "subscription revenue", "customer payment",
                          "invoice paid", "payment received", "stripe payout", "shopify payout",
                          "paypal payout", "square payout", "client payment", "consulting income",
                          "service income", "income", "mrr", "license revenue", "grant", "interest income"]),
    ("Cost of Revenue", OPEX, ["cogs", "cost of goods", "cost of sales", "cost of revenue", "inventory",
                               "raw materials", "materials", "manufacturing", "fulfillment", "fulfilment",
                               "shipping", "freight", "merchandise", "wholesale"]),
    ("Contractors", OPEX, ["contractor", "contractors", "freelance", "freelancer", "upwork", "fiverr", "toptal",
                           "deel", "outsourc"]),
    ("Cloud & Hosting", OPEX, ["aws", "amazon web services", "gcp", "google cloud", "azure", "heroku",
                               "digitalocean", "vercel", "netlify", "cloudflare", "hosting", "datadog",
                               "snowflake", "mongodb", "openai", "anthropic", "twilio", "sendgrid", "cloud"]),
    ("Software & SaaS", OPEX, ["software", "saas", "subscription", "slack", "notion", "github", "gitlab",
                               "atlassian", "jira", "confluence", "zoom", "figma", "hubspot", "salesforce",
                               "adobe", "google workspace", "g suite", "microsoft 365", "office 365", "dropbox",
                               "loom", "asana", "monday.com", "airtable", "zapier", "1password", "docusign",
                               "intercom", "mailchimp", "canva", "linear", "miro", "calendly", "quickbooks",
                               "xero", "license"]),
    ("Rent & Facilities", OPEX, ["rent", "lease", "wework", "regus", "coworking", "office space", "utilities",
                                 "electricity", "water bill", "internet", "broadband", "janitorial", "cleaning",
                                 "facilities"]),
    ("Professional Services", OPEX, ["legal", "lawyer", "attorney", "law firm", "accounting", "accountant",
                                     "bookkeeping", "audit", "cpa", "consulting", "consultant", "advisory",
                                     "recruiting", "recruiter", "professional services"]),
    ("Insurance", OPEX, ["insurance", "d&o", "liability cover"]),
    ("Travel & Meals", OPEX, ["travel", "flight", "airline", "airfare", "hotel", "airbnb", "uber", "lyft",
                              "taxi", "train", "meal", "meals", "restaurant", "doordash", "grubhub",
                              "ubereats", "coffee", "lunch", "dinner", "per diem", "delta", "united airlines",
                              "american airlines", "expensify"]),
    ("Office & Equipment", OPEX, ["office supplies", "supplies", "equipment", "laptop", "computer", "monitor",
                                  "furniture", "staples", "printer", "hardware", "apple store"]),
    ("Telecom", OPEX, ["telephone", "phone bill", "mobile plan", "verizon", "at&t", "t-mobile", "telecom"]),
    ("Training & Education", OPEX, ["training", "course", "education", "udemy", "coursera", "books"]),
]

_COMPILED = [(name, flow, re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(k) for k in kws) + r")(?![a-z0-9])"))
             for name, flow, kws in _RULES]

STANDARD_CATEGORIES = [name for name, _, _ in _RULES]


def match_rule(text: str) -> tuple[str, str] | None:
    """Return (standard_category, flow_class) for the first rule whose keyword occurs in text."""
    if not text:
        return None
    t = str(text).lower()
    for name, flow, rx in _COMPILED:
        if rx.search(t):
            return name, flow
    return None


def classify(category_raw: str, description: str, amount: float) -> tuple[str, str, str, str]:
    """Classify one transaction.

    Returns (display_category, standard_category, flow_class, method) where method explains how
    the decision was made (shown in the validation report for transparency).
    """
    cat = (category_raw or "").strip()
    desc = (description or "").strip()

    if cat:
        hit = match_rule(cat)
        if hit:
            return _title(cat), hit[0], hit[1], "category-keyword"
        hit = match_rule(desc)
        if hit:
            return _title(cat), hit[0], hit[1], "description-keyword"
        if amount >= 0:
            return _title(cat), "Other Income", REVENUE, "sign-fallback"
        return _title(cat), "Other Expenses", OPEX, "sign-fallback"

    hit = match_rule(desc)
    if hit:
        return hit[0], hit[0], hit[1], "description-keyword"
    if amount >= 0:
        return "Uncategorized Income", "Other Income", REVENUE, "sign-fallback"
    return "Uncategorized Expense", "Other Expenses", OPEX, "sign-fallback"


def looks_like_revenue(text: str) -> bool:
    hit = match_rule(text)
    return bool(hit and hit[1] == REVENUE)


_TOTAL_RX = re.compile(r"\b(total|subtotal|sub-total|net income|net profit|net loss|gross profit|gross margin|"
                       r"operating income|operating profit|ebitda|ebit|margin|net cash|closing balance|"
                       r"opening balance|cash at|balance)\b", re.I)


def is_total_line(label: str) -> bool:
    """Lines like 'Total Expenses' or 'Net Income' in a statement are derived; skip them to avoid double counting."""
    return bool(_TOTAL_RX.search(str(label)))


def _title(s: str) -> str:
    s = " ".join(str(s).split())
    return s if any(c.isupper() for c in s) else s.title()

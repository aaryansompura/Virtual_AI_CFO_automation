"""Cash plan built from known commitments first, then the trend.

Commitments (money already agreed, with a date)
  open invoices at each customer's own days to pay; marketplace payouts already earned; online orders not yet paid out;
  open supplier bills on their due date; sales tax on the last month's sales; payroll of the people still employed;
  payments that are the same every month; payments made in the same month every year; loan instalments.
Trend (what new business adds)
  new invoices collected at the historical pace; new marketplace and online sales; new supplier bills, which follow the
  forecast sales through the cost-of-goods ratio; sales tax on those sales; costs that move with sales; other costs;
  owner drawings and interest.

Every amount is what moves through the bank, so sales tax is included everywhere and its payment is its own line.
Each ledger row belongs to exactly one layer (`layer_of`), so nothing is forecast twice. A plan for an earlier date uses
only what was known then, which is how the method is backtested. All arithmetic is in Python."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .utils import first_upper
from .accrual import GATEWAY_DAYS, INCOME_TAX_RX, SALES_TAX_RX, settlement_base
from .analytics import below_usual
from .classification import FINANCING, OPERATING_REVENUE, OPEX
from .documents import PAYABLE, RECEIVABLE, receipt_schedule
from .forecasting_models import forecast_series, model_forecast
from .subledgers import EMPLOYEES, LOAN, ORDERS, SETTLEMENTS, STOCK

MIN_HISTORY = 13                 # months needed before a plan can be backtested
LAST_YEAR_MIN_HISTORY = 18       # months needed before "last year x growth" may be chosen
TAX_TOLERANCE = 0.10             # the rebuilt sales tax is used when it is this close to what was paid
FIXED_VARIATION = 0.15           # a monthly cost varying less than this is a fixed payment
SALES_DRIVEN_CORRELATION = 0.60  # a cost this correlated with sales is forecast as a share of sales
PERIODIC_MAX_MONTHS = 4          # a cost paid in at most this many of the last 12 months follows last year's calendar
SPIKE = 2.0                      # a month this many times the usual level is repeated next year
LAST_YEAR = "last year x growth"


# ---------------------------------------------------------------- trend of one series

def _last_year_growth(y: np.ndarray, h: int) -> np.ndarray | None:
    """The same month last year, scaled by how the last 3 months compare with the same 3 months last year."""
    if len(y) < 15 or y[-15:-12].sum() <= 0:
        return None
    growth = float(np.clip(y[-3:].sum() / y[-15:-12].sum(), 0.5, 2.0))
    return np.array([y[len(y) - 12 + i] * growth if i < 12 else y[len(y) - 12 + i % 12] * growth ** (1 + i // 12)
                     for i in range(h)])


def _candidate(y: np.ndarray, h: int, name: str) -> np.ndarray | None:
    return _last_year_growth(y, h) if name == LAST_YEAR else model_forecast(y, h, name)


def trend(y, h: int) -> dict[str, Any]:
    """Forecast of one monthly series. With 18+ months every candidate is scored on rolling past dates, using only the
    months before each date, and the lowest error wins; with less history the standard holdout selection is used."""
    y = np.asarray(y, dtype=float)
    if not len(y) or not np.abs(y).sum():
        return {"model": "none", "forecast": np.zeros(h), "scores": {}}
    if len(y) < LAST_YEAR_MIN_HISTORY:
        f = forecast_series(y, h)
        return {"model": f["model"], "forecast": f["forecast"], "scores": f["all_scores"]}
    scores = {}
    for name in ("moving_average", "holt_damped", LAST_YEAR):
        err = act = 0.0
        for o in range(15, len(y)):
            k = min(12, len(y) - o)
            p = _candidate(y[:o], k, name)
            if p is None:
                err = np.inf
                break
            err += float(np.abs(p - y[o:o + k]).sum())
            act += float(np.abs(y[o:o + k]).sum())
        if np.isfinite(err) and act:
            scores[name] = round(err / act, 4)
    best = min(scores, key=scores.get) if scores else "moving_average"
    return {"model": best, "forecast": np.maximum(_candidate(y, h, best), 0.0), "scores": scores}


# ---------------------------------------------------------------- helpers

def _pick(docs: list[dict], kind: str) -> dict | None:
    return max((d for d in docs if d["kind"] == kind), key=lambda d: len(d["frame"]), default=None)


def _settles(doc: dict, payments: pd.DataFrame) -> pd.DataFrame:
    """Payments and credit notes that settle the documents: date, reference_id, settles."""
    sign = 1 if doc["kind"] == RECEIVABLE else -1
    p = payments[payments["reference_id"].isin(set(doc["frame"]["doc_id"]))]
    p = p.assign(settles=sign * p["amount"])[["date", "reference_id", "settles"]]
    cn = doc["credits"]
    cn = cn[cn["target"] != ""]
    if len(cn):
        p = pd.concat([p, pd.DataFrame({"date": cn["doc_date"], "reference_id": cn["target"], "settles": cn["amount"]})],
                      ignore_index=True)
    return p


def _outstanding(doc: dict, pay: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    d = doc["frame"][doc["frame"]["doc_date"] < cutoff].copy()
    paid = pay[pay["date"] < cutoff].groupby("reference_id")["settles"].sum()
    d["outstanding"] = (d["amount"] - d["doc_id"].map(paid).fillna(0.0)).clip(lower=0.0)
    return d[d["outstanding"] > 0.005]


def _lagged(new: np.ndarray, lag: list[float]) -> np.ndarray:
    return np.array([sum(new[j] * lag[i - j] for j in range(i + 1) if i - j < len(lag)) for i in range(len(new))])


def usable(docs: list[dict], subs: dict) -> bool:
    """A plan needs invoices and at least one other file with dated commitments."""
    return _pick(docs, RECEIVABLE) is not None and (
        _pick(docs, PAYABLE) is not None or bool({ORDERS, SETTLEMENTS, LOAN, EMPLOYEES} & set(subs)))


# ---------------------------------------------------------------- the plan

def _paid_bills(d: pd.DataFrame, pay: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Bills with a payment before the cutoff; `paid` = date of the last one, `late` = days after the due date."""
    paid = pay[(pay["date"] < cutoff) & (pay["settles"] > 0)].groupby("reference_id")["date"].max()
    done = d[d["doc_id"].isin(paid.index)].copy()
    done["paid"] = done["doc_id"].map(paid)
    done["late"] = (done["paid"] - done["due_date"]).dt.days
    return done


def _recently_paid(d: pd.DataFrame, pay: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Payment habits change, so only bills paid in the last 6 months count (all of them when there are under 10)."""
    done = _paid_bills(d, pay, cutoff)
    recent = done[done["paid"] >= cutoff - pd.DateOffset(months=6)]
    return recent if len(recent) >= 10 else done


def _usual_payment_months(d: pd.DataFrame, pay: pd.DataFrame, open_docs: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """When open bills are likely to be paid: issue date + the supplier's median days to payment, counting only
    recently paid bills that took longer than this one has already waited."""
    done = _recently_paid(d, pay, cutoff)
    took = (done["paid"] - done["doc_date"]).dt.days
    out: dict[str, float] = {}
    for r in open_docs.itertuples():
        waited = (cutoff - r.doc_date).days
        longer = took[took >= waited]
        own = longer[done["party"] == r.party]
        days = float((own if len(own) >= 3 else longer).median()) if len(longer) else float(waited)
        m = str(max(r.doc_date + pd.Timedelta(days=round(days)), cutoff).to_period("M"))
        out[m] = out.get(m, 0.0) + float(r.outstanding)
    return out


class _Plan:
    """One plan, made with what was known before `cutoff` (the first day of the first forecast month)."""

    def __init__(self, docs, subs, tx, payments, pnl, cfg, cutoff: pd.Timestamp, horizon: int, bills: str = "due"):
        self.subs, self.cfg, self.cutoff, self.h, self.bills = subs, cfg, cutoff, horizon, bills
        self.tx = tx[tx["date"] < cutoff]
        self.payments = payments
        self.recv, self.payb = _pick(docs, RECEIVABLE), _pick(docs, PAYABLE)
        self.hist = pd.period_range(tx["month"].min(), cutoff.to_period("M") - 1, freq="M")
        self.months = pd.period_range(cutoff.to_period("M"), periods=horizon, freq="M")
        self.gateway = ((pnl or {}).get("gateway") or {}).get("ledger_category")
        self.rate = float((pnl or {}).get("sales_tax_rate") or cfg.sales_tax_rate or 0.0)
        self.layers: list[dict[str, Any]] = []
        self.facts: dict[str, Any] = {}

    def by_month(self, dates: pd.Series, values: pd.Series, months=None) -> np.ndarray:
        months = self.hist if months is None else months
        return (values.groupby(dates.dt.to_period("M")).sum().reindex(months, fill_value=0.0).to_numpy(dtype=float))

    def add(self, name: str, kind: str, direction: str, amounts, basis: str, section: str = "operating") -> None:
        a = np.asarray(amounts, dtype=float)
        if np.abs(a).sum() > 0.005:
            self.layers.append({"name": name, "kind": kind, "direction": direction, "section": section,
                                "amounts": a, "basis": basis})

    def schedule(self, months: dict) -> np.ndarray:
        return np.array([float(months.get(str(m), 0.0)) for m in self.months])

    def layer_of(self, tx: pd.DataFrame) -> pd.Series:
        """The one layer each operating or financing row belongs to."""
        out = pd.Series("", index=tx.index, dtype=object)
        linked, flow, cat = tx["linked_file"], tx["flow"], tx["category"]

        def put(mask, name: str) -> None:
            out[mask & (out == "")] = name

        put(~flow.isin([OPERATING_REVENUE, OPEX, FINANCING]), "not forecast (investing, other income, transfers)")
        put(tx["one_off"].fillna(False).astype(bool), "not forecast (one-off)")
        rev = flow == OPERATING_REVENUE
        put(rev & tx["reference_id"].isin(set(self.recv["frame"]["doc_id"])), "invoices")
        if SETTLEMENTS in self.subs:
            put(rev & (linked == self.subs[SETTLEMENTS]["file"]), "marketplace")
        if ORDERS in self.subs and self.gateway:
            put(rev & (cat == self.gateway), "online orders")
        put(rev, "other receipts")
        opex = flow == OPEX
        if self.payb is not None:
            put(opex & tx["reference_id"].isin(set(self.payb["frame"]["doc_id"])), "supplier bills")
        if EMPLOYEES in self.subs:
            put(opex & (linked == self.subs[EMPLOYEES]["file"]), "payroll")
        put(opex & cat.str.contains(SALES_TAX_RX), "sales tax")
        put(opex, "other costs")
        fin = flow == FINANCING
        put(fin & (tx["amount"] > 0), "not forecast (new funding)")
        if LOAN in self.subs:
            emis = self.subs[LOAN]["frame"]["emi"].unique()
            put(fin & tx["amount"].map(lambda a: bool((np.abs(emis + a) <= 1.0).any())), "loan instalments")
        put(fin, "owner drawings and interest")
        return out

    def _volumes(self, start: pd.Timestamp) -> dict[str, np.ndarray]:
        """Monthly sales of each stream, sales tax included."""
        f = self.recv["frame"]
        f = f[(f["doc_date"] >= start) & (f["doc_date"] < self.cutoff)]
        out = {"invoices": self.by_month(f["doc_date"], f["amount"])}
        if SETTLEMENTS in self.subs:
            s = self.subs[SETTLEMENTS]["frame"]
            last = s["end"] if "end" in s else s["date"]
            past = ((s["start"] if "start" in s else last) >= start) & (last < self.cutoff)
            out[SETTLEMENTS] = self.by_month(last[past], (s["gross"] - s["returns"])[past])
        if ORDERS in self.subs and self.gateway:
            o = self.subs[ORDERS]["frame"]
            o = o[(o["date"] >= start) & (o["date"] < self.cutoff) & o["sale"]]
            out[ORDERS] = self.by_month(o["date"], o["amount"])
        return out

    def build(self) -> "_Plan":
        c, h, start = self.cutoff, self.h, self.hist[0].to_timestamp()
        tx = self.tx.assign(layer=self.layer_of(self.tx))
        # ---- sales volumes, sales tax included. A month in which one channel alone collapsed is forecast from its
        #      usual level, so last year's accident is not repeated next year
        volumes = self._volumes(start)

        def clean(v: np.ndarray) -> np.ndarray:
            whole = sum(volumes.values())
            usual, dip = below_usual(v, whole - v, whole, self.cfg.stream_drop_share)
            return np.where(dip, usual, v)

        f = self.recv["frame"]
        f = f[(f["doc_date"] >= start) & (f["doc_date"] < c)]
        inv = self.by_month(f["doc_date"], f["amount"])
        inv_net = float(f["net"].sum() / f["amount"].sum()) if f["amount"].sum() else 1.0
        inv_t = trend(clean(inv), h)
        net_hist, net_new = inv * inv_net, inv_t["forecast"] * inv_net
        tax_hist, tax_new = inv - net_hist, inv_t["forecast"] - net_new
        gross_hist, gross_new = inv.copy(), inv_t["forecast"].copy()
        self.facts["sales_trend"] = {"New invoices": {"model": inv_t["model"], "scores": inv_t["scores"]}}

        pay = _settles(self.recv, self.payments)
        sched = receipt_schedule(self.recv["frame"], pay, c, self.cfg.stopped_paying_days)
        self.add("Open invoices", "commitment", "in", self.schedule(sched["expected_by_month"]),
                 "issue date + each customer's median days to pay; customers who stopped paying left out")
        self.facts["receivables"] = {"expected": sched["expected_total"], "at_risk": sched["at_risk_stopped_paying"]}
        self.add("New invoices", "trend", "in", _lagged(inv_t["forecast"], sched["lag_profile"]),
                 f"{inv_t['model']}, collected at the past monthly pace")

        fee_tax_hist, fee_tax_new = np.zeros(len(self.hist)), np.zeros(h)
        if SETTLEMENTS in self.subs:
            s, info = self.subs[SETTLEMENTS]["frame"], self.subs[SETTLEMENTS]["info"]
            first, last = (s["start"], s["end"]) if {"start", "end"} <= set(s.columns) else (s["date"], s["date"])
            vol = s["gross"] - s["returns"]
            known = s[first < c]
            past = (first >= start) & (last < c)
            v = volumes[SETTLEMENTS]
            t = trend(clean(v), h)
            new = t["forecast"].copy()
            ahead = (first < c) & (last >= c)
            new[0] = max(new[0] - float(vol[ahead].sum()), 0.0)         # a payout week already in the file
            recent = past & (last >= c - pd.DateOffset(months=6))
            ratio = float(s.loc[recent, "net"].sum() / vol[recent].sum()) if vol[recent].sum() else 0.0
            days = float(((s["date"] - first).dt.days - (last - first).dt.days / 2).median())
            late = float(np.clip(days / 30.4, 0.0, 1.0))
            due = known[known["date"] >= c]
            channel = settlement_base(self.subs[SETTLEMENTS]["file"])
            self.add(f"{channel} payouts already earned", "commitment", "in",
                     self.by_month(due["date"], due["net"], self.months), "net payout on its payout date")
            self.add(f"New {channel.lower()} sales", "trend", "in", _lagged(new * ratio, [1 - late, late]),
                     f"{t['model']}; {ratio:.0%} of sales reaches the bank, {days:.0f} days after the sale")
            div = 1 + self.rate if info["tax_inclusive"] else 1.0
            fee_tax = s["recoverable_tax"]
            fr = float(fee_tax[recent].sum() / vol[recent].sum()) if vol[recent].sum() else 0.0
            net_hist, net_new = net_hist + v / div, net_new + t["forecast"] / div
            tax_hist, tax_new = tax_hist + v / div * self.rate, tax_new + t["forecast"] / div * self.rate
            fee_tax_hist, fee_tax_new = self.by_month(last[past], fee_tax[past]), t["forecast"] * fr
            gross_hist, gross_new = gross_hist + v, gross_new + t["forecast"]
            self.facts["sales_trend"][f"New {channel.lower()} sales"] = {"model": t["model"], "scores": t["scores"]}

        if ORDERS in self.subs and self.gateway:
            o, info = self.subs[ORDERS]["frame"], self.subs[ORDERS]["info"]
            o = o[(o["date"] >= start) & (o["date"] < c) & o["sale"]]
            v = volumes[ORDERS]
            t = trend(clean(v), h)
            got = self.by_month(*(lambda g: (g["date"], g["amount"]))(tx[tx["layer"] == "online orders"]))
            ratio = float(got[-6:].sum() / v[-6:].sum()) if v[-6:].sum() else 0.0
            waiting = float(o.loc[o["date"] >= c - pd.Timedelta(days=GATEWAY_DAYS), "amount"].sum()) * ratio
            self.add("Online orders awaiting payout", "commitment", "in", [waiting] + [0.0] * (h - 1),
                     f"orders of the last {GATEWAY_DAYS} days")
            late = GATEWAY_DAYS / 30.4
            self.add("New online sales", "trend", "in", _lagged(t["forecast"] * ratio, [1 - late, late]),
                     f"{t['model']}; {ratio:.0%} of sales reaches the bank after {GATEWAY_DAYS} days")
            div = 1 + self.rate if info["tax_inclusive"] else 1.0
            net_hist, net_new = net_hist + v / div, net_new + t["forecast"] / div
            tax_hist, tax_new = tax_hist + v / div * self.rate, tax_new + t["forecast"] / div * self.rate
            gross_hist, gross_new = gross_hist + v, gross_new + t["forecast"]
            self.facts["sales_trend"]["New online sales"] = {"model": t["model"], "scores": t["scores"]}

        rest = tx[tx["layer"] == "other receipts"]
        if len(rest):
            v = self.by_month(rest["date"], rest["amount"])
            t = trend(np.maximum(v, 0), h)
            self.add("Other receipts", "trend", "in", t["forecast"], f"{t['model']} of receipts with no document")
            gross_hist, gross_new = gross_hist + v, gross_new + t["forecast"]

        # ---- supplier bills
        in_tax_hist, in_tax_new = np.zeros(len(self.hist)), np.zeros(h)
        if self.payb is not None:
            in_tax_hist, in_tax_new = self._supplier_bills(net_hist, net_new, start)

        self._sales_tax(tx, tax_hist - in_tax_hist - fee_tax_hist, tax_new - in_tax_new - fee_tax_new, gross_hist, gross_new)
        self._payroll(tx)
        self._other_costs(tx, gross_hist, gross_new)
        if LOAN in self.subs:
            ln = self.subs[LOAN]["frame"]
            ln = ln[ln["date"] >= c]
            self.add("Loan instalments", "commitment", "out", self.by_month(ln["date"], ln["emi"], self.months),
                     f"schedule in {self.subs[LOAN]['file']}", "financing")
        own = tx[tx["layer"] == "owner drawings and interest"]
        kept = {str(k): float(m.mean()) for k, g in own.groupby("category")
                if len(self.hist) >= 3 and ((m := -self.by_month(g["date"], g["amount"])[-3:]) > 0).all()}
        total = sum(kept.values())
        self.add(first_upper(" and ".join(sorted(kept, key=lambda k: -kept[k]))) or "Financing payments", "trend", "out", np.full(h, total),
                 "payments made in each of the last 3 months, at their average", "financing")
        year = tx[tx["month"] > self.hist[-1] - 12]
        self.facts["rows_by_layer"] = {str(k): int(n) for k, n in year["layer"].value_counts().items()}
        self.facts["rows_without_layer"] = int((year["layer"] == "").sum())
        return self

    def _supplier_bills(self, net_hist, net_new, start) -> tuple[np.ndarray, np.ndarray]:
        c, b = self.cutoff, self.payb["frame"]
        pay = _settles(self.payb, self.payments)
        open_bills = _outstanding(self.payb, pay, c)
        past = b[(b["doc_date"] >= start) & (b["doc_date"] < c)]
        buy_net = self.by_month(past["doc_date"], past["net"])
        year = slice(-min(12, len(self.hist)), None)
        used, how = float(buy_net[year].sum()), "bills"
        if STOCK in self.subs:                         # cost of goods sold, so a one-time stock build is not repeated
            k = self.subs[STOCK]["frame"]
            stock = k.groupby(k["date"].dt.to_period("M"))["stock"].last()
            first, last = self.hist[year][0] - 1, self.hist[-1]
            opening = stock.get(first, self.cfg.opening_stock if first < self.hist[0] else None)
            if opening is not None and last in stock.index:
                used, how = used + float(opening) - float(stock[last]), "cost of goods sold"
        ratio = used / float(net_hist[year].sum()) if net_hist[year].sum() else 0.0
        markup = float(past["amount"].sum() / past["net"].sum()) if past["net"].sum() else 1.0
        new = net_new * ratio * markup
        self.facts["payables"] = {"outstanding": round(float(open_bills["outstanding"].sum()), 2),
                                  "overdue": round(float(open_bills.loc[open_bills["due_date"] < c, "outstanding"].sum()), 2),
                                  "cost_ratio": round(ratio, 4), "cost_ratio_basis": how}
        if self.bills == "due":
            when = open_bills["due_date"].clip(lower=c)
            sched = open_bills["outstanding"].groupby(when.dt.to_period("M")).sum()
            self.facts["payables"]["scheduled"] = round(float(sched.sum()), 2)
            amounts = np.array([float(sched.get(m, 0.0)) for m in self.months])
            lag_m = (past["due_date"].dt.to_period("M").astype("int64") - past["doc_date"].dt.to_period("M").astype("int64"))
            lag = (past["amount"].groupby(lag_m.clip(lower=0)).sum() / past["amount"].sum()) if len(past) else pd.Series({1: 1.0})
            lag = [float(lag.get(i, 0.0)) for i in range(int(lag.index.max()) + 1)]
            basis, new_basis = "due date; bills already overdue fall in the first month", "each supplier's terms"
        else:
            by_month = _usual_payment_months(b, pay, open_bills, c)
            amounts, done = self.schedule(by_month), _recently_paid(b, pay, c)
            lag_m = (done["paid"].dt.to_period("M").astype("int64") - done["doc_date"].dt.to_period("M").astype("int64"))
            share = done["amount"].groupby(lag_m.clip(lower=0)).sum() / done["amount"].sum() if len(done) else pd.Series({1: 1.0})
            lag = [float(share.get(i, 0.0)) for i in range(int(share.index.max()) + 1)]
            self.facts["payables"]["scheduled"] = round(sum(by_month.values()), 2)
            basis = new_basis = "each supplier's days to payment over the last 6 months"
        done = _paid_bills(b, pay, c)
        recent = done["paid"] >= c - pd.DateOffset(months=6)
        if recent.sum() >= 10 and (~recent).sum() >= 10:
            self.facts["payables"].update(days_late_last_6_months=float(done.loc[recent, "late"].median()),
                                          days_late_before=float(done.loc[~recent, "late"].median()))
        self.add("Open supplier bills", "commitment", "out", amounts, basis)
        self.add("New supplier bills", "trend", "out", _lagged(new, lag),
                 f"{how} at {ratio:.0%} of forecast sales before tax, paid on {new_basis}")
        return self.by_month(past["doc_date"], past["amount"] - past["net"]), new - new / markup

    def _sales_tax(self, tx, due_hist, due_new, gross_hist, gross_new) -> None:
        rows = tx[tx["layer"] == "sales tax"]
        if rows.empty:
            return
        paid = -self.by_month(rows["date"], rows["amount"])
        pairs = [(due_hist[i], paid[i + 1]) for i in range(len(paid) - 1) if paid[i + 1] > 0]
        gap = float(np.median([abs(a - p) / p for a, p in pairs])) if pairs else None
        if gap is not None and gap <= TAX_TOLERANCE:
            last, future = float(due_hist[-1]), due_new
            basis = f"tax on sales less tax on purchases and fees, paid the next month (past months agree within {gap:.1%})"
        else:
            n = min(6, len(paid) - 1)
            share = float(paid[-n:].sum() / gross_hist[-n - 1:-1].sum()) if n > 0 and gross_hist[-n - 1:-1].sum() else 0.0
            last, future = float(gross_hist[-1]) * share, gross_new * share
            basis = f"{share:.1%} of the previous month's sales, the recent average"
        self.facts["sales_tax"] = {"median_gap_to_paid": None if gap is None else round(gap, 4), "months_compared": len(pairs),
                                   "due_next": round(max(last, 0.0), 2), "method": basis}
        tax = first_upper(getattr(self.cfg, "tax_name", "sales tax"))
        self.add(f"{tax} on last month's sales", "commitment", "out", [max(last, 0.0)] + [0.0] * (self.h - 1), basis)
        self.add(f"{tax} on new sales", "trend", "out", np.concatenate([[0.0], np.maximum(future[:-1], 0.0)]), basis)

    def _payroll(self, tx) -> None:
        rows = tx[(tx["layer"] == "payroll") & (tx["amount"] < 0)]
        if rows.empty:
            return
        e = self.subs[EMPLOYEES]["frame"].drop_duplicates("id").set_index("id")
        left = set(e.index[e["exit"] < self.cutoff]) if "exit" in e else set()
        latest = rows.sort_values("date").groupby("reference_id").tail(1)
        latest = latest[(latest["month"] >= self.hist[-1] - 1) & ~latest["reference_id"].isin(left)]
        self.facts["payroll"] = {"people": int(len(latest)), "monthly": round(float(-latest["amount"].sum()), 2)}
        self.add("Payroll", "commitment", "out", np.full(self.h, float(-latest["amount"].sum())),
                 f"{len(latest)} people still employed, at their latest pay")

    def _other_costs(self, tx, gross_hist, gross_new) -> None:
        rows = tx[tx["layer"] == "other costs"]
        n, h = len(self.hist), self.h
        fixed, periodic, driven, other = (np.zeros(h) for _ in range(4))
        names: dict[str, list[str]] = {"fixed": [], "periodic": [], "with sales": [], "other": []}
        for cat, g in rows.groupby("category"):
            y = -self.by_month(g["date"], g["amount"])
            year = y[-12:]
            active = int((year > 0).sum())

            def last_year(values: np.ndarray) -> np.ndarray:
                return np.array([values[n - 12 + i % 12] for i in range(h)])

            if n >= 12 and (active <= PERIODIC_MAX_MONTHS or INCOME_TAX_RX.search(cat)):
                periodic += last_year(y)
                names["periodic"].append(cat)
                continue
            usual = float(np.median(y[-6:]))
            if n >= 12 and usual > 0:                   # a yearly payment inside a monthly category (an audit fee)
                spike = np.where(year > SPIKE * float(np.median(year[year > 0])), year - float(np.median(year[year > 0])), 0.0)
                if 0 < (spike > 0).sum() <= 2 and float(np.std(np.where(spike > 0, usual, y[-12:])[-6:])) <= FIXED_VARIATION * usual:
                    periodic += np.array([spike[i % 12] for i in range(h)])
                    fixed += usual
                    names["fixed"].append(cat)
                    names["periodic"].append(f"{cat} (yearly part)")
                    continue
            recent = y[-6:]
            if usual > 0 and (recent > 0).all() and float(np.std(recent)) <= FIXED_VARIATION * float(recent.mean()):
                fixed += float(recent[-1])
                names["fixed"].append(cat)
            elif n >= 12 and np.std(y) > 0 and np.std(gross_hist) > 0 \
                    and float(np.corrcoef(y, gross_hist)[0, 1]) >= SALES_DRIVEN_CORRELATION:
                driven += gross_new * float(year.sum() / gross_hist[-12:].sum())
                names["with sales"].append(cat)
            else:
                other += float(recent.mean())
                names["other"].append(cat)
        self.facts["cost_groups"] = names
        self.add("Fixed monthly payments", "commitment", "out", fixed, ", ".join(names["fixed"]) + " at the latest amount")
        self.add("Periodic payments", "commitment", "out", periodic, ", ".join(names["periodic"]) + ", same month last year")
        self.add("Costs that move with sales", "trend", "out", driven, ", ".join(names["with sales"]) + ", as a share of sales")
        self.add("Other running costs", "trend", "out", other, ", ".join(names["other"]) + ", average of the last 6 months")

    def total(self, direction: str, section: str = "operating", kind: str | None = None) -> np.ndarray:
        return sum((x["amounts"] for x in self.layers if x["direction"] == direction and x["section"] == section
                    and (kind is None or x["kind"] == kind)), np.zeros(self.h))


# ---------------------------------------------------------------- backtest and output

def _backtest(make, tx: pd.DataFrame, months: pd.PeriodIndex) -> dict[str, Any] | None:
    """Plans made at the start of each past month with 13+ months behind it, against what then happened; the plain
    trend of total receipts and payments is scored on the same months."""
    flows = {"in": tx[tx["flow"] == OPERATING_REVENUE].groupby("month")["amount"].sum().reindex(months, fill_value=0.0),
             "out": -tx[tx["flow"] == OPEX].groupby("month")["amount"].sum().reindex(months, fill_value=0.0)}
    err: dict[tuple, list[float]] = {}
    act: dict[tuple, list[float]] = {}
    origins, runs = [], []
    for o in range(MIN_HISTORY, len(months)):
        k = min(12, len(months) - o)
        plan = make(months[o].to_timestamp(), k)
        origins.append(str(months[o]))
        for side, y in flows.items():
            actual = y.to_numpy(dtype=float)[o:o + k]
            for method, p in (("plan", plan.total(side)), ("trend", forecast_series(y.to_numpy(dtype=float)[:o], k)["forecast"])):
                if method == "plan":
                    runs.append(np.asarray(p, dtype=float) - actual)
                for i in range(k):
                    key = (method, side, "near" if i < 3 else "far")
                    err.setdefault(key, []).append(float(p[i] - actual[i]))
                    act.setdefault(key, []).append(float(actual[i]))
    if not origins:
        return None
    wape = {f"{m}_{s}_{b}": round(float(np.abs(e).sum() / np.abs(act[(m, s, b)]).sum()), 4)
            for (m, s, b), e in err.items() if np.abs(act[(m, s, b)]).sum()}
    for m in ("plan", "trend"):
        for s in flows:
            keys = [k for k in err if k[:2] == (m, s)]
            total = sum(np.abs(act[k]).sum() for k in keys)
            if total:
                wape[f"{m}_{s}_overall"] = round(float(sum(np.abs(err[k]).sum() for k in keys) / total), 4)
    rmse = {f"{s}_{b}": round(float(np.sqrt(np.mean(np.square(e)))), 2) for (m, s, b), e in err.items() if m == "plan"}
    # how far one month's error carries into the next (0 = not at all): used to simulate cash paths
    both = sum(float((r[:-1] * r[1:]).sum()) for r in runs)
    size = sum(float((r[:-1] ** 2).sum() + (r[1:] ** 2).sum()) / 2 for r in runs)
    carry = float(np.clip(both / size, 0.0, 0.95)) if size else 0.0
    return {"origins": origins, "wape": wape, "rmse": rmse, "error_carry_over": round(carry, 4)}


def build_cash_plan(docs: list[dict], subs: dict, tx: pd.DataFrame, payments: pd.DataFrame | None, pnl: dict | None,
                    cfg, months: list[str]) -> dict[str, Any] | None:
    """The plan for the forecast horizon, or None when the files do not hold enough dated commitments."""
    if payments is None or not usable(docs, subs) or len(months) < 6:
        return None
    hist = pd.PeriodIndex(months, freq="M")

    def make(cutoff: pd.Timestamp, h: int, bills: str = "due") -> _Plan:
        return _Plan(docs, subs, tx, payments, pnl, cfg, cutoff, h, bills).build()

    cutoff = (hist[-1] + 1).to_timestamp()
    base = make(cutoff, cfg.forecast_horizon)
    usual = make(cutoff, cfg.forecast_horizon, "usual") if base.payb is not None else None

    def out(p: _Plan) -> list[dict[str, Any]]:
        return [{**x, "amounts": [round(float(v), 2) for v in x["amounts"]], "total": round(float(x["amounts"].sum()), 2)}
                for x in p.layers]

    # bills are paid late in practice, so the method is scored on the suppliers' usual timing
    test = _backtest(lambda c, h: make(c, h, "usual"), tx, hist)
    return {"months": [str(m) for m in base.months], "layers": out(base),
            "layers_usual_timing": out(usual) if usual else None, "facts": base.facts, "backtest": test,
            "tax_basis": f"including {getattr(cfg, 'tax_name', 'sales tax')}, as it moves through the bank",
            "rule": "known commitments first, then the trend of new business; every ledger row belongs to one layer"}


__all__ = ["build_cash_plan", "trend", "usable"]

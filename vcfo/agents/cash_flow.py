"""Agent 2 - Cash Flow Analyst: inflows/outflows, operating cash flow, burn, cash balance, shortages."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..classification import (FINANCING, INVESTING, NON_FLOW, OPENING, OPERATING_CASH_CLASSES, OPERATING_REVENUE,
                              OPEX, OTHER_INCOME)
from ..utils import first_upper, fmt_money, fmt_months, from_json_number, fmt_pct, md_table, month_label, r2, safe_div
from .base import Agent, Check, PipelineContext


LIMIT_WARNING = 0.85        # share of the overdraft used that counts as close to the limit


class CashFlowAnalystAgent(Agent):
    key = "cash_flow"
    name = "Cash Flow Analyst"
    output_file = "analysis/cash_flow_analysis.md"
    requires = ("financial_summary",)

    def analyze(self, ctx: PipelineContext) -> dict[str, Any]:
        cfg = ctx.config
        tx = ctx.transactions
        months, full = ctx.months, ctx.full_months
        flows = tx[~tx["flow"].isin(NON_FLOW)]

        def monthly(mask) -> pd.Series:
            return flows[mask].groupby("month")["amount"].sum().reindex(months, fill_value=0.0)

        inflows = monthly(flows["amount"] > 0)
        outflows = -monthly(flows["amount"] < 0)
        operating = monthly(flows["flow"].isin(OPERATING_CASH_CLASSES))
        investing = monthly(flows["flow"] == INVESTING)
        financing = monthly(flows["flow"] == FINANCING)
        net = operating + investing + financing
        one_off = flows["one_off"].fillna(False).astype(bool) if "one_off" in flows else flows["flow"] != flows["flow"]
        # gross burn = cash spent per month. Including view: all operating spend + investing outflows (capex,
        # deposits paid). Excluding view: recurring operating spend only (no investing, no one-off items).
        inv_out = -monthly((flows["flow"] == INVESTING) & (flows["amount"] < 0))
        op_out_recurring = -monthly((flows["flow"] == OPEX) & ~one_off)
        one_off_out = -monthly((flows["flow"] == OPEX) & one_off & (flows["amount"] < 0))
        op_out = op_out_recurring + one_off_out + inv_out
        receipts = monthly(flows["flow"] == OPERATING_REVENUE)
        other_in = monthly((flows["amount"] > 0) & ~flows["flow"].isin([OPERATING_REVENUE, OPEX]))
        # core operating result: operating revenue - operating expenses, without one-off items. Other income
        # (interest, refunds, write-backs) is not operating, so it is left out of this view.
        operating_core = monthly(flows["flow"].isin([OPERATING_REVENUE, OPEX]) & ~one_off)

        opening, basis = self._opening_cash(ctx, float(net.sum()))
        closing = opening + net.cumsum()
        current_cash = float(closing.iloc[-1])
        # a sanctioned overdraft lets the balance go down to -credit_limit: that is the floor, not zero
        floor = -float(cfg.credit_limit or 0.0)
        available = current_cash - floor
        daily = opening + flows.groupby("date")["amount"].sum().sort_index().cumsum()
        low = float(daily.min()) if len(daily) else current_cash
        funding = {"credit_limit": r2(-floor), "floor": r2(floor), "available_funds": r2(available),
                   "lowest_balance": r2(low), "lowest_balance_date": str(daily.idxmin().date()) if len(daily) else None,
                   "lowest_headroom": r2(low - floor),
                   "days_overdrawn_share": r2(float((daily.resample("D").last().ffill() < 0).mean()), 4) if len(daily) else 0.0,
                   "peak_utilisation": r2(safe_div(max(-low, 0.0), -floor), 4) if floor else None,
                   "current_utilisation": r2(safe_div(max(-current_cash, 0.0), -floor), 4) if floor else None}
        last_period = months[-1]

        # -- burn and runway (full months only, last 3). Every view starts from the same inflow, operating revenue,
        #    and each adds outflows to the one before, so a wider view can never show less burn:
        #    excluding: recurring operating costs; including: + one-off costs and investing payments;
        #    after financing: + loan repayments, interest and owner drawings.
        #    Other income, refunds of investments and new funding are listed separately, never netted.
        window = full[-3:] if len(full) else months[-3:]

        def burn_view(gross: pd.Series, free: pd.Series, label: str, basis_text: str) -> dict[str, Any]:
            g = float(gross.reindex(window).mean())
            avg_free = float(free.reindex(window).mean())
            nb = max(0.0, -avg_free)
            rw = (available / nb if available > 0 else 0.0) if nb > 0 else math.inf
            zm = (str(last_period + math.ceil(rw)) if math.isfinite(rw) and rw > 0
                  else (str(last_period) if rw == 0 else None))
            return {"label": label, "basis": basis_text, "gross_burn": r2(g), "avg_free_cash_flow": r2(avg_free),
                    "net_burn": r2(nb), "runway_months": r2(rw) if math.isfinite(rw) else math.inf,
                    "cash_zero_month": zm, "status": "cash-generative" if nb == 0 else "burning"}

        burn_incl = burn_view(op_out, receipts - op_out, "including investing and one-off items",
                              "operating payments + one-off costs + investing payments - operating revenue")
        burn_excl = burn_view(op_out_recurring, receipts - op_out_recurring,
                              "excluding investing and one-off items",
                              "recurring operating payments - operating revenue")
        views = {"including_investing_and_one_offs": burn_incl, "excluding_investing_and_one_offs": burn_excl}
        # money that also leaves for loans and the owners, when it does in the window
        fin_out = -monthly((flows["flow"] == FINANCING) & (flows["amount"] < 0))
        if float(fin_out.reindex(window).sum()) > 0:
            paid = flows[(flows["flow"] == FINANCING) & (flows["amount"] < 0) & flows["month"].isin(window)]
            names = (-paid.groupby("category")["amount"].sum()).sort_values(ascending=False).index
            views["after_financing"] = burn_view(op_out + fin_out, receipts - op_out - fin_out, "after financing payments ("
                                                 + ", ".join(map(str, names)) + ")", "all payments - operating revenue")
        gross_burn, net_burn = burn_incl["gross_burn"], burn_incl["net_burn"]
        runway = from_json_number(burn_incl["runway_months"])
        zero_month = burn_incl["cash_zero_month"]
        avg_free_cf = burn_incl["avg_free_cash_flow"]

        buffer = cfg.cash_buffer_months * gross_burn
        # simple straight-line projection at the current net burn (the Forecasting agent refines this)
        projection = []
        for h in range(1, cfg.forecast_horizon + 1):
            projection.append({"month": str(last_period + h), "projected_cash": r2(current_cash - net_burn * h)})
        below_buffer = next((p["month"] for p in projection if p["projected_cash"] - floor < buffer), None)
        below_zero = next((p["month"] for p in projection if p["projected_cash"] < floor), None)

        table = []
        for m in months:
            table.append({"month": str(m), "inflows": r2(inflows[m]), "outflows": r2(outflows[m]),
                          "operating_cf": r2(operating[m]), "investing_cf": r2(investing[m]),
                          "financing_cf": r2(financing[m]), "net_cash_flow": r2(net[m]),
                          "closing_cash": r2(closing[m]), "partial": str(m) in ctx.validation.partial_months})

        hist_negative = [str(m) for m in months if closing[m] < 0]
        neg_op_months = int((operating.reindex(full) < 0).sum())
        revenue_total = ctx.results["financial_summary"]["totals"]["cash"]["revenue"]   # cash flow is cash basis

        shortages = []
        if floor:
            peak, now = funding["peak_utilisation"], funding["current_utilisation"]
            if peak >= LIMIT_WARNING or now > 0:
                shortages.append({
                    "severity": "critical" if available < 0 or peak > 1 else "high" if peak >= LIMIT_WARNING else "medium",
                    "issue": "Overdraft exceeded" if peak > 1 else
                             "Overdraft close to its limit" if peak >= LIMIT_WARNING else "Overdraft in use",
                    "detail": f"{fmt_money(max(-current_cash, 0), ctx.sym)} of the {fmt_money(-floor, ctx.sym)} overdraft "
                              f"is in use ({fmt_pct(now, 0)}), leaving {fmt_money(available, ctx.sym)}. At the lowest "
                              f"point, {funding['lowest_balance_date']}, {fmt_pct(peak, 0)} was used and only "
                              f"{fmt_money(low - floor, ctx.sym)} was left."})
        elif current_cash < 0:
            shortages.append({"severity": "critical", "issue": "Cash balance is negative",
                              "detail": f"Current cash is {fmt_money(current_cash, ctx.sym)}."})
        if hist_negative and not floor:
            shortages.append({"severity": "high", "issue": "Cash went negative in the past",
                              "detail": "Closing cash below zero in: " + ", ".join(month_label(m) for m in hist_negative)})
        if below_zero:
            shortages.append({"severity": "critical" if runway < 6 else "high",
                              "issue": "Projected cash-out within the forecast horizon",
                              "detail": f"At the current net burn of {fmt_money(net_burn, ctx.sym)}/month cash runs "
                                        f"out around {month_label(below_zero)} ({fmt_months(runway)})."})
        if below_buffer and below_buffer != below_zero:
            shortages.append({"severity": "medium", "issue": "Cash falls below the safety buffer",
                              "detail": f"Buffer = {cfg.cash_buffer_months:g} months of gross burn = "
                                        f"{fmt_money(buffer, ctx.sym)}; projected to be breached around "
                                        f"{month_label(below_buffer)}."})
        if 0 <= available < buffer:
            shortages.append({"severity": "high", "issue": "Cash already below the safety buffer",
                              "detail": f"{fmt_money(available, ctx.sym)}{' of unused overdraft' if floor else ''} vs buffer {fmt_money(buffer, ctx.sym)}."})
        vol = self._volatility(operating.reindex(full), -monthly(flows["flow"] == OPEX), full, cfg)
        cv = vol["cv"]
        if vol["volatile"] and len(full) >= 4:
            shortages.append({"severity": "medium", "issue": "Volatile operating cash flow",
                              "detail": vol["explanation"] + " Month-to-month swings make timing shortfalls likely "
                                        "even if the average looks fine."})

        statement = self._statement(flows)
        data = {
            "opening_cash": r2(opening), "opening_cash_basis": basis,
            "current_cash": r2(current_cash), "as_of_month": str(last_period), "funding": funding,
            "totals": {"inflows": r2(float(inflows.sum())), "outflows": r2(float(outflows.sum())),
                       "operating_cf": r2(float(operating.sum())), "investing_cf": r2(float(investing.sum())),
                       "financing_cf": r2(float(financing.sum())), "net_cash_flow": r2(float(net.sum()))},
            "cash_flow_statement": statement,
            # top-level burn / runway = the conservative view (including investing and one-off items);
            # "views" holds both, as the reports show both
            "burn": {"window_months": [str(m) for m in window],
                     "gross_burn": r2(gross_burn), "net_burn": r2(net_burn),
                     "avg_free_cash_flow": r2(avg_free_cf),
                     "runway_months": r2(runway) if math.isfinite(runway) else math.inf,
                     "cash_zero_month": zero_month,
                     "cash_buffer_target": r2(buffer),
                     "status": "cash-generative" if net_burn == 0 else "burning",
                     "views": views,
                     "other_inflows_avg_not_counted": r2(float(other_in.reindex(window).mean())),
                     "one_off_items_in_window": r2(float(-flows[one_off & flows["month"].isin(window)]
                                                         ["amount"].sum())),
                     "core_operating_result_avg": r2(float(operating_core.reindex(window).mean())),
                     "investing_outflows_in_window": r2(float(inv_out.reindex(window).sum())),
                     "one_off_costs_in_window": r2(float(-flows[one_off & (flows["flow"] == OPEX)
                                                               & flows["month"].isin(window)]["amount"].sum()))},
            "metrics": {"operating_cf_margin": r2(safe_div(float(operating.sum()), revenue_total), 4),
                        "negative_operating_months": neg_op_months, "full_months": len(full),
                        "operating_cf_volatility_cv": r2(cv, 3),
                        "operating_cf_volatility": vol,
                        "best_month": {"month": str(net.idxmax()), "net": r2(float(net.max()))},
                        "worst_month": {"month": str(net.idxmin()), "net": r2(float(net.min()))}},
            "monthly": table,
            "simple_projection": projection,
            "projection_breaches": {"below_buffer": below_buffer, "below_zero": below_zero},
            "shortage_flags": shortages,
        }
        return data

    @staticmethod
    def by_width(views: dict) -> list[dict]:
        """Burn views from the narrowest to the widest."""
        return [views[k] for k in ("excluding_investing_and_one_offs", "including_investing_and_one_offs",
                                   "after_financing") if k in views]

    @staticmethod
    def _statement(flows: pd.DataFrame) -> dict[str, Any]:
        """Cash flow statement for the period: operating, investing and financing sections with their lines."""
        def lines(mask) -> list[dict[str, Any]]:
            g = flows[mask].groupby(["std_category", flows.loc[mask, "amount"] > 0])["amount"].sum()
            out = [{"line": f"{cat} ({'received' if is_in else 'paid'})", "amount": r2(float(v))}
                   for (cat, is_in), v in g.items()]
            return sorted(out, key=lambda x: -abs(x["amount"]))

        def section(classes: set[str]) -> dict[str, Any]:
            mask = flows["flow"].isin(classes)
            amt = flows.loc[mask, "amount"]
            return {"lines": lines(mask), "inflows": r2(float(amt[amt > 0].sum())),
                    "outflows": r2(float(-amt[amt < 0].sum())), "net": r2(float(amt.sum())),
                    "entries": int(mask.sum())}

        op = section(OPERATING_CASH_CLASSES)
        op["receipts_from_customers"] = r2(float(flows.loc[flows["flow"] == OPERATING_REVENUE, "amount"].sum()))
        op["other_income"] = r2(float(flows.loc[flows["flow"] == OTHER_INCOME, "amount"].sum()))
        op["operating_payments"] = r2(float(flows.loc[flows["flow"] == OPEX, "amount"].sum()))
        return {"operating": op, "investing": section({INVESTING}), "financing": section({FINANCING})}

    def _opening_cash(self, ctx: PipelineContext, total_net_flow: float) -> tuple[float, str]:
        tx = ctx.transactions
        if ctx.config.opening_cash is not None:
            return float(ctx.config.opening_cash), (ctx.config.opening_cash_source
                                                    or "company_profile.json / --opening-cash (provided)")
        bal = tx.dropna(subset=["balance"])
        if not bal.empty:
            last = bal.sort_values(["date", "source_row"]).groupby("source").tail(1)
            current = float(last["balance"].sum())
            return current - total_net_flow, (f"derived from the running balance column ({len(last)} account(s)): "
                                               "opening = latest balance - net flows")
        op = tx[tx["flow"] == OPENING]
        if not op.empty:
            return float(op["amount"].sum()), "opening balance line in the data"
        ctx.validation.add("warning", "opening_cash_unknown",
                           "No opening cash balance was provided, so cash balances assume the account started at 0 "
                           "on the first day of data. Set opening_cash in input/company_profile.json for an exact "
                           "balance and runway.")
        return 0.0, "ASSUMED 0 - no balance information supplied"

    @staticmethod
    def _render_statement(st: dict, t: dict, s: str, tax: str = "") -> list[str]:
        rows = []
        for key, title in (("operating", "Operating activities"), ("investing", "Investing activities"),
                           ("financing", "Financing activities")):
            sec = st[key]
            rows.append((f"**{title}**", ""))
            rows += [(f"  {ln['line']}", fmt_money(ln["amount"], s)) for ln in sec["lines"]] or [("  (none)", "")]
            rows.append((f"**Net cash from {title.lower()}**", f"**{fmt_money(sec['net'], s)}**"))
        rows.append(("**Net change in cash**", f"**{fmt_money(t['net_cash_flow'], s)}**"))
        return [md_table(["Line", f"Amount{tax}"], rows), "",
                f"Operating{tax}: receipts from customers {fmt_money(st['operating']['receipts_from_customers'], s)}, "
                f"other income {fmt_money(st['operating']['other_income'], s)}, operating payments "
                f"{fmt_money(st['operating']['operating_payments'], s)}. Total inflows {fmt_money(t['inflows'], s)}, "
                f"outflows {fmt_money(-t['outflows'], s)}.", ""]

    @staticmethod
    def _volatility(op_cf: pd.Series, op_spend: pd.Series, full, cfg) -> dict[str, Any]:
        """Month-to-month volatility of operating cash flow.

        The coefficient of variation (std / |mean|) is only meaningful when the mean is clearly away from zero;
        when |mean| < volatility_min_mean_to_std x std (e.g. a business near break-even) it explodes, so the
        standard deviation is expressed as a share of average monthly operating expenses instead."""
        x = op_cf.dropna()
        if len(x) < 2:
            return {"method": None, "cv": None, "std_share_of_opex": None, "volatile": False,
                    "mean": None, "std": None, "explanation": "Fewer than 2 full months."}
        mean, std = float(x.mean()), float(x.std(ddof=1))
        avg_opex = float(op_spend.reindex(full).mean())
        share = std / avg_opex if avg_opex > 0 else None
        if std == 0 or abs(mean) >= cfg.volatility_min_mean_to_std * std:
            cv = std / abs(mean) if mean else 0.0
            return {"method": "coefficient_of_variation", "cv": round(cv, 3), "std_share_of_opex": r2(share, 4),
                    "volatile": cv > 0.5, "mean": r2(mean), "std": r2(std),
                    "explanation": f"Coefficient of variation {cv:.2f} (std / |mean| of monthly operating cash "
                                   "flow; volatile above 0.50)."}
        limit = cfg.volatility_std_share_of_opex
        return {"method": "std_share_of_opex", "cv": None, "std_share_of_opex": r2(share, 4),
                "volatile": bool(share is not None and share > limit), "mean": r2(mean), "std": r2(std),
                "explanation": f"Mean monthly operating cash flow is close to zero relative to its standard "
                               f"deviation, so the coefficient of variation is not used. Standard deviation = "
                               f"{fmt_pct(share)} of average monthly operating expenses (volatile above "
                               f"{fmt_pct(limit, 0)})."}

    @staticmethod
    def _views_consistent(views: dict) -> tuple[bool, str]:
        order = [views[k] for k in ("excluding_investing_and_one_offs", "including_investing_and_one_offs",
                                    "after_financing") if k in views]
        ok = all(b["gross_burn"] >= a["gross_burn"] - 0.01 and b["net_burn"] >= a["net_burn"] - 0.01
                 and from_json_number(b["runway_months"]) <= from_json_number(a["runway_months"]) + 0.01
                 for a, b in zip(order, order[1:]))
        return ok, "net burn " + " <= ".join(str(v["net_burn"]) for v in order)

    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        t = d["totals"]
        fs = ctx.results["financial_summary"]["totals"]
        return [
            self.check_finite("cash totals are numeric", t),
            self.check_close("inflows - outflows = net cash flow", t["inflows"] - t["outflows"], t["net_cash_flow"],
                             tol=1.0),
            self.check_close("operating + investing + financing = net", t["operating_cf"] + t["investing_cf"]
                             + t["financing_cf"], t["net_cash_flow"], tol=1.0),
            self.check_close("closing cash = opening + net flow", d["opening_cash"] + t["net_cash_flow"],
                             d["current_cash"], tol=1.0),
            self.check_close("operating CF = Agent 1 operating profit + other income (cash basis)",
                             t["operating_cf"], fs["cash"]["operating_profit"] + fs["other_income"], tol=1.0),
            self.check_true("gross burn excl. investing and one-offs <= gross burn incl. them (strictly less when "
                            "investing outflows or one-off costs fall in the window)",
                            (gi := d["burn"]["views"]["including_investing_and_one_offs"]["gross_burn"])
                            >= (ge := d["burn"]["views"]["excluding_investing_and_one_offs"]["gross_burn"])
                            and (gi > ge or (d["burn"]["investing_outflows_in_window"] == 0
                                             and d["burn"]["one_off_costs_in_window"] == 0)),
                            f"including {gi}/month, excluding {ge}/month; investing outflows in window "
                            f"{d['burn']['investing_outflows_in_window']}, one-off costs "
                            f"{d['burn']['one_off_costs_in_window']}"),
            self.check_close("statement sections = operating / investing / financing totals",
                             d["cash_flow_statement"]["operating"]["net"] + d["cash_flow_statement"]["investing"]["net"]
                             + d["cash_flow_statement"]["financing"]["net"], t["net_cash_flow"], tol=1.0),
            self.check_true("investing is not zero when investing entries exist",
                            (n_inv := d["cash_flow_statement"]["investing"]["entries"]) == 0
                            or (d["cash_flow_statement"]["investing"]["inflows"]
                                + d["cash_flow_statement"]["investing"]["outflows"]) > 0,
                            f"{n_inv} investing entries (capex, deposits); gross "
                            f"{d['cash_flow_statement']['investing']['outflows']} out, "
                            f"{d['cash_flow_statement']['investing']['inflows']} in"),
            *([self.check_close(f"closing cash matches {ref['file']} {ref['column']} ({ref['period']})",
                                d["current_cash"], ref["value"], tol=1.0)]
              if (ref := ctx.config.closing_cash_reference) else []),
            self.check_true("burn excl. one-offs is not zero while the core operating result is a loss",
                            (core := d["burn"]["core_operating_result_avg"]) >= 0
                            or d["burn"]["views"]["excluding_investing_and_one_offs"]["net_burn"] > 0,
                            f"core operating result {core}/month; burn excl. one-offs "
                            f"{d['burn']['views']['excluding_investing_and_one_offs']['net_burn']}/month"),
            self.check_true("burn never falls, and runway never rises, when a view includes more outflows",
                            *self._views_consistent(d["burn"]["views"])),
            self.check_true("burn figures are non-negative",
                            all(v["gross_burn"] >= 0 and v["net_burn"] >= 0 for v in d["burn"]["views"].values()),
                            "; ".join(f"{k}: gross {v['gross_burn']}, net {v['net_burn']}"
                                      for k, v in d["burn"]["views"].items())),
        ]

    def render(self, d: dict, ctx: PipelineContext) -> str:
        s = ctx.sym
        b, t, m = d["burn"], d["totals"], d["metrics"]
        runway = b["runway_months"]
        L = [f"# Cash Flow Analysis - {ctx.config.company_name}", "",
             f"*Agent 2: {self.name} | Cash position as of end of {month_label(d['as_of_month'])} | "
             "All figures computed in Python.*", "",
             *([f"*Amounts are what moved through the bank, including {ctx.tax_name}"
                + ("; profit in the financial summary excludes it" if "excl" in ctx.rep else "") + ".*", ""] if ctx.incl else []),
             "## Cash position", "",
             md_table(["Metric", "Value", "How it is calculated"], [
                 ("Opening cash", fmt_money(d["opening_cash"], s), d["opening_cash_basis"]),
                 ("Current cash balance", fmt_money(d["current_cash"], s), "Opening cash + all net cash flows"),
                 *([("Overdraft limit", fmt_money(d["funding"]["credit_limit"], s), "company_profile.json"),
                    ("Available funds", fmt_money(d["funding"]["available_funds"], s), "Cash balance + overdraft limit"),
                    ("Lowest balance in the period", fmt_money(d["funding"]["lowest_balance"], s),
                     f"End of day, {d['funding']['lowest_balance_date']}; "
                     f"{fmt_pct(d['funding']['peak_utilisation'], 0)} of the overdraft used"),
                    ("Days overdrawn", fmt_pct(d["funding"]["days_overdrawn_share"], 0), "Share of days below zero")]
                   if d["funding"]["credit_limit"] else []),
                 ("Safety buffer target", fmt_money(b["cash_buffer_target"], s),
                  f"{ctx.config.cash_buffer_months:g} months x gross burn (including investing and one-off items)"),
             ], "lrl"), "",
             "## Burn rate and runway", "",
             f"Average of the last 3 full months ({', '.join(month_label(x) for x in b['window_months'])}). "
             f"One-off items in this window: {fmt_money(b['one_off_items_in_window'], s)}.", "",
             md_table(["View", f"Gross burn / month{ctx.incl}", f"Net burn / month{ctx.incl}", "Runway", "Cash-zero month", "Net burn ="],
                      [(first_upper(v["label"]), fmt_money(v["gross_burn"], s), fmt_money(v["net_burn"], s),
                        fmt_months(v["runway_months"]),
                        month_label(v["cash_zero_month"]) if v["cash_zero_month"] else "n/a", v["basis"])
                       for v in self.by_width(b["views"])], "lrrrll"), "",
             f"Not counted in any view: {fmt_money(b['other_inflows_avg_not_counted'], s)} a month of other income, "
             "investment refunds and new funding.", "",
             "## Cash flow statement (whole period)", "",
             *self._render_statement(d["cash_flow_statement"], t, s, ctx.incl),
             f"- Operating cash-flow margin: **{fmt_pct(m['operating_cf_margin'])}** (operating cash flow / revenue).",
             f"- Months with negative operating cash flow: **{m['negative_operating_months']} of {m['full_months']}** "
             "full months.",
             f"- Volatility: {m['operating_cf_volatility']['explanation']} "
             f"{'**Volatile.**' if m['operating_cf_volatility']['volatile'] else 'Not volatile.'}",
             f"- Best month: {month_label(m['best_month']['month'])} ({fmt_money(m['best_month']['net'], s)}); "
             f"worst month: {month_label(m['worst_month']['month'])} ({fmt_money(m['worst_month']['net'], s)}).",
             "", "## Monthly cash flow", "",
             md_table(["Month", f"Inflows{ctx.incl}", f"Outflows{ctx.incl}", "Operating CF", "Investing CF", "Financing CF", "Net",
                       "Closing cash"],
                      [(month_label(r["month"]) + (" (partial)" if r["partial"] else ""), fmt_money(r["inflows"], s),
                        fmt_money(-r["outflows"], s), fmt_money(r["operating_cf"], s), fmt_money(r["investing_cf"], s),
                        fmt_money(r["financing_cf"], s), fmt_money(r["net_cash_flow"], s),
                        fmt_money(r["closing_cash"], s)) for r in d["monthly"]]), "",
             "## Potential cash shortages", ""]
        if d["shortage_flags"]:
            for f in d["shortage_flags"]:
                L.append(f"- **[{f['severity'].upper()}] {f['issue']}** - {f['detail']}")
        else:
            L.append("- No cash shortage indicators: cash is positive, above the safety buffer and not projected "
                     "to run out within the horizon at the current burn rate.")
        L += ["", "## Straight-line projection at current net burn", "",
              "This assumes no revenue growth and no new financing - a deliberately simple stress view. The "
              "Forecasting agent produces a trend-based forecast with uncertainty ranges.", "",
              md_table(["Month", "Projected cash"], [(month_label(p["month"]), fmt_money(p["projected_cash"], s))
                                                     for p in d["simple_projection"]]), "",
              "## Method notes", "",
              "- Operating = operating revenue + other income + operating expenses; investing = equipment, fit-out, "
              "security deposits paid or refunded and other capex; financing = equity, debt, interest on debt and "
              "the costs of raising capital. Internal transfers and opening-balance lines are not cash flows.",
              "- One-off items: operating expense / other income whose category and sub-category occur in at "
              f"most {ctx.config.one_off_max_months} month(s) of the period, plus any listed in one_off_categories "
              "(company_profile.json). Costs that recur, even yearly (bonus, audit, insurance), stay in the run-rate.",
              "- All burn views start from operating revenue and only add outflows, so a wider view never shows less "
              "burn. Other income, investment refunds and new funding are never netted into burn.",
              "- Gross burn including investing and one-off items = all operating payments + investing payments "
              "(capex, deposits paid). Gross burn excluding them = recurring operating payments only.",
              "- Burn rates use the last 3 *full* months so a partial month cannot understate spend.", ""]
        return "\n".join(L)

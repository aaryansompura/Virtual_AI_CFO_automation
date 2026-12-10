# Virtual CFO: multi-agent financial analysis

Drop financial files into `input/` and five agents produce a CFO-grade analysis. **Python does all the
arithmetic** (pandas/numpy). Agents never write a number themselves, and each agent's output must pass
reconciliation checks before the next agent can use it.

```
input/*.csv|xlsx ─▶ Load & detect layout ─▶ Validate & classify ─▶ clean_transactions.csv
                                                                        │
   ┌──────────────────────────────────────────────────────────────────┘
   ▼
 Agent 1 Financial Data Analyst ──▶ output/insights/financial_summary.md
   │ (checked hand-off: output/data/financial_summary.json)
 Agent 2 Cash Flow Analyst      ──▶ output/analysis/cash_flow_analysis.md
   │
 Agent 3 Financial Forecasting  ──▶ output/forecasts/financial_forecast.json
   │
 Agent 4 Financial Strategy     ──▶ output/strategy/financial_strategy.md
   │
 Agent 5 CFO Reporting          ──▶ output/reports/cfo_report.md
```

Also written: `output/validation/data_validation_report.md`, `output/logs/pipeline.log`, and every agent's
JSON hand-off in `output/data/`.

## Quick start

```bash
pip install -r requirements.txt
python run_cfo.py                          # analyse ./input, write ./output
```

Options: `--stage {validate,analyst,cashflow,forecast,strategy,report}` re-runs one agent from the saved
hand-offs; `--opening-cash`, `--horizon`, `--company`, `--currency-symbol`, `-v`.

`input/company_profile.json` is **required on every run**: the currency, the analysis period and the opening
cash balance come from it (see `input/README.md`). The run stops with exit code 4 if it is missing or lacks one
of those settings.

### With Claude Code

The project ships five subagents in `.claude/agents/` and a `/virtual-cfo` command. Each subagent runs its
Python stage, reads the result, and passes a short hand-off note to the next one. Subagents interpret and
explain but are told never to compute figures.

## What each agent does

| Agent | Method |
| --- | --- |
| **1 Data Analyst** | Revenue, expenses, P&L and margin on the reporting basis (accrual when invoices exist, see `reporting_basis`) with the cash view beside it; receivables from invoice files: ageing (not due, 0-30, 31-60, 61-90, 90+ days), top overdue customers, days to collect, customers who stopped paying, and accrual vs cash revenue reconciled through the change in receivables; expense categories with share of revenue and last-3 vs prior-3-month change; OLS trend, R², compound monthly growth; customer concentration, with sales channels (payers pooling many orders) reported separately. Unusual transactions with a severity: modified z-score (median/MAD) against the payee's own history, or against the category for rare payees; one-off payments above 15% of a month's spend; duplicates net of later refunds; large unclassified items. |
| **2 Cash Flow** | Monthly inflows and outflows split into operating, investing and financing; opening cash from the profile, a running-balance column or an opening-balance row (otherwise an explicit 0 assumption); a cash flow statement with separate operating, investing and financing sections; gross and net burn over the last 3 full months and runway, each reported including and excluding investing and one-off items; cash-zero month; safety-buffer breaches; volatility (coefficient of variation, or the standard deviation as a share of average operating expenses when the mean is near zero). Gross burn including investing and one-offs adds investing payments; excluding them it is recurring operating spend only. |
| **3 Forecasting** | Per series it compares moving average, linear trend, damped Holt and seasonal Holt (24+ months) by holdout WAPE and refits the winner. 80% intervals widen with √h. Base, downside and upside scenarios; 5,000-path Monte Carlo for the probability of running out of cash; break-even month; confidence rating. |
| **4 Strategy** | Spend above reference share-of-revenue ceilings (configurable), categories growing faster than revenue, SaaS/cloud vendor audit, duplicate recovery. Overlapping savings are counted once per category. Consolidated risk register (including overdue receivables), health status (cash basis) and prioritised recommendations, each with the numbers that triggered it and the assumption behind any estimate. Recommendations whose impact rests on assumed benchmarks or saving rates are capped at MEDIUM and labelled "benchmark-based". |
| **5 CFO Report** | Executive summary, performance, cash position, forecasts, risks, recommendations, plus appendices with validation results, every integrity check and the methodology. |

## Validation and error handling

- Layout detection: ledgers, debit/credit bank exports with preamble lines, amount+type, wide monthly
  statements and transposed P&L exports (total rows like "Net Income" are skipped to avoid double counting).
- Parsing: `$1,234`, `(500)`, `250 DR`, `12.5-`; ISO, US, day-first and Excel-serial dates. DD/MM is detected
  automatically, and a warning is raised when the format is ambiguous (`date_format` setting).
- Rows with bad or future dates or non-numeric amounts are removed and reported with file and row numbers.
  Cross-file duplicates are removed and within-file duplicates flagged. Partial months are excluded from
  run-rates. Missing months are reported. Every row's classification method is recorded.
- The data-quality score comes from evidence (`vcfo/reconciliation.py`): every money figure in a summary file is
  rebuilt from the ledger and invoices cell by cell; the score falls with figures not reproduced, money with no
  category rule and component differences (a total that agrees while its breakdown does not), and the
  validation report lists every figure that could not be reproduced.
- 31 integrity checks reconcile totals across agents. For example: monthly sums equal totals, closing cash
  equals opening cash plus flows, operating cash flow equals cash operating profit plus other income, accrual
  revenue minus the increase in receivables equals cash revenue, gross burn excluding investing and one-offs is
  not above gross burn including them, investing is non-zero when capex or deposit entries exist, forecast profit equals revenue
  minus expenses, and the cash path is consistent. A failed check stops the pipeline (exit code 3). Input
  problems exit with code 2.

## Limitations

Accrual figures cover invoices (and bills when a payables file exists) only; deferred revenue and depreciation
are not modelled, and cash flow, burn, runway and forecasts are cash basis. Classification reads only structured
fields (type, category, sub-category, account code) and never descriptions; rows with no category fall back to
"Other Income" / "Other Expenses", so a Category column or a `chart_of_accounts` mapping improves accuracy. Benchmarks and savings percentages are heuristics you can change. The
output is decision support, not audited accounts or financial advice.

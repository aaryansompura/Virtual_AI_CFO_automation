# Virtual CFO project notes

- Entry point: `python run_cfo.py` (all agents) or `--stage <name>` for one agent. Package: `vcfo/`.
- Agents live in `vcfo/agents/` and subclass `Agent` (`analyze` -> `verify` -> `render`/`write`). `verify`
  returns `Check`s; a failed critical check raises `HandoffValidationError` and stops the pipeline.
- Hand-offs between agents are the JSON files in `output/data/<agent key>.json`.
- Rule: **all financial arithmetic stays in Python.** Claude subagents (`.claude/agents/`) run stages and
  explain the results; they must never compute or edit figures.
- `input/company_profile.json` is required on every run (`Config.load` raises `SettingsError`); currency,
  analysis period (`data_period`) and opening cash come from it.
- Before loading, `vcfo/data_roles.py` gives each input file a role (`output/data/file_roles.json`); the loader
  only reads files that don't repeat money already counted (summaries of a ledger, invoices settled in it).
- Classes (`vcfo/classification.py`): operating_revenue, other_income, operating_expense, investing, financing,
  transfer - exactly one per entry. Profit, margin and growth = operating_revenue - operating_expense only;
  other_income is a separate line below operating profit. Classification reads structured fields only (never
  descriptions or vendor names): sub-category then category label vs configured `classification_rules`, then
  the built-in generic rules (first match allowed for the direction wins), then `chart_of_accounts`, then
  direction alone. One exception to "never descriptions": an unlabelled row takes the label the company's own rows with
  the same narration pattern and direction carry (`apply_pattern_labels`; `label_pattern_min_share` / `_min_count`), and
  every one is listed. No keyword or vendor lists. Direction (in/out) comes from the type or debit/credit column or the sign; never changed.
- Burn views (`flag_one_offs`) all start from operating revenue and only ever add outflows: recurring operating, then
  one-offs and investing, then financing payments. Other income never lowers burn; a critical check enforces the order.
- Cash forecast (`vcfo/cash_commitments.py`): dated commitments first, then the trend; every ledger row belongs to one
  layer; all amounts include sales tax, the P&L excludes it, and ratios must not mix the two. The base path pays bills
  when due; a second path uses the supplier delay of the last 6 months. Plans for past dates use only what was known then.
- Revenue drops are tested for every stream and channel (z-score, or `stream_drop_share` below the previous 3 months when
  the rest of the business was not), separately from customer churn.
- Invoice / bill files (`vcfo/documents.py`) are not added to the money table; they give accrual figures and the
  receivables analysis. Profit, margin and growth use `reporting_basis` (accrual by default when documents
  exist); cash flow, burn, runway, health and break-even always use cash. Payment status comes from the ledger
  rows linked by reference.
- Every other input file is used through `vcfo/subledgers.py` (orders, settlements, employees, loan, stock: detected by
  columns, never by file name) and ledger rows are linked to documents there. Unlabelled rows take a label only through
  such a link; or the narration-pattern rule above; below its thresholds a label is only suggested. `vcfo/accrual.py` builds the P&L
  excluding sales tax (`documents["pnl"]`), which replaces the simple accrual figures when present;
  `vcfo/crosscheck.py` turns disagreements between files into findings, which become risks and recommendations.
- `credit_limit` sets the cash floor: shortage, runway and cash-out probability mean going below -credit_limit. The
  cash forecast also takes off scheduled loan instalments and financing payments made in each of the last 3 months.
- Data-quality score = evidence (`vcfo/reconciliation.py`): summary figures reproduced cell by cell, unclassified
  money, component differences.
- Recommendations whose impact rests on assumed benchmarks or saving rates are capped at MEDIUM and labelled.
  Sales channels (payers pooling many orders) are not customers in the concentration test.
- Ranking: the first recommendation is the measured answer to the most severe risk; the rest go by priority, then impact x
  confidence. Receivable, stock and payable days (`vcfo/working_capital.py`) are judged against the same month last year.
- Days off come from `cfg.calendar()` (`vcfo/workdays.py`); never test `dayofweek` directly. Seasonal comparisons use
  `analytics.same_period_last_year`. Bounced receipts and late statutory payments: `vcfo/payment_checks.py`.
- Sales tax: use `ctx.tax_name`, and label amounts with `ctx.incl` (ledger, invoices, bills) or `ctx.rep` (reporting basis);
  never write "GST", "VAT" or "sales tax" in report text. Report sentences must come from this run's data.
- After any change run `python -m unittest discover -s tests` and `python tests/score_datasets.py`; a change is accepted only
  if no dataset's score drops (`--accept` stores new scores). Private datasets: `tests/local_datasets/` (git-ignored).
- Reporting period, currency and number format come only from the profile. Money goes through
  `utils.fmt_money` / `fmt_money_short` (lakh/crore grouping for INR); don't format amounts with `:,`.

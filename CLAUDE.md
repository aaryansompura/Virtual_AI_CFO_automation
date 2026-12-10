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
  direction alone. Direction (in/out) comes from the type or debit/credit column or the sign; never changed.
- Burn / runway are reported including and excluding investing and one-off items (`flag_one_offs`). Gross burn
  including them adds investing payments; excluding them it is recurring operating spend only.
- Invoice / bill files (`vcfo/documents.py`) are not added to the money table; they give accrual figures and the
  receivables analysis. Profit, margin and growth use `reporting_basis` (accrual by default when documents
  exist); cash flow, burn, runway, health and break-even always use cash. Payment status comes from the ledger
  rows linked by reference.
- Data-quality score = evidence (`vcfo/reconciliation.py`): summary figures reproduced cell by cell, unclassified
  money, component differences.
- Recommendations whose impact rests on assumed benchmarks or saving rates are capped at MEDIUM and labelled.
  Sales channels (payers pooling many orders) are not customers in the concentration test.
- Reporting period, currency and number format come only from the profile. Money goes through
  `utils.fmt_money` / `fmt_money_short` (lakh/crore grouping for INR); don't format amounts with `:,`.

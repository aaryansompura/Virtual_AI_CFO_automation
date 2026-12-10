---
description: Run the Virtual CFO multi-agent analysis on the files in /input
argument-hint: "[optional settings, e.g. opening cash 250000, horizon 18, company Acme]"
---
Run the Virtual CFO workflow on the financial files in `input/`. Settings from the user: `$ARGUMENTS`.

1. Check `input/` contains at least one .csv/.tsv/.xlsx/.xls file. If not, tell the user what to upload and stop.
   If the user gave settings (company name, opening cash, horizon, currency symbol, date format), merge them
   into `input/company_profile.json` (keys: `company_name`, `opening_cash`, `forecast_horizon`,
   `currency_symbol`, `date_format`) so every stage picks them up. Keep any keys already in the file.
2. Run these subagents **in order**, each one only after the previous finished successfully, and pass each
   agent's hand-off note to the next one in its prompt:
   1. `financial-data-analyst`
   2. `cash-flow-analyst`
   3. `financial-forecaster`
   4. `financial-strategist`
   5. `cfo-reporter`
3. If any agent reports a failed integrity check or an input error, stop and show it to the user.
4. Finish with the cfo-reporter's summary and links to:
   `output/insights/financial_summary.md`, `output/analysis/cash_flow_analysis.md`,
   `output/forecasts/financial_forecast.json`, `output/strategy/financial_strategy.md`,
   `output/reports/cfo_report.md`, `output/validation/data_validation_report.md`.

All arithmetic is done by the Python pipeline. Agents interpret and explain; they never compute figures.
For a fast non-interactive run, `python run_cfo.py` executes all five agents in one go.

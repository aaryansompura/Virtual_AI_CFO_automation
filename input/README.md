# Drop your financial files here

Supported: `.csv`, `.tsv`, `.txt`, `.xlsx`, `.xlsm`, `.xls` (every sheet is read). Several files are merged;
identical rows appearing in two files are removed as double imports.

Recognised layouts (detected automatically):

| Layout | Example columns |
| --- | --- |
| Transaction ledger | `Date, Description, Category, Amount` (negative = money out) |
| Bank statement | `Date, Narration, Withdrawals, Deposits, Balance` (preamble lines are fine) |
| Typed ledger | `Date, Description, Type (Income/Expense), Amount` |
| Monthly statement (wide) | `Month, Revenue, Payroll, Rent, ...` |
| P&L export (transposed) | line items as rows, months (`Jan 2025`, `Feb 2025`...) as columns |

Optional `company_profile.json` in this folder:

```json
{
  "company_name": "Acme Inc",
  "currency_symbol": "$",
  "opening_cash": 250000,
  "forecast_horizon": 12,
  "cash_buffer_months": 3,
  "date_format": "auto",
  "benchmarks": { "Marketing & Advertising": 0.20 }
}
```

`opening_cash` is the bank balance on the first day of the data. Without it (or a running-balance column or an
"Opening balance" row) cash is assumed to start at 0 and the report says so.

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

## Required: `company_profile.json`

Every run reads `company_profile.json` from this folder and stops if it is missing. Three settings are required:

| Setting | Key | Effect |
| --- | --- | --- |
| Currency | `"currency": "INR"` (ISO code) | Report symbol (₹, $, €, £...; unknown codes are shown as the code). `"currency_symbol"` overrides it. |
| Analysis period | `"data_period": {"start": "2024-12-01", "end": "2026-11-30"}` | Rows outside it are left out; every month inside it is reported, including months with no data. |
| Opening cash | `"opening_cash": 6000000`, or `"starting_capital": {"cash_balance_on_2024-12-01": 6000000}` | Cash on the period start date. A dated balance must be dated on the period start. `--opening-cash` overrides it. |

```json
{
  "company_name": "Acme Inc",
  "currency": "USD",
  "data_period": {"start": "2025-01-01", "end": "2025-12-31"},
  "opening_cash": 250000,
  "forecast_horizon": 12,
  "cash_buffer_months": 3,
  "date_format": "auto",
  "benchmarks": { "Marketing & Advertising": 0.20 }
}
```

Optional settings:

| Key | Effect |
| --- | --- |
| `"number_format": "indian"` or `"western"` | Digit grouping. Defaults from the currency: INR (and NPR, PKR, BDT) use lakh/crore (₹8,80,96,554, short ₹8.81 Cr / ₹17.4 L); others use 88,096,554 / 88.10M. |
| `"classification_rules": [{"match": "legal fees", "class": "financing", "category": "Fundraising costs", "applies_to": "sub_category", "date_from": "2026-03-01", "date_to": "2026-03-31"}]` | Keyword rules on the sub-category / category label, checked before the built-in rules. `applies_to`: `sub_category`, `category` or `any` (default). The optional `date_from` / `date_to` limit a rule to entries dated in that range, e.g. legal fees for a funding round. |
| `"chart_of_accounts": {"6100": "Cloud & Hosting", "Grants": {"category": "Govt grant", "class": "other_income"}}` | Maps an account code, sub-category or category name to a standard category or a class. Used when no rule matches. |
| `"one_off_max_months": 1` | A category / sub-category occurring in at most this many months of the period is one-off (e.g. a single refund or settlement). Anything that recurs, even yearly (festival bonus, audit, insurance), stays in the run-rate. |
| `"one_off_categories"`, `"recurring_categories"` | Labels (category or sub-category) that are always / never one-off. |
| `"reporting_basis": "accrual"` or `"cash"` | Basis for profit, margin and growth. Default: accrual when invoice / bill files exist, otherwise cash. Without a bills file expenses stay cash basis and the report says "accrual revenue, cash-basis expenses (no payables data)". Cash flow, burn, runway, health status and the break-even plan are always cash basis. |
| `"receivables_overdue_risk_share": 0.25` | Overdue invoices above this share of monthly operating revenue raise a receivables risk (HIGH above twice it). |
| `"stopped_paying_days": 60` | A customer with overdue invoices and no payment for this many days counts as having stopped paying. |
| `"revenue_channels": ["Marketplace payouts"]` | Payers or payment methods that are sales channels, not customers. Payers pooling 5+ distinct order references a month are detected as channels automatically. |
| `"planned_subcategories": ["event", "conference", "sponsorship", "annual", "licence", "license", "renewal", "insurance", "audit"]` | Sub-category (or category) label keywords for planned spend. These items, and anything paid in only about two months a year, are compared with the same sub-category (or payee) in earlier periods instead of with everyday payments, and are not flagged as unusual unless they exceed that history. |
| `"planned_growth_tolerance": 0.5` | How far above the largest earlier payment a planned / periodic item may be before it is flagged (0.5 = 50%). |
| `"anomaly_z_threshold": 3.5` | Robust z-score cut-off for an unusually large payment against the same payee's own payments. Severity of an unusual transaction = the number of independent warning signs (size outlier, new payee, round amount, weekend, vague description): two or more = HIGH. |
| `"revenue_drop_z_threshold": 3.0` | Robust z-score of a revenue stream's month-on-month change that marks an unusual drop; each drop is traced to the customers who churned and the channels that fell. |
| `"extreme_z_threshold": 10` | A size outlier with a robust z-score above this is HIGH on its own (one signal is enough). For a payee always paid the same amount (no spread, so no finite z-score), the payment must be at least double that amount. |
| `"round_amount_min": 50000` | A round amount is a multiple of this amount (company currency); the same rule applies to every payee. |
| `"round_normal_categories": ["rent", "event", "insurance", "salar"]` | Words matched at the start of a word in the category or sub-category label; round amounts there are normal and are not a warning sign. |
| `"customer_loss_share": 0.05` | Revenue lost from each customer is reported every month, even when total revenue rises; a single customer's loss above this share of the previous month's recurring revenue is flagged. |
| `"late_payer_median_days": 30`, `"late_payer_min_invoices": 3` | A customer whose median payment is more than this many days after the due date, across at least this many paid invoices, is a chronic late payer - reported separately from customers who have stopped paying. |
| `"recommendation_materiality_share": 0.10` | An evidence-based recommendation impact above this share of average monthly operating expenses is material: if it addresses a HIGH or MEDIUM risk that has fired, the recommendation is at least HIGH. Recommendations rank by priority, then evidence-based impact x confidence. |
| `"volatility_min_mean_to_std": 1.0`, `"volatility_std_share_of_opex": 0.25` | The coefficient of variation is used only when the mean operating cash flow is at least this multiple of its standard deviation; otherwise volatility = standard deviation / average monthly operating expenses, volatile above the second setting. |

### Invoice and bill files

A file with an invoice (or bill) ID, an issue date, a due date and an amount, e.g.
`invoice_id, customer, invoice_type, invoice_date, due_date, amount, payment_status, payment_date`, is read as
documents. When the ledger has a reference column pointing at those IDs, the money is counted once, from the
ledger, and the documents give accrual revenue and the receivables analysis (ageing, overdue customers, days
to collect, customers who stopped paying, accrual vs cash). Whether an invoice is paid comes from the linked
ledger receipts; the file's own status and payment date are only cross-checked.

### Classes

Every ledger entry gets exactly one class:

| Class | What goes in it | Where it is reported |
| --- | --- | --- |
| `operating_revenue` | subscriptions, sales, services, customer collections | operating profit, margin, growth |
| `other_income` | interest, refunds, reversals, write-backs | separate line below operating profit; operating cash flow |
| `operating_expense` | payroll, rent, software, marketing, fees, taxes | operating profit |
| `investing` | equipment, office fit-out, security deposits paid or refunded, other capex | investing cash flow |
| `financing` | equity, debt drawn / repaid, interest on debt, dividends, costs of raising capital | financing cash flow |
| `transfer` | moves between the company's own accounts | excluded everywhere |

The class comes from the sub-category, then the category label, then `chart_of_accounts`; an unrecognised
receipt becomes `other_income` (never operating revenue) and an unrecognised payment `operating_expense`.
Descriptions and vendor / counterparty names are never used. Whether an entry is money in or out comes only
from the type or debit/credit column, or the amount's sign. Add a `Sub Category` column for best results.

Burn and runway are reported twice: including investing and one-off items (all non-financing cash flow), and
excluding them (core operating burn: operating revenue minus recurring operating expenses; other income is
not counted).

If the input also has a cash summary with an opening balance (e.g. `cash_flow.csv`), it is compared with
`opening_cash`; a mismatch is reported as a warning and the settings file wins.

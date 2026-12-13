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

### Other supporting files

These are recognised by their columns, whatever the file is called. Their money is never added to the cash ledger.

| File | Columns that identify it | Used for |
| --- | --- | --- |
| Orders | order ID, order date, amount, status (optional refund date) | Online revenue on the order date, returns, gateway charges |
| Settlements | settlement / payout ID, gross, net payout, payout date (plus fee columns) | Marketplace revenue, fees, payouts received short |
| Stock counts | month, closing stock (needs an opening stock in the profile) | Cost of goods sold, gross margin |
| Employees | employee ID, monthly pay (optional exit date) | Pay after leaving, pay above the recorded amount |
| Loan schedule | due date, EMI, interest, principal | Instalments due, interest, cash forecast |
| Management report (MIS) | month plus totals | Checked against the same figures rebuilt from the other files |

Ledger rows are linked to these files, and to invoices and bills, by the ID in the narration or reference, or by the
exact amount plus the party's name. With these files the P&L is shown excluding sales tax.

Optional settings that go with them (they may also sit inside a section such as `"banking"` or `"tax"`):

| Key | Effect |
| --- | --- |
| `"credit_limit": 5000000` (or `sanctioned_od_limit`) | Overdraft limit. Cash-out then means going beyond the limit, not below zero. |
| `"sales_tax_rate": 0.12` (or `gst_rate_on_sales`) | Takes tax out of files whose amounts include it. |
| `"approval_limit": 50000` (or `single_payment_approval_limit`) | Finds payments split to stay just under the limit. |
| `"opening_stock": 5500000` | Stock at cost on the period start date. |
| `"label_pattern_min_count": 3`, `"label_pattern_min_share": 0.9` | A row with no category takes the label your other rows with the same narration carry, when at least this many rows and this share of them agree. Every label applied is listed in the validation and CFO reports. A count of 0 turns it off. |
| `"country": "IN"` | Sets the default weekend, national holidays and tax name. If left out it is read from the address, then from the currency. |
| `"weekend_days": ["Sunday", "2nd Saturday", "4th Saturday"]` | Weekly days off. Default: the country's usual (bank) weekend; Saturday and Sunday when the country is unknown. |
| `"holidays": ["2025-10-21", {"date": "01-26", "name": "Republic Day"}]` | Holidays: a full date, or `MM-DD` for every year. A list here replaces the default, which holds only the country's fixed-date national holidays, so add festivals whose date moves. |
| `"reversal_window_days": 30` | A customer receipt taken back within this many days is reported as a bounced payment. 0 turns it off. |
| `"statutory_due_days": {"GST": 20, "advance tax": ["06-15", "09-15", "12-15", "03-15"]}` | Due day of the month, or dates, for each statutory payment; later payments are flagged. Keys such as `gst_due_day` in a `tax` section are read too. Only the payments listed here are checked. |
| `"statutory_next_working_day": true` | A due date on a day off can be met on the next working day. |
| `"sales_tax_name": "GST"` | What reports call the sales tax. Default: from the rate's key (`gst_rate_on_sales`, `vat_rate`), then the country. |
| `"working_capital_tolerance": 0.2` | Receivable, stock and payable days further than this from the same month last year (or from earlier months when the history is short) are outside their normal range. |
| `"stream_drop_share": 0.25` | A stream or sales channel is reported when it falls this far below the median of its previous 3 months and the rest of the business did not. |

### Cash forecast

With invoices plus at least one of bills, orders, settlements, employees or a loan schedule, cash is forecast from known
commitments first (open invoices at each customer's payment pattern, open bills by due date, sales tax, payroll, loan),
then the trend of new business. All its amounts include sales tax. Two closing balances are shown: bills paid when due,
and bills paid as late as in the last 6 months. Without those files the trend models are used alone.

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
Vendor / counterparty names are never used, and descriptions only through the narration-pattern rule above, which
copies labels from your own rows. Whether an entry is money in or out comes only
from the type or debit/credit column, or the amount's sign. Add a `Sub Category` column for best results.

Burn and runway are reported in up to three views. Each starts from operating revenue and adds outflows to the one
before: recurring operating costs; plus one-off costs and investing; plus loan, interest and owner payments. Other income,
refunds and new funding are shown beside them and never lower burn.

If the input also has a cash summary with an opening balance (e.g. `cash_flow.csv`), it is compared with
`opening_cash`; a mismatch is reported as a warning and the settings file wins.

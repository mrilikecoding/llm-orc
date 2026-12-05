# billing

A small invoicing toolkit. Invoices are stored in one JSON file; amounts are
whole cents inside the code and dollars on screen.

## Money, tax and discounts

- Tax rates are per region and live in `billing/rates.json`. A region that is
  not listed uses the `default` rate.
- Tax is worked out per taxable line item and the lines are added up. Discounts
  do not reduce tax.
- Discount codes are percentage or fixed amounts (`WELCOME10`, `FLAT5`, ...).
  A discount never takes an invoice below zero.
- An invoice is overdue the day after its due date. Overdue invoices get a late
  fee of 1.5% of the balance, at least $5.
- Voided invoices do not count towards any report.

## Command line

```sh
python -m billing.cli --store invoices.json <command>
```

The store defaults to `$BILLING_STORE`, then `invoices.json`. `--today DATE`
makes every command behave as if it were that date.

| Command | What it does |
|---------|--------------|
| `add CUSTOMER --item DESC:QTY:PRICE ...` | create an invoice (`--terms`, `--issued`, `--region`, `--discount`) |
| `list` | list invoices (`--customer NAME`, `--unpaid`) |
| `show NUMBER` | print one invoice with its totals |
| `pay NUMBER AMOUNT` | record a payment (`--method`) |
| `void NUMBER` | void an invoice |
| `overdue` | list overdue invoices with their balance |
| `report KIND` | `summary`, `monthly`, `quarterly`, `aging` or `top` |
| `export PATH` | write every invoice to a CSV file |

## Layout

- `billing/money.py`, `dates.py`: amounts and date helpers
- `billing/models.py`: `Invoice`, `LineItem`, `Payment`
- `billing/tax.py`, `discounts.py`, `pricing.py`: what an invoice costs
- `billing/store.py`: JSON storage
- `billing/reports.py`: all reports
- `billing/render.py`, `export.py`, `cli.py`: output

## Tests

```sh
python -m pytest
```

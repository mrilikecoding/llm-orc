# lending

A small library lending toolkit. Books, members, loans and holds are stored in
one JSON file; fines are whole cents inside the code and dollars on screen.

## Lending rules

- The rules live in `lending/policy.json`: loan length and fine per day by
  member kind (`adult`, `junior`, `senior`), the number of books a member may
  have out, and how often a loan may be renewed.
- A member may have at most five books out at once.
- A loan can be renewed twice, for 14 days each time, unless someone has a hold
  on the book.
- A book is late the day after its due date. Each day late costs the member's
  daily rate, counted until the book comes back (or until today if it is still
  out).
- A book that is out cannot be borrowed by someone else, but anyone may place a
  hold on it.

## Command line

```sh
python -m lending.cli --store library.json <command>
```

The store defaults to `$LENDING_STORE`, then `library.json`. `--today DATE`
makes every command behave as if it were that date.

| Command | What it does |
|---------|--------------|
| `add-book ID TITLE --author NAME --year YEAR` | add a book (`--genre`, `--price`, `--tag`) |
| `add-member ID NAME` | register a member (`--kind`) |
| `checkout BOOK MEMBER` | lend a book |
| `return BOOK` | take a book back and show any fine |
| `renew BOOK` | extend a loan |
| `hold BOOK MEMBER` | place a hold on a book |
| `loans` | list the books that are out (`--member ID`, `--overdue`) |
| `overdue` | list overdue loans with days late and fine |
| `fines` | list what each member owes |
| `search TEXT` | find books by title, author or tag (`--available`) |
| `report KIND` | `summary`, `circulation`, `popular`, `genres`, `holds` or `owing` |
| `export PATH` | write the catalog to a CSV file |

## Layout

- `lending/models.py`: `Book`, `Member`, `Loan`, `Hold`, `Library`
- `lending/policy.py`, `fines.py`, `limits.py`: the rules and what they cost
- `lending/circulation.py`, `inventory.py`: borrowing, returning, holds
- `lending/catalog.py`: searching and arranging books
- `lending/stats.py`: every statistic and report
- `lending/storage/`: the JSON file
- `lending/output/`: text tables and CSV
- `lending/cli.py`: the command line

## Tests

```sh
python -m pytest
```

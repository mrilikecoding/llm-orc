# stockroom

A small warehouse stock ledger. Items, bins, movements and stock counts are
stored in one JSON file; money is whole cents inside the code and dollars on
screen.

## Stock rules

- The rules live in `stockroom/policy.json`: supplier lead time, safety stock
  and the share of cost that is written off, by item category (`standard`,
  `perishable`, `bulky`), plus the default bin capacity.
- A bin holds up to its capacity (100 units unless the bin says otherwise). A
  lot that does not fit in the space left is refused.
- Stock is reordered once the units on hand are at or below the item's reorder
  level plus the safety stock of its category.
- A movement (`receive`, `ship` or `adjust`) counts as stock the day it is made,
  and is posted to the books on a later day. Movements that are not posted yet
  are listed as waiting.
- A stock count that finds fewer units than the ledger expects writes the
  missing units off, at the item's unit cost times the category's write-off
  share.

## Command line

```sh
python -m stockroom.cli --store ledger.json <command>
```

The store defaults to `$STOCKROOM_STORE`, then `ledger.json`. `--today DATE`
makes every command behave as if it were that date.

| Command | What it does |
|---------|--------------|
| `add-item SKU NAME` | add an item (`--category`, `--cost`, `--reorder-level`, `--tag`) |
| `add-bin CODE` | add a bin (`--zone`, `--capacity`) |
| `receive SKU QTY BIN` | put a lot into a bin |
| `ship SKU QTY BIN` | take units out of a bin |
| `adjust SKU DELTA BIN` | correct a bin by a signed number of units |
| `post ID` | post a movement to the books |
| `count SKU BIN COUNTED` | record a stock count and show any shortfall |
| `stock` | list the items that are in stock (`--location BIN`, `--low`) |
| `moves` | list movements, newest first (`--sku`, `--unposted`) |
| `writeoffs` | list what was written off |
| `search TEXT` | find items by name, SKU or tag (`--stocked`) |
| `report KIND` | `summary`, `throughput`, `movers`, `categories`, `value`, `reorder`, `writeoffs`, `daily` |
| `export PATH` | write the items to a CSV file |

## Layout

- `stockroom/models.py`: `Item`, `Bin`, `Movement`, `Count`, `Ledger`
- `stockroom/policy.py`, `counts.py`, `capacity.py`, `reorder.py`: the rules and what they cost
- `stockroom/movements.py`: receiving, shipping, adjusting, posting, counting
- `stockroom/catalog.py`: searching and arranging items
- `stockroom/zones.py`: bins grouped by zone
- `stockroom/analytics.py`: every statistic and report
- `stockroom/storage/`: the JSON file
- `stockroom/output/`: text tables and CSV
- `stockroom/cli.py`: the command line

## Tests

```sh
python -m pytest
```

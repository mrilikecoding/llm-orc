"""Finding and arranging items: search, filters, sorting, grouping and labels."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from .models import Item, Ledger, Movement
from .movements import on_hand
from .reorder import needs_reorder

# ------------------------------------------------------------------ text helpers

_LEADING_WORDS = ("the ", "a ", "an ")


def normalize(text: str) -> str:
    """Lower case with single spaces, for comparing and searching."""
    return " ".join(text.lower().split())


def sort_name(name: str) -> str:
    """A name as it files: lower case, without a leading article."""
    text = normalize(name)
    for word in _LEADING_WORDS:
        if text.startswith(word):
            return text[len(word) :]
    return text


def sku_family(sku: str) -> str:
    """The part of a SKU before the first dash, upper case ("BLT-100" -> "BLT")."""
    return sku.strip().split("-", 1)[0].upper()


def sku_number(sku: str) -> int:
    """The number after the last dash of a SKU, or 0 when there is none."""
    tail = sku.strip().rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def name_initial(name: str) -> str:
    """The first letter a name files under, upper case ("#" for a digit)."""
    text = sort_name(name)
    if not text:
        return "#"
    first = text[0]
    return first.upper() if first.isalpha() else "#"


# ------------------------------------------------------------------ matching


def matches_name(item: Item, text: str) -> bool:
    return normalize(text) in normalize(item.name)


def matches_sku(item: Item, text: str) -> bool:
    return normalize(text) in normalize(item.sku)


def matches_tag(item: Item, tag: str) -> bool:
    return normalize(tag) in {normalize(t) for t in item.tags}


def matches_any(item: Item, text: str) -> bool:
    """Name, SKU or tag contains the text."""
    return (
        matches_name(item, text) or matches_sku(item, text) or matches_tag(item, text)
    )


# ------------------------------------------------------------------ filters


def search(items: Iterable[Item], text: str) -> list[Item]:
    """Items matching the text in name, SKU or tag, in name order."""
    if not normalize(text):
        return []
    found = [i for i in items if matches_any(i, text)]
    return sorted(found, key=lambda i: (sort_name(i.name), i.sku))


def search_name(items: Iterable[Item], text: str) -> list[Item]:
    found = [i for i in items if matches_name(i, text)]
    return sorted(found, key=lambda i: (sort_name(i.name), i.sku))


def search_sku(items: Iterable[Item], text: str) -> list[Item]:
    found = [i for i in items if matches_sku(i, text)]
    return sorted(found, key=lambda i: i.sku)


def by_category(items: Iterable[Item], category: str) -> list[Item]:
    return [i for i in items if normalize(i.category) == normalize(category)]


def by_family(items: Iterable[Item], family: str) -> list[Item]:
    return [i for i in items if sku_family(i.sku) == family.strip().upper()]


def by_tag(items: Iterable[Item], tag: str) -> list[Item]:
    return [i for i in items if matches_tag(i, tag)]


def cheaper_than(items: Iterable[Item], cents: int) -> list[Item]:
    return [i for i in items if i.unit_cost_cents < cents]


def dearer_than(items: Iterable[Item], cents: int) -> list[Item]:
    return [i for i in items if i.unit_cost_cents > cents]


def costing_between(items: Iterable[Item], low: int, high: int) -> list[Item]:
    """Items whose unit cost is from ``low`` to ``high`` cents, both included."""
    return [i for i in items if low <= i.unit_cost_cents <= high]


def with_reorder_level_over(items: Iterable[Item], level: int) -> list[Item]:
    return [i for i in items if i.reorder_level > level]


def with_tags(items: Iterable[Item], tags: Sequence[str]) -> list[Item]:
    """Items that carry every one of the tags."""
    return [i for i in items if all(matches_tag(i, t) for t in tags)]


# ------------------------------------------------------------------ sorting


def sorted_by_name(items: Iterable[Item]) -> list[Item]:
    return sorted(items, key=lambda i: (sort_name(i.name), i.sku))


def sorted_by_sku(items: Iterable[Item]) -> list[Item]:
    return sorted(items, key=lambda i: (sku_family(i.sku), sku_number(i.sku), i.sku))


def sorted_by_cost(items: Iterable[Item], dearest_first: bool = False) -> list[Item]:
    ordered = sorted(items, key=lambda i: (i.unit_cost_cents, sort_name(i.name)))
    return list(reversed(ordered)) if dearest_first else ordered


def sorted_by_category(items: Iterable[Item]) -> list[Item]:
    return sorted(items, key=lambda i: (normalize(i.category), sort_name(i.name)))


def sorted_by_reorder_level(items: Iterable[Item]) -> list[Item]:
    return sorted(items, key=lambda i: (-i.reorder_level, sort_name(i.name)))


# ------------------------------------------------------------------ listings


def categories(items: Iterable[Item]) -> list[str]:
    """Every category once, sorted, in the spelling of the first item that has it."""
    seen: dict[str, str] = {}
    for item in items:
        seen.setdefault(normalize(item.category), item.category)
    return [seen[key] for key in sorted(seen)]


def families(items: Iterable[Item]) -> list[str]:
    return sorted({sku_family(i.sku) for i in items})


def tags(items: Iterable[Item]) -> list[str]:
    return sorted({normalize(t) for i in items for t in i.tags})


def unit_costs(items: Iterable[Item]) -> list[int]:
    return sorted({i.unit_cost_cents for i in items})


# ------------------------------------------------------------------ grouping


def _group(items: Iterable[Item], key: Callable[[Item], str]) -> dict[str, list[Item]]:
    groups: dict[str, list[Item]] = defaultdict(list)
    for item in sorted_by_name(items):
        groups[key(item)].append(item)
    return dict(sorted(groups.items()))


def cost_band(cents: int) -> str:
    """A rough price band: under $1, $1 to $9.99, $10 to $99.99, $100 and over."""
    if cents < 100:
        return "under $1"
    if cents < 1000:
        return "$1 to $10"
    if cents < 10000:
        return "$10 to $100"
    return "$100 and over"


def group_by_category(items: Iterable[Item]) -> dict[str, list[Item]]:
    return _group(items, lambda i: i.category)


def group_by_family(items: Iterable[Item]) -> dict[str, list[Item]]:
    return _group(items, lambda i: sku_family(i.sku))


def group_by_cost_band(items: Iterable[Item]) -> dict[str, list[Item]]:
    return _group(items, lambda i: cost_band(i.unit_cost_cents))


def group_by_initial(items: Iterable[Item]) -> dict[str, list[Item]]:
    return _group(items, lambda i: name_initial(i.name))


def initial_counts(items: Iterable[Item]) -> dict[str, int]:
    return {k: len(v) for k, v in group_by_initial(items).items()}


# ------------------------------------------------------------------ extremes


def cheapest(items: Iterable[Item]) -> Item | None:
    return min(
        items, key=lambda i: (i.unit_cost_cents, sort_name(i.name)), default=None
    )


def dearest(items: Iterable[Item]) -> Item | None:
    ranked = sorted(items, key=lambda i: (-i.unit_cost_cents, sort_name(i.name)))
    return ranked[0] if ranked else None


def highest_reorder_level(items: Iterable[Item]) -> Item | None:
    ranked = sorted(items, key=lambda i: (-i.reorder_level, sort_name(i.name)))
    return ranked[0] if ranked else None


def cost_range(items: Iterable[Item]) -> tuple[int, int] | None:
    costs = sorted(i.unit_cost_cents for i in items)
    return (costs[0], costs[-1]) if costs else None


def reorder_level_range(items: Iterable[Item]) -> tuple[int, int] | None:
    levels = sorted(i.reorder_level for i in items)
    return (levels[0], levels[-1]) if levels else None


def catalog_value(items: Iterable[Item]) -> int:
    """What one unit of every item costs together, in cents."""
    return sum(i.unit_cost_cents for i in items)


# ------------------------------------------------------------------ quality


def find_duplicates(items: Iterable[Item]) -> list[list[Item]]:
    """Groups of items with the same name, ignoring case."""
    seen: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        seen[normalize(item.name)].append(item)
    groups = [sorted(g, key=lambda i: i.sku) for g in seen.values() if len(g) > 1]
    return sorted(groups, key=lambda g: g[0].sku)


def untagged(items: Iterable[Item]) -> list[Item]:
    return [i for i in items if not i.tags]


def missing_cost(items: Iterable[Item]) -> list[Item]:
    return [i for i in items if i.unit_cost_cents == 0]


def without_reorder_level(items: Iterable[Item]) -> list[Item]:
    return [i for i in items if i.reorder_level == 0]


def names_starting_with(items: Iterable[Item], letter: str) -> list[Item]:
    wanted = letter.strip().upper()[:1]
    return [i for i in sorted_by_name(items) if name_initial(i.name) == wanted]


def family_item_counts(items: Iterable[Item]) -> dict[str, int]:
    return {f: len(v) for f, v in group_by_family(items).items()}


def category_item_counts(items: Iterable[Item]) -> dict[str, int]:
    return {c: len(v) for c, v in group_by_category(items).items()}


def largest_family(items: Iterable[Item]) -> str | None:
    """The family with the most items; the name that sorts first wins a tie."""
    counts = family_item_counts(items)
    if not counts:
        return None
    return max(sorted(counts), key=lambda f: counts[f])


def average_cost(items: Sequence[Item]) -> float:
    return sum(i.unit_cost_cents for i in items) / len(items) if items else 0.0


# ------------------------------------------------------------------ cards


def item_card(item: Item) -> str:
    """Three lines for an item: name and SKU, category and cost, label."""
    tag_text = ", ".join(sorted(item.tags)) or "no tags"
    return (
        f"{item.name} ({item.sku})\n"
        f"{item.category}, reorder at {item.reorder_level} ({tag_text})\n"
        f"{bin_label(item)}"
    )


def catalog_lines(items: Iterable[Item]) -> list[str]:
    """One line per item in name order: SKU, name, category."""
    return [f"{i.sku}  {i.name} - {i.category}" for i in sorted_by_name(items)]


# ------------------------------------------------------------------ labels


def bin_label(item: Item) -> str:
    """A shelf label: the SKU family, three letters of category, the number.

    "BLT-100", "standard" gives "BLT-STA-100".
    """
    family = sku_family(item.sku) or "SKU"
    category = normalize(item.category).replace(" ", "")[:3].upper() or "CAT"
    return f"{family}-{category}-{sku_number(item.sku)}"


def labels(items: Iterable[Item]) -> dict[str, str]:
    return {i.sku: bin_label(i) for i in sorted_by_name(items)}


# ------------------------------------------------------------------ similarity


def similarity(a: Item, b: Item) -> int:
    """A rough score of how alike two items are: category, family, tags, cost."""
    score = 0
    if normalize(a.category) == normalize(b.category):
        score += 3
    if sku_family(a.sku) == sku_family(b.sku):
        score += 4
    score += len({normalize(t) for t in a.tags} & {normalize(t) for t in b.tags})
    if cost_band(a.unit_cost_cents) == cost_band(b.unit_cost_cents):
        score += 1
    return score


def similar_items(item: Item, items: Iterable[Item], limit: int = 5) -> list[Item]:
    """The items most like this one, never the item itself, best first."""
    scored = [(similarity(item, other), other) for other in items if other != item]
    ranked = sorted(
        (pair for pair in scored if pair[0] > 0),
        key=lambda pair: (-pair[0], sort_name(pair[1].name)),
    )
    return [other for _, other in ranked[:limit]]


# ------------------------------------------------------------------ paging


def paginate(items: Sequence[Item], page: int, size: int = 10) -> list[Item]:
    """One page of a listing; pages count from 1 and an empty page is []."""
    if page < 1 or size < 1:
        return []
    start = (page - 1) * size
    return list(items[start : start + size])


def page_count(total: int, size: int = 10) -> int:
    if total <= 0 or size < 1:
        return 0
    return (total + size - 1) // size


# ------------------------------------------------------------------ with stock


def stocked_items(ledger: Ledger) -> list[Item]:
    """Items with at least one unit somewhere in the building, in name order."""
    return sorted_by_name(
        i for i in ledger.items.values() if on_hand(ledger.moves, i.sku) > 0
    )


def items_in_bin(ledger: Ledger, location: str) -> list[Item]:
    """Items with at least one unit in the bin, in name order."""
    return sorted_by_name(
        i for i in ledger.items.values() if on_hand(ledger.moves, i.sku, location) > 0
    )


def search_stocked(ledger: Ledger, text: str) -> list[Item]:
    on_shelf = {i.sku for i in stocked_items(ledger)}
    return [i for i in search(ledger.items.values(), text) if i.sku in on_shelf]


def stocked_in_category(ledger: Ledger, category: str) -> list[Item]:
    return by_category(stocked_items(ledger), category)


def low_stock_items(ledger: Ledger) -> list[Item]:
    """Items at or below their reorder point, in name order."""
    return sorted_by_name(
        i
        for i in ledger.items.values()
        if needs_reorder(i, on_hand(ledger.moves, i.sku))
    )


def companions_for(
    ledger: Ledger, moves: Iterable[Movement], sku: str, limit: int = 5
) -> list[Item]:
    """Stocked items that are like ones this item moved with, best first.

    Two items are companions when they left a bin on the same day.
    """
    days = {m.moved for m in moves if m.sku == sku and m.kind == "ship"}
    together = {
        m.sku for m in moves if m.kind == "ship" and m.moved in days and m.sku != sku
    }
    liked = [ledger.items[s] for s in sorted(together) if s in ledger.items]
    scores: dict[str, int] = defaultdict(int)
    for item in stocked_items(ledger):
        if item.sku == sku:
            continue
        scores[item.sku] = sum(similarity(item, other) for other in liked)
    ranked = sorted(
        (i for i in stocked_items(ledger) if scores.get(i.sku, 0) > 0),
        key=lambda i: (-scores[i.sku], sort_name(i.name)),
    )
    return ranked[:limit]

"""Makes a data split: which item of a dataset goes to training, validation or test, always by whole units.

An item is one image or file of a dataset. A unit is what several items come from together, such as a plate, a
micrograph or a source image; items of one unit look alike, so all of them go to one part. An item without a unit is
its own unit. A split is made in one of three ways: a seeded draw of whole units, a list supplied with the dataset,
or a draw of the remaining units around a part that is fixed, as a published test file is. Items that were already
shown to a person go to training when a split is drawn. Items with the same content digest in two parts are exact
repeats; they are found and never moved. This file uses only Python's standard library and the sibling rundata.py,
so a tool on another computer can load it with no packages installed.

Reads: only its arguments: the project's list of items, and the shares, counts, seed or supplied list.
Writes or returns: an assignment (a dict of item id to part), lists of unit ids, unit keys and repeats; a SplitError
whose message gives counts and 16-character unit keys, never an item id or a unit id.
Used by: splitfolder.py, splitreport.py, data.py, make_split.py and `colabtool splitcheck`, and
tests/test_splitting.py.
"""
import itertools
import random
from dataclasses import dataclass

from rundata import unit_key

PARTS = ("training", "validation", "test")   # the three parts of every split, in the order a draw fills them
WAYS = ("draw", "supplied", "fixed")         # how a split was made; split.json records one of them
# The pairs of parts that exact repeats are searched between, written "test-training" with the names in a to z order.
PAIRS = tuple(f"{first}-{second}" for first, second in itertools.combinations(sorted(PARTS), 2))
# An item id or class name is written into a part file, where a tab ends a cell, a line break ends a line, and
# ';' and '=' separate the classes of an item. A unit id or digest fills a whole cell, so only the first three matter.
CELL_BREAKS = ("\t", "\n", "\r")
CLASS_BREAKS = CELL_BREAKS + (";", "=")
SHARE_TOLERANCE = 1e-9                       # how far the shares may miss 1 through rounding of decimal fractions


class SplitError(ValueError):
    """A split that cannot be made, written or read; the message says why with counts and unit keys only."""


@dataclass(frozen=True)
class Item:
    """One item of a dataset, as the project's item list gives it.

    `unit` is None when the dataset does not say which unit the item comes from. `classes` maps each class name to
    the number of its instances in the item, and is empty for an item that shows none. `digest` is a checksum of the
    item's content, or None; the SHA-256 that the dataset's source.md records for a whole file may serve.
    """
    id: str
    unit: str | None
    classes: dict[str, int]
    digest: str | None = None


def _count(number: int, one: str, many: str) -> str:
    """Returns "1 <one>" or "<number> <many>", so a message agrees with its count."""
    return f"{number} {one if number == 1 else many}"


def _breaks(text: object, breaks: tuple[str, ...]) -> bool:
    """Tells whether `text` cannot fill a cell: it is no text, it is empty, or it holds one of `breaks`."""
    return not isinstance(text, str) or text == "" or any(mark in text for mark in breaks)


def check_items(items: list[Item]) -> None:
    """Raises SplitError unless the list can be split and written; the message gives counts only.

    Refused: an empty list, an id used by two items, an id or class name that is empty or holds a tab, a line break,
    ';' or '=', a unit id or digest that is empty or holds a tab or a line break, and a class count that is not a
    whole number of 1 or more.
    """
    if not items:
        raise SplitError("The item list is empty, so there is nothing to split.")
    # 1. Count each kind of fault over the whole list, so one message names them all.
    ids = [item.id for item in items]
    hashable = [item_id for item_id in ids if isinstance(item_id, str)]
    bad_ids = sum(1 for item_id in ids if _breaks(item_id, CLASS_BREAKS))
    repeated = len(hashable) - len(set(hashable))
    bad_units = sum(1 for item in items if item.unit is not None and _breaks(item.unit, CELL_BREAKS))
    bad_digests = sum(1 for item in items if item.digest is not None and _breaks(item.digest, CELL_BREAKS))
    bad_names = sum(1 for item in items if any(_breaks(name, CLASS_BREAKS) for name in item.classes))
    bad_counts = sum(1 for item in items
                     if any(type(count) is not int or count < 1 for count in item.classes.values()))
    # 2. Word each fault that was found.
    faults = []
    if bad_ids:
        faults.append(_count(bad_ids, "item id is empty or holds", "item ids are empty or hold")
                      + " a tab, a line break, ';' or '='")
    if repeated:
        faults.append(_count(repeated, "item id is", "item ids are") + " used by more than one item")
    if bad_units:
        faults.append(_count(bad_units, "item has", "items have") + " a unit id that is empty or holds a tab or a line break")
    if bad_digests:
        faults.append(_count(bad_digests, "item has", "items have") + " a digest that is empty or holds a tab or a line break")
    if bad_names:
        faults.append(_count(bad_names, "item has", "items have")
                      + " a class name that is empty or holds a tab, a line break, ';' or '='")
    if bad_counts:
        faults.append(_count(bad_counts, "item has", "items have") + " a class count that is not a whole number of 1 or more")
    if faults:
        raise SplitError("The item list cannot be split, and nothing was written: " + "; ".join(faults) + ".")


def unit_of(item: Item) -> tuple[str, str]:
    """Returns the name an item's unit is grouped under: its unit id, or its own id when it has no unit.

    The first element keeps the two kinds apart, so an item without a unit never joins a unit that has its id.
    """
    return ("item", item.id) if item.unit is None else ("unit", item.unit)


def _check_shown(items: list[Item], shown: frozenset[str]) -> None:
    """Raises SplitError with a count when a shown id is not in the list, so a mistyped id is not skipped silently."""
    missing = len(set(shown) - {item.id for item in items})
    if missing:
        raise SplitError(f"{_count(missing, 'shown item is', 'shown items are')} not in the item list. "
                         f"Correct the list of shown items, so that none is drawn into validation or test.")


def _quotas(units: int, shares: dict[str, float] | None, counts: dict[str, int] | None,
            open_parts: tuple[str, ...]) -> dict[str, int]:
    """Returns the number of units each part gets in a draw of `units` units, from shares or from counts.

    Exactly one of `shares` and `counts` is given. Counts must add up to `units`. Shares must add up to 1; each
    part gets its share rounded down, and the units left over go to the parts with the largest remainders.
    `open_parts` are the parts the draw may fill; a part that is fixed is not among them.
    """
    # 1. Exactly one of the two, naming only parts the draw may fill.
    if (shares is None) == (counts is None):
        raise SplitError("A draw needs either shares or counts, and not both.")
    given = shares if counts is None else counts
    for part in given:
        if part not in PARTS:
            raise SplitError(f"'{part}' is not a part. The parts are {', '.join(PARTS)}.")
        if part not in open_parts:
            raise SplitError(f"The part '{part}' is fixed, so a draw cannot add units to it. "
                             f"Give shares or counts for the other parts only.")
    # 2. Counts are taken as they are.
    if counts is not None:
        if any(type(count) is not int or count < 0 for count in counts.values()):
            raise SplitError("Every count must be a whole number of units, 0 or more.")
        if sum(counts.values()) != units:
            raise SplitError(f"The counts add up to {sum(counts.values())} units, and {units} units are to be "
                             f"drawn. The counts must add up to the number of units.")
        return {part: counts.get(part, 0) for part in PARTS}
    # 3. Shares: round down, then hand the units left over to the largest remainders, in the order of PARTS.
    if any(isinstance(share, bool) or not isinstance(share, (int, float)) or share < 0 for share in shares.values()):
        raise SplitError("Every share must be a number of 0 or more.")
    if abs(sum(shares.values()) - 1) > SHARE_TOLERANCE:
        raise SplitError(f"The shares add up to {sum(shares.values()):.4f}. They must add up to 1.")
    exact = {part: shares.get(part, 0) * units for part in PARTS}
    quotas = {part: int(exact[part]) for part in PARTS}
    by_remainder = sorted(PARTS, key=lambda part: quotas[part] - exact[part])   # sorted() keeps PARTS order in a tie
    for part in by_remainder[:units - sum(quotas.values())]:
        quotas[part] += 1
    return quotas


def _draw_units(items: list[Item], seed: int, shares: dict[str, float] | None, counts: dict[str, int] | None,
                shown: frozenset[str], open_parts: tuple[str, ...]) -> dict[str, str]:
    """Draws whole units into parts and returns item id to part; the work behind `draw` and `around_fixed`.

    Units are sorted by id and shuffled with Python's own generator, so the same seed gives the same split on every
    computer, whatever the order of the list. A unit with a shown item is placed in training before the shuffled ones.
    """
    if type(seed) is not int:
        raise SplitError("The seed of a draw must be a whole number.")
    # 1. The units with a shown item come first, in sorted order; the others are shuffled by the seed.
    units = {unit_of(item) for item in items}
    shown_units = sorted({unit_of(item) for item in items if item.id in shown})
    others = sorted(units - set(shown_units))
    random.Random(seed).shuffle(others)
    # 2. Training must have room for every shown unit.
    quotas = _quotas(len(units), shares, counts, open_parts)
    if len(shown_units) > quotas["training"]:
        raise SplitError(f"{_count(len(shown_units), 'unit holds', 'units hold')} an item that was already shown and "
                         f"must go to training, and training gets {_count(quotas['training'], 'unit', 'units')}. "
                         f"Give training a larger share or count.")
    # 3. Hand the units out in the order of PARTS, so the shown units at the front land in training.
    order, part_of_unit, start = shown_units + others, {}, 0
    for part in PARTS:
        for unit in order[start:start + quotas[part]]:
            part_of_unit[unit] = part
        start += quotas[part]
    return {item.id: part_of_unit[unit_of(item)] for item in items}


def draw(items: list[Item], *, seed: int, shares: dict[str, float] | None = None,
         counts: dict[str, int] | None = None, shown: frozenset[str] = frozenset()) -> dict[str, str]:
    """Draws every unit of the list into a part and returns a dict of item id to part.

    Give exactly one of `shares` (part to fraction of the units, adding up to 1) and `counts` (part to number of
    units, adding up to the number of units); a part that is left out gets no unit. `shown` holds the ids of items
    that were already shown to a person: each goes to training with its whole unit. Raises SplitError for a list
    that fails `check_items`, for shares or counts that do not fit, and for more shown units than training gets.
    """
    check_items(items)
    _check_shown(items, shown)
    return _draw_units(items, seed, shares, counts, shown, PARTS)


def broken_units(items: list[Item], assignment: dict[str, str]) -> list[str]:
    """Returns the unit ids that have items in more than one part, sorted; an empty list means every unit is whole.

    `items` may be Item objects or the rows of a split, because only `id` and `unit` are read. An item that the
    assignment leaves out is skipped. The ids are for code only: a message shows `unit_keys` of them.
    """
    parts_of_unit = {}
    for item in items:
        part = assignment.get(item.id)
        if item.unit is not None and part is not None:
            parts_of_unit.setdefault(item.unit, set()).add(part)
    return sorted(unit for unit, parts in parts_of_unit.items() if len(parts) > 1)


def unit_keys(dataset: str, unit_ids: list[str]) -> list[str]:
    """Returns the 16-character key of each unit id, in the order given: the keys a run writes for the same units.

    A message shows these keys in place of the unit ids, which are often file or folder names.
    """
    return [unit_key(dataset, unit_id) for unit_id in unit_ids]


def _broken_message(dataset: str, unit_ids: list[str]) -> str:
    """Returns the refusal for units that sit in more than one part: their number, their keys and the two ways forward."""
    return (f"{_count(len(unit_ids), 'unit has', 'units have')} items in more than one part (unit keys: "
            f"{', '.join(unit_keys(dataset, unit_ids))}). All items of one unit must be in one part. "
            f"There are two ways forward: draw a new split, or supply a corrected list.")


def check_whole_units(dataset: str, items: list[Item], assignment: dict[str, str]) -> None:
    """Raises SplitError when a unit has items in more than one part; `dataset` is needed for the unit keys."""
    broken = broken_units(items, assignment)
    if broken:
        raise SplitError(_broken_message(dataset, broken))


def check_assignment(items: list[Item], assignment: dict[str, str]) -> None:
    """Raises SplitError unless the assignment gives every item of the list one of PARTS and names no other item.

    The message gives counts only. Whole units are checked apart, by `check_whole_units`.
    """
    ids = {item.id for item in items}
    missing = len(ids - set(assignment))
    extra = len(set(assignment) - ids)
    unknown = sum(1 for part in assignment.values() if part not in PARTS)
    if missing:
        raise SplitError(f"{_count(missing, 'item of the list has', 'items of the list have')} no part. "
                         f"Every item needs one of {', '.join(PARTS)}.")
    if extra:
        raise SplitError(f"{_count(extra, 'item in the assignment is', 'items in the assignment are')} not in the "
                         f"item list. The assignment and the item list must name the same items.")
    if unknown:
        raise SplitError(f"{_count(unknown, 'item has', 'items have')} a part that is not one of {', '.join(PARTS)}.")


def supplied(items: list[Item], assignment: dict[str, str], *, dataset: str) -> dict[str, str]:
    """Checks a split that came with the dataset and returns it as a dict of item id to part, in the list's order.

    Raises SplitError when the list fails `check_items`, when an item has no part or an unknown one, when the
    assignment names an item that is not in the list, and when a unit has items in more than one part. `dataset`
    is the dataset's name, which the unit keys of that last message are made from.
    """
    check_items(items)
    check_assignment(items, assignment)
    check_whole_units(dataset, items, assignment)
    return {item.id: assignment[item.id] for item in items}


def around_fixed(items: list[Item], fixed: dict[str, str], *, dataset: str, seed: int,
                 shares: dict[str, float] | None = None, counts: dict[str, int] | None = None,
                 shown: frozenset[str] = frozenset()) -> dict[str, str]:
    """Keeps the fixed items in their parts and draws the remaining units into the other parts.

    `fixed` maps item ids to parts, as a published test file fixes the test part. A unit with a fixed item goes to
    that part whole. `shares` or `counts` cover the remaining units and may name only parts that hold no fixed item.
    A shown item among the remaining units goes to training with its unit; a shown item in a fixed unit stays there.
    Raises SplitError as `draw` does, and when a fixed id is not in the list, when a fixed part is unknown, and when
    the fixed items of one unit sit in two parts (`dataset` gives that message its unit keys).
    """
    check_items(items)
    _check_shown(items, shown)
    # 1. The fixed entries must name items of the list and known parts.
    ids = {item.id for item in items}
    strangers = sum(1 for item_id in fixed if item_id not in ids)
    if strangers:
        raise SplitError(f"{_count(strangers, 'fixed item is', 'fixed items are')} not in the item list.")
    unknown = sum(1 for part in fixed.values() if part not in PARTS)
    if unknown:
        raise SplitError(f"{_count(unknown, 'fixed item has', 'fixed items have')} a part that is not one of "
                         f"{', '.join(PARTS)}.")
    # 2. Each unit with a fixed item takes that item's part; two parts in one unit cannot both be kept.
    parts_of_unit = {}
    for item in items:
        if item.id in fixed:
            parts_of_unit.setdefault(unit_of(item), set()).add(fixed[item.id])
    broken = sorted(unit_id for (_, unit_id), parts in parts_of_unit.items() if len(parts) > 1)
    if broken:
        raise SplitError(_broken_message(dataset, broken))
    fixed_part = {unit: next(iter(parts)) for unit, parts in parts_of_unit.items()}
    # 3. Draw the units that have no fixed item into the parts that hold none.
    remaining = [item for item in items if unit_of(item) not in fixed_part]
    open_parts = tuple(part for part in PARTS if part not in set(fixed.values()))
    drawn = _draw_units(remaining, seed, shares, counts, shown, open_parts)
    return {item.id: fixed_part.get(unit_of(item)) or drawn[item.id] for item in items}


def repeats(items: list[Item], assignment: dict[str, str]) -> dict[str, list[tuple[str, str]]] | None:
    """Finds exact repeats: items with the same digest in two different parts. Nothing is moved.

    Returns, for each pair of parts in PAIRS (such as "test-training"), the sorted pairs of item ids, each pair in
    the order of the pair's name. Returns None when any item has no digest, because the search would then miss
    repeats. `items` may be Item objects or the rows of a split. Repeats inside one part are not listed.
    """
    if any(item.digest is None for item in items):
        return None
    # 1. Group the item ids by digest and part.
    by_digest = {}
    for item in items:
        part = assignment.get(item.id)
        if part is not None:
            by_digest.setdefault(item.digest, {}).setdefault(part, []).append(item.id)
    # 2. Every digest found in two parts gives one pair for each item of the first part and each of the second.
    found = {pair: [] for pair in PAIRS}
    for parts in by_digest.values():
        if len(parts) < 2:
            continue
        for pair in PAIRS:
            first, second = pair.split("-")
            found[pair].extend(itertools.product(parts.get(first, ()), parts.get(second, ())))
    return {pair: sorted(pairs) for pair, pairs in found.items()}

"""The report of a split, before any model is built: which classes the test part can judge.

For each class and each part the report counts the independent images (the units that contain the class), the
images and the instances. It names each class with fewer independent test images than the target, says how many
classes the test part can support, gives the three choices for a class below the target, counts the items that were
already shown by part, and lists exact repeats between parts by item id. A dataset that does not say which unit an
image comes from is reported as such: its counts are counts of images, labelled "images (units unknown)", and none
is presented as a count of independent images. A class below the target is reported and stops nothing.
This file uses only Python's standard library and the siblings splitting.py and splitfolder.py.

Reads: only the Split it is given.
Writes or returns: the report's numbers as a plain dict that json can write, and the markdown of report.md.
Used by: make_split.py, the template's notebooks and `colabtool splitcheck`, and tests/test_splitreport.py.
"""
from splitfolder import Split
from splitting import PAIRS, PARTS, repeats, unit_of

DEFAULT_TARGET = 40   # independent test images a class needs before a result for that class can be judged
NOT_SEARCHED = "repeats not searched"   # what the report says when an item has no digest
# The three choices for a class below the target. A person makes the choice; no code checks it.
CHOICES = (
    "A weaker claim: report one result over all classes together, and no separate result for this class.",
    "Merged classes: join this class with related classes, so that the joined class reaches the target.",
    "More data: collect or label more independent test images of this class.",
)
WAY_WORDS = {"draw": "a seeded draw of whole units", "supplied": "a list supplied with the dataset",
             "fixed": "a seeded draw of the remaining units around a fixed part"}


def numbers(split: Split, target: int = DEFAULT_TARGET) -> dict:
    """Returns the numbers of a split's report as a plain dict.

    Keys: `dataset`, `name`, `way`, `seed`, `made` (as text) and `target`; `units_known` (false when no item has a
    unit); `parts`, per part its `items` and `units`; `classes`, per class and part `independent` (units holding
    the class), `images` and `instances`; `below_target`, the classes with fewer than `target` independent test
    images, sorted; `supported_classes`, the test units divided by the target, rounded down; `shown`, the shown
    items per part; `repeats`, the number of exact repeats per pair of parts, or the text "repeats not searched";
    and `repeat_items`, the pairs of item ids behind those numbers. When units are unknown, `independent` and
    `units` are None, and the test images take the place of the test units. An item without a unit beside items
    with units counts as its own unit.
    """
    # 1. One pass over the rows: images and instances per class and part, and the units behind them.
    rows = [row for part in PARTS for row in split.parts[part]]
    units_known = any(row.unit is not None for row in rows)
    names = sorted({name for row in rows for name in row.classes})
    images = {name: dict.fromkeys(PARTS, 0) for name in names}
    instances = {name: dict.fromkeys(PARTS, 0) for name in names}
    class_units = {name: {part: set() for part in PARTS} for name in names}
    part_units = {part: set() for part in PARTS}
    for part in PARTS:
        for row in split.parts[part]:
            unit = unit_of(row) if units_known else None
            if units_known:
                part_units[part].add(unit)
            for name, count in row.classes.items():
                images[name][part] += 1
                instances[name][part] += count
                if units_known:
                    class_units[name][part].add(unit)
    # 2. The table of classes and the size of each part.
    classes = {name: {part: {"independent": len(class_units[name][part]) if units_known else None,
                             "images": images[name][part], "instances": instances[name][part]}
                      for part in PARTS} for name in names}
    parts = {part: {"items": len(split.parts[part]), "units": len(part_units[part]) if units_known else None}
             for part in PARTS}
    # 3. What the test part can judge: by units when they are known, by images when they are not.
    measure = "independent" if units_known else "images"
    test_size = parts["test"]["units"] if units_known else parts["test"]["items"]
    below = [name for name in names if classes[name]["test"][measure] < target]
    # 4. Exact repeats between parts, counted for the numbers and kept by item id for the report.
    part_of_item = {row.id: part for part in PARTS for row in split.parts[part]}
    found = repeats(rows, part_of_item)
    return {"dataset": split.dataset, "name": split.name, "way": split.way, "seed": split.seed,
            "made": split.made.isoformat(), "target": target, "units_known": units_known, "parts": parts,
            "classes": classes, "below_target": below, "supported_classes": test_size // target,
            "shown": {part: sum(1 for row in split.parts[part] if row.shown) for part in PARTS},
            "repeats": NOT_SEARCHED if found is None else {pair: len(found[pair]) for pair in PAIRS},
            "repeat_items": {} if found is None else {pair: [list(ids) for ids in found[pair]] for pair in PAIRS}}


def _cell(text: str) -> str:
    """Returns a class name fit for a markdown table cell: a vertical bar in it would otherwise end the cell."""
    return text.replace("|", "\\|")


def _table(header: list[str], rows: list[list]) -> list[str]:
    """Returns the lines of a markdown table with the given header cells and rows."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def _class_lines(numbers: dict, count_word: str, measure: str) -> list[str]:
    """Returns the sections on classes: the table, the classes below the target, the choices and the supported number."""
    target, classes, below = numbers["target"], numbers["classes"], numbers["below_target"]
    # 1. The table: for each class and part, the independent images (or the images) and the instances.
    header = ["Class"] + [f"{part}: {label}" for part in PARTS for label in (count_word, "instances")]
    rows = [[_cell(name)] + [classes[name][part][key] for part in PARTS for key in (measure, "instances")]
            for name in classes]
    lines = ["## Classes", ""] + _table(header, rows) + ["", "## Classes below the target", ""]
    # 2. Each class below the target by name, with its number.
    counted = "independent images" if numbers["units_known"] else "images"
    if below:
        named = ", ".join(f"{name} ({classes[name]['test'][measure]})" for name in below)
        noun, verb = "class" if len(classes) == 1 else "classes", "has" if len(below) == 1 else "have"
        lines.append(f"{len(below)} of {len(classes)} {noun} {verb} fewer than {target} {counted} in the test "
                     f"part: {named}.")
    else:
        lines.append(f"Every class has at least {target} {counted} in the test part.")
    # 3. The three choices, and where the choice is written down.
    lines += ["", "A class below the target stops neither the split nor a run. For each such class one of three "
              "choices is made and written down, in the project's decision record or in the experiment's findings.md:",
              ""] + [f"- {choice}" for choice in CHOICES]
    # 4. How many classes the test part can support.
    size = numbers["parts"]["test"]["units"] if numbers["units_known"] else numbers["parts"]["test"]["items"]
    held = f"{size} {'unit' if size == 1 else 'units'}" if numbers["units_known"] else f"{size} {count_word}"
    supported = numbers["supported_classes"]
    lines += ["", "## Classes the test part can support", "",
              f"The test part holds {held}. At {target} {counted} per class it can support {supported} "
              f"{'class' if supported == 1 else 'classes'} ({size} divided by {target}, rounded down)."]
    return lines


def _repeat_lines(numbers: dict) -> list[str]:
    """Returns the section on exact repeats: a number for each pair of parts, and the item ids of each repeat."""
    lines = ["## Exact repeats", ""]
    if numbers["repeats"] == NOT_SEARCHED:
        return lines + [f"Exact repeats between parts: {NOT_SEARCHED}, because at least one item has no digest."]
    lines.append("Items with the same digest in two parts are the same image. They are reported and not moved.")
    lines.append("")
    for pair in PAIRS:
        first, second = pair.split("-")
        count = numbers["repeats"][pair]
        lines.append(f"- {first} and {second}: {count} {'repeat' if count == 1 else 'repeats'}")
        lines += [f"  - `{one}` ({first}) and `{other}` ({second})" for one, other in numbers["repeat_items"][pair]]
    return lines


def render(numbers: dict) -> str:
    """Returns the markdown of report.md from the dict that `numbers` gives; line ends are line feeds.

    When units are unknown the report says so before its first section, and the count columns read
    "images (units unknown)".
    """
    known = numbers["units_known"]
    count_word = "independent images" if known else "images (units unknown)"
    # 1. The title, how the split was made, and the statement on units when they are unknown.
    seed = "" if numbers["seed"] is None else f", seed {numbers['seed']}"
    lines = [f"# Split report: {numbers['dataset']}, split {numbers['name']}", "",
             f"- Made on {numbers['made']} by {WAY_WORDS.get(numbers['way'], numbers['way'])}{seed}.",
             f"- Target: {numbers['target']} independent test images for each class.", ""]
    if not known:
        lines += ["**Units unknown.** This dataset does not say which unit (a plate, a micrograph or a source image) "
                  "each image comes from, so its units cannot be identified. Every count below is a count of images, "
                  "labelled \"images (units unknown)\", and none is a count of independent images.", ""]
    # 2. The size of each part.
    sizes = [[part, numbers["parts"][part]["items"], numbers["parts"][part]["units"] if known else "unknown"]
             for part in PARTS]
    lines += ["## Parts", ""] + _table(["Part", "Images", "Units"], sizes) + [""]
    # 3. The classes, the items already shown and the exact repeats.
    lines += _class_lines(numbers, count_word, "independent" if known else "images")
    lines += ["", "## Items already shown", ""]
    lines += _table(["Part", "Shown items"], [[part, numbers["shown"][part]] for part in PARTS])
    lines += ["", "Shown validation items and shown test items are counted apart, because only shown test items "
              "limit what a test can claim. A shown item in a part that was drawn went to training with its unit; "
              "a shown item in a fixed or supplied part was marked and not moved.", ""]
    lines += _repeat_lines(numbers)
    return "\n".join(lines) + "\n"

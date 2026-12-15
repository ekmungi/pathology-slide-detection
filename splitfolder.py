"""The split folder: a split written once to <artifacts>/data/<dataset>/splits/<name>/ and read back checked.

A split folder holds one file per part (training.tsv, validation.tsv, test.tsv), split.json and report.md. A part
file has a header line and one line per item: item id, unit id, classes as "name=count" joined by ";", "yes" or
"no" for shown, and the digest, with an empty cell for no unit or no digest. split.json says how the split was made
and holds the SHA-256 and the number of items of each part file. A split folder never changes: writing into a name
that exists is refused, and a part file whose checksum no longer fits is refused on reading, because a changed split
is a new split with a new name. One file per part lets training read its items without opening the test file.
This file uses only Python's standard library and the sibling splitting.py, so a tool on another computer can load it.

Reads: the item list and assignment it is given; split.json and the part files of a split folder.
Writes or returns: Split and SplitRow objects; a split folder, written whole or not at all; a SplitError with counts
and unit keys only.
Used by: splitreport.py, data.py, make_split.py, train.py, evaluation.py and `colabtool splitcheck`, and
tests/test_splitfolder.py.
"""
import datetime
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from splitting import PARTS, WAYS, Item, SplitError, check_assignment, check_items, check_whole_units

PART_FILES = {"training": "training.tsv", "validation": "validation.tsv", "test": "test.tsv"}
SPLIT_FILE = "split.json"          # how the split was made, and the checksum of each part file
REPORT_FILE = "report.md"          # the report that splitreport.py renders before any model is built
HEADER = "item\tunit\tclasses\tshown\tdigest"   # the first line of every part file
SHOWN = {True: "yes", False: "no"}              # how the shown cell is written
DETAIL_KEYS = ("dataset", "name", "way", "seed", "target", "made", "items", "parts")   # what split.json must hold
# A split name becomes a folder name: the same rule as a dataset name in paths.py, repeated here because this file
# may import only the standard library and splitting.py.
PLAIN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", re.ASCII)
NEVER_CHANGES = "A split never changes: a changed split is a new split with a new name."


@dataclass(frozen=True)
class SplitRow:
    """One item of a part, as a part file holds it: the item's fields and whether it was already shown to a person."""
    id: str
    unit: str | None
    classes: dict[str, int]
    shown: bool
    digest: str | None


@dataclass(frozen=True)
class Split:
    """A whole split: how it was made and the rows of each part.

    `seed` is None for a supplied split. `made` is the date the split was made. `items` is the number of items the
    split was made from, so a check can tell when the parts together hold another number. `parts` maps each of
    PARTS to its rows, sorted by item id.
    """
    dataset: str
    name: str
    way: str
    seed: int | None
    target: int
    made: datetime.date
    items: int
    parts: dict[str, tuple[SplitRow, ...]]


def _check_name(name: str) -> None:
    """Raises SplitError unless the split's name is one plain folder name, so the folder cannot land elsewhere."""
    if not isinstance(name, str) or not PLAIN_NAME.match(name):
        raise SplitError(f"The split name {name!r} must be one plain folder name of letters, digits, dots, hyphens "
                         f"and underscores, starting with a letter or digit.")


def build_split(dataset: str, name: str, items: list[Item], assignment: dict[str, str], *, way: str,
                seed: int | None, target: int, made: datetime.date, shown: frozenset[str] = frozenset()) -> Split:
    """Returns the Split of an item list and an assignment from splitting.py, after checking both.

    `way` is one of splitting.WAYS, `target` the number of independent test images a class needs, and `shown` the
    ids of items that were already shown to a person, which are marked and not moved. Raises SplitError when the
    list fails `check_items`, when an item of the list has no part or the assignment names an item outside the list,
    when a unit has items in two parts, and when the name, way, seed, target, date or a shown id cannot be used.
    The messages give counts and unit keys only.
    """
    # 1. The details that go into split.json.
    _check_name(name)
    if way not in WAYS:
        raise SplitError(f"The way {way!r} is not one of {', '.join(WAYS)}.")
    if seed is not None and type(seed) is not int:
        raise SplitError("The seed must be a whole number, or None for a split that was not drawn.")
    if type(target) is not int or target < 1:
        raise SplitError("The target must be a whole number of 1 or more.")
    if type(made) is not datetime.date:
        raise SplitError("The date the split was made must be a datetime.date.")
    # 2. The items and their parts: every item once, every unit whole.
    check_items(items)
    check_assignment(items, assignment)
    check_whole_units(dataset, items, assignment)
    strangers = len(set(shown) - {item.id for item in items})
    if strangers:
        raise SplitError(f"{strangers} of the shown item ids {'is' if strangers == 1 else 'are'} not in the item list.")
    # 3. One row per item, sorted by id, so the same split gives the same files whatever the order of the list.
    rows = {part: [] for part in PARTS}
    for item in sorted(items, key=lambda item: item.id):
        rows[assignment[item.id]].append(SplitRow(item.id, item.unit, dict(item.classes), item.id in shown, item.digest))
    return Split(dataset, name, way, seed, target, made, len(items), {part: tuple(rows[part]) for part in PARTS})


def _part_bytes(rows: tuple[SplitRow, ...]) -> bytes:
    """Returns a part file's content: the header and one line per row, each ended by a line feed, as UTF-8 bytes.

    Bytes and not text, so that the file and its checksum are the same on Windows and on Colab.
    """
    lines = [HEADER]
    for row in rows:
        classes = ";".join(f"{name}={count}" for name, count in sorted(row.classes.items()))
        lines.append("\t".join((row.id, row.unit or "", classes, SHOWN[row.shown], row.digest or "")))
    return "".join(line + "\n" for line in lines).encode("utf-8")


def _write_bytes(path: Path, data: bytes) -> None:
    """Writes one file of a split folder; the one place a file is written, so a test can make a write fail."""
    path.write_bytes(data)


def write_split(splits_dir: Path, split: Split, report: str) -> Path:
    """Writes the split folder <splits_dir>/<name> with its three part files, split.json and report.md; returns it.

    Refuses with SplitError when the folder exists. Everything is written into <splits_dir>/.<name>.partial, which
    is renamed to <name> only when every file is there, so a crash leaves no folder under the split's name and the
    next attempt is not refused; a leftover .partial folder is removed first. The split is written as given:
    `build_split` is what checks it.
    """
    # 1. Refuse a name that is taken, and clear what a crashed attempt left behind.
    _check_name(split.name)
    splits_dir = Path(splits_dir)
    folder, partial = splits_dir / split.name, splits_dir / f".{split.name}.partial"
    if folder.exists():
        raise SplitError(f"The split '{split.name}' already exists, and nothing was written. {NEVER_CHANGES}")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    # 2. The part files, each with its checksum and number of items for split.json.
    parts = {}
    for part in PARTS:
        data = _part_bytes(split.parts[part])
        _write_bytes(partial / PART_FILES[part], data)
        parts[part] = {"file": PART_FILES[part], "sha256": hashlib.sha256(data).hexdigest(),
                       "items": len(split.parts[part])}
    # 3. The report, then split.json last, because split.json is what makes a folder a split folder.
    _write_bytes(partial / REPORT_FILE, report.replace("\r\n", "\n").encode("utf-8"))
    details = {"dataset": split.dataset, "name": split.name, "way": split.way, "seed": split.seed,
               "target": split.target, "made": split.made.isoformat(), "items": split.items, "parts": parts}
    _write_bytes(partial / SPLIT_FILE, (json.dumps(details, indent=2) + "\n").encode("utf-8"))
    # 4. The folder appears under its name in one step.
    try:
        partial.rename(folder)
    except FileExistsError:
        raise SplitError(f"The split '{split.name}' already exists, and nothing was written. {NEVER_CHANGES}")
    return folder


def is_split_folder(folder: Path) -> bool:
    """Tells whether a folder is a split folder: true when it holds split.json."""
    return (Path(folder) / SPLIT_FILE).is_file()


def _details(folder: Path) -> dict:
    """Reads split.json of a split folder and returns it; raises SplitError when it is missing or incomplete."""
    path = Path(folder) / SPLIT_FILE
    if not path.is_file():
        raise SplitError(f"{folder} is not a split folder: it has no {SPLIT_FILE}.")
    try:
        details = json.loads(path.read_text(encoding="utf-8"))
        complete = all(key in details for key in DETAIL_KEYS) and all(
            isinstance(details["parts"][part]["sha256"], str) and details["parts"][part]["file"] == PART_FILES[part]
            for part in PARTS)
        made = datetime.date.fromisoformat(details["made"]) if complete else None
    except (OSError, ValueError, KeyError, TypeError):
        complete, made = False, None
    if not complete:
        raise SplitError(f"The {SPLIT_FILE} of {folder} cannot be read or lacks an entry, so the split cannot be "
                         f"checked. {NEVER_CHANGES}")
    return details | {"made": made}


def _rows(text: str, file_name: str) -> tuple[SplitRow, ...]:
    """Turns the text of a part file into rows; raises SplitError with a count for lines that are not rows."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines = lines[:-1]
    if not lines or lines[0] != HEADER:
        raise SplitError(f"{file_name} does not start with the header line of a part file.")
    rows, faulty = [], 0
    for line in lines[1:]:
        cells = line.split("\t")
        try:
            item_id, unit, classes, shown, digest = cells
            counts = {name: int(count) for name, _, count in (pair.rpartition("=") for pair in classes.split(";") if pair)}
            rows.append(SplitRow(item_id, unit or None, counts, {"yes": True, "no": False}[shown], digest or None))
        except (ValueError, KeyError):
            faulty += 1
    if faulty:
        raise SplitError(f"{faulty} of the lines of {file_name} cannot be read as an item of a split.")
    return tuple(rows)


def _read_part(folder: Path, details: dict, part: str) -> tuple[SplitRow, ...]:
    """Reads one part file after checking its SHA-256 against split.json; the work behind read_part and read_split.

    The checksum is taken with every CRLF line end turned back into a line feed. A tool that changed only the line
    ends changed no item, so the file still reads; any other change is refused.
    """
    if part not in PARTS:
        raise SplitError(f"'{part}' is not a part. The parts are {', '.join(PARTS)}.")
    file_name = PART_FILES[part]
    path = Path(folder) / file_name
    if not path.is_file():
        raise SplitError(f"The split '{details['name']}' is incomplete: {file_name} is missing. {NEVER_CHANGES}")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != details["parts"][part]["sha256"]:
        raise SplitError(f"{file_name} of the split '{details['name']}' is not the file the split was made with: "
                         f"its checksum differs from the one in {SPLIT_FILE}. {NEVER_CHANGES} Make the split again "
                         f"under a new name; do not edit a part file.")
    return _rows(data.decode("utf-8"), file_name)


def read_part(folder: Path, part: str) -> tuple[SplitRow, ...]:
    """Returns the rows of one part of a split folder, and opens split.json and that part's file only.

    Raises SplitError when the folder is no split folder, when the part file is missing, and when its checksum
    differs from split.json, with the message that a changed split is a new split with a new name.
    """
    return _read_part(folder, _details(folder), part)


def read_split(folder: Path) -> Split:
    """Returns the whole Split of a split folder, every part checked as `read_part` checks it."""
    details = _details(folder)
    parts = {part: _read_part(folder, details, part) for part in PARTS}
    return Split(details["dataset"], details["name"], details["way"], details["seed"], details["target"],
                 details["made"], details["items"], parts)

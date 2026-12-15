"""The data a run used: stable keys for items and units, data parts, the shared-item count and the count of earlier test readings.

An item key is the first 16 hex characters of the SHA-256 of "<dataset>/<item id>", and a unit key (the plate,
micrograph or source image an item comes from) is made the same way, so the same image has the same key in every
run and the key shows no file name. A data part is a named group of items of one dataset, such as "test". Its
fingerprint is a checksum over the sorted item keys, and the dataset version is a checksum over the file lines of the
dataset's source.md. Every test part carries a reading count: the number of earlier test runs on the same dataset
that read at least one of its items, whatever their split or part name, plus the readings listed by hand for the
dataset. This file uses only Python's standard library, so a tool on another computer can load it with no packages
installed.

Reads: a dataset's source.md, specs/earlier_test_readings.toml, items.jsonl, predictions files and the run.json and
items.jsonl files below an experiments folder.
Writes or returns: keys, fingerprints and versions as text; Part objects; items.jsonl and predictions files; lists of
earlier readings with the items each shares; a refusal (SystemExit) when a hand-readings entry is incomplete, or a
run.json or a test run's items.jsonl below the experiments folder cannot be read.
Used by: train.py, run_eval.py, evaluation.py, splitting.py and `colabtool runcheck`, and tests/test_rundata.py and
test_rundata_readings.py.
"""
import datetime
import gzip
import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

KEY_LENGTH = 16                    # hex characters of an item or unit key: long enough that two keys never collide in practice
RUN_FILE = "run.json"              # the description every run folder of the format starts with
ITEMS_FILE = "items.jsonl"         # the items a run uses, written at its start together with run.json
HAND_READING_KEYS = ("date", "dataset", "part", "recorded_in")   # every hand-listed reading needs all four

# The file line of a source note: the same shape sourcenote.py reads, repeated here so this file has no imports.
FILE_LINE = re.compile(r"- (?P<name>\S(?:.*\S)?)  sha256=(?P<digest>[0-9a-f]{64})(?:  size=(?P<size>\d+))?")


def item_key(dataset, item_id):
    """Returns the key of one item: the first 16 hex characters of SHA-256 of "<dataset>/<item_id>".

    The item id must be unique within the whole dataset across its parts, for example "train/5" and "test/5".
    """
    return hashlib.sha256(f"{dataset}/{item_id}".encode("utf-8")).hexdigest()[:KEY_LENGTH]


def unit_key(dataset, unit_id):
    """Returns the key of one unit (plate, micrograph, source image), made in the same way as an item key."""
    return item_key(dataset, unit_id)


def fingerprint(keys):
    """Returns the SHA-256 of the sorted keys joined by newlines, so the order of the items does not matter."""
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def dataset_version(note_path):
    """Returns a checksum over the sorted file lines of a source.md, or None when the note is missing.

    A file line is "- <name>  sha256=<digest>". The size and every other line of the note are left out, so
    rewording the note does not change the version, and only a changed file list does.
    """
    path = Path(note_path)
    if not path.is_file():
        return None
    lines = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = FILE_LINE.fullmatch(line)
        if match:
            lines.append(f"- {match['name']}  sha256={match['digest']}")
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Part:
    """One named part of a dataset that a run uses in one role.

    `items` is a tuple of (item key, unit key or None). A unit key of None means the dataset does not say which
    unit the item comes from, and `unit_kind` then says "cannot be identified". `split` is the name of the split
    folder the part was read from, or None for a part that comes from no split folder.
    """
    dataset: str
    part: str
    role: str
    items: tuple
    unit_kind: str
    version: str | None
    split: str | None = None

    def entry(self):
        """Returns the part's entry for run.json; `units` is None when any item has no unit key."""
        unit_keys = [unit for _, unit in self.items]
        known = all(unit is not None for unit in unit_keys)
        return {"dataset": self.dataset, "part": self.part, "split": self.split, "version": self.version,
                "fingerprint": fingerprint([key for key, _ in self.items]),
                "items": len(self.items), "unit_kind": self.unit_kind,
                "units": len(set(unit_keys)) if known else None}


def _pairs(side):
    """Returns the (item key, unit key) pairs of a Part, or of a plain collection of pairs."""
    return tuple(side.items) if isinstance(side, Part) else tuple(side)


def overlap(a, b):
    """Counts the items and units that two sides share; each side is a Part or a collection of (item, unit) pairs.

    Returns {"items": n, "units": n}. `units` is None when either side lacks unit keys, because the number would
    then be wrong.
    """
    left, right = _pairs(a), _pairs(b)
    shared_items = {key for key, _ in left} & {key for key, _ in right}
    if any(unit is None for _, unit in left + right):
        return {"items": len(shared_items), "units": None}
    return {"items": len(shared_items), "units": len({unit for _, unit in left} & {unit for _, unit in right})}


def _write_atomic(path, data):
    """Writes bytes to a temporary file beside path and renames it over path, so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def write_items(path, parts):
    """Writes items.jsonl: one line per item of every part, with its role, dataset, item key and unit key.

    Lines of one part are sorted by item key, so the file never ranks images; parts keep the order given.
    """
    lines = []
    for part in parts:
        for key, unit in sorted(part.items, key=lambda pair: pair[0]):
            lines.append(json.dumps({"role": part.role, "dataset": part.dataset, "item": key, "unit": unit}))
    _write_atomic(path, "".join(line + "\n" for line in lines).encode("utf-8"))


def read_items(path):
    """Reads an items.jsonl and returns its lines as a list of dicts with role, dataset, item and unit."""
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def role_items(rows, role, dataset=None):
    """Returns the (item key, unit key) pairs of the lines of `read_items` that have this role (and dataset)."""
    return tuple((row["item"], row["unit"]) for row in rows
                 if row["role"] == role and (dataset is None or row["dataset"] == dataset))


def load_hand_readings(path):
    """Reads specs/earlier_test_readings.toml: the test readings that happened before the run format existed.

    Returns a list of {"date", "dataset", "part", "recorded_in"} with the date as text (YYYY-MM-DD). A missing file
    gives an empty list. Raises SystemExit naming the entry by its position (the first is entry 1) when an entry
    lacks one of its four keys, so a test run is refused before any data is opened.
    """
    path = Path(path)
    if not path.is_file():
        return []
    # 1. Read the file; a file that is not valid TOML is refused, never skipped.
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(f"{path} is not valid TOML ({error}), so the readings listed by hand cannot be counted.")
    entries = document.get("reading", [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path} must list its readings as [[reading]] tables.")
    # 2. Every entry needs all four keys, each with a value.
    readings = []
    for number, entry in enumerate(entries, start=1):
        for key in HAND_READING_KEYS:
            if not isinstance(entry, dict) or entry.get(key) in (None, ""):
                raise SystemExit(f"Entry {number} of {path} has no '{key}'. Every reading needs "
                                 f"{', '.join(HAND_READING_KEYS)}.")
        date = entry["date"]
        readings.append({"date": date.isoformat() if hasattr(date, "isoformat") else str(date),
                         "dataset": str(entry["dataset"]), "part": str(entry["part"]),
                         "recorded_in": str(entry["recorded_in"])})
    return readings


def _as_time(text, run):
    """Parses an ISO time as a timezone-aware datetime (no zone means UTC); refuses a run with no readable time."""
    try:
        moment = datetime.datetime.fromisoformat(str(text))
    except ValueError:
        raise SystemExit(f"Run {run} has no readable start time ({text!r}), so its test readings cannot be ordered.")
    return moment if moment.tzinfo else moment.replace(tzinfo=datetime.timezone.utc)


def _test_items(folder, name, dataset):
    """Returns the item keys a test run read of `dataset`, from its items.jsonl lines with role test.

    Raises SystemExit naming the run when the file is missing or cannot be read, because skipping the run could lose
    a reading.
    """
    try:
        return {row["item"] for row in read_items(Path(folder) / ITEMS_FILE)
                if row["role"] == "test" and row["dataset"] == dataset}
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit(f"Run {name} is a test run whose {ITEMS_FILE} is missing or cannot be read, so the images it "
                         f"read cannot be counted. Put the file back from a copy, or list the run's reading by hand "
                         f"in specs/earlier_test_readings.toml and move the run out of experiments/.")


def earlier_readings(experiments_dir, dataset, item_keys, before=None):
    """Lists the earlier test runs that read at least one of these items of the dataset, oldest first.

    Looks at every run.json below experiments_dir, including the folders of every target. A run counts when its
    kind is "test", one of its test parts is of this dataset, and its items.jsonl holds at least one of `item_keys`
    with role test, whatever its split or part name and whether or not it ever finished. Each is returned as
    {"run": "<path below experiments, with forward slashes>", "date": <started[:10]>, "recorded_in": None,
    "shared": <the number of shared items>}. `before` (an ISO time) limits the list to runs that started earlier.

    Raises SystemExit naming the run when a run.json cannot be read, or a test run of the dataset has no readable
    items.jsonl, because skipping it could lose a reading.
    """
    experiments_dir, wanted = Path(experiments_dir), set(item_keys)
    limit = _as_time(before, "before") if before is not None else None
    found = []
    for run_file in experiments_dir.rglob(RUN_FILE):
        name = run_file.parent.relative_to(experiments_dir).as_posix()
        # 1. Read the run; a file that cannot be read stops the count.
        try:
            run = json.loads(run_file.read_text(encoding="utf-8"))
            parts = run["data"]["test"] if run.get("kind") == "test" else []
            reads_dataset = any(entry["dataset"] == dataset for entry in parts)
        except (OSError, ValueError, KeyError, TypeError):
            raise SystemExit(f"Run {name} has a run.json that cannot be read, so its test readings cannot be "
                             f"counted. Repair or move it before a test run.")
        if not reads_dataset:
            continue
        # 2. Count the items it shares with this run, from the items.jsonl it wrote at its start.
        shared = len(_test_items(run_file.parent, name, dataset) & wanted)
        started = _as_time(run.get("started"), name)
        if shared and (limit is None or started < limit):
            found.append((started, name, str(run["started"])[:10], shared))
    return [{"run": name, "date": date, "recorded_in": None, "shared": shared}
            for _, name, date, shared in sorted(found)]


def hand_readings_for(hand, dataset):
    """Returns the readings listed by hand for `dataset`, whatever their part, as earlier-reading entries.

    A reading listed by hand has no item list, so it counts for every test part of its dataset; `shared` is null.
    """
    return [{"run": None, "date": reading["date"], "recorded_in": reading["recorded_in"], "shared": None}
            for reading in hand if reading["dataset"] == dataset]


def write_predictions(path, rows):
    """Writes predictions/<role>.<model>.jsonl.gz: one JSON line per row, sorted by item key.

    A row is a dict with an "item" key plus the unit, groups, truth and predictions. The input list is not changed.
    """
    ordered = sorted(rows, key=lambda row: row["item"])
    text = "".join(json.dumps(row) + "\n" for row in ordered)
    # mtime=0 keeps the compressed bytes the same for the same rows.
    _write_atomic(path, gzip.compress(text.encode("utf-8"), mtime=0))


def read_predictions(path):
    """Reads a predictions file written by write_predictions and returns its rows as a list of dicts."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

"""The plaque split: which photos train, which tune (development), which are held out, and which are left out.

The official VACVPlaque holdouts put photos of the same plate on both sides: the Xiaomi phone often took two photos of
one plate a few seconds apart, and an iPhone photographed some plates too. Photos are therefore grouped by plate, the
21 official test photos stay the held-out test (so scores compare with the paper's), and every other photo in a group
that holds a test photo, or a training photo in a group that holds a development photo, is excluded.

Two photos are put in one group when (a) both are Xiaomi photos (names IMG_YYYYMMDD_HHMMSS) taken at most 10 seconds
apart whose sorted per-well plaque counts differ by less than 15%, or (b) both hold at least 20 plaques and their sorted
per-well counts differ by less than 8%. Rule (b) also joins replicate plates of one experiment, which is conservative.

Reads: per-photo records (name, official holdout, sorted per-well counts) and the committed plaques/split.tsv.
Writes or returns: group lists, the assignment {name: split}, and the split file with its fingerprint.
Used by: plaques/make_split.py, plaques/train.py, plaques/evaluate.py and tests/test_plaques_data.py.
"""
import hashlib
import re
from pathlib import Path

import numpy as np

SPLIT_FILE = Path(__file__).resolve().parent / "split.tsv"
# The fingerprint of the committed split; load_split refuses a file that differs, so no run trains on a changed split.
SPLIT_SHA256 = "e69a2d9786a4e240e8b557ed9b1765df0c99f928a84a4b711aaa20efeec1af50"
SPLITS = ("train", "dev", "test", "excluded")
OFFICIAL_TO_OURS = {"train": "train", "validation": "dev", "test": "test"}
SAME_SHOT_SECONDS = 10      # two Xiaomi photos this close in time show one plate
SAME_SHOT_DIFFERENCE = 0.15
SAME_COUNTS_DIFFERENCE = 0.08
SAME_COUNTS_MIN_PLAQUES = 20
_XIAOMI = re.compile(r"IMG_\d{8}_(\d{2})(\d{2})(\d{2})")


def shot_second(name):
    """Returns the second of the day a Xiaomi photo was taken (from its name), or None for other names."""
    m = _XIAOMI.match(name)
    return int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else None


def count_difference(a, b):
    """Returns the sum of absolute differences of two sorted per-well count lists, relative to their mean total."""
    a = np.array(list(a) + [0] * 6, dtype=float)[:6]
    b = np.array(list(b) + [0] * 6, dtype=float)[:6]
    return float(np.abs(a - b).sum() / max(1.0, (a.sum() + b.sum()) / 2))


def same_plate(r1, r2):
    """Returns True when two records (name, official, sorted per-well counts) are judged to show one plate."""
    diff = count_difference(r1[2], r2[2])
    t1, t2 = shot_second(r1[0]), shot_second(r2[0])
    same_shot = t1 is not None and t2 is not None and abs(t1 - t2) <= SAME_SHOT_SECONDS and diff < SAME_SHOT_DIFFERENCE
    enough = min(sum(r1[2]), sum(r2[2])) >= SAME_COUNTS_MIN_PLAQUES
    return same_shot or (enough and diff < SAME_COUNTS_DIFFERENCE)


def plate_groups(records):
    """Returns the list of groups (sorted name lists) from the records, joining any two photos of one plate."""
    parent = {r[0]: r[0] for r in records}

    def find(a):
        """Returns the group root of name `a`, shortening the path on the way."""
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, r1 in enumerate(records):
        for r2 in records[i + 1:]:
            if same_plate(r1, r2):
                parent[find(r1[0])] = find(r2[0])
    groups = {}
    for name in parent:
        groups.setdefault(find(name), []).append(name)
    return sorted(sorted(g) for g in groups.values())


def assign(records):
    """Returns {name: split}: the official holdout mapped to ours, with photos of a test or dev plate excluded."""
    official = {r[0]: OFFICIAL_TO_OURS[r[1]] for r in records}
    rank = {"test": 0, "dev": 1, "train": 2}
    assignment = {}
    for group in plate_groups(records):
        best = min(rank[official[n]] for n in group)
        for name in group:
            ours = official[name]
            assignment[name] = ours if rank[ours] == best or ours == "test" else "excluded"
    return assignment


def split_text(assignment, official):
    """Returns the split file's text: a header, then one sorted line per photo, name, official holdout and split."""
    lines = ["name\tofficial\tsplit"] + [f"{n}\t{official[n]}\t{assignment[n]}" for n in sorted(assignment)]
    return "\n".join(lines) + "\n"


def digest(text):
    """Returns the SHA-256 hex digest of the split file's text, with Windows line endings read as plain newlines."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def load_split(path=SPLIT_FILE, expected=None):
    """Returns a list of (name, official holdout, split) rows, refusing a file whose fingerprint differs from `expected`."""
    text = Path(path).read_text(encoding="utf-8")
    expected = SPLIT_SHA256 if expected is None else expected
    if expected and digest(text) != expected:
        raise ValueError(f"{path} has changed (sha256 {digest(text)}, expected {expected}); the split is fixed")
    rows = [tuple(line.split("\t")) for line in text.splitlines()[1:] if line.strip()]
    bad = [r for r in rows if len(r) != 3 or r[2] not in SPLITS]
    if bad:
        raise ValueError(f"{path} has malformed rows such as {bad[:2]}")
    return rows


def entries(rows, split):
    """Returns the (official holdout, name) pairs of one split, sorted by name."""
    return [(official, name) for name, official, s in rows if s == split]

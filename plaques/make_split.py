"""Builds the plaque split file once from the VACVPlaque masks; run it again only to check the committed file.

For every photo it counts the plaques whose centre falls in each well, groups the photos by plate with the rules in
plaques/splits.py, and writes plaques/split.tsv. With --check it compares the result with the committed file instead.

Reads: the unpacked VACVPlaque folders (plaques/vacv.ensure_data), --data-dir, --check.
Writes or returns: plaques/split.tsv (unless --check) and the counts per split with the file's SHA-256 fingerprint.
Used by: a person on this computer (`python -m plaques.make_split`); never by a training run.
"""
import argparse
import sys

import numpy as np

from plaques import splits, vacv


def well_counts(plaques, wells):
    """Returns the per-well plaque counts of one photo, sorted from largest to smallest."""
    centres = vacv.label_centres(plaques)
    if len(centres) == 0:
        return []
    ys, xs = np.rint(centres[:, 0]).astype(int), np.rint(centres[:, 1]).astype(int)
    found = wells[ys, xs]
    return sorted(np.bincount(found[found > 0]).tolist()[1:], reverse=True)


def main(argv=None):
    """Computes the records, the assignment and the file text; writes or checks the file; returns the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None,
                        help="folder holding the dataset folders; defaults to the artifacts folder's data/")
    parser.add_argument("--check", action="store_true", help="compare with the committed file instead of writing it")
    args = parser.parse_args(argv)
    root = vacv.ensure_data(args.data_dir)
    records = []
    for official in vacv.ARCHIVES:
        for name in vacv.list_photos(root, official):
            _, plaques, wells = vacv.read_photo(root, official, name)
            records.append((name, official, well_counts(plaques, wells)))
    assignment = splits.assign(records)
    text = splits.split_text(assignment, {r[0]: r[1] for r in records})
    counts = {s: sum(1 for v in assignment.values() if v == s) for s in splits.SPLITS}
    print(f"photos per split: {counts}; sha256 {splits.digest(text)}")
    if args.check:
        same = splits.SPLIT_FILE.read_text(encoding="utf-8") == text
        print("the committed split matches" if same else "the committed split DIFFERS")
        return 0 if same else 1
    splits.SPLIT_FILE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {splits.SPLIT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Writes the CoNIC split as a CSV for a person to inspect: every patch assigned to training, development or test.

The split groups patches by source image and stratifies by cohort (conic.make_split), so no source image is in two
splits. Runs never read this file; they rebuild the split and check it against conic.SPLIT_SHA256.

Reads: the folder that holds the CoNIC release's patch_info.csv (first argument) and --seed (default 0).
Writes or returns: the CSV at --out (by default <artifact root>/splits/conic_seed<seed>.csv, outside the repository),
and prints the split sizes and the fingerprint, with whether it matches the recorded one.
Used by: Claude or Anant from the command line: `python tools/make_split.py C:/path/to/conic`.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so the project's modules import from tools/

import conic  # noqa: E402


def main(argv=None):
    """Builds the split from the patch names and writes it; returns 0."""
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="folder holding the CoNIC patch_info.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    names = conic.read_patch_names(args.folder)
    assignment = conic.make_split(names, seed=args.seed)
    out = args.out or conic.paths.artifact_root() / "splits" / f"conic_seed{args.seed}.csv"
    conic.write_split(out, assignment)
    images = Counter(dict((conic.source_image(n), s) for n, s in assignment.items()).values())
    print("source images per split:", dict(images), "patches per split:", dict(Counter(assignment.values())))
    digest = conic.split_digest(assignment)
    print(f"wrote {out}; fingerprint {digest} ({'matches' if digest == conic.SPLIT_SHA256 else 'differs from'} the recorded one)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Copies VACVPlaque photos into a viewer task folder, each with its true plaque centres and a case file.

The viewer opens ordinary pictures (.png) in a task folder such as viewer/data/viral-plaques/. Beside each picture this
writes <stem>.case.json (the source, the split, and whether the named model saw the photo in training), plus the task's
protocol.json. With --with-truth it also writes <stem>.truth.json, the true plaque centres; the viewer reads truth
files only with the CoNIC classes today, so they are off by default and the protocol then opens one pane, the model.
Pictures are written as lossless PNG, so the viewer's model sees the same pixels as the scoring did.

Reads: the VACVPlaque photos (plaques/vacv.py), the committed split (plaques/splits.py), the command line.
Writes or returns: <out>/<stem>.png, <stem>.case.json (and <stem>.truth.json) and <out>/protocol.json.
Used by: the command line (python -m plaques.export_cases --split test --out <viewer>/data/viral-plaques) and
tests/test_plaques.py.
"""
import argparse
import json
import sys
from pathlib import Path

from plaques import splits, vacv

TRUTH_NOTE = "Plaque centres from the VACVPlaque instance masks (De et al., Scientific Data 2025; CC BY 4.0)."
# What the case file says about the model for each of our splits: only training photos were seen in training.
SEEN = {"train": "seen", "dev": "not seen", "test": "not seen", "excluded": "not seen"}


def truth_cells(plaques):
    """Returns the true plaques as viewer cells: [{"x", "y", "cls": "plaque"}], centres in picture pixels."""
    return [{"x": round(float(x), 1), "y": round(float(y), 1), "cls": "plaque"} for y, x in vacv.label_centres(plaques)]


def case_record(split, model_name, official):
    """Returns the case file's content for one photo of our `split` (the paper's holdout is `official`)."""
    note = (f"VACVPlaque photo, official {official} holdout; our split: {split}. Test photos were read once for the "
            "test report; development photos chose the epoch and the decoding.")
    return {"source": "vacvplaque", "split": split, "note": note, "seen": {model_name: SEEN[split]}}


def protocol(model_name, with_truth=False):
    """Returns the task's hanging protocol: the model alone, or the true plaques beside it when truth files exist."""
    line_up = ["truth", model_name] if with_truth else [model_name]
    return {"panes": len(line_up), "line_up": line_up, "marks": with_truth,
            "colors": {"found": {"plaque": "#22d3ee", "well": "#facc15"}, "marked": {"plaque": "#ffffff"}}}


def export_cases(photos, out_dir, model_name, split, with_truth=False):
    """Writes each (official, name, image, plaque labels) photo with its case (and truth) file; returns the stems."""
    from PIL import Image

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stems = []
    for official, name, image, plaques in photos:
        stem = Path(name).stem
        Image.fromarray(image).save(out / f"{stem}.png", optimize=False)
        if with_truth:
            truth = {"note": TRUTH_NOTE, "cells": truth_cells(plaques)}
            (out / f"{stem}.truth.json").write_text(json.dumps(truth), encoding="utf-8")
        (out / f"{stem}.case.json").write_text(json.dumps(case_record(split, model_name, official)), encoding="utf-8")
        stems.append(stem)
    (out / "protocol.json").write_text(json.dumps(protocol(model_name, with_truth), indent=2), encoding="utf-8")
    return stems


def main(argv=None):
    """Command line entry point: exports one split's photos (or the first --count of them) to --out."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=splits.SPLITS)
    parser.add_argument("--out", required=True, help="the viewer task folder, such as viewer/data/viral-plaques")
    parser.add_argument("--model-name", default="plaques-exp-001-run-001", help="the model's folder name in viewer/models")
    parser.add_argument("--data-dir", default=None,
                        help="folder holding the dataset folders; defaults to the artifacts folder's data/")
    parser.add_argument("--count", type=int, default=0, help="export only the first N photos (0 = all)")
    parser.add_argument("--with-truth", action="store_true", help="also write <stem>.truth.json (plaque centres)")
    args = parser.parse_args(argv)
    root = vacv.ensure_data(args.data_dir)
    entries = splits.entries(splits.load_split(), args.split)
    entries = entries[:args.count] if args.count else entries
    photos = ((official, name, *vacv.read_photo(root, official, name)[:2]) for official, name in entries)
    stems = export_cases(photos, args.out, args.model_name, args.split, args.with_truth)
    print(f"exported {len(stems)} {args.split} photos to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

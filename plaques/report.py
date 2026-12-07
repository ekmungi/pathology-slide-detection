"""Scores an exported plaque model once on the held-out test photos, at working scale and at full resolution.

The test photos are the paper's 21 test photos (plaques/split.tsv). They are read once, after every choice was made on
the development photos, so the run folder gets a test_report.json and a second reading is refused unless --again is
given (and then the earlier report is kept beside the new one). The model runs through the viewer's own adapter code
(detector.py in the model folder's copy of the repository file), so the numbers describe what the viewer shows.

Two sets of scores are written. "test_*" uses the half-resolution label images, like the development scores during
training. "test_full_*" maps the predicted outlines and centres back to the 3264 x 2448 photo and scores them against
the original masks, which is how De et al. 2025 score StarDist (AP at IoU 0.1 to 0.9, IoU_R, per photo then averaged).

Reads: --model (an exported model folder: model.json, weights.pt), the VACVPlaque photos under --data-dir.
Writes or returns: <run folder>/test_report.json (or --out), and a short summary on standard output.
Used by: the command line after training (python -m plaques.report --model <run>/model --data-dir <folder>) and
tests/test_plaques.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import evaluation
from plaques import detector, evaluate, metrics, splits, vacv

REPORT_NAME = "test_report.json"
# Kept in the summary printed to the screen; the JSON file holds every score.
HEADLINE = ("ap_0.1", "ap_0.5", "iou_r_0.1", "iou_r_0.5", "f1", "precision", "recall", "count_mae",
            "count_median_abs_error", "count_ratio", "count_pearson_r", "well_ap_0.5")


def to_full_resolution(out, scale, shape):
    """Returns decoded working-scale output mapped to the full photo of `shape` (h, w): centres and label images."""
    return {"ys": detector.to_region_pixels(out["ys"].astype(np.float64), scale),
            "xs": detector.to_region_pixels(out["xs"].astype(np.float64), scale),
            "plaque_labels": vacv.shrink_labels(out["plaque_labels"], shape),
            "well_labels": vacv.shrink_labels(out["well_labels"], shape)}


def score_one(det, image, plaques, wells, taus=metrics.TAUS):
    """Returns (working-scale raw counts, full-resolution raw counts, number of predicted plaques) for one photo."""
    scale = float(det.settings["scale"])
    item = vacv.prepare(image, plaques, wells, scale)
    amp = det.device.type == "cuda"
    out = detector.decode(detector.predict_maps(det.net, item["image"], det.device, amp=amp), det.settings)
    working = evaluate.score_decoded(item, out, evaluate.RADIUS_FULL * scale, taus)
    full_item = {"plaque_labels": plaques, "well_labels": wells, "centres": vacv.label_centres(plaques)}
    full = evaluate.score_decoded(full_item, to_full_resolution(out, scale, plaques.shape), evaluate.RADIUS_FULL, taus)
    return working, full, len(out["ys"])


def run_report(model_dir, photos, device="cpu", taus=metrics.TAUS, say=print):
    """Returns the report dict for an iterable of (name, image, plaque labels, well labels) photos."""
    det = detector.Detector().load(model_dir, device)
    working, full, per_photo = [], [], []
    started = time.time()
    for name, image, plaques, wells in photos:
        w, f, found = score_one(det, image, plaques, wells, taus)
        working.append(w)
        full.append(f)
        true_count = int((np.unique(plaques) > 0).sum())
        per_photo.append({"name": name, "true_plaques": true_count, "found_plaques": found,
                          "ap_0.5_full": metrics.summarise_ap([f["ap"]], (0.5,))[0.5]["ap_mean"]})
        say(f"{name}: {true_count} true, {found} found")
    card = json.loads((Path(model_dir) / "model.json").read_text(encoding="utf-8"))
    report = {"model": card.get("name"), "split": "test", "photos": len(per_photo), "decoding": det.settings,
              "matching_radius_full_pixels": evaluate.RADIUS_FULL, "seconds": round(time.time() - started, 1),
              **evaluate.summarise(working, taus, "test"), **evaluate.summarise(full, taus, "test_full"),
              "per_photo": per_photo}
    return evaluation.to_jsonable(report)


def test_photos(data_dir):
    """Yields (name, image, plaque labels, well labels) for each held-out test photo of the committed split."""
    root = vacv.ensure_data(data_dir)
    for official, name in splits.entries(splits.load_split(), "test"):
        yield (name, *vacv.read_photo(root, official, name))


def main(argv=None):
    """Command line entry point: scores the model folder on the test photos and writes the report once."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="an exported model folder (model.json, weights.pt, detector.py)")
    parser.add_argument("--data-dir", default=None,
                        help="folder holding the dataset folders; defaults to the artifacts folder's data/")
    parser.add_argument("--out", default=None, help=f"defaults to <model>/../{REPORT_NAME}")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--again", action="store_true", help="read the test photos a second time (keeps the old report)")
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.model).resolve().parent / REPORT_NAME
    # 1. The held-out test is read once; a second reading needs --again and keeps the first report
    if out.is_file():
        if not args.again:
            raise SystemExit(f"{out} exists: the test photos were already read. Use --again only with a logged reason.")
        out.rename(out.with_name(f"{out.stem}_{time.strftime('%Y%m%d-%H%M%S')}{out.suffix}"))
    # 2. Score every test photo and write the report
    report = run_report(args.model, test_photos(args.data_dir), args.device)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for prefix in ("test", "test_full"):
        # A score with no defined value (no wells, no spread for a correlation) was written as null
        shown = (report[f"{prefix}_{k}"] for k in HEADLINE)
        print(prefix + ": " + ", ".join(f"{k}={'n/a' if v is None else f'{v:.3f}'}" for k, v in zip(HEADLINE, shown)))
    print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

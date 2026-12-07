"""Block zero: a classical detector that needs no training, scored with the same rule as the trained model.

It finds dark nuclei as peaks of the smoothed haematoxylin channel and labels every peak a lymphocyte, the most
common inflammatory cell. Its scores show that the scoring pipeline produces a number end to end, and they are the
floor that the trained detector must clear: the other three inflammatory classes score zero by construction.

Reads: the CoNIC release and its split through conic.py; only training and development patches.
Writes or returns: <artifact-root>/exp-001/<run-id>/metrics.json with the chosen settings and the development scores.
Used by: a laptop run (`python baseline.py`), and tests/test_baseline.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import augment
import conic
import evaluation
import paths
import runlib
import scoring

LYMPHOCYTE = conic.CLASSES.index("lymphocyte")
# A nucleus at 0.5 micrometres per pixel is about 8 to 14 pixels across: smoothing over about 2 pixels merges the
# texture inside one nucleus, and peaks closer than 4 pixels are almost always the same nucleus.
# The detection task this entry point scores; it is the folder level inside experiments/ and scratch/.
TARGET = "cells"

SIGMA, MIN_DISTANCE = 2.0, 4
# Haematoxylin optical-density values tried; the range reaches well past the darkest nuclei, so the best value is not
# at the edge of the grid (a first run with a top value of 0.6 chose 0.6).
THRESHOLDS = tuple(np.round(np.arange(0.05, 2.01, 0.05), 3))
TUNE_PATCHES = 300  # training patches used to choose the threshold; enough to be stable, quick on a laptop


def haematoxylin(image):
    """Returns the haematoxylin optical density of an RGB uint8 image (H, W, 3) as a float (H, W) map, 0 where none."""
    rgb = np.maximum(image.astype(np.float64) / 255.0, 1e-6)
    density = -np.log(rgb)  # optical density: each stain adds to it in proportion to the amount present
    return np.maximum(density @ augment.HED_FROM_RGB[:, 0], 0.0)


def detect(image, threshold, sigma=SIGMA, min_distance=MIN_DISTANCE):
    """Returns an (N, 3) array of (y, x, class) for the peaks of the smoothed haematoxylin map above threshold."""
    smooth = ndimage.gaussian_filter(haematoxylin(image), sigma)
    window = 2 * min_distance + 1
    peaks = (smooth == ndimage.maximum_filter(smooth, size=window)) & (smooth > threshold)
    y, x = np.nonzero(peaks)
    return np.column_stack([y, x, np.full(len(y), LYMPHOCYTE)]).astype(np.float32)


def choose_threshold(images, centres, positions, thresholds=THRESHOLDS):
    """Returns (best threshold, {threshold: lymphocyte F1}) from scoring each threshold on the given patches."""
    if len(positions) == 0:
        raise ValueError("choose_threshold needs at least one patch")
    smooth = [ndimage.gaussian_filter(haematoxylin(images[i]), SIGMA) for i in positions]
    maxima = [s == ndimage.maximum_filter(s, size=2 * MIN_DISTANCE + 1) for s in smooth]
    truth = [centres[i] for i in positions]
    table = {}
    for t in thresholds:
        predicted = []
        for s, m in zip(smooth, maxima):
            y, x = np.nonzero(m & (s > t))
            predicted.append(np.column_stack([y, x, np.full(len(y), LYMPHOCYTE)]).astype(np.float32))
        totals = scoring.score_patches(truth, predicted, n_classes=len(conic.CLASSES)).matches.sum(axis=0)
        table[float(t)] = scoring.f1_from_counts(*totals[LYMPHOCYTE])
    best = max(table, key=lambda t: -1.0 if np.isnan(table[t]) else table[t])
    return best, table


def score(images, centres, names, positions, threshold, bootstrap=1000):
    """Returns the flat development scores of the detector at `threshold`, with bootstrap intervals when asked."""
    predicted = [detect(images[i], threshold) for i in positions]
    counts = scoring.score_patches([centres[i] for i in positions], predicted, n_classes=len(conic.CLASSES))
    flat = evaluation.flatten(scoring.summarise(counts, conic.CLASSES, conic.TARGET_CLASSES), "dev")
    if bootstrap:
        groups = [conic.source_image(names[i]) for i in positions]
        for name, (low, high) in zip(conic.CLASSES, scoring.bootstrap_f1(counts, groups, n_resamples=bootstrap)):
            flat[f"dev_{name}_f1_low"], flat[f"dev_{name}_f1_high"] = low, high
    return flat


def main(argv=None):
    """Chooses the threshold on training patches, scores the development split and writes metrics.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", default="run-001")
    parser.add_argument("--artifact-root", default=None, help="defaults to paths.artifact_root()")
    parser.add_argument("--data-dir", default=None,
                        help="folder holding the dataset folders; defaults to the artifacts folder's data/")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    started = time.time()
    # 1. Data: training and development patches only; the held-out test split is never read
    images, labels, names = conic.load_arrays(conic.ensure_data(args.data_dir))
    assignment = conic.load_split(names)
    train_pos = conic.split_indices(names, assignment, "train")
    dev_pos = conic.split_indices(names, assignment, "dev")
    tune_pos = sorted(np.random.default_rng(args.seed).choice(train_pos, TUNE_PATCHES, replace=False).tolist())
    used = sorted(set(tune_pos) | set(dev_pos))
    centres = dict(zip(used, conic.all_centres(labels, used)))
    # 2. Choose the threshold on training patches, then score the development split once
    threshold, table = choose_threshold(images, centres, tune_pos)
    flat = score(images, centres, names, dev_pos, threshold, args.bootstrap)
    metrics = {"exp": "exp-001", "run_id": args.run_id, "model": "haematoxylin_peaks", "threshold": threshold,
               "sigma": SIGMA, "min_distance": MIN_DISTANCE, "tune_patches": len(tune_pos),
               "tune_lymphocyte_f1": table, "dev_patches": len(dev_pos), "seconds": round(time.time() - started, 1),
               **flat}
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    run_dir = paths.run_dir("exp-001", args.run_id, root, target=TARGET)
    run_dir.mkdir(parents=True, exist_ok=True)
    runlib.write_json_atomic(run_dir / "metrics.json", evaluation.to_jsonable(metrics))
    print(json.dumps({k: metrics[k] for k in ("threshold", "dev_mean_f1_target", "dev_mean_f1_all",
                                              "dev_lymphocyte_f1", "dev_lymphocyte_f1_low", "dev_lymphocyte_f1_high")
                      if k in metrics}, indent=1, default=float))
    print(f"wrote {run_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

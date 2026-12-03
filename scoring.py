"""Scoring of detected nucleus centres against labelled centres, with KongNet's CoNIC rule.

The rule (section 3.6.3 of arXiv:2510.23559v2): for each class, predicted and labelled centres of that class are paired
one to one within a radius of 6 pixels, and the true positives, false positives and false negatives are summed over
all images before F1 is computed. The pairing is TIAToolbox's `pair_coordinates` (Hungarian pairing on Euclidean
distance, then pairs further apart than the radius are dropped); tests/test_scoring.py checks it against a copy.

Reads: per-patch arrays of centres, each row (y, x, class index), and the patches' group names for the bootstrap.
Writes or returns: match counts per patch and class, per-class F1, precision, recall and count R squared, the
four-class and six-class mean F1, and bootstrap intervals.
Used by: train.py (development scores), baseline.py and tests/test_scoring.py.
"""
import dataclasses

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import distance

# KongNet's matching radius at 0.5 micrometres per pixel (the standard radius from CellViT).
RADIUS = 6.0
DEFAULT_TARGETS = ("lymphocyte", "plasma", "neutrophil", "eosinophil")


def pair_coordinates(set_a, set_b, radius):
    """Returns (pairing Kx2, unpaired indices of A, unpaired indices of B), exactly as TIAToolbox computes them."""
    set_a = np.asarray(set_a, dtype=float).reshape(-1, 2)
    set_b = np.asarray(set_b, dtype=float).reshape(-1, 2)
    cost = distance.cdist(set_a, set_b, metric="euclidean")
    rows, cols = linear_sum_assignment(cost)
    close = cost[rows, cols] <= radius  # Hungarian pairs further apart than the radius do not count
    paired_a, paired_b = rows[close], cols[close]
    pairing = np.concatenate([paired_a[:, None], paired_b[:, None]], axis=-1)
    return pairing, np.delete(np.arange(len(set_a)), paired_a), np.delete(np.arange(len(set_b)), paired_b)


def count_matches(true_points, pred_points, radius=RADIUS):
    """Returns (tp, fp, fn) for one image and one class, given (y, x) arrays of labelled and predicted centres."""
    pairing, unpaired_true, unpaired_pred = pair_coordinates(true_points, pred_points, radius)
    return len(pairing), len(unpaired_pred), len(unpaired_true)


def f1_from_counts(tp, fp, fn):
    """Returns 2tp / (2tp + fp + fn), or NaN when there is nothing to score."""
    denominator = 2 * tp + fp + fn
    return float("nan") if denominator == 0 else 2 * tp / denominator


@dataclasses.dataclass(frozen=True)
class PatchCounts:
    """Per-patch results: matches (P, C, 3) holds tp, fp, fn; counts (P, C, 2) holds the true and predicted counts."""

    matches: np.ndarray
    counts: np.ndarray


def score_patches(true_list, pred_list, n_classes=6, radius=RADIUS):
    """Returns PatchCounts for lists of (N, 3) centre arrays, one labelled and one predicted array per patch."""
    if len(true_list) != len(pred_list):
        raise ValueError(f"{len(true_list)} labelled patches but {len(pred_list)} predicted patches")
    matches = np.zeros((len(true_list), n_classes, 3), dtype=np.int64)
    counts = np.zeros((len(true_list), n_classes, 2), dtype=np.int64)
    for p, (true, pred) in enumerate(zip(true_list, pred_list)):
        true = np.asarray(true, dtype=float).reshape(-1, 3)
        pred = np.asarray(pred, dtype=float).reshape(-1, 3)
        for c in range(n_classes):
            # Each class is scored on its own: a right place with the wrong class is a miss and a false alarm
            t, q = true[true[:, 2] == c, :2], pred[pred[:, 2] == c, :2]
            matches[p, c] = count_matches(t, q, radius)
            counts[p, c] = (len(t), len(q))
    return PatchCounts(matches, counts)


def r2(true_counts, pred_counts):
    """Returns the coefficient of determination of predicted against true counts, as CoNIC scores counting."""
    true_counts = np.asarray(true_counts, dtype=float)
    pred_counts = np.asarray(pred_counts, dtype=float)
    spread = ((true_counts - true_counts.mean()) ** 2).sum()
    if spread == 0:
        return float("nan")
    return float(1 - ((pred_counts - true_counts) ** 2).sum() / spread)


def summarise(patch_counts, class_names, target_classes=DEFAULT_TARGETS):
    """Returns per-class tp, fp, fn, F1, precision, recall and count R squared, pooled over all patches, and the means."""
    totals = patch_counts.matches.sum(axis=0)
    per_class = {}
    for c, name in enumerate(class_names):
        tp, fp, fn = (int(v) for v in totals[c])
        per_class[name] = {
            "tp": tp, "fp": fp, "fn": fn, "f1": f1_from_counts(tp, fp, fn),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "count_r2": r2(patch_counts.counts[:, c, 0], patch_counts.counts[:, c, 1]),
        }
    targets = [n for n in target_classes if n in per_class]
    return {
        "per_class": per_class,
        "mean_f1_target": float(np.mean([per_class[n]["f1"] for n in targets])) if targets else float("nan"),
        "mean_f1_all": float(np.mean([v["f1"] for v in per_class.values()])),
    }


def bootstrap_f1(patch_counts, groups, n_resamples=1000, seed=0, level=0.95):
    """Returns one (low, high) F1 interval per class from resampling whole groups (source images) with replacement."""
    groups = np.asarray(groups)
    names = sorted(set(groups.tolist()))
    # Sum the match counts of each group once, so each resample only adds group totals
    per_group = np.stack([patch_counts.matches[groups == g].sum(axis=0) for g in names])
    rng = np.random.default_rng(seed)
    f1s = np.empty((n_resamples, per_group.shape[1]))
    for r in range(n_resamples):
        total = per_group[rng.integers(0, len(names), len(names))].sum(axis=0)
        f1s[r] = [f1_from_counts(*total[c]) for c in range(per_group.shape[1])]
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(f1s, tail, axis=0), np.nanpercentile(f1s, 100 - tail, axis=0)
    return [(float(lo), float(hi)) for lo, hi in zip(low, high)]

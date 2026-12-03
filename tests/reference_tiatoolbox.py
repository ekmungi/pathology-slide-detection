"""TIAToolbox's own point-pairing and detection F1 functions, copied so the tests can check scoring.py against them.

Copied verbatim (docstrings shortened) from tiatoolbox/utils/metrics.py on its develop branch, read on 2026-12-03 at
https://raw.githubusercontent.com/TissueImageAnalytics/tiatoolbox/develop/tiatoolbox/utils/metrics.py .
TIAToolbox is BSD 3-Clause licensed, copyright the TIA Centre, University of Warwick. KongNet's CoNIC evaluation pairs
predicted and labelled centres within 6 pixels following CellViT, which uses this pairing.

Reads: two Nx2 coordinate arrays and a radius.
Writes or returns: the pairing and the unpaired indices; the F1 of one image.
Used by: tests/test_scoring.py only.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import distance


def pair_coordinates(set_a, set_b, radius):
    """Find optimal unique pairing between two sets of coordinates (TIAToolbox, verbatim body)."""
    # * Euclidean distance as the cost matrix
    pair_distance = distance.cdist(set_a, set_b, metric="euclidean")

    # * Munkres pairing with scipy library
    # The algorithm return (row indices, matched column indices) if
    # there is multiple same cost in a row, index of first occurrence is
    # return, thus the unique pairing is ensured.
    indices_a, paired_indices_b = linear_sum_assignment(pair_distance)

    # Extract the paired cost and remove instances outside designated
    # radius.
    pair_cost = pair_distance[indices_a, paired_indices_b]

    paired_a = indices_a[pair_cost <= radius]
    paired_b = paired_indices_b[pair_cost <= radius]

    pairing = np.concatenate([paired_a[:, None], paired_b[:, None]], axis=-1)
    unpaired_a = np.delete(np.arange(set_a.shape[0]), paired_a)
    unpaired_b = np.delete(np.arange(set_b.shape[0]), paired_b)
    return pairing, unpaired_a, unpaired_b


def f1_detection(true, pred, radius):
    """Calculate the F1-score for predicted set of coordinates (TIAToolbox, verbatim body)."""
    (paired_true, unpaired_true, unpaired_pred) = pair_coordinates(true, pred, radius)

    tp = len(paired_true)
    fp = len(unpaired_pred)
    fn = len(unpaired_true)
    return tp / (tp + 0.5 * fp + 0.5 * fn)

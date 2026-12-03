"""Scores for plaque detection: the VACVPlaque paper's IoU-based AP and IoU_R, centre-matched F1, and per-well counts.

The paper (De et al., Scientific Data 2025, equations 5 and 6) matches true and predicted plaque outlines one to one
when their overlap (IoU) is at least tau, then reports per image AP(tau) = TP / (TP + FP + FN) and
IoU_R(tau) = (sum of the IoU of matched pairs) / (number of true plaques), averaged over images. The matching follows
StarDist's `matching` function, which the paper's code builds on: an optimal assignment that first maximises the
number of pairs with IoU >= tau and then their IoU.

Reads: integer label images (0 = background) of true and predicted plaques and wells, and (y, x) centre arrays.
Writes or returns: plain numbers and dicts.
Used by: plaques/evaluate.py and tests/test_plaques_metrics.py.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import scoring

TAUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def iou_matrix(true_labels, pred_labels):
    """Returns the (n_true, n_pred) IoU matrix of two label images; labels need not be consecutive."""
    t_ids, t_inv = np.unique(true_labels, return_inverse=True)
    p_ids, p_inv = np.unique(pred_labels, return_inverse=True)
    # Position 0 is background when the label 0 is present; the joint histogram counts every pair of labels once
    joint = np.bincount(t_inv.ravel() * len(p_ids) + p_inv.ravel(), minlength=len(t_ids) * len(p_ids))
    joint = joint.reshape(len(t_ids), len(p_ids)).astype(np.float64)
    t_keep, p_keep = t_ids != 0, p_ids != 0
    inter = joint[np.ix_(t_keep, p_keep)]
    t_area = joint.sum(axis=1)[t_keep][:, None]
    p_area = joint.sum(axis=0)[p_keep][None, :]
    union = t_area + p_area - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _assign(sub, tau):
    """Returns the matched IoU values of one block: most pairs with IoU >= tau first, then the largest IoU."""
    # Each qualifying pair is worth 1; its IoU, scaled below 1 in total, only breaks ties between equal pair counts
    cost = -(sub >= tau).astype(np.float64) - sub / (2 * max(sub.shape))
    r, c = linear_sum_assignment(cost)
    values = sub[r, c]
    return values[values >= tau]


def match(iou, tau):
    """Returns the IoU values of the matched pairs at threshold tau (one to one, at most one pair per object)."""
    rows, cols = np.nonzero(iou >= tau) if iou.size else (np.zeros(0, int), np.zeros(0, int))
    if len(rows) == 0:
        return np.zeros(0)
    if tau > 0.5:
        return iou[rows, cols]  # an overlap above one half pairs each object with at most one other, so no choice exists
    # Below one half an object can qualify with several others: solve the assignment separately in each group of
    # objects linked by qualifying pairs, which is exact and far faster than one assignment over thousands of plaques
    n_true = iou.shape[0]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols + n_true)), shape=(n_true + iou.shape[1],) * 2)
    _, component = connected_components(graph, directed=False)
    edge_group = component[rows]
    order = np.argsort(edge_group, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(edge_group[order]) != 0])
    values = []
    for edges in np.split(order, starts[1:]):
        r_idx, c_idx = np.unique(rows[edges]), np.unique(cols[edges])
        if len(r_idx) == 1 and len(c_idx) == 1:
            values.append(iou[r_idx, c_idx])
        else:
            values.append(_assign(iou[np.ix_(r_idx, c_idx)], tau))
    return np.concatenate(values)


def image_scores(true_labels, pred_labels, taus=TAUS):
    """Returns {tau: (tp, fp, fn, iou_sum)} for one image."""
    iou = iou_matrix(true_labels, pred_labels)
    n_true, n_pred = iou.shape
    out = {}
    for tau in taus:
        matched = match(iou, tau)
        out[tau] = (len(matched), n_pred - len(matched), n_true - len(matched), float(matched.sum()))
    return out


def summarise_ap(per_image, taus=TAUS):
    """Returns per-tau AP and IoU_R averaged over images (the paper's way) and pooled over all images.

    An image with no true and no predicted plaques has no AP and is left out of the average.
    """
    result = {}
    for tau in taus:
        rows = np.array([img[tau] for img in per_image], dtype=np.float64).reshape(-1, 4)
        tp, fp, fn, iou_sum = rows.T
        denom = tp + fp + fn
        valid = denom > 0
        n_true = tp + fn
        result[tau] = {
            "ap_mean": float(np.mean(tp[valid] / denom[valid])) if valid.any() else float("nan"),
            "iou_r_mean": float(np.mean(iou_sum[n_true > 0] / n_true[n_true > 0])) if (n_true > 0).any() else float("nan"),
            "ap_pooled": float(tp.sum() / denom.sum()) if denom.sum() else float("nan"),
            "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
        }
    return result


def centre_counts(true_points, pred_points, radius):
    """Returns (tp, fp, fn) for one image with one-to-one centre matching within `radius` pixels."""
    return scoring.count_matches(true_points, pred_points, radius)


def per_well_counts(well_labels, true_points, pred_points):
    """Returns an (n_wells, 2) array of true and predicted plaque counts, each plaque assigned to the well under its centre."""
    n = int(well_labels.max())
    counts = np.zeros((n, 2), dtype=np.int64)
    for column, points in enumerate((true_points, pred_points)):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(points) == 0 or n == 0:
            continue
        ys = np.clip(np.rint(points[:, 0]).astype(int), 0, well_labels.shape[0] - 1)
        xs = np.clip(np.rint(points[:, 1]).astype(int), 0, well_labels.shape[1] - 1)
        wells = well_labels[ys, xs]
        counts[:, column] = np.bincount(wells, minlength=n + 1)[1:n + 1]
    return counts


def count_errors(counts):
    """Returns the per-well count error summary for an (n, 2) array of true and predicted counts."""
    counts = np.asarray(counts, dtype=np.float64).reshape(-1, 2)
    true, pred = counts[:, 0], counts[:, 1]
    if len(true) == 0:
        return {"wells": 0}
    err = pred - true
    pearson = float(np.corrcoef(true, pred)[0, 1]) if len(true) > 1 and true.std() > 0 and pred.std() > 0 else float("nan")
    return {"wells": int(len(true)), "mae": float(np.abs(err).mean()), "median_abs_error": float(np.median(np.abs(err))),
            "mean_error": float(err.mean()), "relative_error": float(np.abs(err).sum() / max(true.sum(), 1.0)),
            "ratio": float(pred.sum() / max(true.sum(), 1.0)), "pearson_r": pearson}

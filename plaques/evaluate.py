"""Scores a plaque model on whole photos: the paper's AP and IoU_R, centre F1 and the per-well count error.

Whole photos are scored (not crops), at the network's working scale, with the decoding of plaques/detector.py, so the
numbers describe what the viewer will show. The centre-matching radius is given in full-resolution photo pixels.

Reads: a network, prepared photo dicts (plaques/vacv.py) and the decoding settings.
Writes or returns: a flat {name: number} dict such as dev_ap_0.5; tune_decoding returns the chosen settings.
Used by: plaques/train.py (development scores and the decoding choice), plaques/report.py and
tests/test_plaques_train.py.
"""
import itertools

import numpy as np

from plaques import detector, metrics

# The centre-matching radius in full-resolution pixels: 10 pixels is half the median plaque diameter (19 pixels), so a
# predicted centre counts when it falls inside the inner part of the true plaque.
RADIUS_FULL = 10.0
TRAIN_TAUS = (0.5,)          # scored every few epochs (about 1.5 s a photo); 0.1 to 0.9 are scored at the end
# The decoding grid tried on the development split once training ends.
# 12 settings at about 1.2 s a photo keep the search near 9 minutes on 36 photos; the area threshold stays at 0.5.
GRID = {"threshold_logit": (-1.0, -0.5, 0.0, 0.5), "min_distance": (1, 2, 3)}


def predict_all(net, items, device, amp=True):
    """Returns the float16 logits (3, H, W) of every photo, kept so decoding can be tried many times without the network."""
    return [detector.predict_maps(net, item["image"], device, amp=amp).astype(np.float16) for item in items]


def score_decoded(item, out, radius, taus, wells=True):
    """Returns the per-photo raw counts of decoded output against one photo's labels, both at the same pixel scale.

    item holds plaque_labels, well_labels and centres; out holds ys, xs, plaque_labels and well_labels; radius is the
    centre-matching radius in that scale's pixels. The result has AP tuples per tau, centre tp/fp/fn, per-well counts
    and (with wells) the well AP tuples.
    """
    pred_points = np.stack([out["ys"], out["xs"]], axis=1).astype(np.float32)
    return {"ap": metrics.image_scores(item["plaque_labels"], out["plaque_labels"], taus),
            "centre": metrics.centre_counts(item["centres"], pred_points, radius),
            "wells": metrics.per_well_counts(item["well_labels"], item["centres"], pred_points),
            "well_ap": metrics.image_scores(item["well_labels"], out["well_labels"], (0.5,)) if wells else None}


def score_photo(item, logits, settings, taus, scale, wells=True):
    """Returns the per-photo raw counts (see score_decoded) of one photo's logits decoded with `settings`."""
    out = detector.decode(logits.astype(np.float32), settings, wells=wells)
    return score_decoded(item, out, RADIUS_FULL * scale, taus, wells)


def summarise(per_photo, taus, prefix):
    """Returns the flat scores from the per-photo raw counts."""
    flat = {}
    for tau, values in metrics.summarise_ap([p["ap"] for p in per_photo], taus).items():
        for key in ("ap_mean", "iou_r_mean", "ap_pooled"):
            flat[f"{prefix}_{key.replace('_mean', '')}_{tau}"] = values[key]
    tp, fp, fn = np.sum([p["centre"] for p in per_photo], axis=0)
    flat[f"{prefix}_precision"] = tp / (tp + fp) if tp + fp else float("nan")
    flat[f"{prefix}_recall"] = tp / (tp + fn) if tp + fn else float("nan")
    flat[f"{prefix}_f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    flat.update({f"{prefix}_tp": int(tp), f"{prefix}_fp": int(fp), f"{prefix}_fn": int(fn)})
    counts = np.concatenate([p["wells"] for p in per_photo]) if per_photo else np.zeros((0, 2))
    flat.update({f"{prefix}_count_{k}": v for k, v in metrics.count_errors(counts).items()})
    if per_photo and per_photo[0]["well_ap"] is not None:
        flat[f"{prefix}_well_ap_0.5"] = metrics.summarise_ap([p["well_ap"] for p in per_photo], (0.5,))[0.5]["ap_mean"]
    return flat


def score_logits(items, logits, settings, taus=TRAIN_TAUS, prefix="dev", wells=True):
    """Returns the flat scores of already computed logits under one decoding setting."""
    scale = float({**detector.DEFAULTS, **(settings or {})}["scale"])
    return summarise([score_photo(i, l, settings, taus, scale, wells) for i, l in zip(items, logits)], taus, prefix)


def score_model(net, items, device, settings=None, taus=TRAIN_TAUS, prefix="dev", amp=True):
    """Returns the flat scores of the network on whole photos."""
    return score_logits(items, predict_all(net, items, device, amp), settings, taus, prefix)


def tune_decoding(items, logits, base_settings, grid=GRID, count_band=(0.9, 1.1), say=print):
    """Returns (settings, scores): the grid setting with the best development AP at 0.5 whose count stays within the band.

    When no setting keeps the count within the band, the best AP at 0.5 is taken and the count is reported as it is.
    """
    trials = []
    for values in itertools.product(*grid.values()):
        settings = {**base_settings, **dict(zip(grid, values))}
        scores = score_logits(items, logits, settings, taus=(0.5,), wells=False)
        trials.append((settings, scores))
    in_band = [t for t in trials if count_band[0] <= t[1]["dev_count_ratio"] <= count_band[1]]
    best = max(in_band or trials, key=lambda t: t[1]["dev_ap_0.5"])
    say(f"decoding: {len(trials)} settings tried, {len(in_band)} within the count band; chose {best[0]}")
    return best

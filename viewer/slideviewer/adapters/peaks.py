"""Turn centre maps into cells, and merge detections that sit on the same cell.

local_peaks finds the peaks of a batch of centre maps on whatever device holds them, so the
graphics card does the search instead of the processor. suppress_close then keeps the most
confident detection within a distance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial import cKDTree


def suppress_close(cells: list[dict], distance: float) -> list[dict]:
    """Return the cells left after dropping any cell closer than distance to a higher-scoring one.

    A cell found by two class heads is one cell; the class with the higher score wins.
    """
    if len(cells) < 2:
        return list(cells)
    ordered = sorted(cells, key=lambda c: c["score"], reverse=True)
    points = np.array([[c["x"], c["y"]] for c in ordered])
    tree = cKDTree(points)
    removed = np.zeros(len(ordered), dtype=bool)
    kept = []
    for index, cell in enumerate(ordered):
        if removed[index]:
            continue
        kept.append(cell)
        for neighbour in tree.query_ball_point(points[index], r=distance - 1e-9):
            if neighbour != index:
                removed[neighbour] = True
    return kept


def local_peaks(logits, classes: Sequence[str], min_distance: int,
                threshold_logit: float | Sequence[float] = 0.0) -> list[list[dict]]:
    """Return the cells of each image in logits, a tensor (B, C, H, W) of centre-map logits.

    A pixel is a cell of class c when it is the largest logit of map c within min_distance pixels
    in every direction and above threshold_logit (0 is probability 0.5), which is one number or
    one number per class in the order of classes. Logits are compared
    rather than probabilities because the float32 sigmoid rounds every logit above about 16.7 to
    exactly 1.0, and that flat top would give several peaks for one nucleus. The score is the
    sigmoid of the peak logit, computed in float64 so that it is not rounded.
    """
    import torch
    import torch.nn.functional as F

    pooled = F.max_pool2d(logits, kernel_size=2 * min_distance + 1, stride=1, padding=min_distance)
    if not isinstance(threshold_logit, (int, float)):  # one per class, broadcast over (B, C, H, W)
        threshold_logit = torch.tensor(threshold_logit, dtype=logits.dtype, device=logits.device).view(1, -1, 1, 1)
    b, c, y, x = ((logits == pooled) & (logits > threshold_logit)).nonzero(as_tuple=True)
    scores = torch.sigmoid(logits[b, c, y, x].double()).cpu().numpy()
    b, c, y, x = (t.cpu().numpy() for t in (b, c, y, x))
    cells: list[list[dict]] = [[] for _ in range(logits.shape[0])]
    for i in range(len(b)):
        cells[b[i]].append({"x": float(x[i]), "y": float(y[i]), "cls": classes[c[i]], "score": float(scores[i])})
    return cells

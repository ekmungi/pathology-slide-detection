"""Merge detections that sit on the same cell: keep the most confident one within a distance."""

from __future__ import annotations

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

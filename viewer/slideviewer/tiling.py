"""Cut a region into overlapping patches, run a model on them in batches, and merge the cells.

Each cell is kept by exactly one patch: the region is split at the middle of every overlap,
so a cell near a patch border is never counted twice and never lost.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

# A batch function takes N patches (N x P x P x 3, uint8 RGB) and returns, for each patch,
# a list of cells {"x", "y", "cls", "score"} in that patch's pixel coordinates.
BatchFn = Callable[[np.ndarray], Sequence[Sequence[dict]]]

# White, like empty glass, so padding beyond the region does not look like tissue.
PAD_VALUE = 255


class Cancelled(Exception):
    """Raised when a run is cancelled between two batches."""


def _origins(length: int, valid: int, stride: int) -> list[int]:
    """Return patch origins along one axis so that the valid parts cover [0, length).

    Origins are in region coordinates of the valid part (the padding offset is added later).
    """
    origins = [0]
    while origins[-1] + valid < length:
        origins.append(origins[-1] + stride)
    return origins


def _bounds(origins: list[int], valid: int) -> list[tuple[float, float]]:
    """Return the slice of the axis each patch owns: split at the middle of each overlap."""
    cuts = [(origins[i + 1] + origins[i] + valid) / 2 for i in range(len(origins) - 1)]
    lows = [-np.inf, *cuts]
    highs = [*cuts, np.inf]
    return list(zip(lows, highs))


def detect_in_patches(
    region: np.ndarray,
    batch_fn: BatchFn,
    patch: int,
    margin: int = 0,
    overlap: int = 0,
    batch_size: int = 8,
    cancel: Callable[[], bool] | None = None,
) -> list[dict]:
    """Run a patch model over a region of any size and return its cells in region pixels.

    Args:
        region: H x W x 3 uint8 RGB image.
        batch_fn: the model, called on batches of patches.
        patch: the patch size the model takes.
        margin: pixels at each patch edge where the model's output is not valid.
        overlap: extra overlap between the valid parts of neighbouring patches.
        batch_size: patches per call to batch_fn.
        cancel: called before each batch; when it returns True, Cancelled is raised. When it
            also has progress(done, total), that is called after each batch.

    Returns:
        Cells {"x", "y", "cls", "score", ...} with x and y in region pixels.
    """
    valid = patch - 2 * margin
    stride = valid - overlap
    if valid <= 0 or stride <= 0:
        raise ValueError(f"patch {patch} too small for margin {margin} and overlap {overlap}")

    height, width = region.shape[:2]
    xs, ys = _origins(width, valid, stride), _origins(height, valid, stride)
    padded = _pad(region, margin, xs[-1] + patch - margin - width, ys[-1] + patch - margin - height)
    x_bounds, y_bounds = _bounds(xs, valid), _bounds(ys, valid)

    jobs = [(i, j) for j in range(len(ys)) for i in range(len(xs))]
    cells: list[dict] = []
    for start in range(0, len(jobs), batch_size):
        if cancel is not None and cancel():
            raise Cancelled()
        chunk = jobs[start : start + batch_size]
        batch = np.stack([padded[ys[j] : ys[j] + patch, xs[i] : xs[i] + patch] for i, j in chunk])
        for (i, j), found in zip(chunk, batch_fn(batch)):
            cells.extend(_keep(found, xs[i] - margin, ys[j] - margin, x_bounds[i], y_bounds[j], width, height))
        report = getattr(cancel, "progress", None)  # the server's cancel function also takes progress
        if report is not None:
            report(min(start + batch_size, len(jobs)), len(jobs))
    return cells


def _pad(region: np.ndarray, margin: int, right: int, bottom: int) -> np.ndarray:
    """Pad the region with white: margin on the left and top, enough on the right and bottom."""
    widths = ((margin, max(bottom, 0)), (margin, max(right, 0)), (0, 0))
    return np.pad(region, widths, mode="constant", constant_values=PAD_VALUE)


def _keep(
    found: Sequence[dict],
    dx: int,
    dy: int,
    x_bound: tuple[float, float],
    y_bound: tuple[float, float],
    width: int,
    height: int,
) -> list[dict]:
    """Shift a patch's cells into region pixels and keep those this patch owns."""
    kept = []
    for cell in found:
        x, y = cell["x"] + dx, cell["y"] + dy
        if x_bound[0] <= x < x_bound[1] and y_bound[0] <= y < y_bound[1] and 0 <= x < width and 0 <= y < height:
            kept.append({**cell, "x": float(x), "y": float(y)})
    return kept

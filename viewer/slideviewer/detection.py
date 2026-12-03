"""Run a detector on a region of an image and return the cells in slide pixels, with counts."""

from __future__ import annotations

import time
from collections.abc import Callable

from slideviewer.adapters import accepts_cancel
from slideviewer.images import ImageSource

# About 4,096 x 4,096 pixels at the model's resolution (2 x 2 mm at 0.5 µm per pixel). KongNet
# takes about 5 s per mm² on an RTX 2080 Ti, so the largest region takes about 20 s.
MAX_PIXELS = 4096 * 4096

# Pixels of tissue read around the region at the model's resolution, so that cells on the
# region's edge are judged with their neighbours in view; cells found there are dropped.
CONTEXT = 32


class RegionTooLarge(ValueError):
    """The region would take too long; the message says the largest size allowed."""


def detect_region(
    source: ImageSource,
    detector,
    x: int,
    y: int,
    w: int,
    h: int,
    cancel: Callable[[], bool] | None = None,
    max_pixels: int = MAX_PIXELS,
) -> dict:
    """Detect cells in the rectangle (x, y, w, h), given in full-resolution slide pixels.

    Returns {"cells", "counts", "area_mm2", "seconds", "region"}. Each cell is
    {"x", "y", "cls", "score"} in slide pixels. Raises ValueError when the rectangle misses the
    image, RegionTooLarge when it exceeds max_pixels at the model's resolution, and
    tiling.Cancelled when a newer run cancels this one.
    """
    started = time.perf_counter()
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(source.width, int(x + w)), min(source.height, int(y + h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("The selected region lies outside the image. Select a region on the tissue.")

    factor = detector.mpp / source.mpp
    model_pixels = (x1 - x0) / factor * (y1 - y0) / factor
    if model_pixels > max_pixels:
        side_mm = (max_pixels**0.5) * detector.mpp / 1000
        raise RegionTooLarge(f"This region is too large for one run. Select at most about {side_mm:.1f} × {side_mm:.1f} mm, "
                             "or zoom in and use the visible area.")

    stage = getattr(cancel, "stage", None)  # the server's cancel function also reports stages
    if stage is not None:
        stage("reading")
    margin = round(CONTEXT * factor)
    left, top = x0 - margin, y0 - margin
    width, height = x1 - x0 + 2 * margin, y1 - y0 + 2 * margin
    region = source.read(left, top, width, height, target_mpp=detector.mpp)
    scale_x, scale_y = width / region.shape[1], height / region.shape[0]

    if stage is not None:
        stage("finding")
    found = detector.detect(region, cancel=cancel) if accepts_cancel(detector) else detector.detect(region)
    cells = []
    for cell in found:
        # A model reports the pixel that holds the centre; its middle is half a pixel further.
        sx, sy = left + (cell["x"] + 0.5) * scale_x, top + (cell["y"] + 0.5) * scale_y
        if x0 <= sx < x1 and y0 <= sy < y1:
            cells.append({"x": round(sx, 1), "y": round(sy, 1), "cls": cell["cls"], "score": round(float(cell["score"]), 3)})

    return {
        "cells": cells,
        "counts": count_cells(cells, detector.classes),
        "area_mm2": (x1 - x0) * source.mpp / 1000 * (y1 - y0) * source.mpp / 1000,
        "seconds": round(time.perf_counter() - started, 3),
        "region": [x0, y0, x1 - x0, y1 - y0],
    }


def count_cells(cells: list[dict], classes) -> dict:
    """Count cells per class, listing every class of the model even when its count is zero."""
    counts = {name: 0 for name in classes}
    for cell in cells:
        counts[cell["cls"]] = counts.get(cell["cls"], 0) + 1
    return counts

"""The tile-and-merge helper must find every cell exactly once, whatever the region size."""

import numpy as np
import pytest

from slideviewer.tiling import Cancelled, detect_in_patches


def dot_region(width, height, n, seed=0):
    """A white region with n single black pixels at known, distinct positions."""
    rng = np.random.default_rng(seed)
    region = np.full((height, width, 3), 255, dtype=np.uint8)
    points = set()
    while len(points) < n:
        points.add((int(rng.integers(0, width)), int(rng.integers(0, height))))
    for x, y in points:
        region[y, x] = 0
    return region, points


def black_pixel_model(margin):
    """A stand-in model: reports each black pixel, but only inside the patch's valid area."""

    def batch_fn(patches):
        results = []
        for patch in patches:
            size = patch.shape[0]
            cells = []
            for y, x in np.argwhere(patch[:, :, 0] == 0):
                if margin <= x < size - margin and margin <= y < size - margin:
                    cells.append({"x": float(x), "y": float(y), "cls": "dot", "score": 1.0})
            results.append(cells)
        return results

    return batch_fn


@pytest.mark.parametrize("width,height", [(100, 80), (256, 256), (700, 530), (1030, 257)])
@pytest.mark.parametrize("margin,overlap", [(0, 0), (0, 24), (46, 0), (16, 16)])
def test_every_cell_found_exactly_once(width, height, margin, overlap):
    region, points = dot_region(width, height, n=60)
    cells = detect_in_patches(
        region, black_pixel_model(margin), patch=256, margin=margin, overlap=overlap, batch_size=3
    )
    found = [(int(c["x"]), int(c["y"])) for c in cells]
    assert len(found) == len(set(found)), "a cell was reported twice"
    assert set(found) == points


def test_cancel_stops_between_batches():
    region, _ = dot_region(1024, 1024, n=10)
    calls = []

    def batch_fn(patches):
        calls.append(len(patches))
        return [[] for _ in patches]

    with pytest.raises(Cancelled):
        detect_in_patches(region, batch_fn, patch=256, batch_size=2, cancel=lambda: len(calls) >= 1)
    assert len(calls) == 1


def test_rejects_margin_too_large():
    region, _ = dot_region(300, 300, n=1)
    with pytest.raises(ValueError):
        detect_in_patches(region, black_pixel_model(0), patch=256, margin=128)

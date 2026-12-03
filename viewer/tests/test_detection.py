"""A run on a region: cells come back in slide pixels, inside the region, with counts per class."""

import json
import threading
import time

import numpy as np
import pytest
from PIL import Image

from slideviewer.detection import RegionTooLarge, detect_region
from slideviewer.images import ImageSource
from slideviewer.runs import RunManager
from slideviewer.tiling import Cancelled


class PointModel:
    """A stand-in model that reports the centre of each black dot, as the class 'lymphocyte'."""

    mpp = 0.5
    classes = ["lymphocyte", "plasma"]

    def detect(self, region, cancel=None):
        ys, xs = np.nonzero(region[:, :, 0] < 60)
        return [{"x": float(x), "y": float(y), "cls": "lymphocyte", "score": 0.8} for x, y in zip(xs, ys)]


def slide_with_dots(tmp_path, mpp=0.25):
    """A 0.25 µm-per-pixel picture with 2x2 black dots at known slide positions."""
    pixels = np.full((800, 800, 3), 240, dtype=np.uint8)
    dots = [(100, 100), (300, 420), (602, 250), (700, 700)]
    for x, y in dots:
        pixels[y : y + 2, x : x + 2] = 0
    Image.fromarray(pixels).save(tmp_path / "s.png")
    (tmp_path / "s.png.json").write_text(json.dumps({"mpp": mpp}))
    return ImageSource.open(tmp_path / "s.png"), dots


def test_cells_map_back_to_slide_pixels_and_stay_inside_the_region(tmp_path):
    source, dots = slide_with_dots(tmp_path)
    result = detect_region(source, PointModel(), 50, 50, 600, 600)
    found = sorted((round(c["x"]), round(c["y"])) for c in result["cells"])
    inside = [(x, y) for x, y in dots if 50 <= x < 650 and 50 <= y < 650]
    assert len(found) == len(inside)
    for (fx, fy), (dx, dy) in zip(found, sorted(inside)):
        assert abs(fx - dx) <= 2 and abs(fy - dy) <= 2


def test_counts_and_area(tmp_path):
    source, _ = slide_with_dots(tmp_path)
    result = detect_region(source, PointModel(), 0, 0, 800, 800)
    assert result["counts"] == {"lymphocyte": 4, "plasma": 0}
    assert result["area_mm2"] == pytest.approx(0.2 * 0.2)
    assert result["seconds"] >= 0


def test_region_is_clipped_to_the_image(tmp_path):
    source, _ = slide_with_dots(tmp_path)
    result = detect_region(source, PointModel(), 500, 500, 5000, 5000)
    assert result["region"] == [500, 500, 300, 300]


def test_region_outside_the_image_is_rejected(tmp_path):
    source, _ = slide_with_dots(tmp_path)
    with pytest.raises(ValueError):
        detect_region(source, PointModel(), 900, 900, 50, 50)


def test_too_large_region_is_rejected(tmp_path):
    source, _ = slide_with_dots(tmp_path)
    with pytest.raises(RegionTooLarge):
        detect_region(source, PointModel(), 0, 0, 800, 800, max_pixels=100 * 100)


def test_new_run_cancels_the_running_one():
    manager = RunManager()
    started = threading.Event()
    outcome = {}

    def slow(cancel):
        started.set()
        for _ in range(200):
            if cancel():
                raise Cancelled()
            time.sleep(0.01)
        return "finished"

    def first():
        try:
            outcome["first"] = manager.run(slow)
        except Cancelled:
            outcome["first"] = "cancelled"

    thread = threading.Thread(target=first)
    thread.start()
    started.wait(2)
    outcome["second"] = manager.run(lambda cancel: "second done")
    thread.join(5)
    assert outcome == {"first": "cancelled", "second": "second done"}

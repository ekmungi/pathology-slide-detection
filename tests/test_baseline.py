"""Tests for baseline.py: the haematoxylin map, the peak detector and the threshold choice."""
import numpy as np
import pytest

import baseline


def nuclei_image(points, size=64):
    """Returns a pale pink image with a dark purple disk of radius 4 at each (y, x) point."""
    image = np.full((size, size, 3), (235, 215, 225), dtype=np.uint8)
    yy, xx = np.mgrid[:size, :size]
    for y, x in points:
        image[(yy - y) ** 2 + (xx - x) ** 2 <= 16] = (70, 40, 130)
    return image


def test_haematoxylin_is_higher_on_nuclei_than_on_background():
    image = nuclei_image([(32, 32)])
    h = baseline.haematoxylin(image)
    assert h[32, 32] > 0.3 > h[2, 2]


def test_detect_finds_each_nucleus_once_and_calls_it_a_lymphocyte():
    points = [(12, 12), (12, 50), (40, 30)]
    found = baseline.detect(nuclei_image(points), threshold=0.2)
    assert len(found) == 3
    assert set(found[:, 2].tolist()) == {baseline.LYMPHOCYTE}
    for y, x in points:
        assert np.min(np.hypot(found[:, 0] - y, found[:, 1] - x)) <= 1


def test_choose_threshold_prefers_a_threshold_that_finds_the_nuclei():
    points = [[(12, 12), (40, 40)], [(20, 44)]]
    images = np.stack([nuclei_image(p) for p in points])
    centres = [np.array([[y, x, baseline.LYMPHOCYTE] for y, x in p], dtype=np.float32) for p in points]
    best, table = baseline.choose_threshold(images, centres, [0, 1], thresholds=(0.01, 0.2, 5.0))
    assert best == 0.2 and table[0.2] == 1.0
    assert table[5.0] == 0.0  # nothing found: every nucleus is a miss, so F1 is 0, not undefined


def test_choose_threshold_refuses_no_patches():
    with pytest.raises(ValueError):
        baseline.choose_threshold(np.zeros((1, 8, 8, 3), np.uint8), [None], [])

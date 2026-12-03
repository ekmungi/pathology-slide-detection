"""Finding peaks in centre maps, and merging two detections of the same cell."""

import pytest

from slideviewer.adapters.peaks import local_peaks, suppress_close


def cell(x, y, cls, score):
    return {"x": x, "y": y, "cls": cls, "score": score}


def test_close_detections_keep_the_most_confident_class():
    kept = suppress_close([cell(10, 10, "plasma", 0.6), cell(12, 11, "lymphocyte", 0.9)], distance=5)
    assert [c["cls"] for c in kept] == ["lymphocyte"]


def test_distant_detections_are_all_kept():
    kept = suppress_close([cell(10, 10, "plasma", 0.6), cell(30, 10, "lymphocyte", 0.9)], distance=5)
    assert len(kept) == 2


def test_empty_and_single_inputs():
    assert suppress_close([], 5) == []
    assert len(suppress_close([cell(1, 1, "a", 0.5)], 5)) == 1


@pytest.mark.slow  # imports PyTorch
def test_local_peaks_keep_one_peak_per_window_at_kongnet_spacing():
    """At KongNet's 5-pixel spacing a weaker value 4 pixels away is dropped and one 6 pixels away is kept."""
    import torch

    logits = torch.full((1, 1, 30, 30), -10.0)
    logits[0, 0, 10, 10] = 3.0
    logits[0, 0, 10, 14] = 2.0   # 4 pixels from a stronger value: not a peak
    logits[0, 0, 16, 10] = 1.0   # 6 pixels below, clear of both: a peak of its own
    logits[0, 0, 20, 20] = -0.5  # below probability 0.5
    cells = local_peaks(logits, ["a"], min_distance=5)[0]
    assert sorted((c["x"], c["y"]) for c in cells) == [(10.0, 10.0), (10.0, 16.0)]

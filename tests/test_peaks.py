"""Merging two detections of the same cell."""

from slideviewer.adapters.peaks import suppress_close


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

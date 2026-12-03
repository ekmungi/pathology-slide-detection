"""Finding model folders, loading a model through the adapter, and the built-in stand-in model."""

import json

import numpy as np
from skimage.draw import disk

from slideviewer.adapters import list_models, load_detector

CUSTOM_DETECTOR = '''
class Detector:
    def load(self, folder, device):
        self.folder = folder

    def detect(self, region):
        return [{"x": 1.0, "y": 2.0, "cls": "lymphocyte", "score": 0.9}]
'''


def nuclei_picture(centres, size=(400, 400), radius=5):
    """Pink tissue with dark purple discs, a rough stand-in for nuclei in H&E."""
    pixels = np.full((*size, 3), (232, 182, 212), dtype=np.uint8)
    for x, y in centres:
        rr, cc = disk((y, x), radius, shape=size)
        pixels[rr, cc] = (70, 40, 140)
    return pixels


def grid_centres(step=40, start=20, stop=380):
    return [(x, y) for x in range(start, stop, step) for y in range(start, stop, step)]


def test_builtin_model_is_always_listed(tmp_path):
    ids = {spec.id: spec for spec in list_models(tmp_path)}
    assert ids["classic"].available


def test_community_cards_are_listed_but_unavailable_without_weights(tmp_path):
    ids = {spec.id: spec for spec in list_models(tmp_path)}
    assert not ids["kongnet-conic"].available
    assert "lymphocyte" in ids["kongnet-conic"].target_classes


def test_own_model_folder_plugs_in_without_code_change(tmp_path):
    folder = tmp_path / "my-detector"
    folder.mkdir()
    (folder / "detector.py").write_text(CUSTOM_DETECTOR)
    (folder / "model.json").write_text(
        json.dumps({"name": "My detector", "adapter": "detector.py:Detector", "mpp": 0.5,
                    "classes": ["lymphocyte", "plasma"], "target_classes": ["lymphocyte"]})
    )
    spec = {s.id: s for s in list_models(tmp_path)}["my-detector"]
    detector = load_detector(spec, device="cpu")
    assert detector.detect(np.zeros((8, 8, 3), np.uint8))[0]["cls"] == "lymphocyte"


def test_broken_model_folder_is_reported_not_fatal(tmp_path):
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "model.json").write_text("{not json")
    spec = {s.id: s for s in list_models(tmp_path)}["broken"]
    assert not spec.available and spec.error


def test_classic_finds_dark_nuclei():
    centres = grid_centres()
    detector = load_detector({s.id: s for s in list_models(None)}["classic"], device="cpu")
    cells = detector.detect(nuclei_picture(centres))
    assert abs(len(cells) - len(centres)) <= 2
    nearest = min(abs(c["x"] - 60) + abs(c["y"] - 100) for c in cells)
    assert nearest <= 3


def test_classic_finds_nothing_on_empty_glass():
    detector = load_detector({s.id: s for s in list_models(None)}["classic"], device="cpu")
    assert detector.detect(np.full((300, 300, 3), 250, np.uint8)) == []

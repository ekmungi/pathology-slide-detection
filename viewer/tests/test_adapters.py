"""Finding model folders, loading a model through the adapter, and the built-in stand-in model."""

import json

import numpy as np
import pytest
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


def plaque_folder(tmp_path, **extra):
    """A model folder for a task counted in pixels, with extra model.json keys."""
    folder = tmp_path / "plaques"
    folder.mkdir()
    (folder / "detector.py").write_text(CUSTOM_DETECTOR)
    card = {"adapter": "detector.py:Detector", "mpp": 1.0, "classes": ["plaque"], "task": "viral-plaques", **extra}
    (folder / "model.json").write_text(json.dumps(card))
    return {s.id: s for s in list_models(tmp_path)}["plaques"]


def test_model_names_its_count_and_its_units(tmp_path):
    spec = plaque_folder(tmp_path, count_label="plaques", units="pixels")
    assert spec.available
    assert spec.public()["count_label"] == "plaques"
    assert spec.public()["units"] == "pixels"


def test_model_without_count_label_or_units_keeps_the_old_meaning(tmp_path):
    spec = plaque_folder(tmp_path)
    assert spec.public()["count_label"] == ""  # the page picks the noun from the target classes
    assert spec.public()["units"] == "micrometres"


def test_unknown_units_are_reported_not_fatal(tmp_path):
    spec = plaque_folder(tmp_path, units="furlongs")
    assert not spec.available and "units" in spec.error


def test_a_task_name_that_is_not_a_plain_folder_name_is_refused(tmp_path):
    """The task names a folder under data/, so it may not climb out of it."""
    spec = plaque_folder(tmp_path, task="../../outside")
    assert not spec.available and "task" in spec.error


def test_broken_model_folder_is_reported_not_fatal(tmp_path):
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "model.json").write_text("{not json")
    spec = {s.id: s for s in list_models(tmp_path)}["broken"]
    assert not spec.available and spec.error


def test_model_files_outside_the_folder_are_refused(tmp_path):
    # model.json must not point the viewer at code or weights elsewhere on the disk
    (tmp_path / "elsewhere.py").write_text(CUSTOM_DETECTOR)
    cards = {
        "climbs-out": {"adapter": "../elsewhere.py:Detector"},
        "absolute": {"adapter": f"{(tmp_path / 'elsewhere.py').as_posix()}:Detector"},
        "weights-out": {"adapter": "detector.py:Detector", "weights": "../w.pt"},
    }
    for name, card in cards.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "detector.py").write_text(CUSTOM_DETECTOR)
        (folder / "model.json").write_text(json.dumps({**card, "mpp": 0.5, "classes": ["lymphocyte"]}))
    specs = {s.id: s for s in list_models(tmp_path)}
    for name in cards:
        assert not specs[name].available and "inside the model folder" in specs[name].error
        with pytest.raises(RuntimeError):
            load_detector(specs[name], device="cpu")


def test_tuned_run_is_named_as_tuned_and_listed_before_older_runs(tmp_path):
    card = {"name": "exp-002/run-001", "adapter": "centre_map_unet", "architecture": "unet_resnet34",
            "classes": ["lymphocyte", "plasma"], "mpp": 0.5, "best_epoch": 45}
    for folder, extra in (("exp-002-run-001", {}), ("exp-003-run-001", {"class_threshold_logit": {"plasma": -0.5}})):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "model.json").write_text(json.dumps({**card, **extra}))
    own = [m for m in list_models(tmp_path) if m.adapter == "centre_map_unet"]
    assert [m.id for m in own] == ["exp-003-run-001", "exp-002-run-001"]  # the newest run is the default
    assert own[0].name == "Our detector (exp-002/run-001, thresholds tuned per class)"
    assert own[1].name == "Our detector (exp-002/run-001)"
    assert "own detection threshold" in own[0].description and "own detection threshold" not in own[1].description


def test_start_up_warms_the_default_line_up():
    from types import SimpleNamespace

    from slideviewer.__main__ import models_to_warm

    def spec(model_id, adapter="centre_map_unet", available=True, slow=False, task="inflammation"):
        return SimpleNamespace(id=model_id, adapter=adapter, available=available, slow=slow, task=task)

    listed = [spec("exp-003-run-001"), spec("exp-002-run-001"), spec("kongnet-conic", "kongnet"),
              spec("hovernet-pannuke", "hovernet", slow=True), spec("classic", "classic")]
    assert models_to_warm(listed) == ("exp-003-run-001", "kongnet-conic", "hovernet-pannuke")  # the default line-up
    assert models_to_warm(listed[:2]) == ("exp-003-run-001", "exp-002-run-001")  # no community model: our next one
    assert models_to_warm(listed[4:]) == ()  # the classical finder is never warmed
    # A model of another task is not part of the inflammation line-up, so it neither warms nor displaces one
    plaques = spec("plaques-exp-001-run-001", "detector.py:Detector", task="viral-plaques")
    assert models_to_warm([*listed[:3], plaques, *listed[3:]]) == ("exp-003-run-001", "kongnet-conic", "hovernet-pannuke")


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

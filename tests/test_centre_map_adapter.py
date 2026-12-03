"""Tests for the adapter that loads a model folder written by the project's own training code.

The training code saves the state dict of a ResNet-34 U-Net as weights.pt next to a model.json.
These tests build an untrained network of that design, save it the same way, and check that the
viewer lists the folder, loads it strictly and returns cells in its format. They import PyTorch,
which takes minutes on a cold start, so they are marked slow.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from slideviewer.adapters import list_models, load_detector

pytestmark = pytest.mark.slow

CLASSES = ["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective"]
TARGETS = ["lymphocyte", "plasma", "neutrophil", "eosinophil"]


def _model_json(**overrides) -> dict:
    """The model.json the training code writes, with any field replaced."""
    card = {
        "name": "exp-002/run-001", "architecture": "unet_resnet34", "classes": CLASSES,
        "target_classes": TARGETS, "mpp": 0.5, "patch_size": 256, "adapter": "centre_map_unet",
        "normalisation": "imagenet", "best_epoch": 12,
    }
    return {**card, **overrides}


def _write_folder(root, state_dict=None, **overrides):
    """Write a model folder as the training code does and return it."""
    import torch

    from slideviewer.adapters.unet_resnet34 import UNetResNet34

    folder = root / "our-detector"
    folder.mkdir()
    (folder / "model.json").write_text(json.dumps(_model_json(**overrides)))
    if state_dict is None:
        state_dict = UNetResNet34(n_classes=len(CLASSES), pretrained=False).state_dict()
    torch.save(state_dict, folder / "weights.pt")
    return folder


def test_folder_from_training_code_is_listed_with_its_classes(tmp_path):
    _write_folder(tmp_path)
    spec = {s.id: s for s in list_models(tmp_path)}["our-detector"]
    assert spec.available
    assert spec.classes == tuple(CLASSES)
    assert spec.target_classes == tuple(TARGETS)


def test_folder_without_weights_is_listed_as_unavailable(tmp_path):
    folder = _write_folder(tmp_path)
    (folder / "weights.pt").unlink()
    spec = {s.id: s for s in list_models(tmp_path)}["our-detector"]
    assert not spec.available
    assert "weights.pt" in spec.error


def test_untrained_network_runs_and_returns_cells_in_the_viewer_format(tmp_path):
    _write_folder(tmp_path)
    spec = {s.id: s for s in list_models(tmp_path)}["our-detector"]
    detector = load_detector(spec, "cpu")
    region = np.random.default_rng(0).integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
    cells = detector.detect(region)
    assert isinstance(cells, list)
    for cell in cells:
        assert set(cell) == {"x", "y", "cls", "score"}
        assert cell["cls"] in CLASSES
        assert 0 <= cell["x"] < 300 and 0 <= cell["y"] < 300


def test_weights_of_another_design_are_refused_with_a_clear_error(tmp_path):
    import torch

    _write_folder(tmp_path, state_dict={"layer.weight": torch.zeros(1)})
    spec = {s.id: s for s in list_models(tmp_path)}["our-detector"]
    with pytest.raises(RuntimeError, match="does not match"):
        load_detector(spec, "cpu")


def test_unknown_architecture_is_refused(tmp_path):
    _write_folder(tmp_path, architecture="unet_resnet50")
    spec = {s.id: s for s in list_models(tmp_path)}["our-detector"]
    with pytest.raises(ValueError, match="unet_resnet50"):
        load_detector(spec, "cpu")


def test_peaks_follow_the_training_rule():
    """A peak is the largest value within 3 pixels and above 0.5, as the training code decodes."""
    import torch

    from slideviewer.adapters.centre_map import find_peaks

    prob = torch.zeros(1, 2, 20, 20)
    prob[0, 0, 5, 5] = 0.9   # a peak of class 0
    prob[0, 0, 5, 7] = 0.8   # 2 pixels from a stronger value: not a peak
    prob[0, 0, 15, 15] = 0.4  # below the threshold
    prob[0, 1, 10, 12] = 0.7  # a peak of class 1
    cells = find_peaks(prob, ["a", "b"])[0]
    assert sorted((c["cls"], c["x"], c["y"]) for c in cells) == [("a", 5.0, 5.0), ("b", 12.0, 10.0)]
    assert cells[0]["score"] == pytest.approx(0.9) or cells[1]["score"] == pytest.approx(0.9)

"""The community adapters run end to end with untrained networks (no weights are downloaded).

This checks the plumbing (shapes, patching, class names), not the quality of the detections.
"""

import numpy as np
import pytest

# Slow on a processor (a large untrained network): run with  uv run pytest -m slow
pytestmark = pytest.mark.slow

from slideviewer.adapters.hovernet import HoVerNetDetector
from slideviewer.adapters.kongnet import ARCHITECTURE, KongNetDetector


def tissue(size=300, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (size, size, 3), dtype=np.uint8)


def check_cells(cells, classes, size):
    for cell in cells:
        assert set(cell) >= {"x", "y", "cls", "score"}
        assert cell["cls"] in classes
        assert 0 <= cell["x"] < size and 0 <= cell["y"] < size


def test_kongnet_adapter_runs_untrained():
    # Imported here so the default (fast) test run never loads PyTorch.
    torch = pytest.importorskip("torch")
    from tiatoolbox.models.architecture.kongnet import KongNet

    detector = KongNetDetector()
    detector._torch, detector._device = torch, "cpu"
    detector._model = KongNet(**ARCHITECTURE).eval()
    check_cells(detector.detect(tissue()), detector.classes, 300)


def test_hovernet_adapter_runs_untrained():
    torch = pytest.importorskip("torch")
    from tiatoolbox.models.architecture.hovernet import HoVerNet

    detector = HoVerNetDetector()
    detector._torch, detector._device, detector._net = torch, "cpu", HoVerNet
    detector._model = HoVerNet(num_types=6, mode="fast").eval()
    check_cells(detector.detect(tissue()), detector.classes, 300)

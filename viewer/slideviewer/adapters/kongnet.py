"""Adapter for KongNet trained on CoNIC (community weights from the TIA Centre, Warwick).

KongNet has one decoder head per cell class. Each head outputs a centre-probability map; a
cell is a local peak above 0.5 that is at least 5 pixels from a stronger peak. The settings
are TIAToolbox's own for the KongNet_CoNIC_1 weights. The peak search runs on the graphics
card, on the logits, which finds the same peaks as searching the probabilities.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from slideviewer.adapters.peaks import local_peaks, suppress_close
from slideviewer.tiling import detect_in_patches

CLASSES = ["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective"]
ARCHITECTURE = {
    "num_heads": 6,
    "num_channels_per_head": [3, 3, 3, 3, 3, 3],
    "target_channels": [2, 5, 8, 11, 14, 17],  # the centre map is the third channel of each head
    "wide_decoder": False,
    "min_distance": 5,
    "threshold_abs": 0.5,
}
PATCH = 256
MARGIN = 16  # predictions near a patch edge see too little tissue, so neighbours overlap there
BATCH = 16
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet normalisation, as in training
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# TIAToolbox keeps peaks whose probability is above threshold_abs; the same test on logits.
THRESHOLD_LOGIT = float(np.log(ARCHITECTURE["threshold_abs"] / (1 - ARCHITECTURE["threshold_abs"])))


class KongNetDetector:
    """Six-class CoNIC detector at 0.5 µm per pixel."""

    classes = CLASSES
    target_classes = ["lymphocyte", "plasma", "neutrophil", "eosinophil"]
    mpp = 0.5

    def load(self, folder: Path, device: str, weights: str = "KongNet_CoNIC_1.pth") -> None:
        """Build the network and load the weights file from the model folder."""
        import torch
        from tiatoolbox.models.architecture.kongnet import KongNet

        self._torch = torch
        self._device = device
        model = KongNet(**ARCHITECTURE)
        # weights_only=True refuses pickled code, so a tampered weights file cannot run anything.
        state = torch.load(Path(folder) / weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state)  # TIAToolbox's KongNet unwraps the "model" key itself
        self._model = model.eval().to(device)

    def detect(self, region: np.ndarray, cancel: Callable[[], bool] | None = None) -> list[dict]:
        """Return cells in region pixels."""
        return detect_in_patches(region, self._batch, patch=PATCH, margin=MARGIN, batch_size=BATCH, cancel=cancel)

    @property
    def patch_size(self) -> int:
        """The tile size the network takes in one pass."""
        return PATCH

    def detect_tiles(self, tiles: np.ndarray) -> list[list[dict]]:
        """Cells of whole tiles of patch_size, one pass each, as the training evaluation decodes them."""
        return [cells for start in range(0, len(tiles), BATCH) for cells in self._batch(np.asarray(tiles[start : start + BATCH]))]

    def _batch(self, patches: np.ndarray) -> list[list[dict]]:
        """Run one batch on the device and turn each patch's probability maps into cells."""
        torch = self._torch
        normalised = (patches.astype(np.float32) / 255.0 - MEAN) / STD
        images = torch.from_numpy(normalised).permute(0, 3, 1, 2).to(self._device)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", enabled=self._device == "cuda"):
                logits = self._model(images)[:, ARCHITECTURE["target_channels"]].float()
            # The peak search runs where the logits are, on the card when there is one.
            per_patch = local_peaks(logits, CLASSES, ARCHITECTURE["min_distance"], THRESHOLD_LOGIT)
        # A cell found by two class heads is one cell; the more confident class wins.
        return [suppress_close(cells, ARCHITECTURE["min_distance"]) for cells in per_patch]

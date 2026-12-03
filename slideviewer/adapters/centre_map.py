"""Adapter for model folders written by the project's own training code (adapter "centre_map_unet").

The folder holds weights.pt, the state dict of the ResNet-34 U-Net, and a model.json with the
architecture name, the classes, the µm per pixel and the patch size. A cell is a pixel of a class's
centre map that is the largest value within 3 pixels and above probability 0.5. That is the rule the
training code scores its runs with, so the viewer counts what the evaluation counted. Like the
training code, it compares logits rather than probabilities: in float32 the sigmoid rounds every
logit above about 16.7 to exactly 1.0, and the flat top that makes would turn one nucleus into
several peaks.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from slideviewer.tiling import detect_in_patches

ARCHITECTURES = ("unet_resnet34",)
WEIGHTS = "weights.pt"
THRESHOLD_LOGIT = 0.0  # logit of probability 0.5, the training code's detection threshold
MIN_DISTANCE = 3  # pixels between peaks, as in the training code's decoding
MARGIN = 16  # predictions near a patch edge see too little tissue, so neighbours overlap there
BATCH = 16
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet normalisation, as in training
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ERROR_CHARS = 300  # PyTorch lists every mismatched layer; the start is enough to see the cause


class CentreMapUNet:
    """A detector trained by this project; its classes and resolution come from model.json."""

    def load(self, folder: Path, device: str) -> None:
        """Read model.json, build the network and load weights.pt.

        Raises ValueError for an architecture or patch size the viewer does not know, and
        RuntimeError when the weights do not fit the network that model.json describes.
        """
        import torch

        from slideviewer.adapters.unet_resnet34 import UNetResNet34

        folder = Path(folder)
        card = json.loads((folder / "model.json").read_text())
        architecture = card.get("architecture")
        if architecture not in ARCHITECTURES:
            raise ValueError(f"architecture {architecture!r} is not supported; the viewer knows {', '.join(ARCHITECTURES)}")
        self.classes = list(card["classes"])
        self.target_classes = list(card.get("target_classes", self.classes))
        self.mpp = float(card["mpp"])
        self._patch = int(card.get("patch_size", 256))
        if self._patch % 32 or self._patch <= 2 * MARGIN:
            raise ValueError(f"patch_size {self._patch} must be a multiple of 32 and larger than {2 * MARGIN}")
        model = UNetResNet34(n_classes=len(self.classes))
        # weights_only=True refuses pickled code, so a tampered weights file cannot run anything.
        state = torch.load(folder / WEIGHTS, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(state)
        except RuntimeError as error:
            raise RuntimeError(
                f"{WEIGHTS} does not match the {architecture} network with {len(self.classes)} classes: "
                f"{str(error)[:ERROR_CHARS]}"
            ) from error
        self._torch = torch
        self._device = device
        self._model = model.eval().to(device)

    def detect(self, region: np.ndarray, cancel: Callable[[], bool] | None = None) -> list[dict]:
        """Return cells in region pixels for an RGB region at the model's µm per pixel."""
        return detect_in_patches(region, self._batch, patch=self._patch, margin=MARGIN, batch_size=BATCH, cancel=cancel)

    def _batch(self, patches: np.ndarray) -> list[list[dict]]:
        """Run one batch at full precision, as the training code scores, and decode each patch."""
        torch = self._torch
        normalised = (patches.astype(np.float32) / 255.0 - MEAN) / STD
        images = torch.from_numpy(normalised).permute(0, 3, 1, 2).to(self._device)
        with torch.inference_mode():
            return find_peaks(self._model(images).float(), self.classes)


def find_peaks(logits, classes: Sequence[str]) -> list[list[dict]]:
    """Return the cells of each image in logits, a tensor (B, C, H, W) of centre-map logits.

    A pixel is a cell of class c when it is the largest logit of map c within MIN_DISTANCE pixels
    in every direction and above THRESHOLD_LOGIT. Classes are decoded separately, as in training.
    The score is the sigmoid of the peak logit, computed in float64 so that it is not rounded.
    """
    import torch
    import torch.nn.functional as F

    pooled = F.max_pool2d(logits, kernel_size=2 * MIN_DISTANCE + 1, stride=1, padding=MIN_DISTANCE)
    b, c, y, x = ((logits == pooled) & (logits > THRESHOLD_LOGIT)).nonzero(as_tuple=True)
    scores = torch.sigmoid(logits[b, c, y, x].double()).cpu().numpy()
    b, c, y, x = (t.cpu().numpy() for t in (b, c, y, x))
    cells: list[list[dict]] = [[] for _ in range(logits.shape[0])]
    for i in range(len(b)):
        cells[b[i]].append({"x": float(x[i]), "y": float(y[i]), "cls": classes[c[i]], "score": float(scores[i])})
    return cells

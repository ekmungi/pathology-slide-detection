"""Adapter for model folders written by the project's own training code (adapter "centre_map_unet").

The folder holds weights.pt, the state dict of the ResNet-34 U-Net, and a model.json with the
architecture name, the classes, the µm per pixel and the patch size. A cell is a pixel of a class's
centre map that is the largest value within min_distance pixels (3) and above its class's logit
threshold (0, probability 0.5). A tuned model.json sets both: class_threshold_logit gives a class its
own threshold, threshold_logit covers the classes it leaves out, and a folder without them decodes
as before. That is the rule the training code scores its runs with, so the viewer counts what the
evaluation counted. Like the
training code, it compares logits rather than probabilities: in float32 the sigmoid rounds every
logit above about 16.7 to exactly 1.0, and the flat top that makes would turn one nucleus into
several peaks.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from slideviewer.adapters.peaks import local_peaks
from slideviewer.tiling import detect_in_patches

ARCHITECTURES = ("unet_resnet34",)
WEIGHTS = "weights.pt"
THRESHOLD_LOGIT = 0.0  # logit of probability 0.5: the threshold when model.json gives none
MIN_DISTANCE = 3  # pixels between peaks when model.json gives none, as in the training code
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
        self._min_distance, self._thresholds = decoding_rule(card, self.classes)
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

    @property
    def decoding(self) -> dict:
        """The peak rule in use: {"min_distance": pixels, "thresholds": {class: logit}}."""
        return {"min_distance": self._min_distance, "thresholds": dict(zip(self.classes, self._thresholds))}

    @property
    def patch_size(self) -> int:
        """The tile size the network takes in one pass."""
        return self._patch

    def detect_tiles(self, tiles: np.ndarray) -> list[list[dict]]:
        """Cells of whole tiles of patch_size, one pass each, as the training evaluation decodes them."""
        return [cells for start in range(0, len(tiles), BATCH) for cells in self._batch(np.asarray(tiles[start : start + BATCH]))]

    def _batch(self, patches: np.ndarray) -> list[list[dict]]:
        """Run one batch at full precision, as the training code scores, and decode each patch."""
        torch = self._torch
        normalised = (patches.astype(np.float32) / 255.0 - MEAN) / STD
        images = torch.from_numpy(normalised).permute(0, 3, 1, 2).to(self._device)
        with torch.inference_mode():
            return find_peaks(self._model(images).float(), self.classes, self._min_distance, self._thresholds)


def decoding_rule(card: dict, classes: Sequence[str]) -> tuple[int, list[float]]:
    """The peak spacing and one logit threshold per class, from model.json or the defaults.

    Raises ValueError for a spacing below 1 or a threshold named for a class the model lacks,
    which is most likely a misspelling that would otherwise be ignored without a word.
    """
    min_distance = int(card.get("min_distance", MIN_DISTANCE))
    if min_distance < 1:
        raise ValueError(f"min_distance must be at least 1 pixel, not {min_distance}")
    fallback = float(card.get("threshold_logit", THRESHOLD_LOGIT))
    per_class = card.get("class_threshold_logit") or {}
    unknown = sorted(set(per_class) - set(classes))
    if unknown:
        raise ValueError(f"class_threshold_logit names classes the model does not have: {', '.join(unknown)}")
    return min_distance, [float(per_class.get(name, fallback)) for name in classes]


def find_peaks(logits, classes: Sequence[str], min_distance: int = MIN_DISTANCE,
               thresholds: float | Sequence[float] = THRESHOLD_LOGIT) -> list[list[dict]]:
    """Return the cells of each image in logits (B, C, H, W) by the training code's rule.

    Each class is decoded separately: a cell is the largest logit within min_distance pixels and
    above its class's threshold (one number, or one per class), scored by its sigmoid.
    """
    return local_peaks(logits, classes, min_distance, thresholds)

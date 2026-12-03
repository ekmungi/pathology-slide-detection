"""A classical nucleus finder with no training: a stand-in model for tests and for demos without weights.

It separates the haematoxylin stain (which colours nuclei blue-purple in H&E), keeps the
strongly stained areas, and marks one point at the centre of each blob.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import remove_small_objects

from slideviewer.tiling import detect_in_patches

# Tuned for 0.5 µm per pixel (20x), where a nucleus is about 10 to 20 pixels across.
PATCH = 512
MARGIN = 16
MIN_STAIN = 0.03  # haematoxylin optical density below this is background, whatever Otsu says
MIN_AREA = 20  # pixels; smaller blobs are noise
MIN_DISTANCE = 4  # pixels between two nucleus centres


class ClassicNuclei:
    """Detector with one class, "nucleus"."""

    classes = ["nucleus"]
    target_classes = ["nucleus"]
    mpp = 0.5

    def load(self, folder: Path | None, device: str) -> None:
        """Nothing to load: the method has no weights."""

    def detect(self, region: np.ndarray, cancel: Callable[[], bool] | None = None) -> list[dict]:
        """Return nucleus centres in region pixels."""
        return detect_in_patches(region, self._batch, patch=PATCH, margin=MARGIN, batch_size=1, cancel=cancel)

    def _batch(self, patches: np.ndarray) -> list[list[dict]]:
        """Find nuclei in each patch of a batch."""
        return [_nuclei(patch) for patch in patches]


def _nuclei(patch: np.ndarray) -> list[dict]:
    """Find the centres of stained blobs in one RGB patch."""
    stain = gaussian(rgb2hed(patch)[..., 0], sigma=1.0)
    if stain.max() < MIN_STAIN:
        return []
    mask = stain > max(threshold_otsu(stain), MIN_STAIN)
    mask = remove_small_objects(mask, max_size=MIN_AREA - 1)
    if not mask.any():
        return []
    distance = ndi.distance_transform_edt(mask)
    labels, _ = ndi.label(mask)
    peaks = peak_local_max(distance, min_distance=MIN_DISTANCE, labels=labels, exclude_border=False)
    top = float(stain.max())
    return [
        {"x": float(x), "y": float(y), "cls": "nucleus", "score": round(min(1.0, float(stain[y, x]) / top), 3)}
        for y, x in peaks
    ]

"""Adapter for HoVer-Net (fast mode) trained on PanNuke, as published in TIAToolbox.

HoVer-Net outlines each nucleus and gives it a type. Its PanNuke classes put every immune
cell into one "inflammatory" class, so it cannot tell lymphocytes from plasma cells,
neutrophils or eosinophils. Fast mode takes 256-pixel patches at 0.25 µm per pixel and
predicts only the central 164 pixels.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from slideviewer.tiling import detect_in_patches

# PanNuke type ids as TIAToolbox numbers them; 0 is background.
TYPES = {1: "neoplastic", 2: "inflammatory", 3: "connective", 4: "dead", 5: "epithelial"}
PATCH = 256
MARGIN = 46  # (256 - 164) / 2: the border fast mode does not predict
OVERLAP = 32  # neighbours overlap so a nucleus on an output edge is seen whole by one of them
BATCH = 8


class HoVerNetDetector:
    """Five-class PanNuke nucleus detector at 0.25 µm per pixel."""

    classes = list(TYPES.values())
    target_classes = ["inflammatory"]
    mpp = 0.25

    def load(self, folder: Path, device: str, weights: str = "hovernet_fast-pannuke.pth") -> None:
        """Build the network and load the weights file from the model folder."""
        import torch
        from tiatoolbox.models.architecture.hovernet import HoVerNet

        self._torch, self._device, self._net = torch, device, HoVerNet
        model = HoVerNet(num_types=6, mode="fast")
        # weights_only=True refuses pickled code, so a tampered weights file cannot run anything.
        model.load_state_dict(torch.load(Path(folder) / weights, map_location="cpu", weights_only=True))
        self._model = model.eval().to(device)

    def detect(self, region: np.ndarray, cancel: Callable[[], bool] | None = None) -> list[dict]:
        """Return nucleus centres in region pixels."""
        return detect_in_patches(
            region, self._batch, patch=PATCH, margin=MARGIN, overlap=OVERLAP, batch_size=BATCH, cancel=cancel
        )

    def _batch(self, patches: np.ndarray) -> list[list[dict]]:
        """Run one batch and turn each patch's maps into typed nucleus centres."""
        batch = self._torch.from_numpy(np.ascontiguousarray(patches))
        np_maps, hv_maps, tp_maps = self._net.infer_batch(self._model, batch, device=self._device)
        return [self._cells(np_maps[i], hv_maps[i], tp_maps[i]) for i in range(len(patches))]

    def _cells(self, np_map: np.ndarray, hv_map: np.ndarray, tp_map: np.ndarray) -> list[dict]:
        """Separate touching nuclei with the HoVer maps and read each one's centre and type."""
        instances = self._net._proc_np_hv(np_map, hv_map)
        types = np.around(tp_map).astype("uint8")
        info = self._net.get_instance_info(instances, types, verbose=False)
        cells = []
        for nucleus in info.values():
            kind = TYPES.get(int(nucleus["type"]))
            if kind is None:
                continue
            x, y = nucleus["centroid"]
            # The maps cover the central 164 pixels; shift back to the 256-pixel patch.
            cells.append({"x": float(x) + MARGIN, "y": float(y) + MARGIN, "cls": kind, "score": float(nucleus["prob"])})
        return cells

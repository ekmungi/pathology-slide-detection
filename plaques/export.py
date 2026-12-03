"""Writes a viral-plaques model folder that the viewer opens: weights.pt, detector.py and model.json.

detector.py is this repository's plaques/detector.py copied as it is, so the folder runs without the repository and the
viewer decodes exactly as the evaluation scored. model.json declares the task, the classes, the decoding settings
chosen on the development split, and the run's development scores.

Reads: the model's state dict, the run name, the decoding settings and extra fields from the caller.
Writes or returns: the folder (weights.pt, detector.py, model.json), returned as a Path.
Used by: plaques/train.py and tests/test_plaques_train.py.
"""
import json
import shutil
from pathlib import Path

import torch

from plaques import detector

TASK = "viral-plaques"
DATASET = "VACVPlaque (De et al., Scientific Data 2025; doi 10.14278/rodare.3003; CC BY 4.0)"
# The viewer's dot colours: cyan plaques stand out on the purple-stained cell layer, yellow marks the well centres.
COLORS = {"plaque": "#22d3ee", "well": "#facc15"}


def model_card(name, settings, extra=None):
    """Returns the model.json content for a run name, its decoding settings and extra fields."""
    return {
        "name": f"Viral-plaque counter ({name})", "task": TASK, "adapter": "detector.py:Detector",
        # Photos carry no microns-per-pixel scale. 0.5 equals the viewer's default for a picture, so the region arrives
        # at the photo's own pixels; detect() halves it itself (decoding.scale) and answers in region pixels.
        "mpp": 0.5, "units": "pixels",
        "classes": list(detector.CLASSES), "target_classes": ["plaque"], "count_label": "plaques", "colors": dict(COLORS),
        "channels": list(detector.CHANNELS), "architecture": "unet_resnet34", "weights": "weights.pt",
        "normalisation": {"mean": detector.IMAGENET_MEAN.tolist(), "std": detector.IMAGENET_STD.tolist()},
        "decoding": {**detector.DEFAULTS, **settings},
        "output": "dicts with x, y in region pixels, cls plaque or well, score, r (radius in region pixels) and well "
                  "(the number of the well a plaque sits in, 0 outside every well)",
        "dataset": DATASET, **(extra or {}),
    }


def export_model(state_dict, folder, name, settings, extra=None):
    """Writes weights.pt, detector.py and model.json into `folder` and returns it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, folder / "weights.pt")
    shutil.copyfile(Path(detector.__file__), folder / "detector.py")
    (folder / "model.json").write_text(json.dumps(model_card(name, settings, extra), indent=2), encoding="utf-8")
    return folder

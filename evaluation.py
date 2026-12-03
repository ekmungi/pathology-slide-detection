"""Scores a model on a set of CoNIC patches with KongNet's rule, and exports a trained model for the application.

Reads: a model, the image array, the centres of every patch, the patch names and the positions of the patches to score.
Writes or returns: a flat dict of scores (per-class F1, precision, recall and count R squared, the four-class and
six-class mean F1, and optionally bootstrap intervals); export_model writes weights.pt and model.json into a folder.
Used by: train.py (development scores during and after training), baseline.py and tests/test_trainer.py. It is not
called evaluate.py, because a file of that name at the project root would hide the Hugging Face evaluate package.
"""
import json
from pathlib import Path

import numpy as np
import torch

import conic
import decode
import scoring


def flatten(summary, prefix="dev"):
    """Returns the summary of scoring.summarise as a flat {name: number} dict, such as dev_lymphocyte_f1."""
    flat = {f"{prefix}_mean_f1_target": summary["mean_f1_target"], f"{prefix}_mean_f1_all": summary["mean_f1_all"]}
    for name, values in summary["per_class"].items():
        for key in ("f1", "precision", "recall", "count_r2", "tp", "fp", "fn"):
            flat[f"{prefix}_{name}_{key}"] = values[key]
    return flat


def score_model(model, images, centres, names, positions, device, bootstrap=0, prefix="dev", batch_size=32):
    """Returns the flat scores of `model` on the patches at `positions`; bootstrap > 0 adds 95% F1 intervals."""
    # 1. Predict the centres of every patch, one batch at a time to bound memory
    predicted = []
    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        batch = torch.stack([conic.to_tensor(images[i]) for i in chunk])
        predicted.extend(decode.predict_centres(model, batch, device, batch_size=batch_size))
    # 2. Pair them with the labelled centres and pool the counts over all patches
    counts = scoring.score_patches([centres[i] for i in positions], predicted, n_classes=len(conic.CLASSES))
    flat = flatten(scoring.summarise(counts, conic.CLASSES, conic.TARGET_CLASSES), prefix)
    # 3. Optionally, intervals from resampling whole source images
    if bootstrap:
        groups = [conic.source_image(names[i]) for i in positions]
        for name, (low, high) in zip(conic.CLASSES, scoring.bootstrap_f1(counts, groups, n_resamples=bootstrap)):
            flat[f"{prefix}_{name}_f1_low"], flat[f"{prefix}_{name}_f1_high"] = low, high
    return flat


def export_model(model, folder, name, extra=None):
    """Writes the model's weights and a model.json describing it, for the application's model adapter."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "weights.pt")
    description = {
        "name": name, "architecture": "unet_resnet34", "classes": list(conic.CLASSES),
        "target_classes": list(conic.TARGET_CLASSES), "mpp": conic.MPP, "patch_size": conic.PATCH_SIZE,
        "normalisation": {"mean": conic.IMAGENET_MEAN.tolist(), "std": conic.IMAGENET_STD.tolist()},
        "output": f"centre maps; detections are peaks above probability 0.5 at least {decode.MIN_DISTANCE} pixels apart",
        # The decoding rule as numbers, so an application can decode as training scored; tune_decode.py may change them
        "threshold_logit": decode.logit(decode.THRESHOLD), "min_distance": decode.MIN_DISTANCE,
        "adapter": "centre_map_unet", **(extra or {}),
    }
    (folder / "model.json").write_text(json.dumps(description, indent=2))
    return folder


def to_jsonable(value):
    """Returns `value` with numpy numbers turned into plain floats and NaN into None, for json.dump."""
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value

"""The model adapter: every model, community or our own, loads and runs the same way.

A model is a folder under models/ with a model.json and its weights. model.json names an
adapter: a built-in one ("classic", "kongnet", "hovernet", or "centre_map_unet" for a folder
written by the project's own training code) or a Python file in the folder ("detector.py:Detector"). The adapter's class has load(folder, device) and detect(region),
where region is an RGB array at the model's µm per pixel and each returned cell is
{"x", "y", "cls", "score"} in region pixels.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

# Built-in adapters, imported only when a model that uses them is loaded, so that the app
# starts without PyTorch when only the classic model is used.
BUILTIN_ADAPTERS = {
    "classic": "slideviewer.adapters.classic:ClassicNuclei",
    "kongnet": "slideviewer.adapters.kongnet:KongNetDetector",
    "hovernet": "slideviewer.adapters.hovernet:HoVerNetDetector",
    "centre_map_unet": "slideviewer.adapters.centre_map:CentreMapUNet",
}

# The weights file a built-in adapter reads when model.json does not name one, so that a folder
# missing its weights is listed as unavailable instead of failing when it is run.
DEFAULT_WEIGHTS = {"centre_map_unet": "weights.pt"}

# Cards for the community models: they appear in the model list and become available once
# their weights are downloaded into models/<id>/.
CARDS_DIR = Path(__file__).resolve().parent.parent / "model_cards"

# The task a model serves, such as "inflammation" or "viral-plaques". A model.json written before
# tasks existed has no task field, and every such model counts inflammatory cells.
DEFAULT_TASK = "inflammation"
TASK_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")  # a task is also a folder name under data/, so nothing else

# What a model's coordinates measure. "micrometres": the picture has a resolution, so the page shows
# a density per mm². "pixels": the task has no physical scale (a photographed well plate, say), so
# the page shows counts only.
UNITS = ("micrometres", "pixels")
COUNT_LABEL_MAX = 40  # characters kept of a model's own name for what it counts

CLASSIC = {
    "name": "Classical nucleus finder (no AI, for testing)",
    "task": "inflammation",
    "adapter": "classic",
    "mpp": 0.5,
    "classes": ["nucleus"],
    "target_classes": ["nucleus"],
    "description": "Finds dark haematoxylin-stained nuclei by thresholding; no training, no classes.",
}


@dataclass(frozen=True)
class ModelSpec:
    """What the app knows about a model before loading it."""

    id: str
    name: str
    adapter: str
    mpp: float
    classes: tuple[str, ...]
    target_classes: tuple[str, ...]
    folder: Path | None = None
    weights: str | None = None
    description: str = ""
    available: bool = True
    error: str = ""
    colors: dict = field(default_factory=dict)
    # True for a model too slow for a live demonstration run (about a minute per mm²)
    slow: bool = False
    task: str = DEFAULT_TASK
    # The noun under the headline count, such as "plaques"; empty lets the page name it from the classes
    count_label: str = ""
    units: str = UNITS[0]

    def public(self) -> dict:
        """The fields the browser needs."""
        return {
            "id": self.id, "name": self.name, "mpp": self.mpp, "classes": list(self.classes),
            "target_classes": list(self.target_classes), "description": self.description,
            "available": self.available, "error": self.error, "colors": self.colors, "slow": self.slow,
            "task": self.task, "count_label": self.count_label, "units": self.units,
        }


def _inside(folder: Path, name: str) -> Path:
    """The path of a file named in model.json. Raises ValueError unless it stays inside the model folder."""
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"{name} must be a file inside the model folder")
    return path


def _spec(model_id: str, card: dict, folder: Path | None) -> ModelSpec:
    """Build a spec from a model.json dictionary. Raises KeyError or ValueError when it is invalid."""
    weights = card.get("weights", DEFAULT_WEIGHTS.get(card.get("adapter")))
    if folder is not None:
        # A model.json may name only files in its own folder, never code or weights elsewhere on the disk
        if card["adapter"] not in BUILTIN_ADAPTERS:
            file_name, _, class_name = card["adapter"].rpartition(":")
            if not file_name or not class_name:
                raise ValueError(f"adapter {card['adapter']!r} must be a built-in name or \"file.py:Class\"")
            _inside(folder, file_name)
        if weights is not None:
            _inside(folder, weights)
    task = str(card.get("task", DEFAULT_TASK))
    if not TASK_NAME.fullmatch(task):
        raise ValueError(f"task {task!r} must be lower-case letters, digits and hyphens, such as \"viral-plaques\"")
    units = str(card.get("units", UNITS[0]))
    if units not in UNITS:
        raise ValueError(f"units {units!r} must be one of {', '.join(UNITS)}")
    available = weights is None or (folder is not None and (folder / weights).is_file())
    classes = tuple(card["classes"])
    name, description = card.get("name", model_id), card.get("description", "")
    if card["adapter"] == "centre_map_unet":
        # A folder exported by the training code names itself by its run id and has no description
        tuned = bool(card.get("class_threshold_logit"))  # the decoding rule was tuned after training
        name = card.get("display_name", f"Our detector ({name}{', thresholds tuned per class' if tuned else ''})")
        epoch = f", best epoch {card['best_epoch']}" if "best_epoch" in card else ""
        threshold = (" Each cell type has its own detection threshold, tuned on the "
                     f"{card.get('decode_tuned_on', 'development split')} so that its count comes out right.") if tuned else ""
        description = description or (
            "The project's own detector: a U-Net with a ResNet-34 encoder that predicts one centre map per class, "
            f"trained on the CoNIC training split{epoch}.{threshold} Research use only."
        )
    return ModelSpec(
        id=model_id, name=name, adapter=card["adapter"], mpp=float(card["mpp"]),
        classes=classes, target_classes=tuple(card.get("target_classes", classes)), folder=folder,
        weights=weights, description=description, available=available,
        error="" if available else f"weights file {weights} not found in models/{model_id}/",
        colors=card.get("colors", {}), slow=bool(card.get("slow", False)),
        task=task,
        count_label=str(card.get("count_label", ""))[:COUNT_LABEL_MAX], units=units,
    )


def list_models(models_dir: Path | None) -> list[ModelSpec]:
    """Return every folder under models_dir, the community cards and the built-in model, in display order."""
    specs = {"classic": _spec("classic", CLASSIC, None)}
    for card_path in sorted(CARDS_DIR.glob("*.json")):
        model_id = card_path.stem
        folder = Path(models_dir) / model_id if models_dir else None
        specs[model_id] = _spec(model_id, json.loads(card_path.read_text()), folder)
    if models_dir and Path(models_dir).is_dir():
        for card_path in sorted(Path(models_dir).glob("*/model.json")):
            folder = card_path.parent
            try:
                specs[folder.name] = _spec(folder.name, json.loads(card_path.read_text()), folder)
            except (ValueError, KeyError, TypeError) as error:
                log.warning("model folder %s is not usable: %s", folder, error)
                specs[folder.name] = ModelSpec(
                    id=folder.name, name=folder.name, adapter="", mpp=0.5, classes=(), target_classes=(),
                    folder=folder, available=False, error=f"model.json is not valid: {error}",
                )

    def rank(spec: ModelSpec) -> tuple[bool, bool, bool]:
        """The project's own models first, then community models, slow ones, and the classical finder last."""
        return spec.id == "classic", spec.slow, (CARDS_DIR / f"{spec.id}.json").is_file()

    newest_first = sorted(specs.values(), key=lambda spec: spec.id, reverse=True)  # exp-003 before exp-002
    return sorted(newest_first, key=rank)  # a stable sort keeps that order within each group


def _adapter_class(spec: ModelSpec) -> type:
    """Find the adapter class: a built-in one, or "file.py:Class" inside the model folder."""
    if spec.adapter in BUILTIN_ADAPTERS:
        module_name, class_name = BUILTIN_ADAPTERS[spec.adapter].split(":")
        return getattr(importlib.import_module(module_name), class_name)
    file_name, _, class_name = spec.adapter.rpartition(":")
    module_spec = importlib.util.spec_from_file_location(f"model_{spec.id}", _inside(spec.folder, file_name))
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, class_name)


def load_detector(spec: ModelSpec, device: str):
    """Create and load a model's detector. Raises RuntimeError when the model is not available."""
    if not spec.available:
        raise RuntimeError(spec.error or f"model {spec.id} is not available")
    detector = _adapter_class(spec)()
    detector.load(spec.folder, device)
    for name in ("classes", "target_classes", "mpp"):
        if not hasattr(detector, name):
            setattr(detector, name, getattr(spec, name))
    return detector


def accepts_cancel(detector) -> bool:
    """True when the detector's detect() takes a cancel callback, so a run can stop mid-region."""
    return "cancel" in inspect.signature(detector.detect).parameters

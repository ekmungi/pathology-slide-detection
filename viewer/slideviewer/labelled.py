"""Labelled CoNIC tiles: the nucleus centres that pathologists marked, and scores against them.

The viewer uses the training code's own modules at the repository root: conic.py for the release,
the split and the centres, and scoring.py for the pairing within 6 pixels and the pooled scores.
The viewer's numbers therefore agree with the training report. The held-out test split is never
listed or served, so that it stays unseen until it is read once at the end.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOWN_SPLITS = ("dev", "train")
SPLIT_NOTES = {
    "dev": "Development split: it chose the best training epoch, so scores here run slightly high.",
    "train": "Training split: the model learned from these tiles, so scores here are not a fair measure.",
    "test": "Test split: held out, so no threshold, epoch or design choice was based on it.",
}
TILE_BATCH = 16
ANY = "any nucleus"
INFLAMMATORY_GROUP = ("lymphocyte", "plasma", "neutrophil", "eosinophil")


def training_modules():
    """The training code's conic and scoring modules, imported from the repository root."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import conic
    import scoring

    return conic, scoring


class LabelledTiles:
    """The development and training tiles of the CoNIC release, with their marked centres."""

    def __init__(self, folder: Path, assignment: dict[str, str] | None = None, splits: tuple[str, ...] = SHOWN_SPLITS) -> None:
        """Open the release in folder; assignment replaces the recorded split only in tests.

        splits names the splits to open. The server always keeps the default, which leaves out the
        test split; only the export script asks for it, once the test tiles are opened for the demo.
        """
        conic, _ = training_modules()
        self._images, self._labels, names = conic.load_arrays(folder)
        if assignment is None:
            assignment = conic.load_split(names)  # refuses a release whose split differs from training's
        self._index = {n: i for i, n in enumerate(names) if assignment[n] in splits}
        self.split = {n: assignment[n] for n in self._index}
        self._truth: dict[str, np.ndarray] = {}

    @classmethod
    def find(cls, folder: Path | None = None, splits: tuple[str, ...] = SHOWN_SPLITS) -> LabelledTiles | None:
        """The tiles from `folder` or the training code's data folder; None when the release is absent."""
        if folder is None:
            training_modules()
            import paths

            folder = paths.work_data_dir() / "conic"
        if not all((Path(folder) / f).is_file() for f in ("images.npy", "labels.npy", "patch_info.csv")):
            return None
        return cls(Path(folder), splits=splits)

    def names(self, split: str) -> list[str]:
        """The tile names of a shown split, in release order."""
        return [n for n, s in self.split.items() if s == split]

    def image(self, name: str) -> np.ndarray:
        """The tile's RGB pixels (256 x 256 x 3). Raises KeyError for a test or unknown tile."""
        return np.asarray(self._images[self._index[name]])

    def truth(self, name: str) -> np.ndarray:
        """The marked centres as rows (y, x, class index), as the training evaluation reads them."""
        if name not in self._truth:
            conic, _ = training_modules()
            labels = self._labels[self._index[name]]
            self._truth[name] = conic.centres_from_labels(labels[..., 0], labels[..., 1])
        return self._truth[name]


def detect_tiles(detector, tiles: np.ndarray, mpp: float = 0.5) -> list[list[dict]]:
    """Run a detector on whole tiles the way the training evaluation does; cells in tile pixels.

    A model with detect_tiles takes each tile in one pass, as in training. Any other model runs
    its own detect on the tile, resampled to its resolution and back.
    """
    if hasattr(detector, "detect_tiles") and tiles.shape[1] == getattr(detector, "patch_size", -1):
        return detector.detect_tiles(tiles)
    factor = detector.mpp / mpp
    found = []
    for tile in tiles:
        size = (round(tile.shape[1] / factor), round(tile.shape[0] / factor))
        scaled = tile if factor == 1 else np.asarray(Image.fromarray(tile).resize(size, Image.Resampling.LANCZOS))
        found.append([{**c, "x": c["x"] * factor, "y": c["y"] * factor} for c in detector.detect(scaled)])
    return found


def _rows(cells: list[dict], classes: tuple[str, ...]) -> np.ndarray:
    """Cells as rows (y, x, class index); a class the release does not have gets index -1."""
    index = {name: i for i, name in enumerate(classes)}
    return np.array([[c["y"], c["x"], index.get(c["cls"], -1)] for c in cells], dtype=float).reshape(-1, 3)


def _views(model_classes, release) -> list[tuple[str, tuple, Callable, Callable]]:
    """The ways a model can be scored: (view, class names, truth rows -> rows, cells -> rows)."""
    views = []
    if any(c in model_classes for c in release):
        views.append(("per class", release, lambda t: t, lambda cells: _rows(cells, release)))
    if "inflammatory" in model_classes:  # a model with one class for all four inflammatory types
        group = [release.index(c) for c in INFLAMMATORY_GROUP]
        views.append(("inflammatory", ("inflammatory",), lambda t: _only(t, group),
                      lambda cells: _rows(cells, ("inflammatory",))))
    views.append((ANY, (ANY,), _all_one, lambda cells: _all_one(_rows(cells, release))))
    return views


def _only(rows: np.ndarray, keep: list[int]) -> np.ndarray:
    """Keep the rows whose class is in `keep`, as one class 0."""
    picked = rows[np.isin(rows[:, 2], keep)].copy()
    picked[:, 2] = 0
    return picked


def _all_one(rows: np.ndarray) -> np.ndarray:
    """All rows as one class 0 (finding nuclei, whatever their class)."""
    rows = rows.copy()
    rows[:, 2] = 0
    return rows


def score(truth_list: list[np.ndarray], cells_list: list[list[dict]], model_classes, target_classes) -> dict:
    """Pooled scores over tiles, with the training code's pairing and summary.

    Returns {"rows": [{"name", "true", "found", "tp", "precision", "recall", "f1"}], "mean_f1_target"}.
    """
    conic, scoring = training_modules()
    release, model_classes = tuple(conic.CLASSES), tuple(model_classes)
    rows, mean_target = [], math.nan
    for view, names, to_truth, to_pred in _views(model_classes, release):
        counts = scoring.score_patches([to_truth(t) for t in truth_list], [to_pred(c) for c in cells_list],
                                       n_classes=len(names))
        summary = scoring.summarise(counts, names, target_classes)
        for i, name in enumerate(names):
            if view == "per class" and name not in model_classes:
                continue
            stats = summary["per_class"][name]
            rows.append({"name": name, "true": int(counts.counts[:, i, 0].sum()), "found": int(counts.counts[:, i, 1].sum()),
                         "tp": stats["tp"], "precision": _num(stats["precision"]), "recall": _num(stats["recall"]),
                         "f1": _num(stats["f1"])})
        if view == "per class":
            mean_target = summary["mean_f1_target"]
    return {"rows": rows, "mean_f1_target": _num(mean_target)}


def pairing(model_classes) -> dict:
    """How the page draws the pairing: the radius in tile pixels, and whether the class must agree."""
    conic, scoring = training_modules()
    return {"radius": float(scoring.RADIUS), "by_class": any(c in model_classes for c in conic.CLASSES)}


def match_flags(truth: np.ndarray, cells: list[dict], model_classes) -> tuple[list[bool], list[bool]]:
    """Which marked centres and which detections found a partner, with the training code's pairing.

    Pairs within each class when the model shares the release's classes; otherwise ignores class.
    A model's single inflammatory class pairs with any of the four inflammatory types.
    """
    conic, scoring = training_modules()
    release = tuple(conic.CLASSES)
    pred, truth = _rows(cells, release + ("inflammatory",)), truth.copy()
    if "inflammatory" in model_classes:
        group = [release.index(c) for c in INFLAMMATORY_GROUP]
        truth[np.isin(truth[:, 2], group), 2] = len(release)  # the index _rows gave "inflammatory"
    if not pairing(model_classes)["by_class"]:
        truth, pred = _all_one(truth), _all_one(pred)
    truth_ok, pred_ok = [False] * len(truth), [False] * len(pred)
    for c in np.unique(np.concatenate([truth[:, 2], pred[:, 2]])):
        t_idx, p_idx = np.flatnonzero(truth[:, 2] == c), np.flatnonzero(pred[:, 2] == c)
        if len(t_idx) and len(p_idx):
            pairs, _, _ = scoring.pair_coordinates(truth[t_idx, :2], pred[p_idx, :2], scoring.RADIUS)
            for a, b in pairs:
                truth_ok[t_idx[a]], pred_ok[p_idx[b]] = True, True
    return truth_ok, pred_ok


def _num(value: float) -> float | None:
    """A JSON-safe number: NaN (nothing to score) becomes None."""
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def read_truth(path: Path) -> dict:
    """Read <picture>.truth.json: {"note": str, "cells": [{"x", "y", "cls"}]} with x, y the pixel that
    holds each marked centre, as the release gives them. Returns {"rows": (y, x, class index), "note"}.

    Raises ValueError for a class the release does not have.
    """
    import json

    conic, _ = training_modules()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    index = {name: i for i, name in enumerate(conic.CLASSES)}
    unknown = sorted({c["cls"] for c in data["cells"]} - set(index))
    if unknown:
        raise ValueError(f"{Path(path).name} marks classes the release does not have: {', '.join(unknown)}")
    rows = np.array([[c["y"], c["x"], index[c["cls"]]] for c in data["cells"]], dtype=float).reshape(-1, 3)
    return {"rows": rows, "note": str(data.get("note", ""))}


def detect_labelled(source, detector, region: tuple[int, int, int, int], truth: dict, cancel=None) -> dict:
    """Run a model on a small labelled picture the way the training evaluation does, and score it.

    The whole picture goes through the model in one pass, so the cells and the scores match the
    training report; only the cells and marked centres inside region (x, y, w, h) count. Returns
    detect_region's fields plus "truth" (marked cells with "matched"), "pairing", "rows",
    "mean_f1_target" and "truth_note". Raises ValueError when the region misses the picture.
    """
    import time

    from slideviewer.detection import count_cells

    started = time.perf_counter()
    x, y, w, h = region
    x0, y0, x1, y1 = max(0, x), max(0, y), min(source.width, x + w), min(source.height, y + h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("The selected region lies outside the image. Select a region on the tissue.")
    if getattr(cancel, "stage", None) is not None:
        cancel.stage("finding")
    pixels = source.read(0, 0, source.width, source.height, target_mpp=source.mpp)
    inside = lambda px, py: x0 <= px + 0.5 < x1 and y0 <= py + 0.5 < y1  # noqa: E731  the pixel's middle
    cells = [c for c in detect_tiles(detector, pixels[None], mpp=source.mpp)[0] if inside(c["x"], c["y"])]
    rows = truth["rows"][[inside(px, py) for py, px, _ in truth["rows"]]] if len(truth["rows"]) else truth["rows"]
    truth_ok, cells_ok = match_flags(rows, cells, detector.classes)
    release = training_modules()[0].CLASSES
    shown = [{"x": float(c["x"]) + 0.5, "y": float(c["y"]) + 0.5, "cls": c["cls"], "score": round(float(c["score"]), 3),
              "matched": ok} for c, ok in zip(cells, cells_ok)]
    return {
        "cells": shown, "counts": count_cells(shown, detector.classes),
        "area_mm2": (x1 - x0) * source.mpp / 1000 * (y1 - y0) * source.mpp / 1000,
        "seconds": round(time.perf_counter() - started, 3), "region": [x0, y0, x1 - x0, y1 - y0],
        "truth": [{"x": float(px) + 0.5, "y": float(py) + 0.5, "cls": release[int(c)], "matched": ok}
                  for (py, px, c), ok in zip(rows, truth_ok)],
        "pairing": pairing(detector.classes), "truth_note": truth["note"],
        **score([rows], [cells], detector.classes, detector.target_classes),
    }

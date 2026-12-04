"""The images and models the server shares between requests.

Images live in one folder per task under the data folder (data/inflammation/, later
data/viral-plaques/). Only the image on screen and the two opened before it are kept open, so
switching back is instant and a large folder costs no memory. Each image's thumbnail is made once
and cached on disk, in a hidden folder of the data folder. A picture may carry the cells pathologists marked in a file beside it,
<picture>.truth.json; such a picture is labelled, and runs on it are scored. A case file,
<picture>.case.json, gives the picture's source and split and which models have seen it in
training. A task's protocol.json is its hanging protocol: the panes, the model in each pane, whether
the marks show on the models' panes, and the class colours a case of that task opens with.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import HTTPException

from slideviewer.adapters import DEFAULT_TASK, ModelSpec, list_models, load_detector
from slideviewer.images import ImageInfo, ImageSource, list_images
from slideviewer.sources import list_added
from slideviewer.labelled import LabelledTiles, read_truth

log = logging.getLogger(__name__)

# Loaded models kept in memory: the default line-up of three models plus one switched in. The
# three take well under 2 GB of the 11 GB of an RTX 2080 Ti; a run's working memory comes on top.
LOADED_MODELS = 4
OPEN_IMAGES = 3  # the image on screen and the two opened before it stay open
THUMBNAIL_FOLDER = ".thumbnails"  # inside the data folder; folders starting with "." hold no images
TILE_PREFIX = "tile:"  # the image id of a CoNIC tile served straight from the release
TRUTH_SUFFIX = ".truth.json"
CASE_SUFFIX = ".case.json"
PROTOCOL_FILE = "protocol.json"
SEEN = ("seen", "not seen", "may have been seen")  # the only wordings a case file may use
LAYOUTS = (1, 2, 4)  # the pane counts the page offers
COLOR = re.compile(r"#[0-9a-fA-F]{6}")
NO_CASE = {"source": "", "split": "", "note": "", "seen": {}}  # an image without a case file
# How long one scan of the data folder is reused. Listing a task reads every image's marks and case
# file, and a scan per image made a folder of a few hundred images take minutes; images added to the
# folder show up within this time.
SCAN_SECONDS = 5.0


def _read_json(path: Path) -> dict:
    """A small JSON file as a dict; {} when it is missing, unreadable or not an object."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("could not read %s", path)
        return {}
    return raw if isinstance(raw, dict) else {}


def _read_truth_or_none(path: Path) -> dict | None:
    """The marks of a labelled picture, or None when its truth file cannot be read.

    One unreadable file, or one that marks classes the release does not have, leaves that picture
    unlabelled; it must not take down the listing of the whole task.
    """
    try:
        return read_truth(path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("ignoring the marks in %s: %s", path, error)
        return None


def read_case(path: Path) -> dict:
    """A case file's source, split, note and {model id: SEEN wording}; unknown wordings are dropped."""
    raw = _read_json(path)
    seen = raw.get("seen") if isinstance(raw.get("seen"), dict) else {}
    return {"source": str(raw.get("source", ""))[:60], "split": str(raw.get("split", ""))[:40],
            "note": str(raw.get("note", ""))[:400], "seen": {str(k)[:80]: v for k, v in seen.items() if v in SEEN}}


def read_protocol(path: Path) -> dict:
    """A task's hanging protocol, keeping only well-formed fields: panes, line_up, marks, colors."""
    raw, protocol = _read_json(path), {}
    if raw.get("panes") in LAYOUTS:
        protocol["panes"] = raw["panes"]
    if isinstance(raw.get("line_up"), list):
        protocol["line_up"] = [str(m)[:80] for m in raw["line_up"]][: LAYOUTS[-1]]
    if isinstance(raw.get("marks"), bool):
        protocol["marks"] = raw["marks"]
    if isinstance(raw.get("colors"), dict):
        protocol["colors"] = {kind: {str(k)[:40]: v for k, v in colors.items() if isinstance(v, str) and COLOR.fullmatch(v)}
                              for kind, colors in raw["colors"].items() if kind in ("found", "marked") and isinstance(colors, dict)}
    return protocol


def task_name(task: str) -> str:
    """How the page names a task: "viral-plaques" becomes "Viral plaques"."""
    return task.replace("-", " ").capitalize()


class Library:
    """Opened images and loaded models, shared by the request threads."""

    def __init__(self, data_dir: Path, models_dir: Path, device: str, labelled: LabelledTiles | None = None) -> None:
        self.data_dir, self.models_dir, self.device = Path(data_dir), Path(models_dir), device
        self.labelled = labelled
        self._sources: OrderedDict[str, ImageSource] = OrderedDict()  # the open images, oldest first
        self._truth: dict[str, dict | None] = {}
        self._cases: dict[str, dict] = {}
        self._detectors: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()  # its own lock: _open() scans while holding _lock
        self._scan: list[ImageInfo] = []
        self._scanned = -SCAN_SECONDS - 1.0  # the time of the last scan; long ago, so the first call scans

    def images(self, task: str | None = None) -> dict[str, ImageInfo]:
        """Images in the data folder, by id; with a task, only that task's folder."""
        return {info.id: info for info in self._images() if task is None or info.task == task}

    def _images(self) -> list[ImageInfo]:
        """The data folder's images and the added ones, scanned again when the last scan is older than SCAN_SECONDS."""
        with self._scan_lock:
            if time.monotonic() - self._scanned > SCAN_SECONDS:
                self._scan = list_images(self.data_dir) + list_added(self.data_dir)
                self._scanned = time.monotonic()
            return self._scan

    def forget_scan(self) -> None:
        """Scan again on the next listing, as after images are added."""
        with self._scan_lock:
            self._scanned = -SCAN_SECONDS - 1.0

    def tasks(self) -> list[dict]:
        """Every task that has a model or an image folder, the default task first."""
        models, images = list_models(self.models_dir), self._images()
        found = {m.task for m in models} | {i.task for i in images}
        return [{"id": t, "name": task_name(t), "images": sum(i.task == t for i in images),
                 "models": sum(m.task == t for m in models), "protocol": read_protocol(self.data_dir / t / PROTOCOL_FILE)
                 if (self.data_dir / t / PROTOCOL_FILE).is_file() else {}}
                for t in sorted(found, key=lambda t: (t != DEFAULT_TASK, t))]

    def source(self, image_id: str) -> ImageSource:
        """The opened image for an id, closing the oldest beyond OPEN_IMAGES. Raises HTTPException 404."""
        with self._lock:
            if image_id not in self._sources:
                self._sources[image_id] = self._open(image_id)
                while len(self._sources) > OPEN_IMAGES:
                    self._sources.popitem(last=False)  # a run still using it keeps its own reference
            self._sources.move_to_end(image_id)
            return self._sources[image_id]

    def _open(self, image_id: str) -> ImageSource:
        """Open an image from the data folder, or a CoNIC tile from the release."""
        if image_id.startswith(TILE_PREFIX):
            return ImageSource.from_array(self.labelled.image(self.tile_name(image_id)), 0.5)
        info = self.images().get(image_id)
        if info is None:
            raise HTTPException(404, "unknown image")
        return ImageSource.open(info.path)

    def thumbnail(self, image_id: str) -> bytes:
        """A small JPEG of the image, made once and cached on disk; the image is not kept open."""
        info = self.images().get(image_id)
        if info is None:
            raise HTTPException(404, "unknown image")
        stat = info.path.stat()
        # The file's size and time in the name make a replaced image get a new thumbnail.
        cached = self.data_dir / THUMBNAIL_FOLDER / f"{image_id}-{stat.st_size}-{int(stat.st_mtime)}.jpg"
        if cached.is_file():
            return cached.read_bytes()
        source = self._sources.get(image_id) or ImageSource.open(info.path)
        picture = source.thumbnail()
        cached.parent.mkdir(exist_ok=True)
        # Each writer has its own temporary file: the start-up pass and the page can make the same
        # thumbnail at once, and on Windows two writers of one file collide.
        partial = cached.with_name(f"{cached.stem}.{uuid.uuid4().hex}.part")
        partial.write_bytes(picture)
        try:
            partial.replace(cached)  # a reader never sees half a file
        except PermissionError:  # Windows: another writer is putting the same picture in place right now
            partial.unlink(missing_ok=True)
        return picture

    def truth(self, image_id: str) -> dict | None:
        """The marked cells of a labelled image, {"rows": (y, x, class index), "note"}, or None."""
        if image_id not in self._truth:
            info = self.images().get(image_id)
            path = info.path.with_name(info.path.stem + TRUTH_SUFFIX) if info else None
            self._truth[image_id] = _read_truth_or_none(path) if path is not None and path.is_file() else None
        return self._truth[image_id]

    def case(self, image_id: str) -> dict:
        """The image's case file, read once; empty fields when it has none."""
        if image_id not in self._cases:
            info = self.images().get(image_id)
            path = info.path.with_name(info.path.stem + CASE_SUFFIX) if info else None
            self._cases[image_id] = read_case(path) if path is not None and path.is_file() else NO_CASE
        return self._cases[image_id]

    def prepare_thumbnails(self) -> None:
        """Make the missing thumbnail of every task image; runs in the background at start-up."""
        for image_id, info in self.images().items():
            try:
                self.thumbnail(image_id)
            except Exception:  # an unreadable image is reported when it is opened
                log.exception("could not make a thumbnail of %s", info.name)
        log.info("thumbnails ready")

    def tile_name(self, image_id: str) -> str:
        """The tile name of a "tile:<name>" id. Raises HTTPException 404 for a test, unknown or absent tile."""
        name = image_id.removeprefix(TILE_PREFIX)
        if not image_id.startswith(TILE_PREFIX) or self.labelled is None or name not in self.labelled.split:
            raise HTTPException(404, "unknown labelled tile")
        return name

    def spec(self, model_id: str) -> ModelSpec:
        """The model's spec. Raises HTTPException 404 for an unknown model."""
        specs = {spec.id: spec for spec in list_models(self.models_dir)}
        if model_id not in specs:
            raise HTTPException(404, "unknown model")
        return specs[model_id]

    def is_loaded(self, model_id: str) -> bool:
        """Whether the model is already in memory, so a run needs no loading time."""
        return model_id in self._detectors

    def detector(self, spec: ModelSpec):
        """The loaded detector, loading it on first use and keeping the most recent ones."""
        if spec.id in self._detectors:
            self._detectors.move_to_end(spec.id)
            return self._detectors[spec.id]
        detector = load_detector(spec, self.device)
        self._detectors[spec.id] = detector
        while len(self._detectors) > LOADED_MODELS:
            self._detectors.popitem(last=False)
        return detector

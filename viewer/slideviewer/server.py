"""The local web server: images and tiles for the viewer, the model list, and detection runs.

It is meant to run on the user's own laptop and listens on 127.0.0.1 only, so it has no
accounts. It refuses any request whose Host header names another computer, which stops a web
page from reaching it through DNS rebinding. Images are addressed by an id from the listing,
never by a path.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from urllib.parse import urlsplit
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from typing import Literal

from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from slideviewer.adapters import ModelSpec, list_models, load_detector
from slideviewer.detection import detect_region
from slideviewer.images import ImageSource, list_images
from slideviewer.labelled import (
    SHOWN_SPLITS, SPLIT_NOTES, TILE_BATCH, LabelledTiles, detect_tiles, match_flags, pairing, score,
)
from slideviewer.runs import RunManager
from slideviewer.tiling import Cancelled

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Loaded models kept in memory; two fit comfortably in the 11 GB of an RTX 2080 Ti.
LOADED_MODELS = 2

# A blank region run once through each warmed model at start-up: 5 x 4 patches of 224 valid pixels,
# so one full batch of 16 and one partial batch load every GPU kernel a real run needs.
WARM_REGION = (896, 1120)

# The only names a browser on this computer uses for the server. A web page that points its own
# domain name at 127.0.0.1 (DNS rebinding) still sends that domain as the Host, so it is refused.
ALLOWED_HOSTS = ("127.0.0.1", "localhost")


class DetectRequest(BaseModel):
    """A run: which image, which model, and the region in full-resolution slide pixels."""

    image: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=64)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class ScoreRequest(BaseModel):
    """Score a model on one labelled tile: the image id is "tile:<name>"."""

    image: str = Field(min_length=6, max_length=80)
    model: str = Field(min_length=1, max_length=64)


class SplitRequest(BaseModel):
    """Score a model on every tile of a shown split."""

    split: Literal["dev", "train"]
    model: str = Field(min_length=1, max_length=64)


TILE_PREFIX = "tile:"


class Library:
    """Opened images and loaded models, shared by the request threads."""

    def __init__(self, data_dir: Path, models_dir: Path, device: str, labelled: LabelledTiles | None = None) -> None:
        self.data_dir, self.models_dir, self.device = Path(data_dir), Path(models_dir), device
        self.labelled = labelled
        self._sources: dict[str, ImageSource] = {}
        self._detectors: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()

    def images(self) -> dict:
        """Images in the data folder, by id."""
        return {info.id: info for info in list_images(self.data_dir)}

    def source(self, image_id: str) -> ImageSource:
        """The opened image for an id. Raises HTTPException 404 for an unknown id."""
        with self._lock:
            if image_id not in self._sources and image_id.startswith(TILE_PREFIX):
                self._sources[image_id] = ImageSource.from_array(self.labelled.image(self.tile_name(image_id)), 0.5)
            if image_id not in self._sources:
                info = self.images().get(image_id)
                if info is None:
                    raise HTTPException(404, "unknown image")
                self._sources[image_id] = ImageSource.open(info.path)
            return self._sources[image_id]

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


def training_classes() -> tuple[str, ...]:
    """The release's class names, in the order of the class indices in the marked centres."""
    from slideviewer.labelled import training_modules

    return tuple(training_modules()[0].CLASSES)


def warm_models(library: Library, runs: RunManager, model_ids) -> None:
    """Load each model and run a blank region through it, so the first real run is as fast as later ones.

    Runs in a background thread at start-up; a run asked for meanwhile waits for the current model.
    """
    for model_id in model_ids:
        try:
            spec = library.spec(model_id)

            def work(ticket, spec=spec):
                ticket.stage("warming", spec.name)
                library.detector(spec).detect(np.full((*WARM_REGION, 3), 230, dtype=np.uint8))

            runs.run(work, stage="warming")
            log.info("model %s is ready", model_id)
        except Exception:  # a model that fails here is reported when it is run
            log.exception("could not prepare model %s", model_id)


def create_app(
    data_dir: Path, models_dir: Path, device: str, warm: tuple[str, ...] = (), labelled: LabelledTiles | None = None
) -> FastAPI:
    """Build the app for a data folder (images) and a models folder (model folders).

    warm names models to load and run once in the background at start-up; labelled holds the
    CoNIC tiles with their marked centres, when the release is on this computer.
    """
    app = FastAPI(title="Slide viewer")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))
    library = Library(data_dir, models_dir, device, labelled)
    runs = RunManager()

    @app.middleware("http")
    async def same_site_posts_only(request, call_next):
        # A page on another site may send a plain POST here (to cancel a run, say); browsers mark it, so refuse it
        if request.method == "POST":
            origin = urlsplit(request.headers.get("origin", "")).hostname
            fetch_site = request.headers.get("sec-fetch-site", "same-origin")
            if (origin is not None and origin not in ALLOWED_HOSTS) or fetch_site not in ("same-origin", "none"):
                return JSONResponse({"detail": "Requests from other sites are refused."}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def revalidate_page(request, call_next):
        # The page and its scripts must never come from the browser's cache after the viewer is updated
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/api/images")
    def images() -> list[dict]:
        return [{"id": i.id, "name": i.name} for i in library.images().values()]

    @app.get("/api/images/{image_id}")
    def image_info(image_id: str) -> dict:
        source = library.source(image_id)
        return {"id": image_id, "width": source.width, "height": source.height, "mpp": source.mpp,
                "mpp_assumed": source.mpp_assumed, "dz_levels": source.dz_levels}

    @app.get("/dz/{image_id}.dzi")
    def dzi(image_id: str) -> Response:
        return Response(library.source(image_id).dzi(), media_type="application/xml")

    @app.get("/dz/{image_id}_files/{level}/{address}.jpeg")
    def tile(image_id: str, level: int, address: str) -> Response:
        source = library.source(image_id)
        try:
            col, row = (int(part) for part in address.split("_"))
            data = source.tile(level, col, row)
        except ValueError:
            raise HTTPException(404, "no such tile") from None
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/models")
    def models() -> list[dict]:
        return [spec.public() for spec in list_models(library.models_dir)]

    @app.post("/api/detect")
    def detect(request: DetectRequest) -> dict:
        source, spec = library.source(request.image), available_spec(request.model)

        def work(ticket):
            detector = ready_detector(ticket, spec)
            return detect_region(source, detector, request.x, request.y, request.w, request.h, cancel=ticket)

        result = run_or_report(work, spec)
        return result if result.get("cancelled") else {**result, "cancelled": False, "model": spec.id, "image": request.image}

    def run_or_report(work, spec: ModelSpec) -> dict:
        """Run work on the device; a cancel becomes {"cancelled": True} and a failure an HTTP error."""
        try:
            return runs.run(work)
        except Cancelled:
            return {"cancelled": True}
        except ValueError as error:  # includes RegionTooLarge, whose message says what to do
            raise HTTPException(400, str(error)) from None
        except Exception as error:  # a model that fails to load or run must not stop the server
            log.exception("run failed for model %s", spec.id)
            raise HTTPException(500, f"The model could not run: {error}") from None

    def ready_detector(ticket, spec: ModelSpec):
        """The loaded detector, reporting the loading stage when it is not in memory yet."""
        if not library.is_loaded(spec.id):
            ticket.stage("loading", spec.name)
        return library.detector(spec)

    def available_spec(model_id: str) -> ModelSpec:
        spec = library.spec(model_id)
        if not spec.available:
            raise HTTPException(503, spec.error)
        return spec

    @app.get("/api/tiles")
    def tiles() -> dict:
        if library.labelled is None:
            return {"available": False}
        splits = {s: {"count": len(library.labelled.names(s)), "note": SPLIT_NOTES[s]} for s in SHOWN_SPLITS}
        return {"available": True, "splits": splits}

    @app.get("/api/tiles/{split}")
    def tile_names(split: str) -> list[str]:
        if library.labelled is None or split not in SHOWN_SPLITS:
            raise HTTPException(404, "no such split")
        return library.labelled.names(split)

    @app.post("/api/score")
    def score_tile(request: ScoreRequest) -> dict:
        name, spec = library.tile_name(request.image), available_spec(request.model)
        tile, started = library.labelled.image(name), time.perf_counter()

        def work(ticket):
            detector = ready_detector(ticket, spec)
            ticket.stage("finding")
            return {"cells": detect_tiles(detector, tile[None])[0]}

        found = run_or_report(work, spec)
        if found.get("cancelled"):
            return found
        truth, cells = library.labelled.truth(name), found["cells"]
        truth_ok, cells_ok = match_flags(truth, cells, spec.classes)
        classes = training_classes()
        return {
            "cancelled": False, "image": request.image, "model": spec.id, "split": library.labelled.split[name],
            "note": SPLIT_NOTES[library.labelled.split[name]], "seconds": round(time.perf_counter() - started, 3),
            # +0.5: a centre given as a pixel index lies in the middle of that pixel on screen
            "truth": [{"x": float(x) + 0.5, "y": float(y) + 0.5, "cls": classes[int(c)], "matched": ok}
                      for (y, x, c), ok in zip(truth, truth_ok)],
            "cells": [{**c, "x": float(c["x"]) + 0.5, "y": float(c["y"]) + 0.5, "score": round(float(c["score"]), 3),
                       "matched": ok} for c, ok in zip(cells, cells_ok)],
            "pairing": pairing(spec.classes),
            **score([truth], [cells], spec.classes, spec.target_classes),
        }

    @app.post("/api/score-split")
    def score_split(request: SplitRequest) -> dict:
        if library.labelled is None:
            raise HTTPException(404, "the labelled tiles are not on this computer")
        spec, names = available_spec(request.model), library.labelled.names(request.split)
        started = time.perf_counter()

        def work(ticket):
            detector = ready_detector(ticket, spec)
            ticket.stage("scoring")
            cells_list = []
            for start in range(0, len(names), TILE_BATCH):
                if ticket():
                    raise Cancelled()
                batch = np.stack([library.labelled.image(n) for n in names[start : start + TILE_BATCH]])
                cells_list.extend(detect_tiles(detector, batch))
                ticket.progress(min(start + TILE_BATCH, len(names)), len(names))
            ticket.stage("pairing")
            return score([library.labelled.truth(n) for n in names], cells_list, spec.classes, spec.target_classes)

        result = run_or_report(work, spec)
        if result.get("cancelled"):
            return result
        return {**result, "cancelled": False, "model": spec.id, "split": request.split, "tiles": len(names),
                "note": SPLIT_NOTES[request.split], "seconds": round(time.perf_counter() - started, 1)}

    @app.get("/api/progress")
    def progress() -> dict:
        return runs.status()

    @app.post("/api/cancel")
    def cancel() -> dict:
        runs.cancel()
        return {"cancelled": True}

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    if warm:
        threading.Thread(target=warm_models, args=(library, runs, warm), daemon=True, name="warm-models").start()
    return app

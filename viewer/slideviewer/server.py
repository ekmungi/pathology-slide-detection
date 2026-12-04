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
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from slideviewer.adapters import ModelSpec, list_models
from slideviewer.detection import detect_region
from slideviewer.labelled import (
    SHOWN_SPLITS, SPLIT_NOTES, TILE_BATCH, LabelledTiles, detect_labelled, detect_tiles, match_flags, pairing, score,
)
from slideviewer.library import LOADED_MODELS, NO_CASE, TILE_PREFIX, Library  # noqa: F401  LOADED_MODELS: start-up reads it here
from slideviewer import sources
from slideviewer.runs import RunManager
from slideviewer.tiling import Cancelled

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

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
    # The panes of one region selection share a group: they queue behind each other, and a new
    # selection stops them all. Without a group, a run stops every earlier run.
    group: str | None = Field(default=None, max_length=40)


class ScoreRequest(BaseModel):
    """Score a model on one labelled tile: the image id is "tile:<name>"."""

    image: str = Field(min_length=6, max_length=80)
    model: str = Field(min_length=1, max_length=64)


class SourcesRequest(BaseModel):
    """Open the dialog to add a folder or pictures to a task; the paths come from the dialog, never from here."""

    task: str = Field(min_length=1, max_length=64)
    kind: Literal["folder", "files"]


class SplitRequest(BaseModel):
    """Score a model on every tile of a shown split."""

    split: Literal["dev", "train"]
    model: str = Field(min_length=1, max_length=64)
    group: str | None = Field(default=None, max_length=40)


def training_classes() -> tuple[str, ...]:
    """The release's class names, in the order of the class indices in the marked centres."""
    from slideviewer.labelled import training_modules

    return tuple(training_modules()[0].CLASSES)


def warm_models(library: Library, runs: RunManager, model_ids) -> None:
    """Load each model and run a blank region through it, so the first real run is as fast as later ones.

    Runs in a background thread at start-up; a run asked for meanwhile waits for the current model,
    and the next model's warm-up waits for that run. Warming never cancels a run.
    """
    for model_id in model_ids:
        try:
            spec = library.spec(model_id)

            def work(ticket, spec=spec):
                ticket.stage("warming", spec.name)
                library.detector(spec).detect(np.full((*WARM_REGION, 3), 230, dtype=np.uint8))

            runs.run(work, stage="warming", label=model_id, background=True)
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

    @app.get("/api/tasks")
    def tasks() -> list[dict]:
        return library.tasks()

    @app.get("/api/images")
    def images(task: str | None = None) -> list[dict]:
        return [{"id": i.id, "name": i.label, "task": i.task, "labelled": library.truth(i.id) is not None,
                 "case": library.case(i.id)} for i in library.images(task).values()]

    @app.get("/api/images/{image_id}")
    def image_info(image_id: str) -> dict:
        source = library.source(image_id)
        truth = None if image_id.startswith(TILE_PREFIX) else library.truth(image_id)
        return {"id": image_id, "width": source.width, "height": source.height, "mpp": source.mpp,
                "mpp_assumed": source.mpp_assumed, "dz_levels": source.dz_levels,
                "labelled": truth is not None, "truth_note": truth["note"] if truth else "",
                "case": library.case(image_id) if not image_id.startswith(TILE_PREFIX) else NO_CASE,
                # +0.5: a centre given as a pixel index lies in the middle of that pixel on screen
                "truth": [{"x": float(x) + 0.5, "y": float(y) + 0.5, "cls": training_classes()[int(c)]}
                          for y, x, c in truth["rows"]] if truth else []}

    @app.get("/api/images/{image_id}/thumbnail")
    def thumbnail(image_id: str) -> Response:
        return Response(library.thumbnail(image_id), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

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
        truth = None if request.image.startswith(TILE_PREFIX) else library.truth(request.image)
        region = (request.x, request.y, request.w, request.h)

        def work(ticket):
            detector = ready_detector(ticket, spec)
            if truth is not None:  # a labelled picture: scored the way the training evaluation scores
                return detect_labelled(source, detector, region, truth, cancel=ticket)
            return detect_region(source, detector, *region, cancel=ticket)

        result = run_or_report(work, spec, request.group)
        return result if result.get("cancelled") else {**result, "cancelled": False, "model": spec.id, "image": request.image}

    def run_or_report(work, spec: ModelSpec, group: str | None = None) -> dict:
        """Run work on the device; a cancel becomes {"cancelled": True} and a failure an HTTP error."""
        try:
            return runs.run(work, group=group, label=spec.id)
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

        result = run_or_report(work, spec, request.group)
        if result.get("cancelled"):
            return result
        return {**result, "cancelled": False, "model": spec.id, "split": request.split, "tiles": len(names),
                "note": SPLIT_NOTES[request.split], "seconds": round(time.perf_counter() - started, 1)}

    @app.get("/api/progress")
    def progress() -> dict:
        return runs.status()

    @app.post("/api/sources")
    def add_images(request: SourcesRequest) -> dict:
        if request.task not in {t["id"] for t in library.tasks()}:
            raise HTTPException(404, "There is no such task.")
        try:
            paths = sources.choose_paths(request.kind)
        except sources.DialogBusy as error:
            raise HTTPException(409, str(error)) from None
        except RuntimeError as error:
            raise HTTPException(500, str(error)) from None
        if not paths:
            return {"added": 0, "refused": [], "cancelled": True}
        try:
            added = sources.add_sources(library.data_dir, request.task, paths)
        except sources.SourcesUnreadable as error:
            raise HTTPException(409, str(error)) from None
        library.forget_scan()
        return {"added": added.added, "refused": added.refused, "cancelled": False}

    @app.post("/api/cancel")
    def cancel() -> dict:
        runs.cancel()
        return {"cancelled": True}

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    threading.Thread(target=library.prepare_thumbnails, daemon=True, name="thumbnails").start()
    if warm:
        threading.Thread(target=warm_models, args=(library, runs, warm), daemon=True, name="warm-models").start()
    return app

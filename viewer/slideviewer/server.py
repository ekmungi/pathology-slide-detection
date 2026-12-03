"""The local web server: images and tiles for the viewer, the model list, and detection runs.

It is meant to run on the user's own laptop and listens on 127.0.0.1 only, so it has no
accounts. It refuses any request whose Host header names another computer, which stops a web
page from reaching it through DNS rebinding. Images are addressed by an id from the listing,
never by a path.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from slideviewer.adapters import ModelSpec, list_models, load_detector
from slideviewer.detection import RegionTooLarge, detect_region
from slideviewer.images import ImageSource, list_images
from slideviewer.runs import RunManager
from slideviewer.tiling import Cancelled

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Loaded models kept in memory; two fit comfortably in the 11 GB of an RTX 2080 Ti.
LOADED_MODELS = 2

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


class Library:
    """Opened images and loaded models, shared by the request threads."""

    def __init__(self, data_dir: Path, models_dir: Path, device: str) -> None:
        self.data_dir, self.models_dir, self.device = Path(data_dir), Path(models_dir), device
        self._sources: dict[str, ImageSource] = {}
        self._detectors: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()

    def images(self) -> dict:
        """Images in the data folder, by id."""
        return {info.id: info for info in list_images(self.data_dir)}

    def source(self, image_id: str) -> ImageSource:
        """The opened image for an id. Raises HTTPException 404 for an unknown id."""
        with self._lock:
            if image_id not in self._sources:
                info = self.images().get(image_id)
                if info is None:
                    raise HTTPException(404, "unknown image")
                self._sources[image_id] = ImageSource.open(info.path)
            return self._sources[image_id]

    def spec(self, model_id: str) -> ModelSpec:
        """The model's spec. Raises HTTPException 404 for an unknown model."""
        specs = {spec.id: spec for spec in list_models(self.models_dir)}
        if model_id not in specs:
            raise HTTPException(404, "unknown model")
        return specs[model_id]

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


def create_app(data_dir: Path, models_dir: Path, device: str) -> FastAPI:
    """Build the app for a data folder (images) and a models folder (model folders)."""
    app = FastAPI(title="Slide viewer")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))
    library = Library(data_dir, models_dir, device)
    runs = RunManager()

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
        source = library.source(request.image)
        spec = library.spec(request.model)
        if not spec.available:
            raise HTTPException(503, spec.error)

        def work(cancel):
            detector = library.detector(spec)
            return detect_region(source, detector, request.x, request.y, request.w, request.h, cancel=cancel)

        try:
            result = runs.run(work)
        except Cancelled:
            return {"cancelled": True}
        except RegionTooLarge as error:
            raise HTTPException(400, str(error)) from None
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        except Exception as error:  # a model that fails to load or run must not stop the server
            log.exception("run failed for model %s", spec.id)
            raise HTTPException(500, f"the model could not run: {error}") from None
        return {**result, "cancelled": False, "model": spec.id, "image": request.image}

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app

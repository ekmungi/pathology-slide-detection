"""Open whole-slide files and ordinary pictures behind one interface.

OpenSlide reads the slide formats; its ImageSlide wraps ordinary pictures, so tiles for the
viewer and regions for a model come from the same code for both kinds of image.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openslide
from openslide.deepzoom import DeepZoomGenerator
from PIL import Image

from slideviewer.adapters import DEFAULT_TASK

# Resolution assumed for a picture that carries none: 0.5 µm per pixel is the 20x
# magnification of the Lizard and CoNIC images. A sidecar "<file>.json" overrides it.
DEFAULT_MPP = 0.5

SLIDE_SUFFIXES = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".bif", ".vms", ".svslide"}
PICTURE_SUFFIXES = {".png", ".jpg", ".jpeg"}

# Deep Zoom tiles of 254 pixels plus 1 pixel of overlap give 256-pixel tiles in the browser.
TILE_SIZE = 254
TILE_OVERLAP = 1
TILE_QUALITY = 85
THUMBNAIL_SIZE = 192  # pixels on the longer side of a picture in the image panel


@dataclass(frozen=True)
class ImageInfo:
    """An image found in the data folder; it is opened only when it is used."""

    id: str
    name: str
    path: Path
    task: str = DEFAULT_TASK  # the top folder under the data folder, such as "inflammation"

    @property
    def label(self) -> str:
        """The file name without its task folder, as the image panel shows it."""
        return self.name.split("/", 1)[-1]


def list_images(folder: Path) -> list[ImageInfo]:
    """Return the supported images under a folder, sorted by name, with a stable short id each."""
    folder = Path(folder)
    found = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder).as_posix()
        if relative.startswith(".") or "/." in relative:  # hidden folders, such as the thumbnail cache
            continue
        if path.is_file() and path.suffix.lower() in SLIDE_SUFFIXES | PICTURE_SUFFIXES:
            image_id = hashlib.sha1(relative.encode()).hexdigest()[:10]
            # An image at the top of the data folder, the layout from before tasks existed, joins the default task
            task = relative.split("/", 1)[0] if "/" in relative else DEFAULT_TASK
            found.append(ImageInfo(id=image_id, name=relative, path=path, task=task))
    return found


class ImageSource:
    """One opened image: its size, its resolution, its viewer tiles and its regions."""

    def __init__(self, slide: openslide.AbstractSlide, mpp: float, mpp_assumed: bool) -> None:
        self._slide = slide
        self._zoom = DeepZoomGenerator(slide, tile_size=TILE_SIZE, overlap=TILE_OVERLAP, limit_bounds=False)
        # ImageSlide wraps a Pillow image, which is not safe to read from two threads at once.
        # OpenSlide itself is thread-safe, so slides need no lock and tiles keep flowing while a
        # large region is read for a run.
        is_picture = isinstance(slide, openslide.ImageSlide)
        self._lock = threading.Lock() if is_picture else contextlib.nullcontext()
        self.width, self.height = slide.dimensions
        self.mpp = mpp
        self.mpp_assumed = mpp_assumed

    @classmethod
    def open(cls, path: Path) -> ImageSource:
        """Open a slide or a picture. Raises FileNotFoundError or openslide's error on a bad file."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        slide = openslide.open_slide(str(path))
        mpp, assumed = _resolution(path, slide)
        return cls(slide, mpp, assumed)

    @classmethod
    def from_array(cls, pixels: np.ndarray, mpp: float) -> ImageSource:
        """Open an RGB array held in memory, such as a labelled tile, at a known resolution."""
        return cls(openslide.ImageSlide(Image.fromarray(np.ascontiguousarray(pixels))), mpp, False)

    @property
    def dz_levels(self) -> int:
        """Number of Deep Zoom levels; the last one is full resolution."""
        return self._zoom.level_count

    def thumbnail(self, size: int = THUMBNAIL_SIZE) -> bytes:
        """A small JPEG of the whole image for the image panel."""
        with self._lock:
            picture = self._slide.get_thumbnail((size, size))
        out = io.BytesIO()
        _on_white(picture.convert("RGBA")).save(out, "JPEG", quality=TILE_QUALITY)
        return out.getvalue()

    def dzi(self) -> str:
        """The Deep Zoom descriptor that OpenSeadragon reads."""
        return self._zoom.get_dzi("jpeg")

    def tile(self, level: int, col: int, row: int) -> bytes:
        """One viewer tile as JPEG bytes. Raises ValueError for an address outside the image."""
        if not 0 <= level < self.dz_levels:
            raise ValueError(f"no level {level}")
        cols, rows = self._zoom.level_tiles[level]
        if not (0 <= col < cols and 0 <= row < rows):
            raise ValueError(f"no tile {col},{row} at level {level}")
        with self._lock:
            image = self._zoom.get_tile(level, (col, row))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=TILE_QUALITY)
        return buffer.getvalue()

    def read(self, x: int, y: int, w: int, h: int, target_mpp: float) -> np.ndarray:
        """Read a region given in full-resolution pixels and resample it to target_mpp.

        Returns an RGB uint8 array of about (h, w) * mpp / target_mpp. Areas outside the image
        come back white.
        """
        if w <= 0 or h <= 0 or target_mpp <= 0:
            raise ValueError("region size and resolution must be positive")
        factor = target_mpp / self.mpp
        out_size = (max(1, round(w / factor)), max(1, round(h / factor)))
        level = self._slide.get_best_level_for_downsample(factor)
        down = self._slide.level_downsamples[level]
        level_size = (math.ceil(w / down), math.ceil(h / down))
        with self._lock:
            rgba = self._slide.read_region((int(x), int(y)), level, level_size)
        rgb = _on_white(rgba)
        if rgb.size != out_size:
            rgb = rgb.resize(out_size, Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def _resolution(path: Path, slide: openslide.AbstractSlide) -> tuple[float, bool]:
    """Return (µm per pixel, assumed?) from a sidecar file, the slide's metadata, or the default."""
    # Either name is accepted beside the picture: tile.png.json, or tile.json as the export writes.
    for sidecar in (path.with_name(path.name + ".json"), path.with_suffix(".json")):
        if sidecar.is_file():
            mpp = json.loads(sidecar.read_text()).get("mpp")
            if mpp:
                return float(mpp), False
    value = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if value:
        return float(value), False
    return DEFAULT_MPP, True


def _on_white(rgba: Image.Image) -> Image.Image:
    """Flatten an RGBA region onto white, so transparent areas (outside the slide) read as glass."""
    background = Image.new("RGB", rgba.size, (255, 255, 255))
    background.paste(rgba, mask=rgba.getchannel("A") if rgba.mode == "RGBA" else None)
    return background

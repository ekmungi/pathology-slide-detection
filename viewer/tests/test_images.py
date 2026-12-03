"""Opening images, serving tiles, and reading a region at the model's resolution."""

import io
import json

import numpy as np
import pytest
import tifffile
from PIL import Image

from slideviewer.images import DEFAULT_MPP, ImageSource, list_images


def marked_picture(path, width=600, height=400, marker=(301, 151)):
    """Save a pink picture with one black 4x4 square whose top-left corner is at marker."""
    pixels = np.full((height, width, 3), (230, 180, 210), dtype=np.uint8)
    x, y = marker
    pixels[y : y + 4, x : x + 4] = 0
    Image.fromarray(pixels).save(path)
    return pixels


def test_ordinary_picture_opens_with_default_resolution(tmp_path):
    marked_picture(tmp_path / "a.png")
    source = ImageSource.open(tmp_path / "a.png")
    assert (source.width, source.height) == (600, 400)
    assert source.mpp == DEFAULT_MPP
    assert source.mpp_assumed


def test_sidecar_sets_resolution(tmp_path):
    marked_picture(tmp_path / "a.png")
    (tmp_path / "a.png.json").write_text(json.dumps({"mpp": 0.25}))
    source = ImageSource.open(tmp_path / "a.png")
    assert source.mpp == 0.25
    assert not source.mpp_assumed


def test_deep_zoom_descriptor_and_tile(tmp_path):
    marked_picture(tmp_path / "a.png")
    source = ImageSource.open(tmp_path / "a.png")
    assert 'Width="600"' in source.dzi() and 'Height="400"' in source.dzi()
    tile = Image.open(io.BytesIO(source.tile(source.dz_levels - 1, 0, 0)))
    assert tile.format == "JPEG"


def test_tile_out_of_range_raises(tmp_path):
    marked_picture(tmp_path / "a.png")
    source = ImageSource.open(tmp_path / "a.png")
    with pytest.raises(ValueError):
        source.tile(source.dz_levels - 1, 99, 99)


def test_read_at_native_resolution_is_an_exact_crop(tmp_path):
    pixels = marked_picture(tmp_path / "a.png")
    source = ImageSource.open(tmp_path / "a.png")
    region = source.read(250, 100, 120, 90, target_mpp=source.mpp)
    assert region.shape == (90, 120, 3)
    assert np.array_equal(region, pixels[100:190, 250:370])


def test_read_at_coarser_resolution_halves_the_size(tmp_path):
    marked_picture(tmp_path / "a.png")
    source = ImageSource.open(tmp_path / "a.png")
    region = source.read(200, 100, 200, 100, target_mpp=source.mpp * 2)
    assert region.shape == (50, 100, 3)
    dark = np.argwhere(region.sum(axis=2) < 300)
    centre = dark.mean(axis=0)  # the marker's centre (303, 153) maps to ((303-200)/2, (153-100)/2)
    assert abs(centre[1] - 51.5) <= 1 and abs(centre[0] - 26.5) <= 1


def test_read_outside_the_image_is_white(tmp_path):
    marked_picture(tmp_path / "a.png")
    source = ImageSource.open(tmp_path / "a.png")
    region = source.read(590, 390, 20, 20, target_mpp=source.mpp)
    assert region[-1, -1].tolist() == [255, 255, 255]


def test_pyramidal_tiff_opens_as_a_slide(tmp_path):
    path = tmp_path / "slide.tif"
    base = np.full((1024, 1024, 3), (230, 180, 210), dtype=np.uint8)
    with tifffile.TiffWriter(path) as tif:
        for level in (base, base[::2, ::2], base[::4, ::4]):
            # 0.5 µm per pixel at level 0 = 20,000 pixels per centimetre.
            tif.write(level, tile=(256, 256), photometric="rgb", resolution=(20000, 20000), resolutionunit="CENTIMETER")
    source = ImageSource.open(path)
    assert (source.width, source.height) == (1024, 1024)
    assert source.read(0, 0, 512, 512, target_mpp=source.mpp * 4).shape == (128, 128, 3)


def test_list_images_finds_supported_files_only(tmp_path):
    marked_picture(tmp_path / "a.png")
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / "a.png.json").write_text("{}")
    names = [info.name for info in list_images(tmp_path)]
    assert names == ["a.png"]


def test_open_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ImageSource.open(tmp_path / "missing.svs")

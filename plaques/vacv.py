"""The VACVPlaque dataset: download, read, and prepare each photo at the network's working scale.

VACVPlaque (De et al., Scientific Data 2025; data doi 10.14278/rodare.3003, CC BY 4.0) holds 211 phone photographs
(3264 x 2448 pixels) of vaccinia-virus plaque assays in 6-well plates, with a uint16 instance mask for the plaques and
one for the wells. It is fetched onto the machine's own disk each session (fetch mode) and checked against the MD5 sums
of the RODARE record; nothing is kept in Drive.

Reads: the RODARE record's three zips (downloaded when missing), the unpacked images/, plaque_masks/ and well_masks/.
Writes or returns: the unpacked folders under the work data folder, and per photo a dict of working-scale arrays.
Used by: plaques/train.py, plaques/evaluate.py, plaques/make_split.py and tests/test_plaques_data.py.
"""
import hashlib
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

import paths
from plaques import detector

NAME = "vacvplaque"
RECORD_URL = "https://rodare.hzdr.de/record/3003/files/{file}?download=1"
# The official holdouts as published, with the MD5 sums of the RODARE record (read on 2026-12-03).
ZIPS = {"train": ("VACVPlaque_train.zip", "5c625c046fcdfc20aa4588303b7495c9"),
        "validation": ("VACVPlaque_validation.zip", "36619b3a55f5ad9c9b1a67720160c703"),
        "test": ("VACVPlaque_test.zip", "c7de57674d8a98f13d7949834c9c65fb")}
SUBFOLDERS = ("images", "plaque_masks", "well_masks")
READY_MARKER = ".unpacked"


def md5sum(path):
    """Returns the MD5 hex digest of a file, read in 8 MB chunks."""
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive, target):
    """Unpacks a zip into `target`, refusing any member whose path would leave it."""
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            parts = PurePosixPath(member).parts
            if member.startswith("/") or ".." in parts or ":" in member:
                raise ValueError(f"unsafe path {member!r} in {archive}")
        z.extractall(target)


def ensure_data(work_dir=None, download=urllib.request.urlretrieve):
    """Returns the folder holding train/, validation/ and test/, downloading and unpacking any holdout that is missing.

    A zip downloaded here is deleted once unpacked, because the unpacked copy is what a run reads. A zip that was
    already in the folder is kept: it may be a kept copy of the dataset, such as the one in the Drive-synced folder.
    """
    root = Path(work_dir or paths.work_data_dir()) / NAME
    for split, (file, md5) in ZIPS.items():
        folder = root / split
        if (folder / READY_MARKER).is_file() or all((folder / s).is_dir() for s in SUBFOLDERS):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        archive = root / file
        downloaded = not archive.is_file() or md5sum(archive) != md5
        if downloaded:
            download(RECORD_URL.format(file=file), archive)
        if md5sum(archive) != md5:
            raise ValueError(f"{file} does not match the RODARE checksum {md5}; delete it and run again")
        safe_extract(archive, folder)
        (folder / READY_MARKER).write_text(md5 + "\n")
        if downloaded:
            archive.unlink()
    return root


def list_photos(root, official_split):
    """Returns the sorted photo file names of one official holdout."""
    return sorted(p.name for p in (Path(root) / official_split / "images").glob("*.tif"))


def read_photo(root, official_split, name):
    """Returns (image uint8 (H, W, 3), plaque labels int64 (H, W), well labels int64 (H, W)) at full resolution."""
    from PIL import Image

    folder = Path(root) / official_split
    image = np.asarray(Image.open(folder / "images" / name).convert("RGB"))
    plaques = np.asarray(Image.open(folder / "plaque_masks" / name)).astype(np.int64)
    wells = np.asarray(Image.open(folder / "well_masks" / name)).astype(np.int64)
    if plaques.shape != image.shape[:2] or wells.shape != image.shape[:2]:
        raise ValueError(f"{name}: masks {plaques.shape} and {wells.shape} do not match the image {image.shape[:2]}")
    return image, plaques, wells


def label_centres(labels):
    """Returns an (N, 2) float32 array of the centre of mass (y, x) of every non-zero label."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(ndimage.center_of_mass(np.ones(labels.shape), labels, ids), dtype=np.float32).reshape(-1, 2)


def shrink_mask(mask, size):
    """Returns a uint8 0/1 mask at `size` (h, w): a pixel is set when more than half of the area it covers is set."""
    t = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None, None]
    return (F.interpolate(t, size=size, mode="area")[0, 0] > 0.5).to(torch.uint8).numpy()


def shrink_labels(labels, size):
    """Returns the label image sampled at the centres of the output pixels (nearest neighbour) at `size` (h, w)."""
    ys = np.minimum(((np.arange(size[0]) + 0.5) * labels.shape[0] / size[0]).astype(int), labels.shape[0] - 1)
    xs = np.minimum(((np.arange(size[1]) + 0.5) * labels.shape[1] / size[1]).astype(int), labels.shape[1] - 1)
    return labels[np.ix_(ys, xs)].astype(np.int32)


def prepare(image, plaques, wells, scale):
    """Returns the working-scale arrays of one photo: image, area masks, label images and plaque centres."""
    small = detector.resize_rgb(image, scale)
    size = small.shape[:2]
    centres = label_centres(plaques)
    return {"image": small,
            "plaque_area": shrink_mask(plaques > 0, size), "well_area": shrink_mask(wells > 0, size),
            "plaque_labels": shrink_labels(plaques, size), "well_labels": shrink_labels(wells, size),
            # Centres move with the pixel grid: full-resolution pixel centre (y + 0.5) lands at (y + 0.5) * scale
            "centres": ((centres + 0.5) * scale - 0.5).astype(np.float32)}


def load_items(root, entries, scale, cache_dir=None):
    """Returns one prepared dict per (official split, name) entry, cached as .npz in cache_dir when given."""
    items = []
    for official, name in entries:
        cached = Path(cache_dir) / f"{Path(name).stem}_s{scale}.npz" if cache_dir else None
        if cached is not None and cached.is_file():
            with np.load(cached) as data:
                item = {k: data[k] for k in data.files}
        else:
            item = prepare(*read_photo(root, official, name), scale)
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cached, **item)
        items.append({**item, "name": name})
    return items

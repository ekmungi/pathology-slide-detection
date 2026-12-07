"""The VACVPlaque dataset: read it from its dataset folder and prepare each photo at the network's working scale.

VACVPlaque (De et al., Scientific Data 2025; data doi 10.14278/rodare.3003, CC BY 4.0) holds 211 phone photographs
(3264 x 2448 pixels) of vaccinia-virus plaque assays in 6-well plates, with a uint16 instance mask for the plaques and
one for the wells. The source publishes it as three zips, one per official holdout; those zips are the dataset's raw/,
and unpacking them builds prepared/, which is what a run reads.

Reads: the dataset folder under the artifacts folder's data/, whose source.md gives the mode, the licence, the links
and a checksum for every zip in raw/; the data store checks each zip against that note before this module reads it.
Writes or returns: the unpacked holdout folders in the dataset's prepared/, and per photo a dict of working-scale
arrays.
Used by: plaques/train.py, plaques/evaluate.py, plaques/make_split.py and tests/test_plaques.py.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

import datastore
import paths
from plaques import detector

NAME = "vacvplaque"
# The official holdouts, and the zip the source publishes each one as. The addresses are not here: they are the
# "- download:" lines of the dataset's source.md, which also records a SHA-256 and a size for every zip, so one
# place holds a link and the checksum of what it brings down, and a changed source is noticed.
ARCHIVES = {"train": "VACVPlaque_train.zip",
            "validation": "VACVPlaque_validation.zip",
            "test": "VACVPlaque_test.zip"}
SUBFOLDERS = ("images", "plaque_masks", "well_masks")


def prepare_vacv(raw, prepared):
    """Unpacks each published zip of `raw` into `prepared`/<holdout>, giving the folder layout a run reads.

    The data store calls this whenever prepared/ is missing, half-built, or was built from different raw/ files, so
    the unpacked copy is always derived from the zips the source note records. prepared/ is never recorded itself and
    can be deleted at any time. Each zip holds images/, plaque_masks/ and well_masks/ at its top level, so it is
    unpacked into a folder named after its holdout.

    Args:
        raw: the dataset's raw/ folder, holding the three published zips.
        prepared: the dataset's prepared/ folder, which the data store has just created empty.

    Raises:
        FileNotFoundError: when a holdout's zip is not in raw/, so that a missing zip is named rather than skipped.
    """
    for split, archive in ARCHIVES.items():
        source = Path(raw) / archive
        if not source.is_file():
            raise FileNotFoundError(f"{archive} is not in {raw}, so the {split} holdout cannot be prepared")
        datastore.unpack(source, Path(prepared) / split)       # vets every member before it writes anything


def ensure_data(data_dir=None, work_dir=None, mode=None, on_colab=None):
    """Returns the folder holding train/, validation/ and test/, once the data store has checked and unpacked raw/.

    The note decides who fills raw/: in fetch mode the data store downloads the links it lists, in store mode a
    person has put the zips there. A zip that is missing or does not match its recorded checksum stops the run here.

    Args:
        data_dir: the folder that holds the dataset folders; defaults to the artifacts folder's data/.
        work_dir: the machine's own work folder, where a Colab machine keeps its copy of the dataset; defaults to
            paths.work_data_dir().
        mode: the mode the caller believes the dataset is in, or None to accept whatever the note says.
        on_colab: set only by tests; by default the machine is asked.

    Returns:
        The dataset's prepared/ folder, holding one subfolder per official holdout.
    """
    found = datastore.resolve(NAME, mode, data_dir or paths.data_dir(), work_dir or paths.work_data_dir(),
                              prepare=prepare_vacv, on_colab=on_colab)
    return found.prepared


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

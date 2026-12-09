"""CoNIC data: download, loading, the stored split, nucleus centres and the per-class centre targets.

The CoNIC public release holds 4,981 patches of 256 by 256 pixels at about 0.5 micrometres per pixel, cut from 238
source images of colon tissue (the Lizard dataset). Each patch has an instance map (one integer per nucleus) and a
class map with six nucleus classes.

Reads: images.npy, labels.npy and patch_info.csv of the CoNIC release, from the dataset folder under the artifacts
folder's data/, whose source.md gives the mode, the licence and a checksum for every file; the data store checks each
one against that note before this module reads it. The split is rebuilt from the patch names and checked against
SPLIT_SHA256.
Writes or returns: numpy arrays, one array of nucleus centres per patch, the per-class target maps, and a PyTorch
dataset that yields (image tensor, target maps); nothing is written outside the dataset's own folder.
Used by: train.py, baseline.py, tools/make_split.py and tests/test_conic.py.
"""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

import datastore
import paths

# The six Lizard classes in the order of the class map's values 1 to 6 (0 is background).
CLASSES = ("neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective")
# The four inflammatory classes the project reports as its headline, in KongNet's table order.
TARGET_CLASSES = ("lymphocyte", "plasma", "neutrophil", "eosinophil")
# Micrometres per pixel of the CoNIC patches (20x objective).
MPP = 0.5
PATCH_SIZE = 256

# The dataset's folder name under the artifacts folder's data/, and the three released files this module reads.
# The address of the release is not here: it is a "- download:" line in the dataset's source.md, so that a link and
# the checksums of the files it brings down sit in one place and a changed source is noticed.
NAME = "conic"
FILES = ("images.npy", "labels.npy", "patch_info.csv")
# The split is rebuilt from the patch names on every run rather than stored, so the repository holds code only.
# The fingerprint (SHA-256 of the split written as CSV) is that of the split every recorded run used; load_split
# refuses to go on if a different library version or release would give a different split.
SPLIT_SEED = 0
SPLIT_SHA256 = "cf80119df15a8ea3f79c2233f717988f39e3967835350866a57ceab122d04b53"
SPLITS = ("train", "dev", "test")

# ImageNet channel statistics: fixed values, so no statistic is computed over the CoNIC data itself.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# How many positions each training patch has in the draws of an epoch. The balanced draws pick patches with
# replacement, so a patch rich in rare classes comes up several times in one epoch (up to 7 to 10 times in the training
# split); the flip, turn and stain of a draw depend on its position, so with one position per patch every repeat was
# the same picture, about 43% of an epoch's 3,431 draws. With 256 positions about 10 draws per epoch (0.3%) still
# repeat a picture, and each patch keeps its share of the draws.
COPIES = 256


def fetch_conic(raw, links):
    """Downloads the CoNIC release into `raw` with gdown, from the links the dataset's source note lists.

    The release is published as one Google Drive folder rather than one address per file, so the data store hands the
    note's links to this function and expects the files the note lists to be in `raw` afterwards. It is the only code
    here that uses the network, and it runs only when the note is in fetch mode and raw/ is empty.

    Args:
        raw: the dataset's raw/ folder, which the data store has already created.
        links: the note's "- download:" lines, in the order it gives them.

    Raises:
        ValueError: when the note lists no link, so there is nothing to fetch.
    """
    import gdown  # imported here so the rest of the module works without it

    if not links:
        raise ValueError(f"the source note of {NAME} lists no '- download:' link, so there is nothing to fetch")
    for url in links:
        gdown.download_folder(url=url, output=str(raw), quiet=False)


def ensure_data(data_dir=None, work_dir=None, mode=None, on_colab=None):
    """Returns the folder holding the release files, once the data store has checked them against the source note.

    The note decides who fills raw/: in store mode a person has put the files there, in fetch mode the note's links
    are downloaded. A file that is missing, changed or not listed stops the run here, before any training reads it.

    Args:
        data_dir: the folder that holds the dataset folders; defaults to the artifacts folder's data/.
        work_dir: the machine's own work folder, where a Colab machine keeps its copy of the dataset; defaults to
            paths.work_data_dir().
        mode: the mode the caller believes the dataset is in, or None to accept whatever the note says.
        on_colab: set only by tests; by default the machine is asked.

    Returns:
        The dataset's raw/ folder, which holds the released files.

    Raises:
        FileNotFoundError: when raw/ does not hold the three files this module reads.
    """
    found = datastore.resolve(NAME, mode, data_dir or paths.data_dir(), work_dir or paths.work_data_dir(),
                              fetch=fetch_conic, on_colab=on_colab)
    missing = [name for name in FILES if not (found.raw / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the CoNIC dataset is missing {missing} in {found.raw}")
    return found.raw


def read_patch_names(folder):
    """Returns the patch names of patch_info.csv in file order, such as 'consep_1-0000'."""
    with open(Path(folder) / "patch_info.csv", newline="") as handle:
        rows = list(csv.reader(handle))
    return [row[0] for row in rows[1:]]  # the first row is the header 'patch_info'


def load_arrays(folder):
    """Returns (images, labels, names): uint8 images (N, 256, 256, 3), uint16 labels (N, 256, 256, 2) and patch names.

    The arrays are memory-mapped, so nothing is read until it is used. labels[..., 0] is the instance map and
    labels[..., 1] the class map.
    """
    folder = Path(folder)
    images = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
    names = read_patch_names(folder)
    if not (len(images) == len(labels) == len(names)):
        raise ValueError(f"the release is inconsistent: {len(images)} images, {len(labels)} labels, {len(names)} names")
    return images, labels, names


def source_image(name):
    """Returns the source image of a patch name: 'crag_12-0003' gives 'crag_12'."""
    return name.rsplit("-", 1)[0]


def cohort(name):
    """Returns the cohort (the dataset the source image came from) of a patch name: 'crag_12-0003' gives 'crag'."""
    return source_image(name).split("_")[0]


def make_split(names, seed=0, dev_fraction=0.15, test_fraction=0.15):
    """Returns {patch name: 'train' | 'dev' | 'test'}, grouped by source image and stratified by cohort.

    Within each cohort the source images are sorted, shuffled with the seed, and the first test_fraction of them go to
    the held-out test, the next dev_fraction to development and the rest to training (each at least one image), so no
    source image can be in two splits and every cohort appears in every split.
    """
    # 1. Collect the source images of each cohort in a fixed (sorted) order
    by_cohort = {}
    for image in sorted({source_image(n) for n in names}):
        by_cohort.setdefault(image.split("_")[0], []).append(image)
    # 2. Shuffle each cohort's images with one generator and cut the order into test, dev and train
    rng = np.random.default_rng(seed)
    image_split = {}
    for name in sorted(by_cohort):
        images = by_cohort[name]
        order = [images[i] for i in rng.permutation(len(images))]
        n_test = max(1, round(test_fraction * len(images)))
        n_dev = max(1, round(dev_fraction * len(images)))
        for position, image in enumerate(order):
            image_split[image] = "test" if position < n_test else ("dev" if position < n_test + n_dev else "train")
    # 3. Every patch takes the split of its source image
    return {n: image_split[source_image(n)] for n in names}


def split_text(assignment):
    """Returns the split as CSV text (patch name, source image, split), sorted by patch name, with a header row."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["patch", "source_image", "split"])
    for name in sorted(assignment):
        writer.writerow([name, source_image(name), assignment[name]])
    return buffer.getvalue()


def split_digest(assignment):
    """Returns the SHA-256 fingerprint of the split's CSV text, which load_split compares with SPLIT_SHA256."""
    return hashlib.sha256(split_text(assignment).encode("utf-8")).hexdigest()


def load_split(names, expected=SPLIT_SHA256):
    """Returns {patch name: split} for the release's patch names, after checking it is the recorded split.

    Raises RuntimeError when the fingerprint differs, which means the release or the shuffling changed and the
    scores would no longer be comparable with earlier runs.
    """
    assignment = make_split(names, seed=SPLIT_SEED)
    digest = split_digest(assignment)
    if digest != expected:
        raise RuntimeError(f"the rebuilt split has fingerprint {digest}, not the recorded {expected}; "
                           "check the CoNIC release and the numpy version before training")
    return assignment


def write_split(path, assignment):
    """Writes the split's CSV text to `path`, for reading by a person or another tool."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(split_text(assignment), encoding="utf-8", newline="\n")


def read_split(path):
    """Returns {patch name: split} from a split CSV written by write_split."""
    with open(path, newline="") as handle:
        return {row["patch"]: row["split"] for row in csv.DictReader(handle)}


def split_indices(names, assignment, split):
    """Returns the positions in `names` of the patches assigned to `split`, in file order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose one of {SPLITS}")
    return [i for i, n in enumerate(names) if assignment[n] == split]


def centres_from_labels(instance_map, class_map):
    """Returns an (N, 3) float array of nucleus centres: row = (y, x, class index 0-5), one row per nucleus.

    A centre is the centre of mass of the nucleus's pixels. Each CoNIC nucleus carries one class (checked on the whole
    release on 2026-12-03), so the class is read as the largest class value inside the nucleus.
    """
    from scipy import ndimage

    instance_map = np.asarray(instance_map).astype(np.int64)
    ids = np.unique(instance_map)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    centres = np.array(ndimage.center_of_mass(np.ones_like(instance_map), instance_map, ids), dtype=np.float32)
    classes = np.array(ndimage.maximum(np.asarray(class_map), instance_map, ids), dtype=np.float32) - 1
    keep = (classes >= 0) & (classes < len(CLASSES))  # drops a nucleus whose class is background
    return np.concatenate([centres, classes[:, None]], axis=1)[keep]


def all_centres(labels, indices=None):
    """Returns a list with the centres array of each patch in `indices` (all patches when None)."""
    indices = range(len(labels)) if indices is None else indices
    return [centres_from_labels(labels[i, :, :, 0], labels[i, :, :, 1]) for i in indices]


def disk_offsets(diameter=5):
    """Returns the (dy, dx) offsets of a filled disk of the given diameter in pixels (21 pixels for diameter 5)."""
    r = diameter / 2
    span = int(np.floor(r))
    return [(dy, dx) for dy in range(-span, span + 1) for dx in range(-span, span + 1) if dy * dy + dx * dx <= r * r]


def render_targets(centres, shape=(PATCH_SIZE, PATCH_SIZE), n_classes=len(CLASSES), diameter=5):
    """Returns a float32 array (n_classes, H, W) with a filled disk at every centre in that class's channel.

    KongNet turns centres into disks of 5 pixels diameter at 0.5 micrometres per pixel (section 3.2 of
    arXiv:2510.23559v2), so a small shift of the predicted peak still lands on the target.
    """
    target = np.zeros((n_classes, *shape), dtype=np.float32)
    if len(centres) == 0:
        return target
    ys = np.rint(centres[:, 0]).astype(int)
    xs = np.rint(centres[:, 1]).astype(int)
    cs = centres[:, 2].astype(int)
    for dy, dx in disk_offsets(diameter):
        y, x = ys + dy, xs + dx
        inside = (y >= 0) & (y < shape[0]) & (x >= 0) & (x < shape[1])
        target[cs[inside], y[inside], x[inside]] = 1.0
    return target


def to_tensor(image):
    """Returns a float32 (3, H, W) torch tensor from a uint8 (H, W, 3) image, normalised with ImageNet statistics."""
    import torch

    scaled = (np.asarray(image, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(scaled.transpose(2, 0, 1)))


class ConicPatches:
    """A map-style dataset of CoNIC patches that yields (image tensor, target maps tensor).

    With augment=True each item is flipped and rotated at random and its stain is jittered; the random draws depend
    only on (seed, epoch, position), so a resumed run sees the same augmented images. Set `epoch` before each epoch.
    Position p + len(self) is patch p with other draws, so a patch drawn several times in one epoch (see draw_weights)
    looks different each time.
    """

    def __init__(self, images, centres, indices, augment=False, seed=0, diameter=5):
        """Takes the image array, the list of centres for every patch, the patch positions to serve and the settings."""
        self.images = images
        self.centres = centres
        self.indices = list(indices)
        self.augment = augment
        self.seed = seed
        self.diameter = diameter
        self.epoch = 0

    def __len__(self):
        """Returns the number of patches served."""
        return len(self.indices)

    def __getitem__(self, position):
        """Returns (image tensor (3, 256, 256), target tensor (6, 256, 256)) for the patch at `position`, counted on
        past the last patch: position p + len(self) is patch p again."""
        import torch

        import augment

        # 1. Read the patch and its centres
        index = self.indices[position % len(self)]
        image = np.array(self.images[index])
        centres = self.centres[index]
        # 2. Augment with draws fixed by (seed, epoch, position)
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, position])
            image, centres = augment.flip_rotate(image, centres, rng)
            image = augment.stain_jitter(image, rng)
        # 3. Turn the centres into disk targets and the image into a normalised tensor
        target = render_targets(centres, image.shape[:2], diameter=self.diameter)
        return to_tensor(image), torch.from_numpy(target)

    def draw_weights(self):
        """Returns the class-balanced drawing weights of the patches served, COPIES times over.

        Drawing a position from these weights gives patch p with the same chance as before, and the copy it falls on
        gives that draw its own flip, turn and stain.
        """
        import sampler

        return np.tile(sampler.patch_weights([self.centres[i] for i in self.indices]), COPIES)

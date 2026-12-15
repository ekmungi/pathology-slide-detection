"""Small synthetic datasets and split folders for tests, so no download and no GPU is needed.

Reads: only its arguments (the number of images, the seed and the number of classes, or a dataset to wrap; the
folders and labels of a stand-in MNIST; the sizes of a split).
Writes or returns: a TensorDataset of random 28 by 28 images with a bright band whose position gives the class; a
wrapper that adds fresh random noise to each image it returns, as a random image change does; the rows of a split for
a dataset's item numbers; the four unpacked files of a tiny stand-in MNIST with its store-mode note; and a split
folder with its report.
Used by: the tests that need images or a split: test_callbacks.py, test_checks.py, test_data_split.py,
test_epoch_files.py, test_evaluation.py, test_notebook_pipeline.py, test_parity.py, test_run_eval.py,
test_train_format.py, test_train_split.py, test_train_stopping.py and test_trainer.py.
"""
import datetime
import struct
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset, TensorDataset

import sourcenote
import splitfolder
import splitreport
import splitting

IMAGE_MARKER = 0x00000803   # an IDX file of bytes in three dimensions: images, rows and columns
LABEL_MARKER = 0x00000801   # an IDX file of bytes in one dimension: one label per image
SIDE = 28                   # MNIST images are 28 by 28 pixels


def make_dataset(size=64, seed=0, n_classes=2):
    """Returns a TensorDataset of 1x28x28 images in `n_classes` clearly separable classes (labels 0..n_classes-1)."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(size) % n_classes  # classes take turns, so every class has the same number of images
    images = torch.randn(size, 1, 28, 28, generator=generator) * 0.1  # faint noise as the background
    for k in range(n_classes):
        images[labels == k, 0, k * 2:k * 2 + 4, :] += 1.0  # a bright horizontal band whose position encodes the class
    return TensorDataset(images, labels)


class NoisyDataset(Dataset):
    """Wraps a dataset of (image, label) pairs and adds new noise to the image each time an item is read.

    The noise comes from torch's global random numbers, like a random image change, so a test can check that a
    resumed run draws the same random numbers as one that was never interrupted.
    """

    def __init__(self, base, scale=0.1):
        """Takes the dataset to wrap and the size of the noise."""
        self.base = base
        self.scale = scale

    def __len__(self):
        """Returns the number of items of the wrapped dataset."""
        return len(self.base)

    def __getitem__(self, index):
        """Returns the item at `index` with fresh noise added to its image."""
        image, label = self.base[index]
        return image + torch.randn(image.shape) * self.scale, label


def _numbers(dataset):
    """Returns the number of each item of a dataset in the file it comes from, through nested Subsets."""
    if isinstance(dataset, Subset):
        inner = _numbers(dataset.dataset)
        return [inner[index] for index in dataset.indices]
    return list(range(len(dataset)))


def rows_of(dataset, unit=None):
    """Returns split rows train/<n> for the items of `dataset`, as train.run takes them beside the dataset.

    `unit`, when given, is a function from the item number to its unit id; by default no item has a unit.
    """
    return tuple(splitfolder.SplitRow(f"train/{n}", None if unit is None else unit(n), {}, False, None)
                 for n in _numbers(dataset))


def split_rows(train_set, val_set, unit=None):
    """Returns (training rows, validation rows) for two datasets, as the rows= argument of train.run."""
    return rows_of(train_set, unit), rows_of(val_set, unit)


def pixels(part, index):
    """Returns the 784 pixel bytes of stand-in image `index` of `part` ("train" or "test"), different for every image."""
    seed = (0 if part == "train" else 100) + index
    return bytes((seed * 7 + position) % 256 for position in range(SIDE * SIDE))


def write_mnist(data_root, train_labels, test_labels):
    """Writes the four unpacked MNIST files and a store-mode note under <data_root>/MNIST; returns the folder."""
    folder = Path(data_root) / "MNIST"
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    for part, labels, stem in (("train", train_labels, "train"), ("test", test_labels, "t10k")):
        (folder / "raw" / f"{stem}-labels-idx1-ubyte").write_bytes(
            struct.pack(">II", LABEL_MARKER, len(labels)) + bytes(labels))
        (folder / "raw" / f"{stem}-images-idx3-ubyte").write_bytes(
            struct.pack(">IIII", IMAGE_MARKER, len(labels), SIDE, SIDE)
            + b"".join(pixels(part, index) for index in range(len(labels))))
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC-BY-SA-3.0",
                          acquired_by="Tester", mode="store")
    return folder


def make_split_folder(root, dataset="MNIST", name="test-split", train=4, val=2, test=3, unit=None):
    """Writes the split folder <root>/data/<dataset>/splits/<name> and returns its path.

    The first `train` items train/<n> go to training and the next `val` to validation; test/0 to test/<test - 1> go
    to test. Classes take turns between "0" and "1". `unit`, when given, maps an item id to its unit id, and must keep
    every unit in one part.
    """
    ids = [(f"train/{n}", "training" if n < train else "validation") for n in range(train + val)]
    ids += [(f"test/{n}", "test") for n in range(test)]
    items = [splitting.Item(item_id, None if unit is None else unit(item_id), {str(number % 2): 1})
             for number, (item_id, _) in enumerate(ids)]
    assignment = dict(ids)
    split = splitfolder.build_split(dataset, name, items, assignment, way="supplied", seed=None, target=40,
                                    made=datetime.date(2026, 12, 12))
    report = splitreport.render(splitreport.numbers(split))
    return splitfolder.write_split(Path(root) / "data" / dataset / "splits", split, report)

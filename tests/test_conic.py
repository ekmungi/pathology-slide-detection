"""Tests for conic.py: the grouped split, its fingerprint, centres from label maps and the disk targets."""
import hashlib

import numpy as np
import pytest

import conic


def fake_names():
    """Returns patch names for three cohorts with ten source images each and three patches per image."""
    return [f"{c}_{i}-{p:04d}" for c in ("crag", "glas", "dpath") for i in range(10) for p in range(3)]


def test_no_source_image_is_in_two_splits():
    assignment = conic.make_split(fake_names(), seed=0)
    by_image = {}
    for name, split in assignment.items():
        by_image.setdefault(conic.source_image(name), set()).add(split)
    assert all(len(splits) == 1 for splits in by_image.values())


def test_every_cohort_appears_in_every_split():
    assignment = conic.make_split(fake_names(), seed=0)
    for cohort in ("crag", "glas", "dpath"):
        splits = {s for n, s in assignment.items() if conic.cohort(n) == cohort}
        assert splits == {"train", "dev", "test"}


def test_split_repeats_for_a_seed_and_changes_with_another():
    names = fake_names()
    assert conic.make_split(names, seed=0) == conic.make_split(names, seed=0)
    assert conic.make_split(names, seed=0) != conic.make_split(names, seed=1)


def test_split_file_round_trip(tmp_path):
    assignment = conic.make_split(fake_names(), seed=0)
    conic.write_split(tmp_path / "split.csv", assignment)
    assert conic.read_split(tmp_path / "split.csv") == assignment


def test_digest_is_the_fingerprint_of_the_written_file(tmp_path):
    assignment = conic.make_split(fake_names(), seed=0)
    conic.write_split(tmp_path / "split.csv", assignment)
    assert conic.split_digest(assignment) == hashlib.sha256((tmp_path / "split.csv").read_bytes()).hexdigest()


def test_load_split_refuses_a_split_that_is_not_the_recorded_one():
    with pytest.raises(RuntimeError):
        conic.load_split(fake_names())
    names = fake_names()
    assert conic.load_split(names, expected=conic.split_digest(conic.make_split(names, seed=0))) is not None


def test_release_split_matches_the_recorded_fingerprint():
    folder = conic.paths.work_data_dir() / "conic"
    if not (folder / "patch_info.csv").is_file():
        pytest.skip("the CoNIC release is not in the work data folder (set WORK_DATA_DIR to its parent)")
    assignment = conic.load_split(conic.read_patch_names(folder))
    assert len(assignment) == 4981


def test_split_indices_refuses_an_unknown_split():
    with pytest.raises(ValueError):
        conic.split_indices(["a-0000"], {"a-0000": "train"}, "validation")


def test_centres_from_labels_finds_each_nucleus_and_its_class():
    instance = np.zeros((20, 20), dtype=np.uint16)
    classes = np.zeros((20, 20), dtype=np.uint16)
    instance[2:5, 2:5], classes[2:5, 2:5] = 1, 3      # a lymphocyte centred at (3, 3)
    instance[10:14, 12:16], classes[10:14, 12:16] = 7, 5  # an eosinophil centred at (11.5, 13.5)
    centres = conic.centres_from_labels(instance, classes)
    assert centres.tolist() == [[3.0, 3.0, 2.0], [11.5, 13.5, 4.0]]


def test_centres_from_an_empty_patch():
    assert conic.centres_from_labels(np.zeros((8, 8)), np.zeros((8, 8))).shape == (0, 3)


def test_disk_target_has_21_pixels_in_the_right_channel():
    target = conic.render_targets(np.array([[10.0, 10.0, 4.0]]), (32, 32))
    assert target.shape == (6, 32, 32)
    assert target[4].sum() == 21 and target.sum() == 21
    assert target[4, 10, 10] == 1.0 and target[4, 10, 13] == 0.0


def test_disk_target_is_clipped_at_the_border():
    target = conic.render_targets(np.array([[0.0, 0.0, 0.0]]), (16, 16))
    assert 0 < target.sum() < 21


def test_dataset_yields_normalised_image_and_targets():
    images = np.full((2, 32, 32, 3), 128, dtype=np.uint8)
    centres = [np.array([[16.0, 16.0, 2.0]]), np.zeros((0, 3))]
    dataset = conic.ConicPatches(images, centres, [0, 1], augment=True, seed=0)
    x, y = dataset[0]
    assert tuple(x.shape) == (3, 32, 32) and tuple(y.shape) == (6, 32, 32)
    assert float(y.sum()) == 21.0
    again, _ = dataset[0]
    assert bool((x == again).all())  # the same (seed, epoch, position) gives the same augmentation

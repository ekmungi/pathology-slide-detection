"""Tests for conic.py: the grouped split, its fingerprint, centres from label maps and the disk targets."""
import hashlib
import sys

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
    folder = conic.paths.raw_dir(conic.NAME)
    if not (folder / "patch_info.csv").is_file():
        pytest.skip(f"the CoNIC release is not in {folder}")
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


def nucleus_patches():
    """Returns (images, centres): patch 0 is pale with one dark nucleus centred on (6, 11), patch 1 is pale and empty.

    The nucleus sits off the middle and off both diagonals, so every flip and turn moves it somewhere else.
    """
    images = np.full((2, 32, 32, 3), 220, dtype=np.uint8)
    images[0, 5:8, 10:13] = (80, 40, 120)
    return images, [np.array([[6.0, 11.0, 2.0]]), np.zeros((0, 3))]


def dark_centre(image):
    """Returns the mean (y, x) of the pixels of a normalised image tensor that are darker than the pale background."""
    return np.argwhere(image.numpy().sum(axis=0) < 0).mean(axis=0)


def test_a_patch_drawn_several_times_in_an_epoch_looks_different_each_time():
    import sampler

    images, centres = nucleus_patches()
    dataset = conic.ConicPatches(images, centres, [0, 1], augment=True, seed=0)
    order = sampler.epoch_order(dataset.draw_weights(), 40, seed=0, epoch=0)
    drawn = [dataset[p] for p in order if p % len(dataset) == 0]
    assert len(drawn) > 20  # the patch with a nucleus is drawn far more often than the empty one
    assert len({image.numpy().tobytes() for image, _ in drawn}) > 0.8 * len(drawn)
    for image, target in drawn:  # each picture keeps its own labels: the target disk sits on the moved nucleus
        assert np.allclose(dark_centre(image), np.argwhere(target[2].numpy()).mean(axis=0))


def test_the_draw_weights_keep_the_balance_of_the_patches_served():
    import sampler

    images, centres = nucleus_patches()
    dataset = conic.ConicPatches(images, centres, [1, 0], augment=True)  # served in the other order than stored
    weights = dataset.draw_weights()
    assert len(weights) == conic.COPIES * len(dataset)
    per_patch = weights.reshape(conic.COPIES, len(dataset)).sum(axis=0)
    expected = sampler.patch_weights([centres[1], centres[0]])
    assert np.allclose(per_patch / per_patch.sum(), expected / expected.sum())


def test_without_augmentation_a_position_past_the_last_patch_serves_that_patch_unchanged():
    images, centres = nucleus_patches()
    dataset = conic.ConicPatches(images, centres, [0, 1], augment=False)
    for position in (0, 1):
        image, target = dataset[position + 3 * len(dataset)]
        assert np.array_equal(image.numpy(), conic.to_tensor(images[position]).numpy())
        assert np.array_equal(target.numpy(), conic.render_targets(centres[position], (32, 32)))

# --- Refilling raw/ from the release's Drive folder ---


class FakeGdown:
    """Stands in for the gdown package, recording the calls instead of reaching Google Drive."""

    def __init__(self):
        self.calls = []

    def download_folder(self, url=None, output=None, quiet=None):
        self.calls.append({"url": url, "output": output})


def install_fake_gdown(monkeypatch):
    """Puts a fake gdown where conic.fetch_conic's own `import gdown` will find it, and returns it."""
    fake = FakeGdown()
    monkeypatch.setitem(sys.modules, "gdown", fake)
    return fake


def test_fetch_asks_gdown_for_each_link_and_writes_straight_into_raw(tmp_path, monkeypatch):
    """The release is one Drive folder whose six files sit side by side, and the note lists them without a folder
    part, so the download has to land directly in raw/. Passing raw/ as gdown's output folder is what does that:
    gdown puts a folder's files in the output folder itself and only nests when the Drive folder does.
    """
    fake = install_fake_gdown(monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    conic.fetch_conic(raw, ("https://drive.example.test/drive/folders/abc",))
    assert [call["url"] for call in fake.calls] == ["https://drive.example.test/drive/folders/abc"]
    assert [call["output"] for call in fake.calls] == [str(raw)]


def test_fetch_follows_every_link_the_note_lists_in_order(tmp_path, monkeypatch):
    fake = install_fake_gdown(monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    conic.fetch_conic(raw, ("https://drive.example.test/folders/one", "https://drive.example.test/folders/two"))
    assert [call["url"] for call in fake.calls] == ["https://drive.example.test/folders/one",
                                                    "https://drive.example.test/folders/two"]


def test_fetch_refuses_a_note_that_lists_no_link(tmp_path, monkeypatch):
    """Without a link there is nothing to follow, so the run stops here rather than leaving raw/ half filled."""
    fake = install_fake_gdown(monkeypatch)
    with pytest.raises(ValueError, match="download"):
        conic.fetch_conic(tmp_path, ())
    assert fake.calls == []


def test_the_files_the_fetch_must_leave_are_the_ones_this_module_reads():
    """conic.FILES names what load_arrays and read_patch_names open; the note lists those plus the release's own
    README and licence text, and the data store checks every one of them against the note after a fetch.
    """
    assert set(conic.FILES) <= {"images.npy", "labels.npy", "patch_info.csv", "counts.csv", "README.txt",
                                "by-nc-sa.md"}

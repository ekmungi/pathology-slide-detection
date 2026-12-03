"""Tests for augment.py: centres move exactly with the image, and the stain jitter keeps images valid."""
import numpy as np

import augment
import conic


def centres_and_target(seed=0, size=32):
    """Returns random integer centres and their rendered target maps on a size-by-size patch."""
    rng = np.random.default_rng(seed)
    centres = np.column_stack([rng.integers(3, size - 3, (6, 2)), rng.integers(0, 6, 6)]).astype(np.float32)
    return centres, conic.render_targets(centres, (size, size))


def test_rotation_moves_centres_with_the_image():
    centres, target = centres_and_target()
    image = target.transpose(1, 2, 0)  # treat the six maps as image channels, so they turn exactly as an image does
    for turns in range(4):
        turned, moved = augment.rotate_quarter(image, centres, turns)
        assert np.array_equal(turned.transpose(2, 0, 1), conic.render_targets(moved, turned.shape[:2]))


def test_mirror_moves_centres_with_the_image():
    centres, target = centres_and_target(1)
    mirrored, moved = augment.flip_horizontal(target.transpose(1, 2, 0), centres)
    assert np.array_equal(mirrored.transpose(2, 0, 1), conic.render_targets(moved, mirrored.shape[:2]))


def test_flip_rotate_keeps_classes_and_does_not_change_inputs():
    centres, target = centres_and_target(2)
    image = (target.transpose(1, 2, 0)[:, :, :3] * 255).astype(np.uint8)
    before_image, before_centres = image.copy(), centres.copy()
    _, moved = augment.flip_rotate(image, centres, np.random.default_rng(5))
    assert np.array_equal(image, before_image) and np.array_equal(centres, before_centres)
    assert sorted(moved[:, 2]) == sorted(centres[:, 2])


def test_stain_jitter_with_zero_sigma_returns_the_image():
    image = np.random.default_rng(3).integers(30, 250, (16, 16, 3)).astype(np.uint8)
    out = augment.stain_jitter(image, np.random.default_rng(0), sigma=0.0)
    assert out.dtype == np.uint8
    assert np.abs(out.astype(int) - image.astype(int)).max() <= 1


def test_stain_jitter_changes_colours_a_little():
    image = np.random.default_rng(4).integers(60, 230, (16, 16, 3)).astype(np.uint8)
    out = augment.stain_jitter(image, np.random.default_rng(1))
    difference = np.abs(out.astype(int) - image.astype(int))
    assert out.shape == image.shape and 0 < difference.mean() < 40

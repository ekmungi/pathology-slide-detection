"""Training crops of the plaque photos, with their three target maps, and the training loss.

Each item is a square crop (512 pixels at half resolution, about a well and a half) whose centre falls inside the
plate, so few crops show only the bench. The targets are a plaque-centre map (5-pixel disks, as rung 1 draws nucleus
centres), the plaque-area mask and the well-area mask. Augmentation flips and turns the crop and its targets together
(augment.flip_rotate) and changes brightness, contrast and gamma, because the photos were taken under different room
lights; the paper's own tests vary gamma between 0.5 and 2.

Reads: the prepared photo dicts of plaques/vacv.py (image, plaque_area, well_area, centres).
Writes or returns: (image tensor (3, S, S), target tensor (3, S, S)) per item; plaque_loss returns a scalar.
Used by: plaques/train.py and tests/test_plaques_data.py.
"""
import numpy as np
import torch

import augment
import conic
import losses
from plaques import detector

CROP = 512
CROPS_PER_PHOTO = 8
CENTRE_DIAMETER = 5
GAMMA_RANGE = (0.7, 1.4)
CONTRAST_RANGE = (0.85, 1.15)
BRIGHTNESS_SHIFT = 0.08


def plate_box(item):
    """Returns (y0, y1, x0, x1), the box around the well-area mask, or the whole photo when it has none."""
    ys, xs = np.nonzero(item["well_area"])
    h, w = item["well_area"].shape
    return (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())) if len(ys) else (0, h - 1, 0, w - 1)


def crop_origin(box, shape, size, rng):
    """Returns the crop's top-left corner (top, left) for a crop centre drawn uniformly inside the plate box."""
    cy, cx = rng.integers(box[0], box[1] + 1), rng.integers(box[2], box[3] + 1)
    top = int(np.clip(cy - size // 2, 0, max(0, shape[0] - size)))
    left = int(np.clip(cx - size // 2, 0, max(0, shape[1] - size)))
    return top, left


def photometric(image, rng):
    """Returns the uint8 image with a random gamma, contrast and brightness change."""
    x = image.astype(np.float32) / 255.0
    x = x ** rng.uniform(*GAMMA_RANGE)
    x = (x - 0.5) * rng.uniform(*CONTRAST_RANGE) + 0.5 + rng.uniform(-BRIGHTNESS_SHIFT, BRIGHTNESS_SHIFT)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def pad_to(array, size):
    """Returns the array padded with zeros at the bottom and right to at least size x size (for small photos)."""
    pad_h, pad_w = max(0, size - array.shape[0]), max(0, size - array.shape[1])
    if pad_h == 0 and pad_w == 0:
        return array
    widths = [(0, pad_h), (0, pad_w)] + [(0, 0)] * (array.ndim - 2)
    return np.pad(array, widths)


class PlaquePatches:
    """A map-style dataset of random plate crops; the draws depend only on (seed, epoch, position), so resume repeats them."""

    def __init__(self, items, crops_per_photo=CROPS_PER_PHOTO, size=CROP, augment=True, seed=0):
        """Takes the prepared photo dicts and the settings; finds each photo's plate box once."""
        self.items, self.size, self.augment, self.seed = items, size, augment, seed
        self.crops_per_photo = crops_per_photo
        self.boxes = [plate_box(item) for item in items]
        self.epoch = 0

    def __len__(self):
        """Returns the number of crops served in one epoch."""
        return len(self.items) * self.crops_per_photo

    def __getitem__(self, position):
        """Returns (image tensor, target tensor) for the crop at `position`."""
        # 1. Choose the photo and the crop with draws fixed by (seed, epoch, position)
        rng = np.random.default_rng([self.seed, self.epoch, position])
        index = position // self.crops_per_photo
        item, s = self.items[index], self.size
        top, left = crop_origin(self.boxes[index], item["image"].shape, s, rng)
        # 2. Cut the image and both masks together, and keep the centres that fall inside the crop
        stack = np.concatenate([item["image"], item["plaque_area"][..., None], item["well_area"][..., None]], axis=2)
        stack = pad_to(stack[top:top + s, left:left + s], s)
        centres = item["centres"] - np.array([top, left], dtype=np.float32)
        inside = (centres[:, 0] > -0.5) & (centres[:, 0] < s - 0.5) & (centres[:, 1] > -0.5) & (centres[:, 1] < s - 0.5)
        centres = np.concatenate([centres[inside], np.zeros((int(inside.sum()), 1), np.float32)], axis=1)
        # 3. Flip and turn image, masks and centres together; then change the lighting of the image only
        if self.augment:
            stack, centres = augment.flip_rotate(stack, centres, rng)
        image = photometric(stack[..., :3], rng) if self.augment else stack[..., :3]
        # 4. Targets: centre disks (rung 1's rule) and the two area masks
        centre_map = conic.render_targets(centres, (s, s), n_classes=1, diameter=CENTRE_DIAMETER)
        areas = np.ascontiguousarray(stack[..., 3:].transpose(2, 0, 1), dtype=np.float32)
        target = np.concatenate([centre_map, areas], axis=0)
        return detector.to_tensor(image), torch.from_numpy(target)


def plaque_loss(logits, target):
    """Returns rung 1's Dice-plus-focal loss on the centre map plus the same loss on the two area maps."""
    return losses.centre_loss(logits[:, :1], target[:, :1]) + losses.centre_loss(logits[:, 1:], target[:, 1:])

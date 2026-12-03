"""Training augmentation for CoNIC patches: random flips and quarter turns that move the centres with the image, and a
haematoxylin and eosin (H&E) stain jitter that imitates staining differences between laboratories.

StarDist's CoNIC entry found that H&E stain augmentation raised its preliminary score from 0.365 to 0.434 (Table 2 of
arXiv:2203.02284v3), and KongNet also trains with stain augmentation.

Reads: a uint8 (H, W, 3) image, its (N, 3) centre array (y, x, class) and a numpy random generator.
Writes or returns: new arrays; the inputs are never changed.
Used by: conic.ConicPatches (training items) and tests/test_augment.py.
"""
import numpy as np

# Ruifrok and Johnston's stain vectors for haematoxylin, eosin and DAB, the matrix scikit-image uses in rgb2hed.
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)
# How far each stain's amount may be scaled or shifted; 0.05 keeps the tissue looking like H&E.
STAIN_SIGMA = 0.05


def rotate_quarter(image, centres, turns):
    """Returns the image turned `turns` quarter turns counter-clockwise (np.rot90) and its centres moved to match."""
    image = np.rot90(image, turns, axes=(0, 1))
    centres = np.array(centres, dtype=np.float32).reshape(-1, 3)
    size = image.shape[0]  # CoNIC patches are square, so height and width are equal
    for _ in range(turns % 4):
        # np.rot90 sends the pixel at (y, x) to (size - 1 - x, y)
        centres[:, [0, 1]] = np.stack([size - 1 - centres[:, 1], centres[:, 0]], axis=1)
    return np.ascontiguousarray(image), centres


def flip_horizontal(image, centres):
    """Returns the image mirrored left to right and its centres moved to match."""
    centres = np.array(centres, dtype=np.float32).reshape(-1, 3)
    centres[:, 1] = image.shape[1] - 1 - centres[:, 1]
    return np.ascontiguousarray(image[:, ::-1]), centres


def flip_rotate(image, centres, rng):
    """Returns the image and centres after a random number of quarter turns and, half the time, a mirror."""
    image, centres = rotate_quarter(image, centres, int(rng.integers(4)))
    if rng.random() < 0.5:
        image, centres = flip_horizontal(image, centres)
    return image, centres


def stain_jitter(image, rng, sigma=STAIN_SIGMA):
    """Returns a uint8 image whose haematoxylin, eosin and DAB amounts were each scaled by 1 +/- sigma and shifted by
    +/- sigma, in optical density space; sigma=0 returns the image unchanged up to rounding."""
    # 1. Convert the colours to optical density and then to stain amounts
    rgb = np.clip(np.asarray(image, dtype=np.float64) / 255.0, 1e-6, 1.0)
    stains = -np.log(rgb).reshape(-1, 3) @ HED_FROM_RGB
    # 2. Scale and shift each stain's amount by a small random factor
    alpha = rng.uniform(1 - sigma, 1 + sigma, 3)
    beta = rng.uniform(-sigma, sigma, 3)
    stains = stains * alpha + beta
    # 3. Convert back to colours
    out = np.exp(-(stains @ RGB_FROM_HED)).reshape(image.shape)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)

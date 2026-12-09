"""KongNet's class-balanced patch sampling: patches with more rare-class nuclei are drawn more often.

Section 3.3 of arXiv:2510.23559v2: each class gets a weight from its inverse frequency across the training set; a
patch's weight is the sum of the class weights, each scaled by the share of the patch that class's nuclei occupy
(estimated as the number of nuclei times one average nucleus area); the patch weights are log-normalised so that no
patch is drawn far more or far less often than the rest. The paper does not print its exact normalisation, so this
file uses log(1 + w / mean(w)), with a floor of a tenth of the mean weight: every patch, including empty tissue,
is then drawn about 0.1 times or more per epoch (about 10 times in 100 epochs), so the model still sees tissue
without nuclei and learns not to mark it.

Reads: the centres of each training patch (rows y, x, class) and the number of classes.
Writes or returns: one sampling weight per patch, and the patch order of one epoch drawn from those weights.
Used by: conic.py (ConicPatches.draw_weights), trainer.py and tests/test_model_parts.py.
"""
import numpy as np
import torch

# Area of one average nucleus in pixels at 0.5 micrometres per pixel (a disk of about 10 micrometres diameter);
# it only scales the weights, so its exact value does not change which patches are favoured.
NUCLEUS_AREA = 300.0
# The least weight of any patch, as a share of the mean weight; see the module docstring.
FLOOR_SHARE = 0.1


def patch_weights(centres_list, n_classes=6, patch_area=256 * 256):
    """Returns a float64 array with one sampling weight per patch, larger for patches rich in rare classes."""
    counts = np.zeros((len(centres_list), n_classes))
    for p, centres in enumerate(centres_list):
        counts[p] = np.bincount(np.asarray(centres)[:, 2].astype(int), minlength=n_classes)[:n_classes] if len(centres) else 0
    # 1. Class weights from inverse frequency over the whole training set
    totals = counts.sum(axis=0)
    class_weight = np.where(totals > 0, totals.sum() / np.maximum(totals, 1), 0.0)
    # 2. Patch weight: class weights scaled by the share of the patch each class occupies
    raw = (counts * NUCLEUS_AREA / patch_area) @ class_weight
    # 3. Log-normalise so the most and least favoured patches stay within a moderate ratio
    if raw.mean() <= 0:
        return np.ones(len(centres_list))
    weights = np.log1p(raw / raw.mean())
    return np.maximum(weights, FLOOR_SHARE * weights.mean())


def epoch_order(weights, n_draws, seed, epoch):
    """Returns n_draws patch positions drawn with replacement in proportion to `weights`; fixed by (seed, epoch)."""
    generator = torch.Generator().manual_seed(seed * 100_003 + epoch)
    return torch.multinomial(torch.as_tensor(weights, dtype=torch.float64), n_draws, replacement=True,
                             generator=generator).tolist()

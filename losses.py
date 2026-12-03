"""The training loss for the centre maps: Dice loss plus focal loss, averaged over the classes.

KongNet trains its centre maps with Jaccard, Dice and focal losses together (section 3.5.2 of arXiv:2510.23559v2).
This first version keeps Dice, which rewards overlap with the small target disks whatever their number, and focal
loss, which concentrates on the pixels the model gets wrong; the Jaccard term is left for a later round.

Reads: logits (B, C, H, W) from the model and target maps of the same shape with values 0 or 1.
Writes or returns: one scalar loss tensor.
Used by: train.py and tests/test_losses.py.
"""
import torch
from torchvision.ops import sigmoid_focal_loss

# Standard focal-loss settings from RetinaNet: alpha weighs the rare positive pixels, gamma down-weights easy ones.
FOCAL_ALPHA, FOCAL_GAMMA = 0.25, 2.0


def dice_loss(logits, target, smooth=1.0):
    """Returns 1 minus the soft Dice overlap of each class over the whole batch, averaged over the classes present.

    A class with no target pixels in the batch is left out: its Dice would punish even tiny probabilities and push
    the rare classes towards zero; the focal loss still teaches the model that such a batch holds none of them.
    """
    prob = torch.sigmoid(logits.float())
    dims = (0, 2, 3)  # sum over images and pixels, keep one value per class
    overlap = (prob * target).sum(dims)
    total = prob.sum(dims) + target.sum(dims)
    present = target.sum(dims) > 0
    if not present.any():
        return logits.sum() * 0.0  # keeps the graph connected when the batch holds no nuclei at all
    return (1 - (2 * overlap + smooth) / (total + smooth))[present].mean()


def focal_loss(logits, target):
    """Returns the focal loss summed over all pixels and divided by the number of target pixels (at least 1)."""
    summed = sigmoid_focal_loss(logits.float(), target, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA, reduction="sum")
    return summed / target.sum().clamp(min=1.0)


def centre_loss(logits, target):
    """Returns Dice loss plus focal loss for a batch of centre-map logits and targets."""
    return dice_loss(logits, target) + focal_loss(logits, target)

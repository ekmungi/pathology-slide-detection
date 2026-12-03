"""Turns the model's per-class centre maps into detected centres: the local peaks above a threshold.

KongNet takes detections from the peaks of each class's centre map, with a value above 0.5 and at least 3 pixels
between peaks on CoNIC, and needs no watershed step (section 3.6 of arXiv:2510.23559v2).

Reads: a torch tensor of maps (B, C, H, W), probabilities or logits, the threshold on the same scale and the
minimum distance between peaks.
Writes or returns: one (N, 3) numpy array per image, rows (y, x, class index), and the matching scores.
Used by: train.py (development scores), export and tests/test_decode.py.
"""
import numpy as np
import torch
import torch.nn.functional as F

THRESHOLD = 0.5
MIN_DISTANCE = 3


def find_peaks(prob, threshold=THRESHOLD, min_distance=MIN_DISTANCE):
    """Returns (centres, scores): per image an (N, 3) array of (y, x, class) and an (N,) array of peak values.

    A pixel is a peak when it is the largest value within min_distance pixels in every direction and above threshold.
    """
    # 1. A pixel equal to the maximum of its neighbourhood is a local peak
    window = 2 * min_distance + 1
    pooled = F.max_pool2d(prob, kernel_size=window, stride=1, padding=min_distance)
    peaks = (prob == pooled) & (prob > threshold)
    # 2. Collect the peaks of each image as (y, x, class) rows
    b, c, y, x = torch.nonzero(peaks, as_tuple=True)
    values = prob[b, c, y, x]
    rows = torch.stack([y, x, c], dim=1).cpu().numpy().astype(np.float32)
    b, values = b.cpu().numpy(), values.detach().float().cpu().numpy()
    centres = [rows[b == i] for i in range(prob.shape[0])]
    scores = [values[b == i] for i in range(prob.shape[0])]
    return centres, scores


@torch.no_grad()
def predict_centres(model, images, device, batch_size=32, threshold=THRESHOLD, min_distance=MIN_DISTANCE):
    """Returns the detected centres of each image in `images`, a float tensor (N, 3, H, W) already normalised."""
    model.eval()
    centres = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size].to(device)
        # Peaks are found on the logits: the sigmoid is monotonic, so the peaks are the same, but it rounds every logit
        # above about 16.7 to exactly 1.0 in float32, and the plateaus that makes would each count as many peaks.
        logits = model(batch).float()
        centres.extend(find_peaks(logits, logit(threshold), min_distance)[0])
    return centres


def logit(p):
    """Returns log(p / (1 - p)), the logit whose sigmoid is the probability p; logit(0.5) is 0."""
    return float(np.log(p / (1.0 - p)))

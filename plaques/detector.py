"""The viral-plaque detector: runs the trained network on a photo region and turns its three maps into plaques and wells.

The network is the rung-1 U-Net (ResNet-34 encoder) with three output maps: plaque centres, plaque area and well area.
Plaques are the peaks of the centre map; each plaque's outline is the part of the plaque-area map nearest to its peak
inside the same connected patch; wells are the large connected patches of the well-area map.

This file is copied into every exported model folder and loaded there by the viewer as `detector.py:Detector`, so it
imports only numpy, scipy, torch and torchvision, never another file of this repository. The training code imports
its decoding functions too, so the viewer counts exactly what the evaluation scored.

Reads: in a model folder, model.json (the decoding settings) and weights.pt; a region as an RGB uint8 array.
Writes or returns: detect() returns one dict per object, {"x", "y", "cls", "score", "r", "well"}, in region pixels.
Used by: the viewer (exported model folders), plaques/evaluate.py, plaques/vacv.py (resize_rgb), plaques/export.py and
tests/test_plaques_detector.py.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy import ndimage

# The three output maps, in channel order.
CHANNELS = ("plaque_centre", "plaque_area", "well_area")
CLASSES = ("plaque", "well")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Decoding defaults; model.json overrides them with the values chosen on the development split.
# scale: the network sees the photo at half size, where the smallest plaques (9 pixels in the photo) are 4.5 pixels.
# min_distance: peaks closer than this (working pixels) to a larger peak are dropped; small plaques sit about 5 apart.
# well_min_area: a well is about 335 pixels across at half size (88,000 pixels), so 5,000 drops stray specks.
DEFAULTS = {"scale": 0.5, "threshold_logit": 0.0, "min_distance": 2, "area_threshold": 0.5,
            "well_threshold": 0.5, "well_min_area": 5000}


class _ConvBlock(nn.Sequential):
    """Two 3x3 convolutions with batch normalisation and ReLU (the same layers as models.ConvBlock)."""

    def __init__(self, c_in, c_out):
        """Creates the two convolutions from c_in to c_out channels."""
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class _UpBlock(nn.Module):
    """Doubles the resolution, joins the skip features and convolves (the same layers as models.UpBlock)."""

    def __init__(self, c_in, c_skip, c_out):
        """Creates the block for c_in decoder channels, c_skip skip channels and c_out output channels."""
        super().__init__()
        self.conv = _ConvBlock(c_in + c_skip, c_out)

    def forward(self, x, skip=None):
        """Returns the upsampled features joined with `skip` (when given) and convolved."""
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1) if skip is not None else x)


class UNet(nn.Module):
    """The rung-1 U-Net with a ResNet-34 encoder; its weights load from models.UNetResNet34 one to one."""

    def __init__(self, n_maps=len(CHANNELS)):
        """Builds the encoder (no download: the trained weights replace ImageNet's), decoder and head."""
        super().__init__()
        r = torchvision.models.resnet34(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.layer1 = nn.Sequential(r.maxpool, r.layer1)
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4
        self.up4, self.up3 = _UpBlock(512, 256, 256), _UpBlock(256, 128, 128)
        self.up2, self.up1 = _UpBlock(128, 64, 64), _UpBlock(64, 64, 64)
        self.up0 = _UpBlock(64, 0, 32)
        self.head = nn.Conv2d(32, n_maps, 1)

    def forward(self, x):
        """Returns logits (B, n_maps, H, W) for images x (B, 3, H, W) with H and W divisible by 32."""
        s1 = self.stem(x)
        s2 = self.layer1(s1)
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        d = self.up4(self.layer4(s4), s4)
        d = self.up1(self.up2(self.up3(d, s3), s2), s1)
        return self.head(self.up0(d))


def resize_rgb(image, scale):
    """Returns the uint8 RGB image resized by `scale` with area averaging; training and inference both use this."""
    if scale == 1.0:
        return np.ascontiguousarray(image)
    tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)[None].float()
    size = (max(1, round(image.shape[0] * scale)), max(1, round(image.shape[1] * scale)))
    out = F.interpolate(tensor, size=size, mode="area")[0].permute(1, 2, 0)
    return out.round().clamp(0, 255).to(torch.uint8).numpy()


def to_tensor(image):
    """Returns a float32 (3, H, W) tensor from a uint8 (H, W, 3) image, normalised with ImageNet statistics."""
    scaled = (np.asarray(image, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(scaled.transpose(2, 0, 1)))


@torch.no_grad()
def predict_maps(net, image, device, amp=False):
    """Returns the logits (3, H, W) as float32 numpy for one working-scale uint8 image, padding it to a multiple of 32."""
    h, w = image.shape[:2]
    pad_h, pad_w = (-h) % 32, (-w) % 32
    x = to_tensor(image)[None]
    # Reflection keeps the plate edge looking natural; it needs the padding to be smaller than the image
    mode = "reflect" if pad_h < h and pad_w < w else "replicate"
    x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode).to(device)
    net.eval()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        logits = net(x)
    return logits[0, :, :h, :w].float().cpu().numpy()


def find_peaks(centre_logits, threshold_logit, min_distance):
    """Returns (ys, xs, scores): pixels that are the largest within min_distance and above the threshold (logits)."""
    t = torch.from_numpy(np.ascontiguousarray(centre_logits, dtype=np.float32))[None, None]
    window = 2 * int(min_distance) + 1
    pooled = F.max_pool2d(t, kernel_size=window, stride=1, padding=int(min_distance))
    peaks = ((t == pooled) & (t > threshold_logit))[0, 0].numpy()
    ys, xs = np.nonzero(peaks)
    return ys, xs, 1.0 / (1.0 + np.exp(-centre_logits[ys, xs].astype(np.float64)))


def plaque_instances(area_prob, ys, xs, area_threshold):
    """Returns an int32 label image: label k+1 holds the area pixels nearest to peak k within the same connected patch.

    A peak that falls outside the area map keeps a one-pixel outline, so it still counts as a found plaque.
    """
    labels = np.zeros(area_prob.shape, dtype=np.int32)
    if len(ys) == 0:
        return labels
    # 1. Connected patches of the area map, and the patch each peak sits in
    patches, _ = ndimage.label(area_prob > area_threshold)
    seed_patch = patches[ys, xs]
    # 2. For every pixel, the index of the nearest peak (a distance transform of the peak image)
    seeds = np.ones(area_prob.shape, dtype=bool)
    seeds[ys, xs] = False
    _, (iy, ix) = ndimage.distance_transform_edt(seeds, return_indices=True)
    index_image = np.full(area_prob.shape, -1, dtype=np.int64)
    index_image[ys, xs] = np.arange(len(ys))
    nearest = index_image[iy, ix]
    # 3. Keep a pixel only when it lies in an area patch and its nearest peak lies in the same patch
    keep = (patches > 0) & (seed_patch[nearest] == patches)
    labels[keep] = nearest[keep] + 1
    labels[ys, xs] = np.arange(1, len(ys) + 1)
    return labels


def find_wells(well_prob, threshold, min_area):
    """Returns (label image, list of (cy, cx, r, score)) for connected well patches of at least min_area pixels."""
    patches, n = ndimage.label(well_prob > threshold)
    if n == 0:
        return np.zeros(well_prob.shape, dtype=np.int32), []
    index = np.arange(1, n + 1)
    areas = ndimage.sum_labels(np.ones_like(well_prob), patches, index)
    kept = index[areas >= min_area]
    labels = np.zeros(well_prob.shape, dtype=np.int32)
    wells = []
    for new, old in enumerate(kept, start=1):
        mask = patches == old
        labels[mask] = new
        cy, cx = ndimage.center_of_mass(mask)
        wells.append((float(cy), float(cx), math.sqrt(mask.sum() / math.pi), float(well_prob[mask].mean())))
    return labels, wells


def decode(logits, settings=None, wells=True):
    """Returns a dict of working-scale results from the three logit maps: plaque peaks, scores, outlines and wells.

    wells=False skips the wells (an empty result), which the decoding search uses because its settings never change them.
    """
    s = {**DEFAULTS, **(settings or {})}
    prob = 1.0 / (1.0 + np.exp(-logits[1:].astype(np.float64)))
    ys, xs, scores = find_peaks(logits[0], s["threshold_logit"], s["min_distance"])
    plaque_labels = plaque_instances(prob[0], ys, xs, s["area_threshold"])
    areas = np.bincount(plaque_labels.ravel(), minlength=len(ys) + 1)[1:]
    well_labels, found = (find_wells(prob[1], s["well_threshold"], s["well_min_area"]) if wells
                          else (np.zeros(prob[1].shape, dtype=np.int32), []))
    return {"ys": ys, "xs": xs, "scores": scores, "radii": np.sqrt(np.maximum(areas, 1) / np.pi),
            "plaque_labels": plaque_labels, "well_of_plaque": well_labels[ys, xs], "well_labels": well_labels,
            "wells": found}


def to_region_pixels(value, scale):
    """Returns a working-scale pixel coordinate mapped back to the region's pixels (pixel centres line up)."""
    return (value + 0.5) / scale - 0.5


class Detector:
    """The viewer's adapter: load(folder, device), then detect(region) for an RGB photo region at native pixels."""

    def load(self, folder, device):
        """Reads model.json and weights.pt from `folder` and puts the network on `device` (a string or torch.device)."""
        folder = Path(folder)
        card = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        self.settings = {**DEFAULTS, **card.get("decoding", {})}
        self.device = torch.device(device)
        self.net = UNet(len(card.get("channels", CHANNELS)))
        state = torch.load(folder / card.get("weights", "weights.pt"), map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()
        return self

    def detect(self, region):
        """Returns plaques and wells in `region` (H, W, 3 uint8) as dicts with x, y, r in region pixels."""
        scale = float(self.settings["scale"])
        small = resize_rgb(np.asarray(region, dtype=np.uint8)[..., :3], scale)
        out = decode(predict_maps(self.net, small, self.device, amp=True), self.settings)
        found = [{"x": round(to_region_pixels(x, scale), 1), "y": round(to_region_pixels(y, scale), 1), "cls": "plaque",
                  "score": round(float(p), 3), "r": round(float(r) / scale, 1), "well": int(w)}
                 for y, x, p, r, w in zip(out["ys"], out["xs"], out["scores"], out["radii"], out["well_of_plaque"])]
        found += [{"x": round(to_region_pixels(cx, scale), 1), "y": round(to_region_pixels(cy, scale), 1), "cls": "well",
                   "score": round(score, 3), "r": round(r / scale, 1), "well": k}
                  for k, (cy, cx, r, score) in enumerate(out["wells"], start=1)]
        return found

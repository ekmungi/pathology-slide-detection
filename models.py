"""The detector network: a U-Net whose encoder is an ImageNet-pretrained ResNet-34, with one centre map per class.

This is the slimmed KongNet of the project's decision: KongNet uses one shared encoder and a decoder per class with
centre, mask and contour heads (176 million parameters); this first version keeps one shared decoder and only the
centre maps (about 24 million parameters), so it trains in about an hour on a Colab T4.

Reads: the model name, the number of classes and whether to download the ImageNet weights.
Writes or returns: a model that maps a batch (B, 3, H, W) to logits (B, n_classes, H, W); H and W divisible by 32.
Used by: train.py, export and tests/test_models.py and test_trainer.py.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MODEL_NAMES = ("unet_resnet34",)
# The starting probability of every pixel being a centre; a small value keeps the first loss stable (as in RetinaNet).
PRIOR = 0.01


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, each followed by batch normalisation and ReLU."""

    def __init__(self, c_in, c_out):
        """Creates the two convolutions from c_in to c_out channels."""
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    """Doubles the resolution, joins the encoder's skip features of that resolution, and convolves."""

    def __init__(self, c_in, c_skip, c_out):
        """Creates the block for c_in decoder channels, c_skip skip channels and c_out output channels."""
        super().__init__()
        self.conv = ConvBlock(c_in + c_skip, c_out)

    def forward(self, x, skip=None):
        """Returns the upsampled features joined with `skip` (when given) and convolved."""
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1) if skip is not None else x)


class UNetResNet34(nn.Module):
    """U-Net with a ResNet-34 encoder: features at 1/2, 1/4, 1/8, 1/16 and 1/32 of the input, decoded back to full size."""

    def __init__(self, n_classes=6, pretrained=True):
        """Builds the encoder (ImageNet weights when pretrained), the decoder and the centre-map head."""
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)            # 64 channels at 1/2
        self.layer1 = nn.Sequential(r.maxpool, r.layer1)             # 64 at 1/4
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4  # 128 at 1/8, 256 at 1/16, 512 at 1/32
        self.up4, self.up3 = UpBlock(512, 256, 256), UpBlock(256, 128, 128)
        self.up2, self.up1 = UpBlock(128, 64, 64), UpBlock(64, 64, 64)
        self.up0 = UpBlock(64, 0, 32)
        self.head = nn.Conv2d(32, n_classes, 1)
        nn.init.constant_(self.head.bias, -math.log((1 - PRIOR) / PRIOR))

    def forward(self, x):
        """Returns centre-map logits (B, n_classes, H, W) for images x (B, 3, H, W)."""
        s1 = self.stem(x)
        s2 = self.layer1(s1)
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        d = self.up4(self.layer4(s4), s4)
        d = self.up1(self.up2(self.up3(d, s3), s2), s1)
        return self.head(self.up0(d))


def build_model(name="unet_resnet34", n_classes=6, pretrained=True):
    """Returns a new model for the given name; raises ValueError for an unknown name."""
    if name == "unet_resnet34":
        return UNetResNet34(n_classes, pretrained)
    raise ValueError(f"unknown model {name!r}; choose one of {MODEL_NAMES}")


def count_parameters(model):
    """Returns the number of trainable values in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

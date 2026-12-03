"""The project's own detector network: a U-Net with a ResNet-34 encoder and one centre map per class.

This is a copy of the training code's definition, so that the viewer can load a trained model
folder without importing the training code. The layer names must stay the same as there,
because the saved weights are matched to the network by name; a mismatch makes loading fail
with a clear error instead of running a wrong network.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, each followed by batch normalisation and ReLU."""

    def __init__(self, c_in: int, c_out: int) -> None:
        """Create the two convolutions from c_in to c_out channels."""
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    """Double the resolution, join the encoder's features of that resolution, and convolve."""

    def __init__(self, c_in: int, c_skip: int, c_out: int) -> None:
        """Create the block for c_in decoder channels, c_skip skip channels and c_out output channels."""
        super().__init__()
        self.conv = ConvBlock(c_in + c_skip, c_out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        """Return the upsampled features joined with skip (when given) and convolved."""
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1) if skip is not None else x)


class UNetResNet34(nn.Module):
    """Map images (B, 3, H, W), with H and W divisible by 32, to centre-map logits (B, classes, H, W)."""

    def __init__(self, n_classes: int = 6, pretrained: bool = False) -> None:
        """Build the encoder, the decoder and the head; the viewer never downloads ImageNet weights."""
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # 64 channels at 1/2
        self.layer1 = nn.Sequential(r.maxpool, r.layer1)  # 64 at 1/4
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4  # 128, 256, 512 at 1/8 to 1/32
        self.up4, self.up3 = UpBlock(512, 256, 256), UpBlock(256, 128, 128)
        self.up2, self.up1 = UpBlock(128, 64, 64), UpBlock(64, 64, 64)
        self.up0 = UpBlock(64, 0, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the centre-map logits for a batch of normalised images."""
        s1 = self.stem(x)
        s2 = self.layer1(s1)
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        d = self.up4(self.layer4(s4), s4)
        d = self.up1(self.up2(self.up3(d, s3), s2), s1)
        return self.head(self.up0(d))

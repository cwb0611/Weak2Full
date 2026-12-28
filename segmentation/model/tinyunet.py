"""TinyUNet backbone and original segmentation head for CR-SSS."""

import torch
from torch import nn
from torch.nn import functional as F


def _pointwise(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )


class _CMRF(nn.Module):
    """Cascaded multi-receptive-field block used by TinyU-Net."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.residual = in_channels == out_channels
        width = out_channels // 16
        self.reduce = _pointwise(in_channels, 2 * width)
        self.cascade = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
                nn.BatchNorm2d(width),
            )
            for _ in range(7)
        )
        self.expand = _pointwise(8 * width, out_channels)

    def forward(self, x):
        reduced = self.reduce(x)
        branch = reduced[:, 1::2]
        features = [reduced[:, ::2] + branch]
        for layer in self.cascade:
            branch = layer(branch)
            features.append(branch)
        output = self.expand(torch.cat(features, dim=1))
        return output + x if self.residual else output


class TinyUNet(nn.Module):
    """Return raw segmentation logits at the input resolution."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1):
        super().__init__()
        self.encoder = nn.ModuleList(
            [
                _CMRF(in_channels, 64),
                _CMRF(64, 128),
                _CMRF(128, 256),
                _CMRF(256, 512),
            ]
        )
        self.decoder = nn.ModuleList(
            [
                _CMRF(1024, 512),
                _CMRF(768, 256),
                _CMRF(384, 128),
                _CMRF(192, 64),
            ]
        )
        self.original_segmentation_head = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)

        for block, skip in zip(self.decoder, reversed(skips)):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bicubic", align_corners=False
            )
            x = block(torch.cat((x, skip), dim=1))
        return self.original_segmentation_head(x)

"""The YOLOX-X network, for running the published detector weights.

Follows the architecture of YOLOX (Ge et al., 2021, https://github.com/Megvii-BaseDetection/YOLOX,
Apache-2.0). Attribute names match the parameter names in its checkpoints, so that weights load
without renaming. Only inference is supported.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

# YOLOX sets this on every normalisation layer. Checkpoints do not store it.
NORM_EPS = 1e-3

DEPTH = 1.33
WIDTH = 1.25
STRIDES = (8, 16, 32)


def _channels(base: int) -> int:
    return int(base * WIDTH)


class Conv(nn.Module):
    """Convolution, batch normalisation and SiLU."""

    def __init__(self, c_in: int, c_out: int, size: int = 1, stride: int = 1) -> None:
        """Make the layers."""
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, size, stride, size // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out, eps=NORM_EPS)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        """Run the layers."""
        return self.act(self.bn(self.conv(x)))


class Focus(nn.Module):
    """Moves each 2x2 block of pixels into channels, then a convolution."""

    def __init__(self, c_in: int, c_out: int) -> None:
        """Make the layers."""
        super().__init__()
        self.conv = Conv(4 * c_in, c_out, 3)

    def forward(self, x: Tensor) -> Tensor:
        """Run the layers."""
        corners = [x[..., row::2, column::2] for column in (0, 1) for row in (0, 1)]
        return self.conv(torch.cat(corners, 1))


class Bottleneck(nn.Module):
    """Two convolutions, with a skip connection if ``add``."""

    def __init__(self, channels: int, add: bool) -> None:
        """Make the layers."""
        super().__init__()
        self.conv1 = Conv(channels, channels)
        self.conv2 = Conv(channels, channels, 3)
        self.add = add

    def forward(self, x: Tensor) -> Tensor:
        """Run the layers."""
        y = self.conv2(self.conv1(x))
        return x + y if self.add else y


class CSP(nn.Module):
    """Two branches, one of them through ``count`` bottlenecks."""

    def __init__(self, c_in: int, c_out: int, count: int, add: bool) -> None:
        """Make the layers."""
        super().__init__()
        half = c_out // 2
        self.conv1 = Conv(c_in, half)
        self.conv2 = Conv(c_in, half)
        self.conv3 = Conv(2 * half, c_out)
        self.m = nn.Sequential(*(Bottleneck(half, add) for _ in range(count)))

    def forward(self, x: Tensor) -> Tensor:
        """Run the layers."""
        return self.conv3(torch.cat((self.m(self.conv1(x)), self.conv2(x)), 1))


class Pooling(nn.Module):
    """Max pooling at three sizes side by side."""

    def __init__(self, channels: int) -> None:
        """Make the layers."""
        super().__init__()
        half = channels // 2
        self.conv1 = Conv(channels, half)
        self.m = nn.ModuleList(nn.MaxPool2d(size, 1, size // 2) for size in (5, 9, 13))
        self.conv2 = Conv(4 * half, channels)

    def forward(self, x: Tensor) -> Tensor:
        """Run the layers."""
        x = self.conv1(x)
        return self.conv2(torch.cat([x, *(pool(x) for pool in self.m)], 1))


class Backbone(nn.Module):
    """CSPDarknet, returning its last three feature maps."""

    def __init__(self) -> None:
        """Make the layers."""
        super().__init__()
        c = [_channels(64 * 2**level) for level in range(5)]
        few = round(DEPTH * 3)
        many = few * 3
        self.stem = Focus(3, c[0])
        self.dark2 = nn.Sequential(Conv(c[0], c[1], 3, 2), CSP(c[1], c[1], few, True))
        self.dark3 = nn.Sequential(Conv(c[1], c[2], 3, 2), CSP(c[2], c[2], many, True))
        self.dark4 = nn.Sequential(Conv(c[2], c[3], 3, 2), CSP(c[3], c[3], many, True))
        self.dark5 = nn.Sequential(
            Conv(c[3], c[4], 3, 2), Pooling(c[4]), CSP(c[4], c[4], few, False)
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run the layers."""
        small = self.dark3(self.dark2(self.stem(x)))
        medium = self.dark4(small)
        return small, medium, self.dark5(medium)


class Neck(nn.Module):
    """Feature pyramid that mixes the three feature maps, down and up."""

    def __init__(self) -> None:
        """Make the layers."""
        super().__init__()
        a, b, c = (_channels(size) for size in (256, 512, 1024))
        count = round(DEPTH * 3)
        self.backbone = Backbone()
        self.lateral_conv0 = Conv(c, b)
        self.C3_p4 = CSP(2 * b, b, count, False)
        self.reduce_conv1 = Conv(b, a)
        self.C3_p3 = CSP(2 * a, a, count, False)
        self.bu_conv2 = Conv(a, a, 3, 2)
        self.C3_n3 = CSP(2 * a, b, count, False)
        self.bu_conv1 = Conv(b, b, 3, 2)
        self.C3_n4 = CSP(2 * b, c, count, False)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run the layers."""
        small, medium, large = self.backbone(x)
        top = self.lateral_conv0(large)
        middle = self.reduce_conv1(self.C3_p4(torch.cat([self.upsample(top), medium], 1)))
        out_small = self.C3_p3(torch.cat([self.upsample(middle), small], 1))
        out_medium = self.C3_n3(torch.cat([self.bu_conv2(out_small), middle], 1))
        out_large = self.C3_n4(torch.cat([self.bu_conv1(out_medium), top], 1))
        return out_small, out_medium, out_large


class Head(nn.Module):
    """Box, objectness and class predictions for each feature map."""

    def __init__(self, classes: int) -> None:
        """Make the layers."""
        super().__init__()
        c = _channels(256)

        def pair() -> nn.Sequential:
            return nn.Sequential(Conv(c, c, 3), Conv(c, c, 3))

        self.stems = nn.ModuleList(Conv(_channels(size), c) for size in (256, 512, 1024))
        self.cls_convs = nn.ModuleList(pair() for _ in STRIDES)
        self.reg_convs = nn.ModuleList(pair() for _ in STRIDES)
        self.cls_preds = nn.ModuleList(nn.Conv2d(c, classes, 1) for _ in STRIDES)
        self.reg_preds = nn.ModuleList(nn.Conv2d(c, 4, 1) for _ in STRIDES)
        self.obj_preds = nn.ModuleList(nn.Conv2d(c, 1, 1) for _ in STRIDES)

    def forward(self, maps: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        """``[batch, anchors, 5 + classes]``: raw box, objectness and class scores."""
        found = []
        for level, features in enumerate(maps):
            x = self.stems[level](features)
            regression = self.reg_convs[level](x)
            boxes = self.reg_preds[level](regression)
            objectness = self.obj_preds[level](regression).sigmoid()
            classes = self.cls_preds[level](self.cls_convs[level](x)).sigmoid()
            found.append(torch.cat([boxes, objectness, classes], 1).flatten(2))
        return torch.cat(found, 2).permute(0, 2, 1)


class YOLOX(nn.Module):
    """YOLOX-X."""

    def __init__(self, classes: int = 1) -> None:
        """Make the layers."""
        super().__init__()
        self.backbone = Neck()
        self.head = Head(classes)

    def forward(self, x: Tensor) -> Tensor:
        """``[batch, anchors, 5 + classes]`` for images from `benchmarks.detect.read`."""
        return self.head(self.backbone(x))


def load(weights: Path, device: str) -> nn.Module:
    """The network with ``weights``, ready for inference on ``device``."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = YOLOX()
    model.load_state_dict(checkpoint["model"], strict=True)
    found: nn.Module = model.eval().to(device)
    return found

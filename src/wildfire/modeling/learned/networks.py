"""Reference learned architectures (PyTorch). Deliberately small: these are baselines and
plumbing for the research model, not the research model itself.

* ``PixelLogistic``: a 1x1 convolution = per-pixel logistic regression on the input
  channels. The "conventional engineered variables, no spatial context" baseline.
* ``UNet``: a compact U-Net (GroupNorm, 3 down/up levels) that sees spatial context.

Both output logits of P(cell burns within the horizon); the caller applies the sigmoid.
"""

from __future__ import annotations

import torch
from torch import nn


class PixelLogistic(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.head = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


def _block(cin: int, cout: int) -> nn.Sequential:
    groups = 8 if cout % 8 == 0 else 1
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(groups, cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GroupNorm(groups, cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Input H and W must be multiples of 2**depth (callers pad; see ``pad_to_multiple``)."""

    def __init__(self, in_channels: int, base: int = 32, depth: int = 3) -> None:
        super().__init__()
        self.depth = depth
        chans = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([_block(in_channels, chans[0])])
        self.down.extend(_block(chans[i], chans[i + 1]) for i in range(depth))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in reversed(range(depth))
        )
        self.merge = nn.ModuleList(_block(chans[i] * 2, chans[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(chans[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up, merge in zip(self.up, self.merge, strict=True):
            x = merge(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


def build_network(architecture: str, in_channels: int, base: int = 32, depth: int = 3) -> nn.Module:
    if architecture == "pixel_logistic":
        return PixelLogistic(in_channels)
    if architecture == "unet":
        return UNet(in_channels, base=base, depth=depth)
    raise ValueError(f"unknown architecture {architecture!r}")


def required_multiple(architecture: str, depth: int) -> int:
    return 2**depth if architecture == "unet" else 1


def pad_to_multiple(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Zero-pad (N, C, H, W) on the bottom/right to multiples; returns padded tensor and (H, W)."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        x = nn.functional.pad(x, (0, pw, 0, ph))
    return x, (h, w)

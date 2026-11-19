"""Reference learned architectures (PyTorch). Deliberately small: these are baselines and
plumbing for the research model, not the research model itself.

* ``PixelLogistic``: a 1x1 convolution = per-pixel logistic regression on the input
  channels. The "conventional engineered variables, no spatial context" baseline.
* ``UNet``: a compact U-Net (GroupNorm, 3 down/up levels) that sees spatial context.

All output logits of P(cell burns within the horizon); the caller applies the sigmoid.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from wildfire.modeling.learned.layout import ModalityLayout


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


FUSION_OPS = ("softmax", "sum", "gated")
WEATHER = "weather"


class FusionNet(nn.Module):
    """Per-modality stems, availability-masked softmax fusion, weather FiLM, U-Net trunk.

    ``modality_dropout``: during training each modality is hidden from each sample with this
    probability (never all of them), so the model cannot rely on any single source and stays
    usable when one is missing. ``forward(x, drop=...)`` hides modalities at inference, for
    ablation without retraining.
    """

    def __init__(
        self,
        layout: ModalityLayout,
        base: int = 32,
        depth: int = 3,
        modality_dropout: float = 0.0,
        fusion_op: str = "softmax",
    ) -> None:
        super().__init__()
        if fusion_op not in FUSION_OPS:
            raise ValueError(f"fusion_op {fusion_op!r} not in {FUSION_OPS}")
        self.layout = layout
        self.modality_dropout = modality_dropout
        self.fusion_op = fusion_op
        self.stems = nn.ModuleList(_block(len(ch), base) for ch in layout.channels)
        self.score = nn.ModuleList(nn.Conv2d(base, 1, 1) for _ in layout.channels)
        self.film: nn.Sequential | None = None
        if layout.weather:
            self.film = nn.Sequential(
                nn.Conv2d(len(layout.weather), base, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(base, 2 * base, 1),
            )
            # Start as the identity (gamma = beta = 0), so weather is learned as a modulation.
            last = self.film[-1]
            assert isinstance(last, nn.Conv2d)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)  # type: ignore[arg-type]
        self.trunk = UNet(base, base=base, depth=depth)
        # gated: independent sigmoid gates computed from ALL modalities' features jointly, so
        # a secondary modality adds to the fused feature instead of competing for a softmax
        # share (2026-11-19 review M2). Created only for that operator (state-dict compat).
        self.gate: nn.Conv2d | None = (
            nn.Conv2d(len(layout.channels) * base, len(layout.channels), 1)
            if fusion_op == "gated"
            else None
        )

    def availability(self, x: torch.Tensor) -> torch.Tensor:
        """(B, M, H, W) bool: modality has valid data at the pixel (any validity channel set)."""
        b, _, h, w = x.shape
        out = []
        for valid in self.layout.valid:
            if valid:
                out.append(x[:, list(valid)].amax(dim=1) > 0.5)
            else:
                out.append(torch.ones(b, h, w, dtype=torch.bool, device=x.device))
        return torch.stack(out, dim=1)

    def _drop_mask(self, x: torch.Tensor, drop: Sequence[str]) -> torch.Tensor:
        """(B, M) bool: modalities hidden from each sample."""
        b, m = x.shape[0], len(self.layout.names)
        unknown = set(drop) - set(self.layout.names)
        if unknown:
            raise ValueError(f"cannot drop unknown modalities {sorted(unknown)}")
        mask = torch.tensor([n in drop for n in self.layout.names], device=x.device)
        mask = mask[None].expand(b, m).clone()
        if self.training and self.modality_dropout > 0 and m > 1:
            rand = torch.rand(b, m, device=x.device) < self.modality_dropout
            keep_one = torch.randint(m, (b,), device=x.device)  # never hide every modality
            rand[torch.arange(b, device=x.device), keep_one] = False
            mask |= rand
        return mask

    def fuse(self, x: torch.Tensor, drop: Sequence[str] = ()) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused features (B, base, H, W) and modality weights (B, M, H, W), summing to 1
        where any modality is available and 0 elsewhere."""
        drop_weather = WEATHER in drop  # weather enters via FiLM, not as a token modality
        drop = tuple(d for d in drop if d != WEATHER)
        feats = torch.stack(
            [
                stem(x[:, list(ch)])
                for stem, ch in zip(self.stems, self.layout.channels, strict=True)
            ],
            dim=1,
        )
        avail = self.availability(x) & ~self._drop_mask(x, drop)[:, :, None, None]
        if self.fusion_op == "softmax":
            logits = torch.cat(
                [score(feats[:, i]) for i, score in enumerate(self.score)], dim=1
            )  # (B, M, H, W)
            logits = logits.masked_fill(~avail, torch.finfo(logits.dtype).min)
            weights = torch.softmax(logits, dim=1) * avail.any(dim=1, keepdim=True)
        elif self.fusion_op == "sum":
            weights = avail.to(feats.dtype)
        else:  # gated
            assert self.gate is not None
            masked = feats * avail[:, :, None].to(feats.dtype)
            weights = torch.sigmoid(self.gate(masked.flatten(1, 2))) * avail
        fused = (weights[:, :, None] * feats).sum(dim=1)
        if self.film is not None and not drop_weather:
            gamma, beta = self.film(x[:, list(self.layout.weather)]).chunk(2, dim=1)
            fused = fused * (1 + gamma) + beta
        return fused, weights

    def forward(self, x: torch.Tensor, drop: Sequence[str] = ()) -> torch.Tensor:
        return self.trunk(self.fuse(x, drop)[0])


def build_network(
    architecture: str,
    in_channels: int,
    base: int = 32,
    depth: int = 3,
    layout: ModalityLayout | None = None,
    modality_dropout: float = 0.0,
    fusion_op: str = "softmax",
) -> nn.Module:
    if architecture == "pixel_logistic":
        return PixelLogistic(in_channels)
    if architecture == "unet":
        return UNet(in_channels, base=base, depth=depth)
    if architecture == "fusion":
        if layout is None:
            raise ValueError("architecture 'fusion' needs a ModalityLayout")
        if layout.n_channels != in_channels:
            raise ValueError(f"layout covers {layout.n_channels} channels, input has {in_channels}")
        return FusionNet(
            layout, base=base, depth=depth, modality_dropout=modality_dropout, fusion_op=fusion_op
        )
    raise ValueError(f"unknown architecture {architecture!r}")


def required_multiple(architecture: str, depth: int) -> int:
    return 2**depth if architecture in ("unet", "fusion") else 1


def pad_to_multiple(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Zero-pad (N, C, H, W) on the bottom/right to multiples; returns padded tensor and (H, W)."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        x = nn.functional.pad(x, (0, pw, 0, ph))
    return x, (h, w)

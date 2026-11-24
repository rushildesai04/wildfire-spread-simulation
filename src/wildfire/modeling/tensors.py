"""Scene -> fixed channel stack for learning, plus train-only normalisation.

Framework-agnostic (NumPy). A ``TensorSpec`` lists channels in a fixed order so every
scene yields the same (C, H, W) layout regardless of which modalities it has:

* continuous bands are copied (``encoding: value``) and z-normalised with stats fitted on
  TRAINING scenes only;
* categorical bands are one-hot encoded over a fixed class vocabulary
  (``encoding: one_hot``); codes outside the vocabulary become all-zero and are counted;
* mask bands are copied as 0/1.

Invalid or missing data is filled with ``fill_value`` *after* normalisation and reported
in a parallel validity stack; with ``include_valid_channels`` a per-layer validity channel
is appended so a model can tell "0" from "unknown". A missing layer never raises at
tensorisation time; it is all-invalid, so ablations are just specs without that layer.

``NormalizationStats`` records the scene IDs it was fitted on; ``assert_not_fitted_on``
fails if any evaluation scene was among them (normalisation leakage).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from wildfire.core.layers import ValueKind
from wildfire.core.scene import SceneInputs, WildfireScene


class ChannelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    layer: str
    band: str | None = None
    """Band name; None means every band of the layer, in layer order."""
    encoding: Literal["value", "one_hot"] = "value"
    transform: Literal["sin_deg", "cos_deg"] | None = None
    """For circular quantities in degrees (aspect, wind direction): emit sin or cos so that
    359 deg and 1 deg are neighbours. Use one channel spec per component."""
    classes: tuple[int, ...] | None = None
    """Fixed vocabulary for one_hot (e.g. the FBFM40 codes)."""


class TensorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    channels: tuple[ChannelSpec, ...] = Field(min_length=1)
    include_valid_channels: bool = True
    fill_value: float = 0.0
    modalities: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    """Optional grouping for multimodal models: modality name -> its layers. When set, every
    layer in ``channels`` must belong to exactly one modality. Does not change the stack."""

    @model_validator(mode="after")
    def _modalities_cover_layers(self) -> TensorSpec:
        if not self.modalities:
            return self
        grouped = [layer for layers in self.modalities.values() for layer in layers]
        if len(grouped) != len(set(grouped)):
            raise ValueError(f"a layer is in more than one modality: {sorted(grouped)}")
        used = {ch.layer for ch in self.channels}
        if set(grouped) != used:
            raise ValueError(
                f"modalities do not match channel layers: "
                f"ungrouped {sorted(used - set(grouped))}, unknown {sorted(set(grouped) - used)}"
            )
        return self


@dataclass(frozen=True)
class SceneTensor:
    scene_id: str
    x: np.ndarray  # (C, H, W) float32
    valid: np.ndarray  # (C, H, W) bool
    names: tuple[str, ...]
    normalizable: tuple[bool, ...]
    unknown_class_pixels: int


def _expand(
    spec: TensorSpec, inputs: SceneInputs
) -> list[tuple[str, ChannelSpec, int | None, int | None]]:
    """Resolve channel specs to (name, spec, band index or None if absent, class)."""
    out: list[tuple[str, ChannelSpec, int | None, int | None]] = []
    for ch in spec.channels:
        layer = inputs.get(ch.layer)
        if ch.band is None and layer is None:
            raise ValueError(
                f"channel '{ch.layer}' with band=None: layer absent, so channel count is unknown; "
                "name the band explicitly to keep a fixed layout"
            )
        bands = [ch.band] if ch.band is not None else [b.name for b in layer.meta.bands]  # type: ignore[union-attr]
        for b in bands:
            idx = None
            if layer is not None:
                names = [x.name for x in layer.meta.bands]
                if b not in names:
                    raise KeyError(f"layer '{ch.layer}' has no band '{b}' (has {names})")
                idx = names.index(b)
            if ch.encoding == "one_hot":
                if not ch.classes:
                    raise ValueError(f"one_hot channel {ch.layer}.{b} needs `classes`")
                out += [(f"{ch.layer}.{b}=={c}", ch, idx, c) for c in ch.classes]
            else:
                suffix = f"|{ch.transform}" if ch.transform else ""
                out.append((f"{ch.layer}.{b}{suffix}", ch, idx, None))
    return out


def stack_inputs(
    inputs: SceneInputs, spec: TensorSpec, norm: NormalizationStats | None = None
) -> SceneTensor:
    h, w = inputs.spec.grid.shape
    chans = _expand(spec, inputs)
    xs: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    names: list[str] = []
    normalizable: list[bool] = []
    unknown = 0
    seen_unknown: set[tuple[str, int]] = set()
    for name, ch, idx, cls in chans:
        layer = inputs.get(ch.layer)
        if layer is None or idx is None:
            xs.append(np.zeros((h, w), np.float32))
            vs.append(np.zeros((h, w), bool))
            names.append(name)
            normalizable.append(ch.encoding == "value")
            continue
        data, valid = layer.data[idx], layer.valid[idx]
        kind = layer.meta.value_kind
        if ch.encoding == "one_hot":
            if kind is not ValueKind.CATEGORICAL:
                raise TypeError(f"one_hot needs a categorical layer; {ch.layer} is {kind}")
            xs.append((data == cls).astype(np.float32))
            if (ch.layer, idx) not in seen_unknown:
                seen_unknown.add((ch.layer, idx))
                unknown += int((valid & ~np.isin(data, ch.classes or ())).sum())
            normalizable.append(False)
        else:
            if kind is ValueKind.CATEGORICAL:
                raise TypeError(f"categorical layer {ch.layer} must use encoding: one_hot")
            arr = data.astype(np.float32)
            if ch.transform == "sin_deg":
                arr = np.sin(np.deg2rad(arr)).astype(np.float32)
            elif ch.transform == "cos_deg":
                arr = np.cos(np.deg2rad(arr)).astype(np.float32)
            xs.append(arr)
            normalizable.append(kind is ValueKind.CONTINUOUS)
        vs.append(valid.copy())
        names.append(name)
    x = np.stack(xs)
    valid = np.stack(vs)
    if norm is not None:
        x = norm.apply(x, tuple(names))
    x[~valid] = spec.fill_value
    if spec.include_valid_channels:
        layers_in_order = list(dict.fromkeys(ch.layer for ch in spec.channels))
        for ln in layers_in_order:
            sel = [i for i, (_, ch, _, _) in enumerate(chans) if ch.layer == ln]
            v = valid[sel].any(axis=0)
            x = np.concatenate([x, v[None].astype(np.float32)])
            valid = np.concatenate([valid, np.ones((1, h, w), bool)])
            names.append(f"{ln}.__valid__")
            normalizable.append(False)
    return SceneTensor(
        scene_id=inputs.spec.scene_id,
        x=x.astype(np.float32),
        valid=valid,
        names=tuple(names),
        normalizable=tuple(normalizable),
        unknown_class_pixels=unknown,
    )


def modality_channels(spec: TensorSpec, names: Sequence[str]) -> dict[str, tuple[int, ...]]:
    """Channel indices of each modality in a stack with these ``names`` (``SceneTensor.names``).

    A layer's ``__valid__`` channel goes with that layer's modality.
    """
    if not spec.modalities:
        raise ValueError("tensor spec defines no modalities")
    owner = {layer: m for m, layers in spec.modalities.items() for layer in layers}
    groups: dict[str, list[int]] = {m: [] for m in spec.modalities}
    for i, name in enumerate(names):
        groups[owner[name.split(".", 1)[0]]].append(i)
    return {m: tuple(idx) for m, idx in groups.items()}


class NormalizationStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    names: tuple[str, ...]
    mean: tuple[float | None, ...]
    std: tuple[float | None, ...]
    count: tuple[int, ...]
    fitted_on: tuple[str, ...]
    """Scene IDs the statistics were computed from (must all be training scenes)."""

    def apply(self, x: np.ndarray, names: Sequence[str]) -> np.ndarray:
        lookup = {n: i for i, n in enumerate(self.names)}
        out = x.copy()
        for c, n in enumerate(names):
            i = lookup.get(n)
            if i is None or self.mean[i] is None:
                continue
            std = self.std[i] or 1.0  # None or 0 (constant channel) -> no scaling
            out[c] = (x[c] - np.float32(self.mean[i])) / np.float32(std)
        return out

    def assert_not_fitted_on(self, scene_ids: Iterable[str]) -> None:
        overlap = set(self.fitted_on) & set(scene_ids)
        if overlap:
            raise ValueError(f"normalisation leakage: stats were fitted on {sorted(overlap)[:5]}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))

    @classmethod
    def load(cls, path: Path) -> NormalizationStats:
        return cls.model_validate_json(Path(path).read_text())


@dataclass(frozen=True)
class ChannelSums:
    """One scene's float64 per-channel sums over valid pixels (input to normalisation)."""

    scene_id: str
    names: tuple[str, ...]
    normalizable: tuple[bool, ...]
    s: np.ndarray
    s2: np.ndarray
    n: np.ndarray


def channel_sums(t: SceneTensor) -> ChannelSums:
    """Per-scene sums for :func:`normalization_from_sums`. Can run in a worker process: the
    combined result is bit-identical to :func:`fit_normalization` because each scene's sums
    are computed the same way and added in the same (scene) order."""
    c_n = len(t.names)
    s, s2, n = np.zeros(c_n), np.zeros(c_n), np.zeros(c_n, dtype=np.int64)
    for c in range(c_n):
        v = t.x[c][t.valid[c]].astype(np.float64)
        s[c] = v.sum()
        s2[c] = (v * v).sum()
        n[c] = v.size
    return ChannelSums(t.scene_id, t.names, t.normalizable, s, s2, n)


def normalization_from_sums(parts: Iterable[ChannelSums]) -> NormalizationStats:
    """Per-channel mean/std from per-scene sums, accumulated in the order given.

    Uses float64 running sums; constant channels get std 0 -> treated as 1 when applied.
    """
    names: tuple[str, ...] | None = None
    normalizable: tuple[bool, ...] = ()
    s = s2 = n = None
    ids: list[str] = []
    for p in parts:
        if names is None:
            names, normalizable = p.names, p.normalizable
            s = np.zeros(len(names))
            s2 = np.zeros(len(names))
            n = np.zeros(len(names), dtype=np.int64)
        elif p.names != names:
            raise ValueError(f"{p.scene_id}: channel layout differs from the first scene")
        assert s is not None and s2 is not None and n is not None
        for c in range(len(names)):
            s[c] += p.s[c]
            s2[c] += p.s2[c]
            n[c] += p.n[c]
        ids.append(p.scene_id)
    if names is None or s is None or s2 is None or n is None:
        raise ValueError("no tensors to fit normalisation on")
    mean: list[float | None] = []
    std: list[float | None] = []
    for c in range(len(names)):
        if not normalizable[c] or n[c] == 0:
            mean.append(None)
            std.append(None)
            continue
        m = s[c] / n[c]
        mean.append(float(m))
        std.append(float(np.sqrt(max(s2[c] / n[c] - m * m, 0.0))))
    return NormalizationStats(
        names=names,
        mean=tuple(mean),
        std=tuple(std),
        count=tuple(int(v) for v in n),
        fitted_on=tuple(ids),
    )


def fit_normalization(tensors: Iterable[SceneTensor]) -> NormalizationStats:
    """Per-channel mean/std over valid pixels of all given (training) scene tensors.

    Uses float64 running sums; constant channels get std 0 -> treated as 1 when applied.
    """
    return normalization_from_sums(channel_sums(t) for t in tensors)


def training_pair(
    scene: WildfireScene,
    spec: TensorSpec,
    horizon_h: float,
    norm: NormalizationStats | None = None,
    target_layer: str | None = None,
) -> tuple[SceneTensor, np.ndarray, np.ndarray]:
    """(inputs tensor, target (H, W) float32 0/1, target valid (H, W) bool) for training.

    Training code is the one place that legitimately reads targets; inputs still go
    through ``scene.inputs()`` so the tensor cannot contain target layers.
    """
    t = scene.target_for_horizon(horizon_h, target_layer)
    return (
        stack_inputs(scene.inputs(), spec, norm),
        t.data[0].astype(np.float32),
        t.valid[0].copy(),
    )

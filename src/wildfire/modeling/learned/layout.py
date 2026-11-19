"""Channel-to-modality layout shared by the JEPA encoder and the fusion network.

A ``TensorSpec`` groups its layers into ``modalities``; ``ModalityLayout`` turns that grouping
into channel indices of a stacked input. ``weather`` is special: it is coarse and nearly
uniform over a scene, so models use it to condition other modalities (FiLM) rather than
encoding it as a modality of its own.

Extra channels appended after the tensor stack (``learned/features.py``: Prithvi or JEPA PCA,
stored physics predictions) form one modality per name prefix (``prithvi``, ``jepa``,
``prediction``), so a fusion model can weight them like any other source.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from wildfire.modeling.tensors import TensorSpec, modality_channels

WEATHER = "weather"
"""Modality name used for FiLM conditioning instead of its own encoder."""
VALID_SUFFIX = ".__valid__"


@dataclass(frozen=True)
class ModalityLayout:
    """Which stacked channels feed which modality, their validity channels, and FiLM."""

    names: tuple[str, ...]
    """Encoded modalities, in spec order, then extra-feature modalities."""
    channels: tuple[tuple[int, ...], ...]
    valid: tuple[tuple[int, ...], ...]
    """Each modality's ``<layer>.__valid__`` channels; empty means always valid."""
    weather: tuple[int, ...]

    @classmethod
    def from_spec(
        cls,
        spec: TensorSpec,
        channel_names: Sequence[str],
        extra_names: Sequence[str] = (),
    ) -> ModalityLayout:
        """Layout of ``channel_names`` (a ``SceneTensor``'s names) followed by ``extra_names``."""
        groups = dict(modality_channels(spec, channel_names))
        offset = len(channel_names)
        for j, name in enumerate(extra_names):
            prefix = name.split(".", 1)[0]
            if prefix in groups:
                raise ValueError(f"extra feature {name!r} clashes with modality {prefix!r}")
            groups.setdefault(f"extra:{prefix}", ())
            groups[f"extra:{prefix}"] += (offset + j,)
        names_all = [*channel_names, *extra_names]
        encoded = [m for m in groups if m != WEATHER and groups[m]]
        if not encoded:
            raise ValueError("layout needs at least one modality other than 'weather'")
        return cls(
            names=tuple(m.removeprefix("extra:") for m in encoded),
            channels=tuple(groups[m] for m in encoded),
            valid=tuple(
                tuple(i for i in groups[m] if names_all[i].endswith(VALID_SUFFIX)) for m in encoded
            ),
            weather=groups.get(WEATHER, ()),
        )

    @property
    def n_channels(self) -> int:
        return len({i for ch in self.channels for i in ch} | set(self.weather))

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "channels": [list(c) for c in self.channels],
            "valid": [list(v) for v in self.valid],
            "weather": list(self.weather),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModalityLayout:
        return cls(
            names=tuple(d["names"]),
            channels=tuple(tuple(c) for c in d["channels"]),
            valid=tuple(tuple(v) for v in d["valid"]),
            weather=tuple(d["weather"]),
        )

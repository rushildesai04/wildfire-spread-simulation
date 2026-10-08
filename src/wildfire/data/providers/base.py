"""Provider interface.

A provider turns a ``LayerRequest`` into aligned ``Layer`` objects in three steps that
are independently testable:

1. ``search(req)``   -> provider-native items (catalogue query; no bulk download)
2. ``fetch(req, items)`` -> raw artifacts in the local cache (clipped, source CRS)
3. ``build(req, fetched)`` -> preprocessing + alignment to the scene grid -> Layers

Providers are responsible for setting each layer's ``TemporalInfo`` honestly and for
filtering out anything not admissible at ``as_of`` *before* it reaches the scene; the
scene then re-validates as a second line of defence.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

from wildfire.core.layers import Layer
from wildfire.core.provenance import SourceArtifact
from wildfire.core.scene import SceneSpec
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient

log = logging.getLogger(__name__)


class LayerUnavailable(RuntimeError):
    """The provider ran correctly but no admissible data exists for this request."""


class ProviderParams(BaseModel):
    """Base for provider-specific config blocks. Unknown keys are errors (catch typos)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True)
class LayerRequest:
    name: str
    """Base name for the produced layer(s)."""
    spec: SceneSpec
    params: Mapping[str, Any]
    config_dir: Path
    """Relative paths in params resolve against the config file's directory."""


@dataclass(frozen=True)
class Fetched:
    path: Path
    artifact: SourceArtifact
    item: Any


ItemT = TypeVar("ItemT")
ParamsT = TypeVar("ParamsT", bound=ProviderParams)


class Provider(ABC, Generic[ItemT, ParamsT]):
    name: ClassVar[str]
    params_model: ClassVar[type[ProviderParams]]

    def __init__(self, cache: RawCache, http: HttpClient) -> None:
        self.cache = cache
        self.http = http

    def parse_params(self, req: LayerRequest) -> ParamsT:
        return self.params_model.model_validate(dict(req.params))  # type: ignore[return-value]

    @abstractmethod
    def search(self, req: LayerRequest) -> Sequence[ItemT]: ...

    @abstractmethod
    def fetch(self, req: LayerRequest, items: Sequence[ItemT]) -> list[Fetched]: ...

    @abstractmethod
    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]: ...

    def ingest(self, req: LayerRequest) -> list[Layer]:
        log.info("[%s] searching %s for layer '%s'", req.spec.scene_id, self.name, req.name)
        items = self.search(req)
        if not items:
            raise LayerUnavailable(f"{self.name}: search returned no admissible items")
        log.info("[%s] %s: %d item(s) selected", req.spec.scene_id, self.name, len(items))
        fetched = self.fetch(req, items)
        if not fetched:
            raise LayerUnavailable(f"{self.name}: selected items do not intersect the scene")
        log.info(
            "[%s] %s: aligning %d artifact(s) to grid", req.spec.scene_id, self.name, len(fetched)
        )
        return self.build(req, fetched)

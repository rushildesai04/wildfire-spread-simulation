"""Local data-root layout shared by ingestion, modeling, and evaluation (see data/cache.py)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @classmethod
    def from_env(cls, root: str | Path | None = None) -> DataPaths:
        chosen = root or os.environ.get("WILDFIRE_DATA_DIR") or "data"
        return cls(Path(chosen).expanduser().resolve())

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def scenes(self) -> Path:
        return self.root / "scenes"

    @property
    def predictions(self) -> Path:
        return self.root / "predictions"

    @property
    def evaluations(self) -> Path:
        return self.root / "evaluations"

    @property
    def datasets(self) -> Path:
        return self.root / "datasets"

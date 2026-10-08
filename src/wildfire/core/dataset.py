"""Dataset index: one JSON line per scene built for a dataset.

The index is the hand-off between ingestion (which builds many scenes per fire across
time) and evaluation/training (which splits them by fire, year, region, or ecosystem).
It lives at ``<data>/datasets/<name>/index.jsonl``; ``scene_dir`` is relative to the
data root so a dataset can be moved with its data directory.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from wildfire.core.grid import Bounds
from wildfire.core.temporal import UTCDatetime


class DatasetEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    scene_id: str
    fire_id: str
    as_of: UTCDatetime
    region: str | None = None
    ecosystem: str | None = None
    lonlat_bounds: Bounds
    scene_dir: str
    status: Literal["ok", "failed"]
    error: str | None = None
    layers: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    target_horizons_h: tuple[float, ...] = ()

    @property
    def year(self) -> int:
        return self.as_of.year


def append_entries(path: Path, entries: Iterable[DatasetEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for e in entries:
            f.write(e.model_dump_json() + "\n")


def read_index(path: Path, only_ok: bool = True) -> list[DatasetEntry]:
    """Read an index; later lines for the same scene_id supersede earlier ones (resume)."""
    latest: dict[str, DatasetEntry] = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            e = DatasetEntry.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: invalid index entry: {exc}") from exc
        latest[e.scene_id] = e
    entries = sorted(latest.values(), key=lambda e: (e.fire_id, e.as_of))
    return [e for e in entries if e.status == "ok"] if only_ok else entries

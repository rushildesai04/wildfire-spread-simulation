"""Deterministic, human-readable local storage.

Layout under the data root (``$WILDFIRE_DATA_DIR`` or ``./data``)::

    raw/<provider>/<dataset>/<item>/<file>                 provider-native bytes (clipped)
    raw/<provider>/<dataset>/<item>/<file>.provenance.json sidecar: URL, checksum, time, CRS
    scenes/<scene_id>/                                     aligned WildfireScene (see core.io)
    predictions/<scene_id>/<model>__<h>h.{tif,json}
    evaluations/<experiment_id>/records.jsonl

Raw files stay in their source CRS and resolution; only the scene is on the common grid.
A raw file counts as cached only if its sidecar exists and the checksum still matches,
so a partially written or corrupted download is re-fetched rather than trusted.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path

from wildfire.core.paths import DataPaths
from wildfire.core.provenance import SourceArtifact, sha256_file, utc_now

log = logging.getLogger(__name__)

_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,150}$")


def safe_component(value: str) -> str:
    """Make an externally supplied identifier safe to use as one path component.

    Identifiers come from remote catalogues and are treated as untrusted: anything that is
    not a plain token (e.g. contains '/', '..', spaces) is replaced by a readable prefix
    plus a hash, so it can never escape the cache directory.
    """
    if _SAFE_COMPONENT.match(value) and ".." not in value:
        return value
    digest = hashlib.sha256(value.encode()).hexdigest()[:16]
    prefix = re.sub(r"[^A-Za-z0-9_\-]", "_", value)[:40].strip("_") or "id"
    return f"{prefix}-{digest}"


def bbox_tag(bounds: tuple[float, float, float, float], ndigits: int = 4) -> str:
    """Readable, deterministic tag for a bbox, e.g. 'w-120.2000_s38.7000_e-120.1000_n38.8000'."""
    w, s, e, n = (round(v, ndigits) for v in bounds)
    return f"w{w:.{ndigits}f}_s{s:.{ndigits}f}_e{e:.{ndigits}f}_n{n:.{ndigits}f}"


class RawCache:
    def __init__(self, paths: DataPaths) -> None:
        self.paths = paths

    def path_for(self, provider: str, dataset: str, item: str, filename: str) -> Path:
        parts = [safe_component(p) for p in (provider, dataset, item, filename)]
        return self.paths.raw.joinpath(*parts)

    @staticmethod
    def _sidecar(path: Path) -> Path:
        return path.with_name(path.name + ".provenance.json")

    def lookup(self, path: Path) -> SourceArtifact | None:
        """Return the recorded artifact if ``path`` is a complete, unmodified cache entry."""
        sidecar = self._sidecar(path)
        if not (path.exists() and sidecar.exists()):
            return None
        artifact = SourceArtifact.model_validate_json(sidecar.read_text())
        if artifact.sha256 != sha256_file(path):
            log.warning("cache entry %s failed checksum; will re-fetch", path)
            return None
        return artifact

    def store(
        self,
        path: Path,
        write: Callable[[Path], None],
        artifact: SourceArtifact,
    ) -> SourceArtifact:
        """Run ``write(tmp_path)``, then atomically publish the file and its sidecar."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".part" + path.suffix)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            write(tmp)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        rel = path.relative_to(self.paths.root).as_posix()
        final = artifact.model_copy(
            update={"sha256": sha256_file(path), "local_path": rel, "retrieved_at": utc_now()}
        )
        self._sidecar(path).write_text(final.model_dump_json(indent=2))
        return final

    def get_or_fetch(
        self,
        path: Path,
        write: Callable[[Path], None],
        artifact: SourceArtifact,
    ) -> SourceArtifact:
        cached = self.lookup(path)
        if cached is not None:
            log.info("cache hit: %s", path.relative_to(self.paths.root))
            return cached
        log.info("fetching -> %s", path.relative_to(self.paths.root))
        return self.store(path, write, artifact)

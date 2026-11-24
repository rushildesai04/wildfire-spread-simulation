"""Out-of-core scene stacks for training: write each (C, H, W) stack once to an ``.npy`` file
and keep only a read-only memory map in RAM.

Training samples random patches, so only the touched slices are paged in; the page cache
holds hot scenes and the kernel evicts the rest, instead of every stack living in the heap
(~50-80 MB per scene; thousands of scenes would not fit). Slicing a memmap returns exactly
the stored bytes, so results are bit-identical to the in-memory path.

The cache lives in ``<run_dir>/.cache`` and is wiped on open (a leftover from an interrupted
run is never trusted) and on close.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from types import TracebackType

import numpy as np

_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,200}$")


def write_entry(root: Path, key: str, arr: np.ndarray) -> None:
    """Write one cache entry atomically (usable from a worker process; the parent then calls
    :meth:`TensorCache.adopt`)."""
    if not _KEY.match(key):
        raise ValueError(f"bad cache key: {key!r}")
    tmp = Path(root) / f".{key}.tmp.npy"
    np.save(tmp, np.ascontiguousarray(arr, dtype=np.float32))
    os.replace(tmp, Path(root) / f"{key}.npy")


class TensorCache:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True)
        self._keys: set[str] = set()

    def put(self, key: str, arr: np.ndarray) -> np.ndarray:
        """Store ``arr`` as float32 under ``key``; return a read-only memmap of it."""
        self._claim(key)
        write_entry(self.root, key, arr)
        return np.load(self.root / f"{key}.npy", mmap_mode="r")

    def adopt(self, key: str) -> np.ndarray:
        """Register an entry that a worker process wrote with :func:`write_entry`; return a
        read-only memmap of it."""
        self._claim(key)
        path = self.root / f"{key}.npy"
        if not path.exists():
            raise FileNotFoundError(f"cache entry {key!r} was not written")
        return np.load(path, mmap_mode="r")

    def _claim(self, key: str) -> None:
        if not _KEY.match(key) or key in self._keys:
            raise ValueError(f"bad or duplicate cache key: {key!r}")
        self._keys.add(key)

    def nbytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.glob("*.npy"))

    def close(self) -> None:
        """Delete the cache files (open memmaps stay readable until released, on POSIX)."""
        shutil.rmtree(self.root, ignore_errors=True)
        self._keys.clear()

    def __enter__(self) -> TensorCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

"""Ordered parallel map for CPU-bound per-scene preparation (load, stack, normalise).

Loading a scene (checksums + GeoTIFF decode) and stacking it costs about 1 s; training and
JEPA pretraining touch every fit scene twice before the first step. On the 208-fire dataset
that is 30+ minutes of CPU work inside a GPU job, and the course cluster shuts GPU nodes down
after 20 minutes at low GPU utilisation (2026-11-24). Spreading the work over the job's CPUs
keeps that phase short.

Results come back in input order, and every worker computes exactly what the serial loop
did, so outputs are identical to the serial path. ``workers <= 1`` (the default outside
Slurm) runs the plain serial loop in this process.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

ENV = "WILDFIRE_LOAD_WORKERS"


def load_workers() -> int:
    """Worker processes for scene preparation: $WILDFIRE_LOAD_WORKERS, else the Slurm job's
    $SLURM_CPUS_PER_TASK, else 1 (serial)."""
    raw = os.environ.get(ENV) or os.environ.get("SLURM_CPUS_PER_TASK") or "1"
    try:
        n = int(raw)
    except ValueError:
        n = 1
    return max(1, min(n, os.cpu_count() or 1))


def ordered_map(
    fn: Callable[[T], R], items: Sequence[T], workers: int | None = None
) -> Iterator[R]:
    """``map(fn, items)`` in input order, over ``workers`` spawned processes.

    ``fn`` and the items must be picklable (module-level functions, ``functools.partial``).
    Spawn, not fork: the parent may already hold CUDA state, which forked children must not
    inherit.
    """
    n = load_workers() if workers is None else workers
    if n <= 1 or len(items) < 2:
        yield from map(fn, items)
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(n, len(items)), mp_context=ctx) as pool:
        yield from pool.map(fn, items)

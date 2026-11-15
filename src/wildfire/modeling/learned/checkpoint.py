"""Per-epoch training checkpoints with exact resume.

A checkpoint holds every module's and the optimiser's state, the numpy and torch (CPU and
CUDA) random states, the epoch, and loop state (history, best score, elapsed time). Resuming
from it continues the same random stream, so on CPU an interrupted run that is resumed ends
bitwise identical to an uninterrupted one.

Each checkpoint records a fingerprint of everything that defines the run (config, tensor
spec, split, scenes). Resuming with a different fingerprint is refused: delete the checkpoint
(or the run directory) to start over. The file is written atomically, so a run killed while
saving keeps its previous checkpoint. Trainers delete it once ``run.json`` is written.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

log = logging.getLogger(__name__)

CHECKPOINT = "checkpoint.pt"


class CheckpointMismatch(RuntimeError):
    pass


def fingerprint(*parts: Any) -> str:
    """Stable hash of JSON-serialisable parts (configs, specs, scene lists)."""
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def save_checkpoint(
    out_dir: Path,
    fp: str,
    epoch: int,
    modules: dict[str, nn.Module],
    opt: torch.optim.Optimizer,
    rng: np.random.Generator,
    state: dict[str, Any],
) -> None:
    payload = {
        "fingerprint": fp,
        "epoch": epoch,
        "modules": {k: m.state_dict() for k, m in modules.items()},
        "optimizer": opt.state_dict(),
        "np_rng": json.dumps(rng.bit_generator.state),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "state": json.dumps(state),
    }
    tmp = out_dir / f"{CHECKPOINT}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_dir / CHECKPOINT)


def load_checkpoint(
    out_dir: Path,
    fp: str,
    modules: dict[str, nn.Module],
    opt: torch.optim.Optimizer,
    rng: np.random.Generator,
) -> tuple[int, dict[str, Any]] | None:
    """Restore into ``modules``/``opt``/``rng``; returns (last finished epoch, loop state)."""
    path = out_dir / CHECKPOINT
    if not path.exists():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["fingerprint"] != fp:
        raise CheckpointMismatch(
            f"{path} belongs to a different run setup (config, spec or split changed); "
            "delete it to start this run over"
        )
    for k, m in modules.items():
        m.load_state_dict(ck["modules"][k])
    opt.load_state_dict(ck["optimizer"])
    rng.bit_generator.state = json.loads(ck["np_rng"])
    torch.set_rng_state(ck["torch_rng"])
    if ck["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
    log.info("resuming %s after epoch %d", out_dir, ck["epoch"])
    return int(ck["epoch"]), json.loads(ck["state"])


def clear_checkpoint(out_dir: Path) -> None:
    (out_dir / CHECKPOINT).unlink(missing_ok=True)

"""Name -> constructor for models runnable from the CLI. Only real implementations.

Model parameters come from ``--model-config`` YAML (see configs/physics_external_example.yaml).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from wildfire.modeling.baselines import PersistenceBaseline
from wildfire.modeling.interfaces import WildfireModel
from wildfire.modeling.physics import ExternalCommandPhysics, PhysicsInputMap


def _external_physics(
    name: str,
    command: list[str],
    version: str = "unversioned",
    output: str = "arrival_time_h",
    timeout_s: float = 3600.0,
    inputs_map: dict[str, Any] | None = None,
    workdir: str | None = None,
    env: dict[str, str] | None = None,
) -> ExternalCommandPhysics:
    return ExternalCommandPhysics(
        name=name,
        version=version,
        command=tuple(command),
        output=output,  # type: ignore[arg-type]  # validated by Literal at runtime below
        timeout_s=timeout_s,
        inputs_map=PhysicsInputMap.model_validate(inputs_map or {}),
        workdir=Path(workdir) if workdir else None,
        env=tuple(sorted((env or {}).items())),
    )


def _learned(
    run_dir: str,
    name: str = "learned",
    drop: list[str] | None = None,
    calibrated: bool = False,
    feature_root: str | None = None,
) -> WildfireModel:
    """Trained run directory; ``drop`` hides modalities of a fusion model (ablation);
    ``calibrated`` uses the run's validation-tuned threshold.json (learned/calibrate.py)."""
    try:
        from wildfire.modeling.learned.model import LearnedSceneModel
    except ImportError as exc:  # torch is an optional extra
        raise RuntimeError('learned models need PyTorch: pip install -e ".[learn]"') from exc
    return LearnedSceneModel(
        run_dir=Path(run_dir),
        name=name,
        drop=tuple(drop or ()),
        calibrated=calibrated,
        feature_root=Path(feature_root) if feature_root else None,
    )


def _learned_ensemble(
    run_dirs: list[str],
    name: str = "learned_ensemble",
    calibrated: bool = False,
    feature_root: str | None = None,
) -> WildfireModel:
    """Mean probability of several trained runs (seeds); ``calibrated``: median of the
    members' validation-tuned thresholds (learned/ensemble.py explains why not re-tuned)."""
    from wildfire.modeling.learned.ensemble import LearnedEnsemble

    return LearnedEnsemble(
        run_dirs=tuple(Path(r) for r in run_dirs),
        name=name,
        calibrated=calibrated,
        feature_root=Path(feature_root) if feature_root else None,
    )


def _spread(run_dir: str, name: str | None = None) -> WildfireModel:
    """Train-fitted spread baseline (logistic / capsule buffer) from ``fit-spread``."""
    from wildfire.modeling.spread import load_spread_model

    return load_spread_model(run_dir, name)


def _rollout(base_model: str, base_params: dict[str, Any] | None = None) -> WildfireModel:
    """``base_model`` (a 24 h model) rolled out day by day for longer horizons (rollout.py)."""
    from wildfire.modeling.rollout import RolloutModel

    return RolloutModel(base=create_model(base_model, **(base_params or {})))


MODELS: dict[str, Callable[..., WildfireModel]] = {
    "persistence": PersistenceBaseline,
    "external_physics": _external_physics,
    "learned": _learned,
    "learned_ensemble": _learned_ensemble,
    "spread": _spread,
    "rollout": _rollout,
}


def create_model(model_type: str, /, **params: Any) -> WildfireModel:
    try:
        factory = MODELS[model_type]
    except KeyError:
        raise ValueError(f"unknown model '{model_type}'; available: {sorted(MODELS)}") from None
    return factory(**params)

"""Model contracts. Learned, physics, and hybrid models all emit ``SpatialPrediction`` on
the scene grid so the evaluator can compare them like-for-like.

Every model receives ``SceneInputs`` (never the full ``WildfireScene``), so target layers
are unreachable from inside ``predict``.

Planned layout as implementations arrive (create modules when there is real code):

    modeling/encoders/   modality encoders (remote-sensing backbone, terrain, fuels, thermal)
    modeling/fusion/     cross-modal fusion
    modeling/heads/      spatial prediction heads
    modeling/physics/    adapters wrapping an external fire-spread simulator
    modeling/hybrid/     learned + physics combinations
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from wildfire.core.prediction import ModelFamily, SpatialPrediction
from wildfire.core.scene import SceneInputs


@runtime_checkable
class WildfireModel(Protocol):
    """Any model that maps scene inputs to a spatial forecast for one horizon."""

    @property
    def name(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def family(self) -> ModelFamily: ...

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction: ...


@runtime_checkable
class PhysicsSpreadModel(Protocol):
    """Adapter around a physics-based spread simulator.

    Expected inputs (by layer name, all on the scene grid): ``elevation``/``slope``/
    ``aspect``; a categorical fuel-model layer with a documented fuel-model system
    (e.g. Scott & Burgan 40); weather (wind speed/direction, RH, temperature) valid over
    the horizon -- for honest comparison these must be *forecasts* issued <= as_of, not
    reanalysis; fuel moisture; and an ignition/current-fire mask.

    Output: ``SpatialPrediction`` with family PHYSICS. A deterministic simulator gives
    BINARY arrival-within-horizon; an ensemble gives PROBABILITY (fraction of members).
    ``required_inputs`` lets the caller fail fast when a scene lacks a needed layer.
    """

    @property
    def name(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def family(self) -> ModelFamily: ...
    @property
    def required_inputs(self) -> tuple[str, ...]: ...

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction: ...


@runtime_checkable
class HybridModel(Protocol):
    """A learned model that additionally consumes a physics forecast for the same scene.

    This signature covers the *inference-time* hybrid (physics output as an extra input
    representation). Physics used as a training constraint/loss lives in the training
    loop and does not change this contract.
    """

    @property
    def name(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def family(self) -> ModelFamily: ...

    def predict(
        self, inputs: SceneInputs, horizon_h: float, physics: SpatialPrediction
    ) -> SpatialPrediction: ...


def check_required_inputs(inputs: SceneInputs, required: tuple[str, ...]) -> None:
    absent = [n for n in required if n not in inputs.layers]
    if absent:
        reasons = {n: inputs.missing.get(n, "not requested in config") for n in absent}
        raise KeyError(f"scene {inputs.spec.scene_id} lacks required inputs: {reasons}")

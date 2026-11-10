"""Run an external fire-spread simulator as a subprocess on a physics bundle.

The simulator lives in its own environment (many pin old NumPy/Python, e.g. pyretechnics
requires Python 3.11 + NumPy 1.26), so it is invoked as a command, not imported:

    command: ["/path/to/sim-env/bin/python", "run_sim.py", "{bundle}", "{output}"]

``{bundle}`` is replaced by the bundle directory and ``{output}`` by the path where the
simulator must write ``arrival_time_h.tif`` (hours after as_of; NaN = not reached) on the
bundle grid. Placeholders are substituted as whole arguments; no shell is involved.
The prediction is BINARY: arrival <= horizon. Ensembles can write a ``burn_probability.tif``
instead (``output: burn_probability``) and the prediction is then PROBABILITY.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from wildfire.core.io import read_geotiff
from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.modeling.physics.bundle import PhysicsInputMap, export_bundle

log = logging.getLogger(__name__)

PLACEHOLDERS = ("{bundle}", "{output}")
MAX_LOG_CHARS = 4000


class SimulatorError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExternalCommandPhysics:
    name: str
    version: str
    command: tuple[str, ...]
    output: Literal["arrival_time_h", "burn_probability"] = "arrival_time_h"
    timeout_s: float = 3600.0
    inputs_map: PhysicsInputMap = field(default_factory=PhysicsInputMap)
    workdir: Path | None = None
    """Keep bundles here for inspection; default is a temporary directory."""
    env: tuple[tuple[str, str], ...] = ()
    family: ModelFamily = ModelFamily.PHYSICS

    def __post_init__(self) -> None:
        if not self.command:
            raise ValueError("command must not be empty")
        joined = " ".join(self.command)
        for ph in PLACEHOLDERS:
            if ph not in self.command:
                raise ValueError(f"command must contain {ph} as a separate argument: {joined}")
        if self.output not in ("arrival_time_h", "burn_probability"):
            raise ValueError(f"unknown output '{self.output}'")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

    @property
    def required_inputs(self) -> tuple[str, ...]:
        m = self.inputs_map
        names = [
            m.elevation.layer,
            m.slope.layer,
            m.aspect.layer,
            m.fuel_model.layer,
            m.ignition.layer,
        ]
        names += [r.layer for r in (*m.canopy, *m.moisture)]
        if m.weather_layer:
            names.append(m.weather_layer)
        return tuple(dict.fromkeys(names))

    def _run(self, bundle_dir: Path, out_path: Path) -> None:
        argv = [
            str(bundle_dir) if a == "{bundle}" else str(out_path) if a == "{output}" else a
            for a in self.command
        ]
        env = {"PATH": os.environ.get("PATH", ""), **dict(self.env)}
        log.info("physics %s: running %s", self.name, argv[0])
        try:
            # argv list comes from researcher config; no shell is involved
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=self.timeout_s, env=env, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise SimulatorError(f"{self.name}: timed out after {self.timeout_s}s") from exc
        except FileNotFoundError as exc:
            raise SimulatorError(f"{self.name}: executable not found: {argv[0]}") from exc
        (bundle_dir / "simulator_stdout.log").write_text(proc.stdout[-MAX_LOG_CHARS:])
        (bundle_dir / "simulator_stderr.log").write_text(proc.stderr[-MAX_LOG_CHARS:])
        if proc.returncode != 0:
            raise SimulatorError(
                f"{self.name}: exit code {proc.returncode}; stderr tail: {proc.stderr[-500:]!r}"
            )
        if not out_path.is_file():
            raise SimulatorError(f"{self.name}: simulator did not write {out_path.name}")

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        grid = inputs.spec.grid
        fname = f"{self.output}.tif"
        ign_ref = self.inputs_map.ignition
        ign = inputs.get(ign_ref.layer)
        if ign is not None:
            i = [b.name for b in ign.meta.bands].index(ign_ref.band)
            if not ign.data[i][ign.valid[i]].any():
                # Nothing burning in the scene at as_of: the simulator's answer is "no spread".
                # Returned explicitly (not an error) so every scene has a physics prediction.
                return self._wrap(
                    inputs, horizon_h, np.zeros(grid.shape, np.float32), no_ignition=True
                )
        if self.workdir is not None:
            # Per-simulator run dir (2026-11-09, review F-1): simulators sharing one workdir
            # used to overwrite each other's bundle and arrival_time_h.tif.
            run_dir = self.workdir / self.name / f"{inputs.spec.scene_id}__{horizon_h:g}h"
            values = self._predict_in(inputs, horizon_h, run_dir, fname)
        else:
            with tempfile.TemporaryDirectory(prefix="physics-") as tmp:
                values = self._predict_in(inputs, horizon_h, Path(tmp), fname)
        return self._wrap(inputs, horizon_h, values)

    def _wrap(
        self, inputs: SceneInputs, horizon_h: float, values: np.ndarray, no_ignition: bool = False
    ) -> SpatialPrediction:
        kind = (
            PredictionKind.BINARY if self.output == "arrival_time_h" else PredictionKind.PROBABILITY
        )
        return SpatialPrediction(
            meta=PredictionMeta(
                scene_id=inputs.spec.scene_id,
                fire_id=inputs.spec.fire_id,
                as_of=inputs.spec.as_of,
                horizon_h=horizon_h,
                kind=kind,
                model_name=self.name,
                model_version=self.version,
                model_family=self.family,
                grid=inputs.spec.grid,
                inputs_used=self.required_inputs,
                params={
                    "command0": Path(self.command[0]).name,
                    "output": self.output,
                    "no_ignition": no_ignition,
                },
            ),
            values=values,
        )

    def _predict_in(
        self, inputs: SceneInputs, horizon_h: float, run_dir: Path, fname: str
    ) -> np.ndarray:
        bundle = export_bundle(inputs, horizon_h, run_dir / "bundle", self.inputs_map)
        out_path = run_dir / fname
        self._run(bundle.path, out_path)
        raw = read_geotiff(out_path, inputs.spec.grid)[0].astype(np.float64)
        if self.output == "arrival_time_h":
            pred = np.where(np.isfinite(raw), (raw <= horizon_h).astype(np.float32), 0.0)
            if np.any(raw[np.isfinite(raw)] < 0):
                raise SimulatorError(f"{self.name}: negative arrival times in output")
            return pred.astype(np.float32)
        finite = raw[np.isfinite(raw)]
        if finite.size and (finite.min() < 0 or finite.max() > 1):
            raise SimulatorError(f"{self.name}: burn_probability outside [0, 1]")
        return raw.astype(np.float32)

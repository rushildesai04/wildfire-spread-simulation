"""Inference wrapper: a trained run directory as a ``WildfireModel``."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.modeling.learned.features import FeatureSpec, PrithviPCA, extra_channels
from wildfire.modeling.learned.layout import ModalityLayout
from wildfire.modeling.learned.networks import build_network, required_multiple
from wildfire.modeling.learned.train import predict_full
from wildfire.modeling.tensors import NormalizationStats, TensorSpec, stack_inputs

log = logging.getLogger(__name__)


@dataclass
class LearnedSceneModel:
    run_dir: Path
    name: str = "learned"
    family: ModelFamily = ModelFamily.LEARNED
    drop: tuple[str, ...] = ()
    """Fusion only: modalities hidden at inference (ablation without retraining)."""
    calibrated: bool = False
    """Opt-in: threshold predictions at the run's validation-tuned ``threshold.json``
    (``learned/calibrate.py``) via ``params["decision_threshold"]``; default: 0.5."""
    feature_root: Path | None = None
    """Data root holding extra features (Prithvi/JEPA tokens); default: the run's own
    ``feature_root`` (where it was trained). Set it when the run directory was copied."""
    decision_threshold: float | None = field(default=None, init=False)
    _net: torch.nn.Module | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        self.run = json.loads((self.run_dir / "run.json").read_text())
        self.spec = TensorSpec.model_validate(self.run["tensor_spec"])
        self.norm = NormalizationStats.load(self.run_dir / "norm.json")
        pca_path = self.run_dir / "pca.npz"
        self.pca = PrithviPCA.load(pca_path) if pca_path.exists() else None
        cfg = self.run["config"]
        self.architecture: str = cfg["architecture"]
        self.horizon_h: float = float(cfg["horizon_h"])
        self.multiple = required_multiple(self.architecture, cfg["unet_depth"])
        weights = (self.run_dir / "model.pt").read_bytes()
        self.version = hashlib.sha256(weights).hexdigest()[:12]
        self.weights_version = self.version
        """Hash of model.pt alone (``version`` gains -drop/-cal suffixes)."""
        layout_d = self.run.get("modality_layout")
        net = build_network(
            self.architecture,
            self.run["in_channels"],
            cfg["unet_base"],
            cfg["unet_depth"],
            ModalityLayout.from_dict(layout_d) if layout_d else None,
            fusion_op=cfg.get("fusion_op", "softmax"),  # absent in runs before 2026-11-19
        )
        net.load_state_dict(
            torch.load(self.run_dir / "model.pt", map_location="cpu", weights_only=True)
        )
        self._net = net
        if self.drop:
            if self.architecture != "fusion":
                raise ValueError("drop (modality ablation) needs a fusion model")
            layout = list(self.run["modality_layout"]["names"])
            if self.run["modality_layout"].get("weather"):
                layout.append("weather")  # FiLM conditioning can be hidden too (review F3)
            unknown = set(self.drop) - set(layout)
            if unknown:
                raise ValueError(f"cannot drop {sorted(unknown)}; modalities are {layout}")
            self.version = f"{self.version}-drop-{'-'.join(sorted(self.drop))}"
        if self.calibrated:
            from wildfire.modeling.learned.calibrate import load_threshold

            self.decision_threshold = load_threshold(self.run_dir, self.version)
            self.version = f"{self.version}-cal"
        if self.name == "learned":
            self.name = f"learned_{self.architecture}"

    def from_stored(self, pred: SpatialPrediction) -> SpatialPrediction:
        """This model's prediction from a stored prediction of the SAME weights (any name):
        identical values, this model's name/version/threshold. Saves re-running inference
        for the calibrated variant of an already predicted run."""
        stored = pred.meta.model_version.split("-", 1)[0]
        if stored != self.weights_version or pred.meta.params.get("drop"):
            raise ValueError(
                f"stored prediction {pred.meta.model_name} ({pred.meta.model_version}) is not "
                f"from {self.run_dir} ({self.weights_version}) without dropped modalities"
            )
        if self.drop:
            raise ValueError("from_stored does not apply to modality ablations")
        params = {k: v for k, v in pred.meta.params.items() if k != "decision_threshold"}
        if self.decision_threshold is not None:
            params["decision_threshold"] = self.decision_threshold
        meta = pred.meta.model_copy(
            update={"model_name": self.name, "model_version": self.version, "params": params}
        )
        return SpatialPrediction(meta=meta, values=pred.values)

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        if horizon_h != self.horizon_h:
            raise ValueError(f"model trained for {self.horizon_h} h, asked for {horizon_h} h")
        if inputs.spec.scene_id in set(self.run["fit_scenes"]):
            # Allowed (e.g. diagnostics) but must never be mistaken for held-out evaluation.
            log.warning("predicting on a TRAINING scene %s", inputs.spec.scene_id)
        t = stack_inputs(inputs, self.spec, self.norm)
        if list(t.names) != self.run["channels"]:
            raise ValueError("scene channel layout differs from the trained model's")
        x = t.x
        specs = [
            FeatureSpec.model_validate(f) for f in self.run["config"].get("extra_features", [])
        ]
        if specs:
            ex, names = extra_channels(
                specs,
                inputs.spec.scene_id,
                Path(self.feature_root or self.run["feature_root"]),
                horizon_h,
                self.pca,
            )
            if names != self.run["extra_channels"]:
                raise ValueError("extra feature channels differ from the trained model's")
            x = np.concatenate([x, ex])
        assert self._net is not None
        prob = predict_full(self._net, x, self.multiple, torch.device("cpu"), drop=self.drop)
        return SpatialPrediction(
            meta=PredictionMeta(
                scene_id=inputs.spec.scene_id,
                fire_id=inputs.spec.fire_id,
                as_of=inputs.spec.as_of,
                horizon_h=horizon_h,
                kind=PredictionKind.PROBABILITY,
                model_name=self.name,
                model_version=self.version,
                model_family=self.family,
                grid=inputs.spec.grid,
                inputs_used=tuple(dict.fromkeys(c.layer for c in self.spec.channels)),
                params={
                    "run_dir": self.run_dir.name,
                    "architecture": self.architecture,
                    **({"drop": list(self.drop)} if self.drop else {}),
                    **(
                        {"decision_threshold": self.decision_threshold}
                        if self.decision_threshold is not None
                        else {}
                    ),
                },
            ),
            values=np.clip(prob, 0.0, 1.0).astype(np.float32),
        )

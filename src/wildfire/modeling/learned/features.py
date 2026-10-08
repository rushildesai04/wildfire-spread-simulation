"""Extra input channels for learned models, beyond the scene's own layers.

Two kinds, both derived from information available at as_of:

* ``prithvi_pca``: frozen Prithvi-EO tokens of the scene's optical layer (cached per scene
  under ``<data>/features/prithvi_v1/``), projected onto principal components fitted on the
  FIT scenes only, whitened, and bilinearly upsampled to the scene grid; plus one validity
  channel (token had >= 50 % valid optical pixels).
* ``prediction``: a stored ``SpatialPrediction`` for the same scene and horizon (e.g. a
  physics simulator's arrival-within-horizon map). This is the inference-time hybrid: the
  learned model sees the physics forecast as an input channel. Physics predictions are
  computed from scene inputs only, so they are admissible inputs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from wildfire.core.io import load_prediction
from wildfire.core.scene import SceneInputs

log = logging.getLogger(__name__)

PRITHVI_DIR = "prithvi_v1"


class FeatureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["prithvi_pca", "prediction"]
    n_components: int = Field(default=16, ge=1, le=256)
    optical_layer: str = "optical"
    model_name: str | None = None
    """For kind=prediction: the stored prediction's model_name (e.g. 'pyretechnics')."""


def tokens_path(root: Path, scene_id: str) -> Path:
    return root / "features" / PRITHVI_DIR / f"{scene_id}.npz"


def compute_tokens(
    inputs: SceneInputs, root: Path, encoder: torch.nn.Module, optical_layer: str = "optical"
) -> Path:
    """Compute (or reuse) frozen Prithvi tokens for a scene. Missing optical -> all-invalid."""
    from wildfire.modeling.learned.prithvi import OPTICAL_BANDS, scene_tokens

    path = tokens_path(root, inputs.spec.scene_id)
    if path.exists():
        return path
    h, w = inputs.spec.grid.shape
    layer = inputs.get(optical_layer)
    if layer is None:
        refl = np.zeros((6, h, w), np.float32)
        valid = np.zeros((h, w), bool)
    else:
        idx = [[b.name for b in layer.meta.bands].index(b) for b in OPTICAL_BANDS]
        refl = layer.data[idx]
        valid = layer.valid[idx].all(axis=0)
    tok, tok_valid = scene_tokens(encoder, refl, valid)  # type: ignore[arg-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, tokens=tok, valid=tok_valid, shape=np.array([h, w]))
    return path


@dataclass
class PrithviPCA:
    mean: np.ndarray  # (768,)
    components: np.ndarray  # (K, 768)
    scale: np.ndarray  # (K,) sqrt eigenvalues
    fitted_on: tuple[str, ...]

    @classmethod
    def fit(
        cls, token_files: dict[str, Path], k: int, max_tokens: int = 200_000, seed: int = 0
    ) -> PrithviPCA:
        rows = []
        for f in token_files.values():
            z = np.load(f)
            tok, ok = z["tokens"].astype(np.float32), z["valid"]
            rows.append(tok[:, ok].T)
        x = np.concatenate(rows) if rows else np.zeros((0, 768), np.float32)
        if len(x) < k + 1:
            raise ValueError(f"only {len(x)} valid Prithvi tokens to fit {k} components")
        if len(x) > max_tokens:
            x = x[np.random.default_rng(seed).choice(len(x), max_tokens, replace=False)]
        mean = x.mean(0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        scale = s[:k] / np.sqrt(len(x) - 1)
        return cls(mean, vt[:k], np.maximum(scale, 1e-6), tuple(sorted(token_files)))

    def transform(self, token_file: Path) -> tuple[np.ndarray, np.ndarray]:
        """(K+1, H, W): whitened PCs bilinearly upsampled + token-valid channel (nearest)."""
        z = np.load(token_file)
        tok, ok, (h, w) = z["tokens"].astype(np.float32), z["valid"], z["shape"]
        k, th, tw = len(self.components), tok.shape[1], tok.shape[2]
        pcs = (self.components @ (tok.reshape(768, -1) - self.mean[:, None])) / self.scale[:, None]
        pcs = pcs.reshape(k, th, tw)
        pcs[:, ~ok] = 0.0
        t = torch.from_numpy(pcs)[None]
        up = torch.nn.functional.interpolate(
            t, size=(th * 16, tw * 16), mode="bilinear", align_corners=False
        )
        up_np = up[0, :, : int(h), : int(w)].numpy()
        okm = np.repeat(np.repeat(ok, 16, axis=0), 16, axis=1)[: int(h), : int(w)]
        return np.concatenate([up_np, okm[None].astype(np.float32)]).astype(np.float32), okm

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, components=self.components, scale=self.scale)
        path.with_suffix(".json").write_text(json.dumps({"fitted_on": list(self.fitted_on)}))

    @classmethod
    def load(cls, path: Path) -> PrithviPCA:
        z = np.load(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        return cls(z["mean"], z["components"], z["scale"], tuple(meta["fitted_on"]))


def prediction_channel(root: Path, scene_id: str, model_name: str, horizon_h: float) -> np.ndarray:
    path = root / "predictions" / scene_id / f"{model_name}__{horizon_h:g}h.json"
    if not path.exists():
        raise FileNotFoundError(
            f"feature prediction missing: {path} (run predict for {model_name} first)"
        )
    pred = load_prediction(path)
    if pred.meta.scene_id != scene_id or pred.meta.horizon_h != horizon_h:
        raise ValueError(f"{path}: prediction does not match scene/horizon")
    return np.nan_to_num(pred.values, nan=0.0)[None].astype(np.float32)


def extra_channels(
    specs: list[FeatureSpec], scene_id: str, root: Path, horizon_h: float, pca: PrithviPCA | None
) -> tuple[np.ndarray, list[str]]:
    arrays: list[np.ndarray] = []
    names: list[str] = []
    for s in specs:
        if s.kind == "prithvi_pca":
            if pca is None:
                raise ValueError("prithvi_pca feature requested but no PCA fitted")
            arr, _ = pca.transform(tokens_path(root, scene_id))
            arrays.append(arr)
            names += [f"prithvi.pc{i}" for i in range(len(pca.components))] + ["prithvi.__valid__"]
        else:
            assert s.model_name is not None
            arrays.append(prediction_channel(root, scene_id, s.model_name, horizon_h))
            names.append(f"prediction.{s.model_name}")
    if not arrays:
        return np.zeros((0, 0, 0), np.float32), []
    return np.concatenate(arrays), names

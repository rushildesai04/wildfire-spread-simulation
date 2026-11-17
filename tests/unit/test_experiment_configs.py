"""The experiment fire configs and their per-era ingest templates (offline checks)."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.conftest import REPO
from wildfire.data.dataset_builder import _ingest_config, load_dataset_config
from wildfire.data.providers.goes_fdc import GoesFdcParams
from wildfire.data.providers.landfire import LandfireParams
from wildfire.data.providers.landfire_lfps import _VERIFIED_RELEASES

CFG = REPO / "configs"
FIRE_CONFIGS = sorted(
    p for p in CFG.glob("experiment_*_20*.yaml") if not p.name.startswith("experiment_template")
)
# LANDFIRE versions whose fuels (FBFM40, CC, CH, CBH, CBD) LFPS serves (checked 2026-11-17;
# LF2020 has no fuels there).
LFPS_FUEL_VERSIONS = {"LF2016", "LF2022", "LF2023", "LF2024", "LF2025"}


def _fire_year(fire: dict[str, Any]) -> int:
    m = re.match(r"^(\d{4})-", fire["fire_id"])
    assert m, fire["fire_id"]
    return int(m.group(1))


def _layer(template: dict[str, Any], provider: str) -> dict[str, Any]:
    (layer,) = [ly for ly in template["layers"] if ly["provider"] == provider]
    return dict(layer.get("params") or {})


def test_fire_configs_exist() -> None:
    names = {p.name for p in FIRE_CONFIGS}
    for year in (2022, 2023, 2024):
        assert f"experiment_all_{year}.yaml" in names
    for year in (2020, 2021):
        assert {f"experiment_ca_{year}.yaml", f"experiment_west_{year}.yaml"} <= names
        assert f"experiment_small_{year}.yaml" in names


@pytest.mark.parametrize("path", FIRE_CONFIGS, ids=lambda p: p.name)
def test_fire_config_validates_and_matches_era(path: Path) -> None:
    cfg, template, tdir = load_dataset_config(path)
    years = {_fire_year(f.model_dump()) for f in cfg.fires}
    assert len(years) == 1, f"{path.name}: one fire year per config (one template per era)"
    year = years.pop()
    for fire in cfg.fires:
        assert fire.as_of is not None and fire.as_of.step_hours == 24.0  # daily scenes
        assert fire.as_of.start.year == year
    # The first scene of the first fire resolves to a valid ingest config.
    fire = cfg.fires[0]
    _ingest_config(template, tdir, fire, fire.times()[0])

    goes = GoesFdcParams.model_validate(_layer(template, "goes_fdc"))
    # GOES-17 was GOES-West until 2023-01-04, GOES-18 since.
    assert goes.satellite == ("goes17" if year <= 2022 else "goes18")

    lf = LandfireParams.model_validate(_layer(template, "landfire_lfps"))
    lf_year = int(lf.version[2:])
    assert lf.version in LFPS_FUEL_VERSIONS
    assert lf_year < year, "LANDFIRE condition year must precede the fire year"
    # Newest LFPS fuel vintage before the fire year.
    assert lf_year == max(int(v[2:]) for v in LFPS_FUEL_VERSIONS if int(v[2:]) < year)
    if lf.version not in _VERIFIED_RELEASES:
        assert lf.release_date is not None, "unverified LANDFIRE version needs release_date"
    assert template["temporal_policy"]["versioned_static_rule"] == "condition_date"


def test_fire_ids_unique_across_configs() -> None:
    ids = [f["fire_id"] for p in FIRE_CONFIGS for f in yaml.safe_load(p.read_text())["fires"]]
    assert len(ids) == len(set(ids))


def _make_parts() -> Any:
    spec = importlib.util.spec_from_file_location(
        "make_parts", REPO / "scripts" / "hpc" / "make_parts.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_parts"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_make_parts_keeps_order_and_per_part_template(tmp_path: Path) -> None:
    mp = _make_parts()
    configs = mp.default_configs(CFG)
    parts = mp.build_parts(configs)
    # The original 70 fires (California first, then the other western states) come first.
    first = [f["fire_id"] for p in configs[:4] for f in yaml.safe_load(p.read_text())["fires"]]
    assert [p.name for p in configs[:4]] == [
        "experiment_ca_2020.yaml",
        "experiment_ca_2021.yaml",
        "experiment_west_2020.yaml",
        "experiment_west_2021.yaml",
    ]
    assert [p["fires"][0]["fire_id"] for p in parts[: len(first)]] == first
    by_year = {_fire_year(p["fires"][0]): Path(p["template"]).name for p in parts}
    assert by_year[2022] == "experiment_template.yaml"
    assert by_year[2023] == "experiment_template_2023.yaml"
    assert by_year[2024] == "experiment_template_2024.yaml"

    # An existing part index that belongs to another fire aborts (renumbering).
    idx = tmp_path / "ca_part00"
    idx.mkdir()
    (idx / "index.jsonl").write_text('{"fire_id": "someone-else"}\n')
    with pytest.raises(SystemExit, match="part numbers"):
        mp.check_stable(parts, tmp_path)
    (idx / "index.jsonl").write_text(f'{{"fire_id": "{first[0]}"}}\n')
    mp.check_stable(parts, tmp_path)

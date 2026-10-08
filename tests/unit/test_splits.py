"""Splits must never put the same fire on both sides."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from wildfire.evaluation.splits import (
    SampleInfo,
    Split,
    SplitLeakageError,
    SplitStrategy,
    apply_buffer,
    bbox_distance_km,
    check_no_leakage,
    make_split,
)


def _samples() -> list[SampleInfo]:
    out = []
    for fire, year, region in [
        ("caldor", 2021, "sierra"),
        ("dixie", 2021, "sierra"),
        ("creek", 2020, "sierra"),
        ("bootleg", 2021, "oregon"),
        ("camp", 2018, "sierra"),
        ("eaton", 2025, "socal"),
    ]:
        for k in range(5):  # several scenes (time steps) per fire
            out.append(SampleInfo(f"{fire}_{k}", fire, year, region, "conifer"))
    # a fire burning across New Year: scenes in two calendar years
    out += [
        SampleInfo("ny_0", "newyear", 2020, "socal"),
        SampleInfo("ny_1", "newyear", 2021, "socal"),
    ]
    return out


@pytest.mark.parametrize("seed", range(10))
def test_fire_split_never_shares_fires(seed: int) -> None:
    s = make_split(_samples(), SplitStrategy.HELD_OUT_FIRE, test_fraction=0.3, seed=seed)
    assert {x.fire_id for x in s.train}.isdisjoint({x.fire_id for x in s.test})
    assert len(s.train) + len(s.test) == len(_samples())
    assert s.test and s.train


def test_fire_split_is_deterministic() -> None:
    a = make_split(_samples(), SplitStrategy.HELD_OUT_FIRE, test_fraction=0.3, seed=7)
    b = make_split(_samples(), SplitStrategy.HELD_OUT_FIRE, test_fraction=0.3, seed=7)
    assert a == b


def test_year_split_keeps_year_crossing_fire_together() -> None:
    s = make_split(_samples(), SplitStrategy.HELD_OUT_YEAR, test_groups={"2021"})
    test_fires = {x.fire_id for x in s.test}
    assert "newyear" not in test_fires  # assigned to its earliest year, 2020 -> train
    assert {x.scene_id for x in s.train if x.fire_id == "newyear"} == {"ny_0", "ny_1"}
    assert test_fires == {"caldor", "dixie", "bootleg"}


def test_region_split() -> None:
    s = make_split(_samples(), SplitStrategy.HELD_OUT_REGION, test_groups=["oregon"])
    assert {x.fire_id for x in s.test} == {"bootleg"}


def test_missing_metadata_is_an_error() -> None:
    with pytest.raises(ValueError, match="ecosystem missing"):
        make_split(_samples(), SplitStrategy.HELD_OUT_ECOSYSTEM, test_groups=["conifer"])


def test_unknown_group_and_ambiguous_args() -> None:
    with pytest.raises(ValueError, match="unknown"):
        make_split(_samples(), SplitStrategy.HELD_OUT_YEAR, test_groups={"1999"})
    with pytest.raises(ValueError, match="exactly one"):
        make_split(_samples(), SplitStrategy.HELD_OUT_FIRE)


def test_leakage_checker_catches_hand_built_bad_split() -> None:
    a, b = SampleInfo("x0", "fireA", 2021), SampleInfo("x1", "fireA", 2021)
    with pytest.raises(SplitLeakageError, match="fireA"):
        check_no_leakage(Split(SplitStrategy.HELD_OUT_YEAR, (), (a,), (b,), None))


# ---------------------------------------------------------------- spatial buffer
def test_bbox_distance() -> None:
    a = (-120.2, 38.7, -120.1, 38.8)
    assert bbox_distance_km(a, a) == 0.0
    b = (-120.0, 38.7, -119.9, 38.8)  # 0.1 deg east at ~38.75N ~= 8.7 km
    assert bbox_distance_km(a, b) == pytest.approx(8.68, abs=0.1)


def test_buffer_removes_only_nearby_train_samples() -> None:
    t0 = datetime(2021, 8, 20, tzinfo=UTC)
    near = SampleInfo("near_0", "near", 2021, lonlat_bounds=(-120.0, 38.7, -119.9, 38.8), as_of=t0)
    far = SampleInfo("far_0", "far", 2021, lonlat_bounds=(-116.0, 34.0, -115.9, 34.1), as_of=t0)
    near_old = SampleInfo(
        "nearold_0",
        "nearold",
        2015,
        lonlat_bounds=(-120.0, 38.7, -119.9, 38.8),
        as_of=t0 - timedelta(days=2000),
    )
    test = SampleInfo(
        "t_0", "test_fire", 2021, lonlat_bounds=(-120.2, 38.7, -120.1, 38.8), as_of=t0
    )
    split = make_split(
        [near, far, near_old, test], SplitStrategy.HELD_OUT_FIRE, test_groups={"test_fire"}
    )

    spatial = apply_buffer(split, distance_km=20)
    assert {s.scene_id for s in spatial.train} == {"far_0"}
    assert spatial.buffer and set(spatial.buffer["removed_from_train"]) == {"near_0", "nearold_0"}
    assert spatial.test == split.test  # test set untouched

    spatiotemporal = apply_buffer(split, distance_km=20, window_days=60)
    assert {s.scene_id for s in spatiotemporal.train} == {"far_0", "nearold_0"}
    assert spatiotemporal.to_json()["buffer"]["window_days"] == 60


def test_buffer_requires_locations() -> None:
    split = make_split(_samples(), SplitStrategy.HELD_OUT_FIRE, test_groups={"caldor"})
    with pytest.raises(ValueError, match="lonlat_bounds"):
        apply_buffer(split, 10)

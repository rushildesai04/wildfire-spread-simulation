"""As-of validation: the primary guard against future-information leakage."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from tests.conftest import AS_OF, make_layer
from wildfire.core.layers import LayerRole, ValueKind
from wildfire.core.scene import SceneSpec, WildfireScene
from wildfire.core.temporal import (
    AvailabilityBasis,
    TemporalInfo,
    TemporalKind,
    TemporalLeakageError,
    TemporalPolicy,
    check_input_layer,
    check_target_layer,
    parse_utc,
)

STRICT = TemporalPolicy()
H = timedelta(hours=1)


def obs(start: datetime, end: datetime, latency: timedelta = timedelta(0)) -> TemporalInfo:
    return TemporalInfo.observed(start, end, latency)


def test_naive_datetimes_rejected() -> None:
    with pytest.raises(ValidationError, match="naive"):
        TemporalInfo(
            kind=TemporalKind.OBSERVATION,
            valid_start=datetime(2021, 8, 26),  # noqa: DTZ001 - deliberately naive
            valid_end=datetime(2021, 8, 26),  # noqa: DTZ001
            available_at=datetime(2021, 8, 26),  # noqa: DTZ001
            availability_basis=AvailabilityBasis.REPORTED,
        )
    with pytest.raises(ValueError, match="naive"):
        parse_utc("2021-08-26T00:00:00")


def test_non_utc_offsets_normalised_to_utc() -> None:
    t = parse_utc("2021-08-26T17:00:00-07:00")
    assert t.utcoffset() == timedelta(0) and t.hour == 0 and t.day == 27


def test_observation_before_as_of_admitted() -> None:
    assert check_input_layer("x", obs(AS_OF - 5 * H, AS_OF - 4 * H, 3 * H), AS_OF, STRICT) == []


def test_observation_ending_after_as_of_rejected() -> None:
    with pytest.raises(TemporalLeakageError, match="valid_end"):
        check_input_layer("x", obs(AS_OF - H, AS_OF + H), AS_OF, STRICT)


def test_observation_published_after_as_of_rejected() -> None:
    """Acquired before as_of but not yet available (latency) -> leakage."""
    with pytest.raises(TemporalLeakageError, match="available_at"):
        check_input_layer("x", obs(AS_OF - 2 * H, AS_OF - 2 * H, 3 * H), AS_OF, STRICT)


def test_forecast_rules() -> None:
    ok = TemporalInfo(
        kind=TemporalKind.FORECAST,
        issued_at=AS_OF - 6 * H,
        available_at=AS_OF - 4 * H,
        valid_start=AS_OF,
        valid_end=AS_OF + 24 * H,  # forecasts may be valid in the future
        availability_basis=AvailabilityBasis.ASSUMED_LATENCY,
    )
    assert check_input_layer("wx", ok, AS_OF, STRICT) == []
    late = ok.model_copy(update={"issued_at": AS_OF + H, "available_at": AS_OF + 2 * H})
    with pytest.raises(TemporalLeakageError, match="issued_at"):
        check_input_layer("wx", late, AS_OF, STRICT)


def test_versioned_static_product_released_after_as_of_rejected() -> None:
    """E.g. a LANDFIRE release that already encodes this fire's burn scar."""
    t = TemporalInfo(
        kind=TemporalKind.STATIC_VERSIONED,
        available_at=AS_OF + timedelta(days=200),
        availability_basis=AvailabilityBasis.DECLARED,
    )
    with pytest.raises(TemporalLeakageError):
        check_input_layer("fuels", t, AS_OF, STRICT)


def test_exemption_is_explicit_and_flagged() -> None:
    t = obs(AS_OF - H, AS_OF + H)
    flags = check_input_layer("x", t, AS_OF, TemporalPolicy(exempt_layers=frozenset({"x"})))
    assert flags[0] == "temporal_exemption_applied"
    with pytest.raises(TemporalLeakageError):
        check_input_layer("y", t, AS_OF, TemporalPolicy(exempt_layers=frozenset({"x"})))


def test_static_invariant_can_be_disallowed() -> None:
    t = TemporalInfo(
        kind=TemporalKind.STATIC_INVARIANT, availability_basis=AvailabilityBasis.NOT_APPLICABLE
    )
    assert check_input_layer("dem", t, AS_OF, STRICT) == ["static_invariant_assumed"]
    with pytest.raises(TemporalLeakageError):
        check_input_layer("dem", t, AS_OF, TemporalPolicy(allow_static_invariant=False))


def test_target_must_be_strictly_future() -> None:
    check_target_layer("t", obs(AS_OF, AS_OF + 24 * H), AS_OF)
    with pytest.raises(TemporalLeakageError, match="before as_of"):
        check_target_layer("t", obs(AS_OF - H, AS_OF + 24 * H), AS_OF)


def test_inconsistent_temporal_info_rejected() -> None:
    with pytest.raises(ValidationError):
        TemporalInfo(
            kind=TemporalKind.OBSERVATION,
            valid_start=AS_OF,
            valid_end=AS_OF,
            available_at=AS_OF - H,  # available before acquisition ended: impossible
            availability_basis=AvailabilityBasis.REPORTED,
        )


def test_scene_construction_rejects_leaky_input(spec: SceneSpec) -> None:
    leaky = make_layer("optical", spec.grid, temporal=obs(AS_OF + H, AS_OF + H))
    with pytest.raises(TemporalLeakageError):
        WildfireScene(spec=spec, layers={"optical": leaky})


def test_future_layer_labelled_input_rejected_even_if_named_like_target(spec: SceneSpec) -> None:
    sneaky = make_layer(
        "fire_mask_future_24h",
        spec.grid,
        ValueKind.MASK,
        LayerRole.INPUT,
        obs(AS_OF, AS_OF + 24 * H),
    )
    with pytest.raises(TemporalLeakageError):
        WildfireScene(spec=spec, layers={sneaky.meta.name: sneaky})


def test_inputs_view_excludes_targets(spec: SceneSpec) -> None:
    fire = make_layer(
        "active_fire", spec.grid, ValueKind.MASK, temporal=obs(AS_OF - 5 * H, AS_OF - 3 * H, 3 * H)
    )
    target = make_layer(
        "fire_mask_future_24h",
        spec.grid,
        ValueKind.MASK,
        LayerRole.TARGET,
        obs(AS_OF, AS_OF + 24 * H),
    )
    scene = WildfireScene(spec=spec, layers={"active_fire": fire, "fire_mask_future_24h": target})
    inputs = scene.inputs()
    assert set(inputs.layers) == {"active_fire"}
    assert not hasattr(inputs, "targets")
    assert scene.target_for_horizon(24).meta.name == "fire_mask_future_24h"
    with pytest.raises(ValueError, match="expected as_of"):
        bad = make_layer(
            "fire_mask_future_12h",
            spec.grid,
            ValueKind.MASK,
            LayerRole.TARGET,
            obs(AS_OF, AS_OF + 24 * H),
        )
        WildfireScene(spec=spec, layers={bad.meta.name: bad}).target_for_horizon(12)


def _versioned(condition_end: datetime, released: datetime) -> TemporalInfo:
    return TemporalInfo(
        kind=TemporalKind.STATIC_VERSIONED,
        valid_start=condition_end - timedelta(days=365),
        valid_end=condition_end,
        available_at=released,
        availability_basis=AvailabilityBasis.REPORTED,
    )


def test_versioned_static_condition_date_rule() -> None:
    """LANDFIRE-style: conditions as of end-2020, released mid-2022, fire in 2021."""
    lf = _versioned(
        datetime(2020, 12, 31, tzinfo=AS_OF.tzinfo), datetime(2022, 6, 1, tzinfo=AS_OF.tzinfo)
    )
    with pytest.raises(TemporalLeakageError):  # default: release_date rule
        check_input_layer("fuels", lf, AS_OF, STRICT)
    cond = TemporalPolicy(versioned_static_rule="condition_date")
    assert check_input_layer("fuels", lf, AS_OF, cond) == ["released_after_as_of"]
    post_fire = _versioned(AS_OF + timedelta(days=100), AS_OF + timedelta(days=400))
    with pytest.raises(TemporalLeakageError, match="may encode this fire"):
        check_input_layer("fuels", post_fire, AS_OF, cond)

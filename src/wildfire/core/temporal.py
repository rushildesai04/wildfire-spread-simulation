"""Temporal semantics and leakage validation.

Every layer carries a ``TemporalInfo``. A scene is defined at ``as_of`` (UTC): the moment
a forecaster would be making the prediction. An INPUT layer is admissible only if it could
have been known at ``as_of``; a TARGET layer must describe the world strictly after it.

Three different times matter and are kept separate:

* ``valid_start``/``valid_end``: the period the data describes (acquisition / valid time).
* ``issued_at``: forecast initialisation time (forecasts only).
* ``available_at``: when the data could have been obtained by a forecaster. This is often
  not reported by providers, so ``availability_basis`` records how it was derived. Note
  that STAC ``created`` timestamps are *not* usable for this: archives are reprocessed
  (e.g. Sentinel-2 Collection-1 items for 2021 have ``created`` in 2024).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, model_validator


class TemporalLeakageError(ValueError):
    """Raised when a layer would leak information from after the scene's as_of time."""


def _require_utc(v: datetime) -> datetime:
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError(f"naive datetime {v!r} is ambiguous; all timestamps must be tz-aware")
    return v.astimezone(UTC)


UTCDatetime = Annotated[datetime, AfterValidator(_require_utc)]


def ensure_utc(v: datetime) -> datetime:
    """Public helper for code paths outside pydantic models."""
    return _require_utc(v)


def parse_utc(s: str) -> datetime:
    """Parse an ISO-8601 timestamp that must include an offset (``Z`` accepted)."""
    return _require_utc(datetime.fromisoformat(s.replace("Z", "+00:00")))


class TemporalKind(StrEnum):
    STATIC_INVARIANT = "static_invariant"
    """Treated as time-invariant at scene scale (e.g. terrain). Acquisition date is
    recorded in provenance but does not participate in the as-of check."""

    STATIC_VERSIONED = "static_versioned"
    """A versioned map product (e.g. a LANDFIRE fuels release). ``available_at`` is the
    release date and must precede as_of: post-fire releases encode the fire's own scar."""

    OBSERVATION = "observation"
    """Measured over [valid_start, valid_end]."""

    FORECAST = "forecast"
    """Issued at ``issued_at`` for [valid_start, valid_end]; valid times may follow as_of."""


class AvailabilityBasis(StrEnum):
    REPORTED = "reported"
    ASSUMED_LATENCY = "assumed_latency"
    DECLARED = "declared"
    NOT_APPLICABLE = "not_applicable"


class TemporalInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: TemporalKind
    valid_start: UTCDatetime | None = None
    valid_end: UTCDatetime | None = None
    available_at: UTCDatetime | None = None
    availability_basis: AvailabilityBasis
    issued_at: UTCDatetime | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TemporalInfo:
        if (self.valid_start is None) != (self.valid_end is None):
            raise ValueError("valid_start and valid_end must be set together")
        if self.valid_start and self.valid_end and self.valid_start > self.valid_end:
            raise ValueError("valid_start must be <= valid_end")
        k = self.kind
        if k is TemporalKind.STATIC_INVARIANT:
            if self.availability_basis is not AvailabilityBasis.NOT_APPLICABLE:
                raise ValueError("static_invariant layers use availability_basis=not_applicable")
            return self
        if self.available_at is None:
            raise ValueError(f"{k} layers require available_at")
        if self.availability_basis is AvailabilityBasis.NOT_APPLICABLE:
            raise ValueError(f"{k} layers need a real availability_basis")
        if k is TemporalKind.OBSERVATION:
            if self.valid_end is None:
                raise ValueError("observation layers require valid_start/valid_end")
            if self.available_at < self.valid_end:
                raise ValueError("available_at precedes the end of the observation window")
        if k is TemporalKind.FORECAST:
            if self.issued_at is None or self.valid_end is None:
                raise ValueError("forecast layers require issued_at and valid window")
            if self.available_at < self.issued_at:
                raise ValueError("forecast available_at precedes issued_at")
        return self

    @classmethod
    def observed(
        cls,
        start: datetime,
        end: datetime,
        latency: timedelta,
        note: str | None = None,
    ) -> TemporalInfo:
        """Observation whose availability is end-of-window plus an assumed latency."""
        if latency < timedelta(0):
            raise ValueError("latency must be non-negative")
        return cls(
            kind=TemporalKind.OBSERVATION,
            valid_start=start,
            valid_end=end,
            available_at=ensure_utc(end) + latency,
            availability_basis=AvailabilityBasis.ASSUMED_LATENCY,
            note=note,
        )


class TemporalPolicy(BaseModel):
    """Experiment-level relaxations of the as-of rule. Defaults are strict.

    ``exempt_layers`` lists input layers whose as-of violation is *deliberately* accepted
    (e.g. an oracle ablation). Exemptions are never silent: the layer is flagged
    ``temporal_exemption_applied`` in the scene manifest and every downstream record.

    ``versioned_static_rule`` decides what "admissible" means for versioned map products
    (e.g. LANDFIRE), which describe landscape conditions as of a vintage but are released
    months to years later:

    * ``release_date`` (default, operational realism): the product must have been
      *released* by as_of. For recent fires this forces older versions.
    * ``condition_date`` (common in retrospective studies): the product's condition period
      (``valid_end``) must precede as_of, so it cannot encode this fire's disturbance, but it
      may have been released later. Such layers are flagged ``released_after_as_of``.
    """

    model_config = ConfigDict(frozen=True)

    allow_static_invariant: bool = True
    exempt_layers: frozenset[str] = frozenset()
    versioned_static_rule: Literal["release_date", "condition_date"] = "release_date"


def check_input_layer(
    name: str, t: TemporalInfo, as_of: datetime, policy: TemporalPolicy
) -> list[str]:
    """Validate an input layer against as_of. Returns quality flags; raises on leakage."""
    as_of = ensure_utc(as_of)
    problems: list[str] = []
    flags: list[str] = []
    if t.kind is TemporalKind.STATIC_INVARIANT:
        if not policy.allow_static_invariant:
            problems.append("static_invariant layers are disallowed by policy")
        else:
            return ["static_invariant_assumed"]
    elif t.kind is TemporalKind.FORECAST:
        assert t.issued_at is not None and t.available_at is not None
        if t.issued_at > as_of:
            problems.append(f"forecast issued_at {t.issued_at.isoformat()} > as_of")
        if t.available_at > as_of:
            problems.append(f"forecast available_at {t.available_at.isoformat()} > as_of")
    elif (
        t.kind is TemporalKind.STATIC_VERSIONED and policy.versioned_static_rule == "condition_date"
    ):
        assert t.available_at is not None
        if t.valid_end is None:
            problems.append("condition_date rule needs the product's condition period (valid_end)")
        elif t.valid_end > as_of:
            problems.append(
                f"condition period ends {t.valid_end.isoformat()} > as_of; may encode this fire"
            )
        elif t.available_at > as_of:
            flags.append("released_after_as_of")
    else:
        assert t.available_at is not None
        if t.valid_end is not None and t.valid_end > as_of:
            problems.append(f"valid_end {t.valid_end.isoformat()} > as_of {as_of.isoformat()}")
        if t.available_at > as_of:
            problems.append(
                f"available_at {t.available_at.isoformat()} ({t.availability_basis}) "
                f"> as_of {as_of.isoformat()}"
            )
    if not problems:
        return flags
    if name in policy.exempt_layers:
        return ["temporal_exemption_applied", *problems]
    raise TemporalLeakageError(f"input layer '{name}' is not admissible: " + "; ".join(problems))


def check_target_layer(name: str, t: TemporalInfo, as_of: datetime) -> None:
    """A target must be an observation lying entirely after as_of."""
    as_of = ensure_utc(as_of)
    if t.kind is not TemporalKind.OBSERVATION or t.valid_start is None:
        raise TemporalLeakageError(f"target '{name}' must be an observation with a valid window")
    if t.valid_start < as_of:
        raise TemporalLeakageError(
            f"target '{name}' window starts {t.valid_start.isoformat()} before as_of "
            f"{as_of.isoformat()}; targets must describe the future only"
        )

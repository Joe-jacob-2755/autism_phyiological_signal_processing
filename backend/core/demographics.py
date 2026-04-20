"""Participant demographic profile generation with flexible per-field overrides.

FieldSpec semantics:
    "random"            → sample from the weighted distribution in core.constants
    str / int           → all users get that exact value
    dict[str, int]      → counts per category; must sum to n_users

The randomised pool for the `mix` case is permuted by the supplied RNG so that
a given seed yields a deterministic assignment across users.
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .constants import (
    AGE_MAX,
    AGE_MIN,
    DEMOGRAPHIC_COMORBIDITY_WEIGHTS,
    DEMOGRAPHIC_ETHNICITY_WEIGHTS,
    DEMOGRAPHIC_GENDER_WEIGHTS,
    DEMOGRAPHIC_SEVERITY_WEIGHTS,
    DEMOGRAPHIC_VERBAL_WEIGHTS,
)

FieldSpec = str | int | dict[str, int]


class DemographicProfile(BaseModel):
    user_id: str
    age: int
    gender: str
    ethnicity: str
    autism_severity: str
    verbal_status: str
    comorbidity: bool


class DemographicsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: FieldSpec = "random"
    gender: FieldSpec = "random"
    ethnicity: FieldSpec = "random"
    autism_severity: FieldSpec = "random"
    verbal_status: FieldSpec = "random"
    comorbidity: FieldSpec = "random"


FIELD_DISTRIBUTIONS: dict[str, dict[str, float]] = {
    "gender": DEMOGRAPHIC_GENDER_WEIGHTS,
    "ethnicity": DEMOGRAPHIC_ETHNICITY_WEIGHTS,
    "autism_severity": DEMOGRAPHIC_SEVERITY_WEIGHTS,
    "verbal_status": DEMOGRAPHIC_VERBAL_WEIGHTS,
    "comorbidity": DEMOGRAPHIC_COMORBIDITY_WEIGHTS,
}


def _sample_categorical(weights: dict[str, float], rng: np.random.Generator) -> str:
    keys = list(weights.keys())
    probs = np.array([weights[k] for k in keys], dtype=float)
    probs = probs / probs.sum()
    return str(rng.choice(keys, p=probs))


def _resolve_field(
    field: str,
    spec: FieldSpec,
    n_users: int,
    rng: np.random.Generator,
) -> list[str]:
    if field == "age":
        if isinstance(spec, str) and spec == "random":
            return [str(int(rng.integers(AGE_MIN, AGE_MAX + 1))) for _ in range(n_users)]
        if isinstance(spec, int):
            if spec < AGE_MIN or spec > AGE_MAX:
                raise ValueError(f"age must be in [{AGE_MIN}, {AGE_MAX}] — got {spec}")
            return [str(spec)] * n_users
        raise ValueError(f"unsupported age spec: {spec!r}")

    distribution = FIELD_DISTRIBUTIONS[field]

    if isinstance(spec, str) and spec == "random":
        return [_sample_categorical(distribution, rng) for _ in range(n_users)]

    if isinstance(spec, str):
        if spec not in distribution:
            raise ValueError(
                f"{field}: unknown value {spec!r}; expected one of {list(distribution)}"
            )
        return [spec] * n_users

    if isinstance(spec, dict):
        unknown = set(spec) - set(distribution)
        if unknown:
            raise ValueError(f"{field}: unknown categories {sorted(unknown)}")
        total = sum(int(v) for v in spec.values())
        if total != n_users:
            raise ValueError(
                f"{field}: counts sum to {total} but n_users={n_users}"
            )
        pool: list[str] = []
        for cat, count in spec.items():
            pool.extend([cat] * int(count))
        perm = rng.permutation(len(pool))
        return [pool[int(i)] for i in perm]

    raise ValueError(f"{field}: unsupported spec type {type(spec).__name__}")


def _to_comorbidity_bool(value: str) -> bool:
    return value.strip().lower() in ("yes", "true", "1")


def generate_profiles(
    n_users: int,
    config: DemographicsConfig,
    rng: np.random.Generator,
    user_id_prefix: str = "user",
) -> list[DemographicProfile]:
    """Generate N demographic profiles deterministically under the given RNG."""
    age_list = _resolve_field("age", config.age, n_users, rng)
    gender_list = _resolve_field("gender", config.gender, n_users, rng)
    ethnicity_list = _resolve_field("ethnicity", config.ethnicity, n_users, rng)
    severity_list = _resolve_field("autism_severity", config.autism_severity, n_users, rng)
    verbal_list = _resolve_field("verbal_status", config.verbal_status, n_users, rng)
    comorbidity_list = _resolve_field("comorbidity", config.comorbidity, n_users, rng)

    return [
        DemographicProfile(
            user_id=f"{user_id_prefix}_{i + 1:03d}",
            age=int(age_list[i]),
            gender=gender_list[i],
            ethnicity=ethnicity_list[i],
            autism_severity=severity_list[i],
            verbal_status=verbal_list[i],
            comorbidity=_to_comorbidity_bool(comorbidity_list[i]),
        )
        for i in range(n_users)
    ]


def generate_profile(
    user_id: str,
    rng: np.random.Generator,
    overrides: DemographicsConfig | None = None,
) -> DemographicProfile:
    cfg = overrides or DemographicsConfig()
    [profile] = generate_profiles(1, cfg, rng, user_id_prefix="tmp")
    return profile.model_copy(update={"user_id": user_id})

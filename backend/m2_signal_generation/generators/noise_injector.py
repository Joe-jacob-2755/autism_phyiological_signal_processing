"""Additive noise injection per signal modality.

Profiles come from `core.constants.NOISE_PROFILES`:
    clean   — near-silent instrument noise
    typical — lab-realistic wrist wearable noise
    noisy   — motion artefacts + loose-contact noise

Each signal column is detected by its CSV name prefix (EDA_, BVP_, IBI_, ST_,
ACC_). The function is signal-agnostic at the API level: pass the per-signal
DataFrame and the profile key, get the same DataFrame back with noise added.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from core.constants import NOISE_PROFILES, SIGNAL_SPECS

_PREFIX_TO_KEY = {
    "EDA_": "eda",
    "BVP_": "bvp",
    "IBI_": "ibi",
    "ST_": "st",
    "ACC_": "acc",
}


def _sigma_for_column(col: str, profile: dict[str, float]) -> float | None:
    for prefix, key in _PREFIX_TO_KEY.items():
        if col.startswith(prefix):
            return float(profile[key])
    return None


def inject_noise(
    df: pd.DataFrame,
    profile: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if profile not in NOISE_PROFILES:
        raise ValueError(
            f"unknown noise profile {profile!r}; "
            f"expected one of {list(NOISE_PROFILES)}"
        )
    sigmas = NOISE_PROFILES[profile]

    out = df.copy()
    for col in out.columns:
        if col == "timestamp_s":
            continue
        sigma = _sigma_for_column(col, sigmas)
        if sigma is None:
            continue
        noise = rng.normal(0.0, sigma, size=len(out))
        out[col] = out[col].to_numpy() + noise
        spec_key = col.rsplit("_", 1)[0]
        if spec_key in SIGNAL_SPECS:
            spec = SIGNAL_SPECS[spec_key]
            out[col] = out[col].clip(lower=spec["min"], upper=spec["max"])
    return out

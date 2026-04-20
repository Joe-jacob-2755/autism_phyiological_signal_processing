"""Build per-user demographic profiles for a generation run.

Thin wrapper over `core.demographics.generate_profiles` that renames user ids
and exposes a single call surface to `simulator.py`.
"""
from __future__ import annotations

import numpy as np
from core.demographics import (
    DemographicProfile,
    DemographicsConfig,
    generate_profiles,
)


def generate_user_profiles(
    n_users: int,
    config: DemographicsConfig,
    rng: np.random.Generator,
) -> list[DemographicProfile]:
    return generate_profiles(n_users, config, rng, user_id_prefix="user")

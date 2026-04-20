"""6-step synthetic-signal orchestrator.

1. Seed the master RNG from the config.
2. Sample per-user demographic profiles.
3. Schedule event windows per user (annotated only).
4. Generate baseline + event-conditioned waveforms per signal.
5. Inject the chosen noise profile into every per-signal frame.
6. Build the 64 Hz combined frame, annotate (annotated-only), and emit a
   PipelinePacket per user.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from core.constants import COMBINED_RATE_HZ, SEVERITY_REACTIVITY
from core.pipeline_packet import PipelinePacket, SourceType

from .config import SimulationConfig
from .generators.auto_annotator import annotate
from .generators.event_scheduler import schedule_events
from .generators.noise_injector import inject_noise
from .generators.signal_generators import (
    generate_acc,
    generate_bvp,
    generate_eda,
    generate_ibi,
    generate_st,
)
from .generators.user_profile_generator import generate_user_profiles

SIGNAL_ORDER = ("EDA", "BVP", "IBI", "ST", "ACC")

# Rough upper bound on events that still fit: min 20s event + 15s gap per slot.
_SECONDS_PER_EVENT_SLOT = 45
_RANDOM_EVENTS_MIN = 1
_RANDOM_EVENTS_MAX = 12


def _resolve_events_per_user(
    spec: int | str, duration_s: int, rng: np.random.Generator
) -> int:
    if isinstance(spec, int):
        return max(0, spec)
    if spec != "random":
        raise ValueError(f"events_per_user: unsupported spec {spec!r}")
    upper = max(_RANDOM_EVENTS_MIN, duration_s // _SECONDS_PER_EVENT_SLOT)
    upper = min(upper, _RANDOM_EVENTS_MAX)
    return int(rng.integers(_RANDOM_EVENTS_MIN, upper + 1))


def _resample_to_combined(signals: dict[str, pd.DataFrame], duration_s: int) -> pd.DataFrame:
    """Align every per-signal frame onto the 64 Hz combined grid via forward-fill."""
    grid = np.arange(0, duration_s, 1.0 / COMBINED_RATE_HZ, dtype=float)
    combined = pd.DataFrame({"timestamp_s": grid})

    for name, df in signals.items():
        if df.empty:
            continue
        if name == "ACC":
            cols = ["ACC_X_g", "ACC_Y_g", "ACC_Z_g"]
        else:
            cols = [c for c in df.columns if c != "timestamp_s"]
        src_t = df["timestamp_s"].to_numpy()
        for col in cols:
            src_v = df[col].to_numpy()
            idx = np.searchsorted(src_t, grid, side="right") - 1
            idx = np.clip(idx, 0, len(src_v) - 1)
            combined[col] = src_v[idx]

    return combined


class SignalSimulator:
    """Orchestrates the 6-step synthetic signal pipeline."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    def run(self) -> list[PipelinePacket]:
        cfg = self.config
        master_rng = np.random.default_rng(cfg.seed)

        profiles = generate_user_profiles(cfg.n_users, cfg.demographics, master_rng)

        packets: list[PipelinePacket] = []
        for profile in profiles:
            # Per-user RNG seeded from the master stream — deterministic and isolated.
            user_seed = int(master_rng.integers(0, 2**31 - 1))
            rng = np.random.default_rng(user_seed)

            severity_mult = SEVERITY_REACTIVITY[profile.autism_severity]
            n_events = _resolve_events_per_user(
                cfg.events_per_user, cfg.duration_s, rng
            )
            events = (
                schedule_events(cfg.duration_s, n_events, rng)
                if cfg.annotated
                else []
            )

            signals: dict[str, pd.DataFrame] = {
                "EDA": generate_eda(cfg.duration_s, events, severity_mult, rng),
                "BVP": generate_bvp(cfg.duration_s, events, severity_mult, rng),
                "IBI": generate_ibi(cfg.duration_s, events, severity_mult, rng),
                "ST": generate_st(cfg.duration_s, events, severity_mult, rng),
                "ACC": generate_acc(cfg.duration_s, events, severity_mult, rng),
            }

            for name in signals:
                signals[name] = inject_noise(signals[name], cfg.noise_profile, rng)

            combined = _resample_to_combined(signals, cfg.duration_s)
            if cfg.annotated:
                combined = annotate(combined, events)

            metadata = {
                "demographics": profile.model_dump(),
                "duration_s": cfg.duration_s,
                "noise_profile": cfg.noise_profile,
                "events": events,
                "seed": user_seed,
                "combined_rate_hz": COMBINED_RATE_HZ,
            }

            packets.append(
                PipelinePacket(
                    signals=signals,
                    combined=combined,
                    metadata=metadata,
                    source_type=SourceType.SIMULATED,
                    is_annotated=cfg.annotated,
                    session_id=f"SES-{profile.user_id}",
                    user_id=profile.user_id,
                )
            )

        return packets

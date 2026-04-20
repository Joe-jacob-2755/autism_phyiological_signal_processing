"""Physiologically-plausible baseline + event-conditioned signal generators.

Every generator accepts:
    duration_s            : int    session length in seconds
    events                : list[dict] output of `event_scheduler.schedule_events`
    severity_multiplier   : float  1.0 / 1.3 / 1.6 (Low / Medium / Severe)
    rng                   : np.random.Generator seeded per-user for determinism

Each returns a pandas DataFrame with `timestamp_s` plus a single signal column
using the canonical CSV names from CLAUDE.md.

The waveforms are not research-grade — they are plausibility stand-ins useful
for downstream module testing and demos. The goal is that distributions, rates,
and event-vs-baseline contrast look sensible to a human reviewer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from core.constants import EMOTION_PROFILES, SIGNAL_SPECS

EDA_BASELINE_US = 3.0
EDA_SCR_TAU_RISE_S = 2.0
EDA_SCR_TAU_DECAY_S = 8.0

ST_BASELINE_DEGC = 32.0

BVP_BASELINE_HR_BPM = 80.0
BVP_AMPLITUDE_NT = 50.0

ACC_GRAVITY_AXIS = "Z"
ACC_IDLE_NOISE_G = 0.02


def _timeline(duration_s: int, rate_hz: int) -> np.ndarray:
    return np.arange(0, duration_s, 1.0 / rate_hz, dtype=float)


def _event_mask(t: np.ndarray, ev: dict) -> np.ndarray:
    return (t >= ev["start_s"]) & (t < ev["end_s"])


def generate_eda(
    duration_s: int,
    events: list[dict],
    severity_multiplier: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rate = SIGNAL_SPECS["EDA"]["rate_hz"]
    t = _timeline(duration_s, rate)

    # Tonic SCL: slow sinusoid + gentle drift
    scl = EDA_BASELINE_US + 0.3 * np.sin(2 * np.pi * 0.01 * t)
    scl += 0.2 * rng.standard_normal(t.size).cumsum() / np.sqrt(t.size)

    # Phasic SCR: Bateman-like exponential response at each event onset
    scr = np.zeros_like(t)
    for ev in events:
        amp = EMOTION_PROFILES[ev["label"]]["eda_amp"] * severity_multiplier
        t_rel = t - ev["start_s"]
        active = (t_rel >= 0) & (t < ev["end_s"] + 3 * EDA_SCR_TAU_DECAY_S)
        response = amp * (
            np.exp(-t_rel / EDA_SCR_TAU_DECAY_S) - np.exp(-t_rel / EDA_SCR_TAU_RISE_S)
        )
        scr[active] += np.clip(response[active], 0.0, None)

    eda = np.clip(scl + scr, SIGNAL_SPECS["EDA"]["min"], SIGNAL_SPECS["EDA"]["max"])
    return pd.DataFrame({"timestamp_s": t, "EDA_uS": eda})


def _hr_over_time(t: np.ndarray, events: list[dict], severity_multiplier: float) -> np.ndarray:
    hr = np.full_like(t, BVP_BASELINE_HR_BPM)
    for ev in events:
        delta = EMOTION_PROFILES[ev["label"]]["hr_delta"] * severity_multiplier
        hr[_event_mask(t, ev)] += delta
    return hr


def generate_bvp(
    duration_s: int,
    events: list[dict],
    severity_multiplier: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rate = SIGNAL_SPECS["BVP"]["rate_hz"]
    t = _timeline(duration_s, rate)

    hr = _hr_over_time(t, events, severity_multiplier)
    # Integrate instantaneous frequency (Hz = bpm/60) to get a smooth phase.
    freq_hz = hr / 60.0
    phase = 2 * np.pi * np.cumsum(freq_hz) / rate
    bvp = BVP_AMPLITUDE_NT * np.sin(phase)
    bvp = np.clip(bvp, SIGNAL_SPECS["BVP"]["min"], SIGNAL_SPECS["BVP"]["max"])
    return pd.DataFrame({"timestamp_s": t, "BVP_nT": bvp})


def generate_ibi(
    duration_s: int,
    events: list[dict],
    severity_multiplier: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Event-based IBI series — one row per heartbeat, not a fixed rate."""
    # Walk a 1 Hz HR grid, emitting beats whose inter-arrival = 60/HR with jitter.
    grid_t = _timeline(duration_s, 1)
    hr = _hr_over_time(grid_t, events, severity_multiplier)

    timestamps: list[float] = []
    ibis_ms: list[float] = []
    t_now = 0.0
    while t_now < duration_s:
        idx = min(int(t_now), hr.size - 1)
        hr_now = max(hr[idx], 30.0)
        ibi_ms = 60_000.0 / hr_now
        ibi_ms += float(rng.normal(0.0, 8.0))  # natural HRV jitter
        ibi_ms = float(np.clip(ibi_ms, SIGNAL_SPECS["IBI"]["min"], SIGNAL_SPECS["IBI"]["max"]))
        t_now += ibi_ms / 1000.0
        if t_now >= duration_s:
            break
        timestamps.append(t_now)
        ibis_ms.append(ibi_ms)

    return pd.DataFrame({"timestamp_s": timestamps, "IBI_ms": ibis_ms})


def generate_st(
    duration_s: int,
    events: list[dict],
    severity_multiplier: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rate = SIGNAL_SPECS["ST"]["rate_hz"]
    t = _timeline(duration_s, rate)

    drift = 0.05 * rng.standard_normal(t.size).cumsum() / np.sqrt(t.size)
    st = np.full_like(t, ST_BASELINE_DEGC) + drift
    for ev in events:
        delta = EMOTION_PROFILES[ev["label"]]["st_delta"] * severity_multiplier
        st[_event_mask(t, ev)] += delta

    st = np.clip(st, SIGNAL_SPECS["ST"]["min"], SIGNAL_SPECS["ST"]["max"])
    return pd.DataFrame({"timestamp_s": t, "ST_degC": st})


def generate_acc(
    duration_s: int,
    events: list[dict],
    severity_multiplier: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rate = SIGNAL_SPECS["ACC_X"]["rate_hz"]
    t = _timeline(duration_s, rate)

    ax = ACC_IDLE_NOISE_G * rng.standard_normal(t.size)
    ay = ACC_IDLE_NOISE_G * rng.standard_normal(t.size)
    az = 1.0 + ACC_IDLE_NOISE_G * rng.standard_normal(t.size)

    for ev in events:
        mask = _event_mask(t, ev)
        if not mask.any():
            continue
        amp = EMOTION_PROFILES[ev["label"]]["motion"] * severity_multiplier
        n = int(mask.sum())
        ax[mask] += amp * rng.standard_normal(n) * 0.5
        ay[mask] += amp * rng.standard_normal(n) * 0.5
        az[mask] += amp * rng.standard_normal(n) * 0.5

    for axis_vals, col in (
        (ax, "ACC_X_g"),
        (ay, "ACC_Y_g"),
        (az, "ACC_Z_g"),
    ):
        np.clip(axis_vals, SIGNAL_SPECS[col.replace("_g", "")]["min"],
                SIGNAL_SPECS[col.replace("_g", "")]["max"], out=axis_vals)

    return pd.DataFrame(
        {"timestamp_s": t, "ACC_X_g": ax, "ACC_Y_g": ay, "ACC_Z_g": az}
    )

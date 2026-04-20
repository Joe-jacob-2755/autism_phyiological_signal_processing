"""Attach target_label, event_id, category, and SQI to a combined frame.

The combined frame is expected to carry `timestamp_s` and one column per
channel at the unified sample rate (64 Hz by default). Samples that fall
inside an event window inherit that event's label; samples outside windows
are marked Neutral.

SQI is a rough 0-1 signal quality proxy computed per-sample from EDA/BVP
range plausibility. A production pipeline would replace this with a
windowed SQI, but this keeps annotation self-contained for the scaffold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from core.constants import NEUTRAL_LABEL, SIGNAL_SPECS, TARGET_CATEGORY


def _base_sqi(combined: pd.DataFrame) -> np.ndarray:
    sqi = np.ones(len(combined))
    for col, spec_key in (("EDA_uS", "EDA"), ("BVP_nT", "BVP")):
        if col not in combined.columns:
            continue
        spec = SIGNAL_SPECS[spec_key]
        values = combined[col].to_numpy()
        in_range = (values >= spec["min"]) & (values <= spec["max"])
        sqi *= np.where(in_range, 1.0, 0.5)
    return sqi


def annotate(combined: pd.DataFrame, events: list[dict]) -> pd.DataFrame:
    out = combined.copy()
    n = len(out)
    labels = np.full(n, NEUTRAL_LABEL, dtype=object)
    event_ids = np.full(n, "", dtype=object)
    categories = np.full(n, TARGET_CATEGORY[NEUTRAL_LABEL], dtype=object)

    t = out["timestamp_s"].to_numpy()
    for ev in events:
        mask = (t >= ev["start_s"]) & (t < ev["end_s"])
        labels[mask] = ev["label"]
        event_ids[mask] = ev["event_id"]
        categories[mask] = ev["category"]

    out["target_label"] = labels
    out["event_id"] = event_ids
    out["category"] = categories
    out["sqi"] = _base_sqi(out)
    return out

"""Place emotion/event windows across a session timeline.

Each event is a dict with:
    start_s   : float   window start in seconds
    end_s     : float   window end in seconds
    label     : str     one of ALL_TARGETS (e.g. "Happy", "SIB", "Hunger")
    category  : str     "affective" | "need" | "behavioural"
    event_id  : str     f"evt_{i:03d}" unique within a user

Gaps between events are baseline/Neutral segments (not returned here — the
annotator infers them from the complement of event windows).
"""
from __future__ import annotations

import numpy as np
from core.constants import ALL_TARGETS, TARGET_CATEGORY

EVENT_MIN_DURATION_S = 20.0
EVENT_MAX_DURATION_S = 60.0
BASELINE_MIN_GAP_S = 15.0


def schedule_events(
    duration_s: int,
    n_events: int,
    rng: np.random.Generator,
    allowed_labels: tuple[str, ...] | None = None,
) -> list[dict]:
    """Place `n_events` non-overlapping event windows in `[0, duration_s]`.

    The scheduler reserves a leading baseline, then lays out events back-to-back
    with uniformly-random durations and gaps. If the requested count does not
    fit, as many as possible are placed and the rest silently dropped — callers
    should size `n_events` against `duration_s` to avoid truncation.
    """
    if n_events <= 0:
        return []

    labels = allowed_labels if allowed_labels is not None else ALL_TARGETS
    events: list[dict] = []

    cursor = float(rng.uniform(BASELINE_MIN_GAP_S, BASELINE_MIN_GAP_S * 2.0))
    for i in range(n_events):
        dur = float(rng.uniform(EVENT_MIN_DURATION_S, EVENT_MAX_DURATION_S))
        gap = float(rng.uniform(BASELINE_MIN_GAP_S, BASELINE_MIN_GAP_S * 2.0))
        end = cursor + dur
        if end + BASELINE_MIN_GAP_S > duration_s:
            break
        label = str(rng.choice(labels))
        events.append(
            {
                "event_id": f"evt_{i + 1:03d}",
                "start_s": cursor,
                "end_s": end,
                "label": label,
                "category": TARGET_CATEGORY[label],
            }
        )
        cursor = end + gap

    return events

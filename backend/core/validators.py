"""Signal range + DataFrame schema validators."""
from __future__ import annotations

import pandas as pd


def validate_signal_range(df: pd.DataFrame, signal: str) -> None:
    raise NotImplementedError("TODO: range-check against core.constants.SIGNAL_SPECS")


def validate_combined_schema(df: pd.DataFrame) -> None:
    raise NotImplementedError("TODO: ensure canonical column names are present")

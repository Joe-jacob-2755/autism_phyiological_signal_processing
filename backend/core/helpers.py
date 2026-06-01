"""Atomic-write + dual-key + packages-snapshot helpers shared across modules.

Atomic writes use `<path>.tmp` + `os.replace` so a crashed kernel never
leaves a half-written artefact. Windows long-path prefix added when the
absolute path exceeds 240 chars.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd


_LONG_PATH_PREFIX = "\\\\?\\"


def long_path(path: Path | str) -> str:
    """Return a Windows long-path-prefixed absolute string when needed."""
    if os.name != "nt":
        return str(path)
    ap = os.path.abspath(str(path))
    if ap.startswith(_LONG_PATH_PREFIX):
        return ap
    if len(ap) > 240:
        return _LONG_PATH_PREFIX + ap
    return ap


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(long_path(tmp), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(long_path(tmp), long_path(path))


def atomic_write_df(path: Path, df: pd.DataFrame, fmt: str = "csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if fmt == "csv":
        df.to_csv(long_path(tmp), index=False)
    elif fmt == "parquet":
        df.to_parquet(long_path(tmp), index=False)
    else:
        raise ValueError(f"Unknown atomic_write_df fmt: {fmt!r}")
    os.replace(long_path(tmp), long_path(path))


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(long_path(tmp), "wb") as f:
        f.write(data)
    os.replace(long_path(tmp), long_path(path))


def dual(machine: Any, display: str | None = None) -> dict:
    """Return a `{machine, display}` block. Default formatting if display omitted."""
    if display is None:
        if isinstance(machine, float) and not math.isnan(machine):
            display = f"{machine:.3f}"
        else:
            display = str(machine)
    return {"machine": machine, "display": display}


def packages_snapshot() -> dict[str, str]:
    """Return a name->version dict for every package the pipeline depends on."""
    import importlib
    pkgs: dict[str, str] = {}
    for name in (
        "numpy", "pandas", "scipy", "sklearn", "torch", "xgboost",
        "imblearn", "shap", "captum", "plotly", "jinja2", "joblib",
        "nbformat", "nbclient", "onnx", "onnxruntime", "skl2onnx",
        "onnxmltools", "typer",
    ):
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception:
            pkgs[name] = "unknown"
    return pkgs

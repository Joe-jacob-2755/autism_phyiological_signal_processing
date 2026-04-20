"""Quick inspection plots for a single run.

Intended as a temporary helper so users can sanity-check signals immediately
after acquisition. This will be superseded by M5 (Exploratory Data Analysis)
when that module is built.

For each user in a run it writes one PNG to `<run_folder>/plots/<user_id>.png`
with five stacked subplots (EDA, BVP, IBI, ST, ACC). When the run is
annotated, event windows are shaded per category and labelled on the EDA axis.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .pipeline_packet import PipelinePacket  # noqa: E402

_CATEGORY_COLORS = {
    "affective": "#FFB84D",
    "need": "#7EC8E3",
    "behavioural": "#FF7F7F",
    "neutral": "#DDDDDD",
}

_SIGNAL_ROWS = [
    ("EDA",  "EDA_uS",  "EDA (uS)",                ["EDA_uS"]),
    ("BVP",  "BVP_nT",  "BVP (nT)",                ["BVP_nT"]),
    ("IBI",  "IBI_ms",  "IBI (ms)",                ["IBI_ms"]),
    ("ST",   "ST_degC", "Skin Temp (degC)",        ["ST_degC"]),
    ("ACC",  None,      "ACC (g)",                 ["ACC_X_g", "ACC_Y_g", "ACC_Z_g"]),
]


def _event_windows(combined: pd.DataFrame) -> list[tuple[float, float, str, str]]:
    """Return (t_start, t_end, label, category) tuples for each annotated event."""
    if "event_id" not in combined.columns or "target_label" not in combined.columns:
        return []
    events: list[tuple[float, float, str, str]] = []
    grouped = combined[combined["event_id"].notna()].groupby("event_id", sort=True)
    for _event_id, group in grouped:
        t_start = float(group["timestamp_s"].iloc[0])
        t_end = float(group["timestamp_s"].iloc[-1])
        label = str(group["target_label"].iloc[0])
        category = str(group["category"].iloc[0]) if "category" in group.columns else "neutral"
        if label and label != "Neutral":
            events.append((t_start, t_end, label, category))
    return events


def _shade_events(ax, events, label_axis: bool) -> None:
    for t_start, t_end, label, category in events:
        color = _CATEGORY_COLORS.get(category, "#CCCCCC")
        ax.axvspan(t_start, t_end, color=color, alpha=0.25, zorder=0)
        if label_axis:
            ax.text(
                (t_start + t_end) / 2,
                ax.get_ylim()[1],
                label,
                ha="center",
                va="top",
                fontsize=7,
                color="#333333",
            )


def _plot_user(packet: PipelinePacket, out_path: Path) -> None:
    fig, axes = plt.subplots(
        nrows=len(_SIGNAL_ROWS),
        ncols=1,
        figsize=(12, 10),
        sharex=True,
    )

    events = _event_windows(packet.combined) if packet.is_annotated else []

    for i, (signal_key, _col, ylabel, columns) in enumerate(_SIGNAL_ROWS):
        ax = axes[i]
        df = packet.signals.get(signal_key)
        if df is None or df.empty:
            ax.text(
                0.5, 0.5,
                f"{signal_key}: no data",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
            ax.set_ylabel(ylabel)
            continue

        t = df["timestamp_s"].to_numpy()
        if signal_key == "IBI":
            ax.scatter(t, df["IBI_ms"].to_numpy(), s=6, color="#333333")
        elif signal_key == "ACC":
            for col, color in zip(columns, ("#D62728", "#2CA02C", "#1F77B4"), strict=True):
                ax.plot(t, df[col].to_numpy(), linewidth=0.7, label=col, color=color)
            ax.legend(loc="upper right", fontsize=7, ncol=3, frameon=False)
        else:
            ax.plot(t, df[columns[0]].to_numpy(), linewidth=0.7, color="#1F77B4")

        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.3)
        _shade_events(ax, events, label_axis=(i == 0))

    axes[-1].set_xlabel("time (s)")

    meta = packet.metadata
    title = (
        f"{packet.user_id}  |  session={packet.session_id}  |  "
        f"source={packet.source_type.value}  |  annotated={packet.is_annotated}"
    )
    subtitle_parts = []
    for key in ("age", "gender", "autism_severity", "verbal_status"):
        if key in meta:
            subtitle_parts.append(f"{key}={meta[key]}")
    if subtitle_parts:
        title += "\n" + "  ".join(subtitle_parts)
    fig.suptitle(title, fontsize=10, y=0.995)

    if events:
        legend_patches = [
            Patch(facecolor=color, alpha=0.25, label=cat)
            for cat, color in _CATEGORY_COLORS.items()
            if cat != "neutral"
        ]
        fig.legend(
            handles=legend_patches,
            loc="lower center",
            ncol=len(legend_patches),
            fontsize=8,
            frameon=False,
        )

    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_run(packets: list[PipelinePacket], run_folder: Path) -> Path:
    """Render per-user PNGs into `<run_folder>/plots/`. Returns the plots folder."""
    plots_folder = Path(run_folder) / "plots"
    plots_folder.mkdir(parents=True, exist_ok=True)
    for packet in packets:
        _plot_user(packet, plots_folder / f"{packet.user_id}.png")
    return plots_folder

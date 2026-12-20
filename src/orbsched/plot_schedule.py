"""Milestone 4 figure: the job queue, compute in use and outcomes over time."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from orbsched.plotting import SERIES, SURFACE, TEXT, TEXT_MUTED, _save, _style

DROPPED = "#c4314b"


def plot_schedule_timeline(result, path: str | Path) -> Path:
    """Three panels: jobs waiting, running and paused; compute in use; done vs dropped."""
    tl = result.timeline
    hours = tl.time_s.to_numpy() / 3600.0
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, facecolor=SURFACE)
    for ax in axes:
        _style(ax)
    kw = {"where": "post", "linewidth": 1.3}

    top = axes[0]
    top.step(hours, tl.running, color=SERIES[0], label="running", **kw)
    top.step(hours, tl.paused, color=SERIES[1], label="paused (no power or too hot)", **kw)
    top.step(hours, tl.waiting, color=TEXT_MUTED, label="waiting to start", **kw)
    top.set_ylabel("Jobs", color=TEXT_MUTED)
    top.set_ylim(0, None)
    top.legend(
        loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False, labelcolor=TEXT
    )

    mid = axes[1]
    mid.step(hours, tl.compute_kw / 1000.0, color=SERIES[2], **kw)
    mid.set_ylabel("Compute in use (MW)", color=TEXT_MUTED)
    mid.set_ylim(0, None)

    low = axes[2]
    low.step(hours, tl.done, color=SERIES[0], label="done on time", **kw)
    low.step(hours, tl.dropped, color=DROPPED, label="dropped", **kw)
    low.set_ylabel("Jobs (cumulative)", color=TEXT_MUTED)
    low.set_ylim(0, None)
    low.set_xlabel("Hours from start", color=TEXT_MUTED)
    low.set_xlim(0, float(np.max(hours)) if len(hours) else 1)
    low.legend(
        loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False, labelcolor=TEXT
    )

    card = result.scorecard()
    top.set_title(
        f"Greedy schedule: {card['on_time']} of {card['decided']} jobs on time "
        f"({100 * card['on_time_frac']:.1f}%)",
        color=TEXT,
        loc="left",
        fontsize=12,
    )
    return _save(fig, path)

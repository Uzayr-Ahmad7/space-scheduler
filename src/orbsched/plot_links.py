"""Milestone 2 figures: the link network on a map, and network health over time."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from orbsched.links import LinkSnapshot
from orbsched.plotting import GRID, SERIES, SURFACE, TEXT, TEXT_MUTED, _map_axes, _save, _style
from orbsched.propagate import OrbitTrack
from orbsched.stations import Station

# One hue, light to dark, for "links to the ground": more hops, darker.
HOP_BINS = [(1, 1, "1 (direct)"), (2, 3, "2-3"), (4, 6, "4-6"), (7, 10, "7-10"), (11, 10**6, "11+")]
HOP_COLORS = ["#a9cdf2", "#6aa6e8", "#2a78d6", "#1a56a3", "#0f3870"]
NO_ROUTE = "#9a9993"


def plot_network_map(
    track: OrbitTrack, snap: LinkSnapshot, stations: Sequence[Station], path: str | Path
) -> Path:
    """Satellites coloured by how many links they are from the ground, with laser links."""
    i = snap.time_index
    when = track.t[i].utc_strftime("%Y-%m-%d %H:%M UTC")
    fig, ax = _map_axes(f"Link network at {when}")
    lon, lat = track.lon_deg[:, i], track.lat_deg[:, i]

    a, b = snap.isl_edges[:, 0], snap.isl_edges[:, 1]
    keep = np.abs(lon[a] - lon[b]) < 180  # skip links that wrap round the map edge
    segments = np.stack(
        [np.stack([lon[a], lat[a]], axis=1), np.stack([lon[b], lat[b]], axis=1)], axis=1
    )[keep]
    ax.add_collection(LineCollection(segments, colors=GRID, linewidths=0.5, zorder=1))

    valid = track.valid[:, i]
    hops = snap.hops_to_ground
    size = 9 if valid.sum() < 3000 else 3
    handles = []
    none = valid & (hops < 0)
    if none.any():
        ax.scatter(lon[none], lat[none], s=size, c=NO_ROUTE, linewidths=0, zorder=2)
        handles.append(
            Line2D([], [], marker="o", ls="", color=NO_ROUTE, label=f"no route ({none.sum()})")
        )
    for (lo, hi, label), color in zip(HOP_BINS, HOP_COLORS, strict=True):
        sel = valid & (hops >= lo) & (hops <= hi)
        if sel.any():
            ax.scatter(lon[sel], lat[sel], s=size, c=color, linewidths=0, zorder=2)
            handles.append(
                Line2D([], [], marker="o", ls="", color=color, label=f"{label} ({sel.sum()})")
            )
    for st in stations:
        ax.plot(st.lon_deg, st.lat_deg, marker="^", color=TEXT, ms=7, zorder=3)
        ax.annotate(
            st.name,
            (st.lon_deg, st.lat_deg),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color=TEXT_MUTED,
            zorder=3,
        )
    handles.append(Line2D([], [], marker="^", ls="", color=TEXT, label="ground station"))
    handles.append(Line2D([], [], color=GRID, lw=1, label="laser link"))
    ax.legend(
        handles=handles,
        title="Links to the ground",
        title_fontsize=8,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        labelcolor=TEXT,
    )
    return _save(fig, path)


def plot_network_over_time(timeseries: pd.DataFrame, path: str | Path) -> Path:
    """Share of satellites that can reach the ground, and the latency of that route."""
    t0 = timeseries["time"].iloc[0]
    hours = (timeseries["time"] - t0).dt.total_seconds() / 3600
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, facecolor=SURFACE)
    for ax in (top, bottom):
        _style(ax)
    top.plot(
        hours,
        100 * timeseries["routed_to_ground_frac"],
        color=SERIES[0],
        lw=2,
        label="route to the ground (any number of laser hops)",
    )
    top.plot(
        hours,
        100 * timeseries["direct_contact_frac"],
        color=SERIES[1],
        lw=2,
        label="in direct view of a station",
    )
    top.set_ylim(0, 105)
    top.set_ylabel("% of satellites", color=TEXT_MUTED)
    top.set_title("Who can reach the ground", color=TEXT, loc="left", fontsize=12)
    top.legend(loc="center right", fontsize=8, frameon=False, labelcolor=TEXT)

    bottom.plot(hours, timeseries["median_latency_ms"], color=SERIES[0], lw=2, label="median")
    bottom.plot(hours, timeseries["p95_latency_ms"], color=SERIES[1], lw=2, label="95th percentile")
    bottom.set_ylim(0, None)
    bottom.set_ylabel("ms", color=TEXT_MUTED)
    bottom.set_title(
        "One-way light time to the ground, satellites with a route",
        color=TEXT,
        loc="left",
        fontsize=12,
    )
    bottom.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=TEXT)
    bottom.set_xlabel(f"Hours after {t0:%Y-%m-%d %H:%M} UTC", color=TEXT_MUTED)
    bottom.set_xlim(hours.iloc[0], hours.iloc[-1])
    return _save(fig, path)

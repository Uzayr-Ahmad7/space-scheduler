"""Milestone 3 figures: one satellite's power and battery over a few orbits, and the
compute each satellite can sustain against its beta angle."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from orbsched import geometry, power
from orbsched.eclipse import runs
from orbsched.plotting import GRID, SERIES, SURFACE, TEXT, TEXT_MUTED, _save, _style
from orbsched.propagate import OrbitTrack


def plot_power_timeline(
    track: OrbitTrack,
    result: power.PowerResult,
    system: power.PowerSystem,
    i: int,
    path: str | Path,
    hours: float = 6.0,
    thermal_result=None,
    thermal_system=None,
) -> Path:
    """Generation, loads and battery state of charge for satellite ``i``, and the
    radiator temperature when a thermal result is given."""
    n = min(len(track.t.tt), int(round(hours * 3600 / track.step_s)) + 1)
    minutes = np.arange(n) * track.step_s / 60.0
    rows = 3 if thermal_result is not None else 2
    fig, axes = plt.subplots(
        rows,
        1,
        figsize=(10, 6 if rows == 2 else 8),
        sharex=True,
        facecolor=SURFACE,
        height_ratios=[3, 2] if rows == 2 else [3, 2, 2],
    )
    top, bottom = axes[0], axes[1]
    for ax in axes:
        _style(ax)
        valid = track.valid[i, :n]
        for iv in runs(valid & ~track.sunlit[i, :n], valid):
            ax.axvspan(
                minutes[iv.start], minutes[min(iv.stop, n - 1)], color=GRID, linewidth=0, zorder=0
            )

    kw = {"where": "post", "linewidth": 1.4}
    top.step(minutes, result.generated_w[i, :n] / 1000, color=SERIES[1], label="solar array", **kw)
    load = result.base_load_w[i, :n] + result.compute_w[i, :n]
    top.step(minutes, load / 1000, color=SERIES[0], label="bus + compute served", **kw)
    demand = result.base_load_w[i, :n] + result.compute_demand_w[i, :n]
    top.step(
        minutes,
        demand / 1000,
        color=SERIES[0],
        linestyle=(0, (3, 2)),
        label="bus + compute asked",
        **kw,
    )
    top.step(minutes, result.base_load_w[i, :n] / 1000, color=TEXT_MUTED, label="bus only", **kw)
    top.set_ylabel("Power (kW)", color=TEXT_MUTED)
    top.set_ylim(0, None)
    top.legend(
        loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False, labelcolor=TEXT
    )

    bottom.step(minutes, 100 * result.state_of_charge[i, :n], color=SERIES[2], **kw)
    bottom.axhline(100 * system.min_state_of_charge, color=TEXT_MUTED, linewidth=1, linestyle=":")
    bottom.text(
        minutes[-1],
        100 * system.min_state_of_charge,
        "  floor",
        color=TEXT_MUTED,
        fontsize=8,
        va="center",
    )
    bottom.set_ylim(min(100 * system.min_state_of_charge - 10, 60), 102)
    bottom.set_ylabel("Battery charge (%)", color=TEXT_MUTED)
    axes[-1].set_xlabel("Minutes from start (grey: eclipse)", color=TEXT_MUTED)
    bottom.set_xlim(0, minutes[-1])
    if thermal_result is not None:
        hot = axes[2]
        hot.step(minutes, thermal_result.temperature_c[i, :n], color=SERIES[1], **kw)
        hot.axhline(thermal_system.max_temp_c, color=TEXT_MUTED, linewidth=1, linestyle=":")
        hot.text(
            minutes[-1],
            thermal_system.max_temp_c,
            "  limit",
            color=TEXT_MUTED,
            fontsize=8,
            va="center",
        )
        hot.set_ylabel("Radiator (°C)", color=TEXT_MUTED)

    beta = geometry.beta_angle_deg(
        track.r_teme_km[i, 0], track.v_teme_km_s[i, 0], track.sun_teme_km[0]
    )
    top.set_title(
        f"{track.constellation.names[i]}: power, battery"
        + (" and heat" if thermal_result is not None else "")
        + f" (beta {beta:.0f} deg)",
        color=TEXT,
        loc="left",
        fontsize=12,
    )
    return _save(fig, path)


def plot_compute_vs_beta(
    track: OrbitTrack, summary: pd.DataFrame, system: power.PowerSystem, path: str | Path
) -> Path:
    """Sustainable compute per satellite against beta angle, with the analytic curve.

    With a thermal limit in the summary, plots the power and thermal limits
    separately: the satellite can sustain the lower of the two.
    """
    ok = (summary.valid_fraction == 1.0).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    _style(ax)
    thermal = "thermal_limit_w" in summary
    ax.scatter(
        summary.beta_mid_deg[ok],
        summary["power_limit_w" if thermal else "sustainable_compute_w"][ok] / 1000,
        s=10,
        c=SERIES[0],
        linewidths=0,
        label="power limit, simulated satellites" if thermal else "simulated satellites",
    )
    if thermal:
        ax.scatter(
            summary.beta_mid_deg[ok],
            summary.thermal_limit_w[ok] / 1000,
            s=10,
            c=SERIES[1],
            linewidths=0,
            label="thermal limit (hot case), simulated satellites",
        )
    radius = float(np.nanmedian(np.linalg.norm(track.r_teme_km[ok], axis=-1)))
    beta = np.linspace(-90, 90, 721)
    f_ecl = geometry.analytic_eclipse_fraction(beta, radius)
    sunlit = system.peak_array_w * float(np.mean(power.sun_distance_factor(track)))
    if system.pointing == "single-axis":
        sunlit = sunlit * np.cos(np.radians(beta))
    period = float(np.median(summary.period_min[ok]))
    curve, _ = power.sustainable_compute_w(system, sunlit, f_ecl, period)
    ax.plot(
        beta, curve / 1000, color=TEXT, linewidth=1.2, label="power limit, orbit-average theory"
    )
    ax.set_xlim(-90, 90)
    ax.set_xticks(range(-90, 91, 30))
    ax.set_ylim(0, None)
    ax.set_xlabel("Solar beta angle at mid-window (deg)", color=TEXT_MUTED)
    ax.set_ylabel("Sustainable compute (kW)", color=TEXT_MUTED)
    ax.set_title(
        (
            "Compute a satellite can sustain: the lower of power and heat"
            if thermal
            else f"Compute the power system can sustain ({system.pointing} array)"
        ),
        color=TEXT,
        loc="left",
        fontsize=12,
    )
    ax.legend(loc="lower center", fontsize=8, frameon=False, labelcolor=TEXT)
    return _save(fig, path)

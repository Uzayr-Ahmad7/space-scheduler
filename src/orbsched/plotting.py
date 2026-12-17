"""Milestone 1 figures: ground tracks, a sunlit snapshot and eclipse time vs. beta angle."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from orbsched import geometry  # noqa: E402
from orbsched.eclipse import eclipse_summary  # noqa: E402
from orbsched.propagate import OrbitTrack  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
NIGHT = "#d8d7d2"
SUNLIT = "#eb6834"
ECLIPSE = "#2a78d6"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _map_axes(title: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=SURFACE)
    _style(ax)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    ax.set_xlabel("Longitude (deg)", color=TEXT_MUTED)
    ax.set_ylabel("Geodetic latitude (deg)", color=TEXT_MUTED)
    ax.set_aspect("equal")
    ax.set_title(title, color=TEXT, loc="left", fontsize=12)
    return fig, ax


def _break_at_antimeridian(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaNs where the track wraps from +180 to -180 so lines don't streak across the map."""
    jumps = np.flatnonzero(np.abs(np.diff(lon)) > 180) + 1
    return np.insert(lon, jumps, np.nan), np.insert(lat, jumps, np.nan)


def _shade_night(ax: plt.Axes, track: OrbitTrack, i: int) -> None:
    """Grey out the part of the ground where the Sun is below the horizon at time step ``i``."""
    sun_itrs = geometry.rotate(
        geometry.teme_to_itrs_matrices(track.t[[i]]), track.sun_teme_km[[i]]
    )[0]
    s = sun_itrs / np.linalg.norm(sun_itrs)
    lon, lat = np.meshgrid(np.linspace(-180, 180, 721), np.linspace(-90, 90, 361))
    lam, phi = np.radians(lon), np.radians(lat)
    up = np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], axis=-1)
    ax.contourf(lon, lat, up @ s, levels=[-1.0, 0.0], colors=[NIGHT], alpha=0.8, zorder=0)


def plot_ground_tracks(
    track: OrbitTrack, indices: Sequence[int], path: str | Path, hours: float | None = None
) -> Path:
    """Ground tracks for a few satellites; solid in sunlight, dotted in Earth's shadow."""
    if len(indices) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} satellites per ground-track plot")
    n_t = len(track.t.tt)
    if hours is not None:
        n_t = min(n_t, int(hours * 3600 / track.step_s) + 1)
    span_h = (n_t - 1) * track.step_s / 3600
    fig, ax = _map_axes(f"Ground tracks over {span_h:g} h")
    handles = []
    for color, i in zip(SERIES, indices, strict=False):
        lon, lat = track.lon_deg[i, :n_t], track.lat_deg[i, :n_t]
        sunlit = track.sunlit[i, :n_t]
        for mask, style in ((sunlit, "-"), (~sunlit, ":")):
            # Keep the samples either side of a transition so segments join up.
            show = mask | np.r_[mask[1:], False] | np.r_[False, mask[:-1]]
            x, y = _break_at_antimeridian(np.where(show, lon, np.nan), np.where(show, lat, np.nan))
            ax.plot(x, y, style, color=color, linewidth=2 if style == "-" else 1.6)
        handles.append(Line2D([], [], color=color, linewidth=2, label=track.constellation.names[i]))
    handles += [
        Line2D([], [], color=TEXT_MUTED, linestyle="-", linewidth=2, label="in sunlight"),
        Line2D([], [], color=TEXT_MUTED, linestyle=":", linewidth=1.6, label="in eclipse"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=8,
        frameon=False,
        labelcolor=TEXT,
    )
    return _save(fig, path)


def plot_sunlit_snapshot(track: OrbitTrack, path: str | Path, i: int = 0) -> Path:
    """Every satellite at one instant, coloured by sunlight, over the day/night map."""
    when = track.t[i].utc_strftime("%Y-%m-%d %H:%M UTC")
    fig, ax = _map_axes(f"Constellation at {when}")
    _shade_night(ax, track, i)
    ok = track.valid[:, i]
    lit = ok & track.sunlit[:, i]
    dark = ok & ~track.sunlit[:, i]
    size = 10 if ok.sum() < 3000 else 4
    ax.scatter(
        track.lon_deg[lit, i],
        track.lat_deg[lit, i],
        s=size,
        c=SUNLIT,
        linewidths=0,
        label=f"in sunlight ({lit.sum()})",
        zorder=2,
    )
    ax.scatter(
        track.lon_deg[dark, i],
        track.lat_deg[dark, i],
        s=size,
        c=ECLIPSE,
        linewidths=0,
        label=f"in eclipse ({dark.sum()})",
        zorder=2,
    )
    ax.legend(
        loc="lower left",
        fontsize=8,
        facecolor=SURFACE,
        edgecolor=GRID,
        labelcolor=TEXT,
        markerscale=2,
    )
    ax.text(178, -86, "grey: night on the ground", ha="right", fontsize=8, color=TEXT_MUTED)
    return _save(fig, path)


def plot_eclipse_vs_beta(track: OrbitTrack, path: str | Path) -> Path:
    """Each satellite's simulated time in shadow against its beta angle, with the textbook curve.

    Points sitting on the curve are a visual check of the whole pipeline:
    propagation, frames, Sun position and shadow test.
    """
    summary = eclipse_summary(track)
    ok = summary.valid_fraction == 1.0
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    _style(ax)
    ax.scatter(
        summary.beta_mid_deg[ok],
        100 * summary.eclipse_fraction[ok],
        s=10,
        c=SERIES[0],
        linewidths=0,
        label="simulated satellites (24 h average)",
    )
    # The theory needs orbit radius; geodetic altitude varies with latitude
    # because the Earth is flattened, so use the geocentric distance directly.
    radius = float(np.nanmedian(np.linalg.norm(track.r_teme_km[ok.to_numpy()], axis=-1)))
    alt = radius - geometry.WGS84_A_KM
    beta = np.linspace(-90, 90, 721)
    curve = geometry.analytic_eclipse_fraction(beta, radius)
    ax.plot(
        beta,
        100 * curve,
        color=TEXT,
        linewidth=1.2,
        label=f"cylindrical-shadow theory, circular orbit, r = R + {alt:.0f} km",
    )
    ax.set_xlim(-90, 90)
    ax.set_xticks(range(-90, 91, 30))
    ax.set_ylim(0, None)
    ax.set_xlabel("Solar beta angle at mid-window (deg)", color=TEXT_MUTED)
    ax.set_ylabel("% of time in eclipse", color=TEXT_MUTED)
    ax.set_title("Time in Earth's shadow vs. beta angle", color=TEXT, loc="left", fontsize=12)
    ax.legend(loc="lower center", fontsize=8, frameon=False, labelcolor=TEXT)
    return _save(fig, path)


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path

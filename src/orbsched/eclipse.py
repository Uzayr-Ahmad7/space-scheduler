"""Turning per-timestep sunlit flags into eclipse intervals and per-satellite statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from orbsched import geometry
from orbsched.propagate import OrbitTrack


@dataclass(frozen=True)
class Interval:
    """A run of consecutive True samples, as half-open sample indices ``[start, stop)``.

    ``clipped_start``/``clipped_stop`` mark runs whose true duration is unknown:
    cut off by the edges of the time window, or by samples with no valid data.
    """

    start: int
    stop: int
    clipped_start: bool
    clipped_stop: bool

    @property
    def complete(self) -> bool:
        return not (self.clipped_start or self.clipped_stop)


def runs(mask: np.ndarray, valid: np.ndarray | None = None) -> list[Interval]:
    """Find runs of True in a 1-D boolean array.

    With a ``valid`` mask, a run that borders an invalid sample (for example a
    satellite whose SGP4 propagation starts failing mid-eclipse) is marked as
    clipped on that side, since we can't tell when it really started or ended.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("mask must be 1-D")
    n = len(mask)
    if valid is None:
        valid = np.ones(n, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != mask.shape:
        raise ValueError("valid must have the same shape as mask")
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, stops = edges[0::2], edges[1::2]
    return [
        Interval(int(a), int(b), a == 0 or not valid[a - 1], b == n or not valid[b])
        for a, b in zip(starts, stops, strict=True)
    ]


def eclipse_summary(track: OrbitTrack) -> pd.DataFrame:
    """One row per satellite: time in shadow, number of eclipses and their durations.

    Durations are only as precise as the time step (an entry or exit can be off
    by up to one step). Eclipses clipped by the window edges or by SGP4 errors
    count towards the fraction but not towards the min/mean/max durations.
    """
    step_min = track.step_s / 60.0
    mid = len(track.t.tt) // 2
    beta = geometry.beta_angle_deg(
        track.r_teme_km[:, mid], track.v_teme_km_s[:, mid], track.sun_teme_km[mid]
    )
    rows = []
    for i, name in enumerate(track.constellation.names):
        valid = track.valid[i]
        eclipsed = valid & ~track.sunlit[i]
        eclipses = runs(eclipsed, valid)
        complete = [iv for iv in eclipses if iv.complete]
        durations = np.array([(iv.stop - iv.start) * step_min for iv in complete])
        rows.append(
            {
                "name": name,
                "catalog_number": int(track.constellation.satrecs[i].satnum),
                "valid_fraction": valid.mean(),
                "eclipse_fraction": eclipsed.sum() / max(valid.sum(), 1),
                "eclipses": len(eclipses),
                "min_eclipse_min": durations.min() if len(durations) else np.nan,
                "mean_eclipse_min": durations.mean() if len(durations) else np.nan,
                "max_eclipse_min": durations.max() if len(durations) else np.nan,
                "mean_alt_km": np.nanmean(track.alt_km[i]) if valid.any() else np.nan,
                "beta_mid_deg": beta[i],
            }
        )
    return pd.DataFrame(rows)


def sunlit_fraction_over_time(track: OrbitTrack) -> np.ndarray:
    """Fraction of valid satellites in sunlight at each time step."""
    n_valid = track.valid.sum(axis=0)
    return np.divide(
        track.sunlit.sum(axis=0), n_valid, out=np.zeros(n_valid.shape), where=n_valid > 0
    )

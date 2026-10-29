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

    ``clipped_start``/``clipped_stop`` mark runs cut off by the edges of the
    time window, whose true duration is unknown.
    """

    start: int
    stop: int
    clipped_start: bool
    clipped_stop: bool

    @property
    def complete(self) -> bool:
        return not (self.clipped_start or self.clipped_stop)


def runs(mask: np.ndarray) -> list[Interval]:
    """Find runs of True in a 1-D boolean array."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("mask must be 1-D")
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, stops = edges[0::2], edges[1::2]
    n = len(mask)
    return [Interval(int(a), int(b), a == 0, b == n) for a, b in zip(starts, stops, strict=True)]


def eclipse_summary(track: OrbitTrack) -> pd.DataFrame:
    """One row per satellite: time in shadow, number of eclipses and their durations.

    Durations are only as precise as the time step (an entry or exit can be off
    by up to one step). Eclipses clipped by the window edges count towards the
    fraction but not towards the min/mean/max durations.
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
        complete = [iv for iv in runs(eclipsed) if iv.complete]
        durations = np.array([(iv.stop - iv.start) * step_min for iv in complete])
        rows.append(
            {
                "name": name,
                "catalog_number": int(track.constellation.satrecs[i].satnum),
                "valid_fraction": valid.mean(),
                "eclipse_fraction": eclipsed.sum() / max(valid.sum(), 1),
                "eclipses": len(runs(eclipsed)),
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

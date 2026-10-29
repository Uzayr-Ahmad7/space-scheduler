"""Propagate a whole constellation over a time window with SGP4."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache

import numpy as np
from sgp4.api import SatrecArray
from skyfield.api import Loader, load
from skyfield.timelib import Time, Timescale

from orbsched import geometry
from orbsched.constellation import Constellation

# SGP4 accuracy decays with distance from the element-set epoch: roughly 1 km
# at epoch, growing by a few km per day. Starlink also manoeuvres often.
STALE_ELEMENTS_DAYS = 3.0

_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@cache
def timescale() -> Timescale:
    # The built-in leap-second and Delta T tables avoid a network download.
    return load.timescale(builtin=True)


@cache
def ephemeris():
    """JPL DE421 planetary ephemeris, from the bundled skyfield-data package if present."""
    try:
        from skyfield_data import get_skyfield_data_path
    except ImportError:
        return load("de421.bsp")
    with warnings.catch_warnings():
        # skyfield-data warns that its Earth-orientation table is old; we only
        # use its DE421 file, which covers 1900-2050.
        warnings.simplefilter("ignore", RuntimeWarning)
        return Loader(get_skyfield_data_path(), expire=False)("de421.bsp")


def time_grid(start: datetime, hours: float, step_s: float) -> Time:
    """Evenly spaced UTC times from ``start`` covering ``hours``, inclusive of the end."""
    if start.tzinfo is None:
        raise ValueError("start must be timezone-aware (UTC)")
    n = int(round(hours * 3600 / step_s)) + 1
    seconds = np.arange(n) * step_s
    start = start.astimezone(UTC)
    return timescale().utc(
        start.year,
        start.month,
        start.day,
        start.hour,
        start.minute,
        start.second + start.microsecond / 1e6 + seconds,
    )


@dataclass
class OrbitTrack:
    """Propagated state of N satellites at T times.

    Positions are stored in TEME (the frame SGP4 works in). Ground-track
    quantities are WGS84 geodetic.
    """

    constellation: Constellation
    t: Time
    r_teme_km: np.ndarray  # (N, T, 3)
    v_teme_km_s: np.ndarray  # (N, T, 3)
    sun_teme_km: np.ndarray  # (T, 3), geocentric
    lat_deg: np.ndarray  # (N, T)
    lon_deg: np.ndarray  # (N, T)
    alt_km: np.ndarray  # (N, T)
    sunlit: np.ndarray  # (N, T) bool
    valid: np.ndarray  # (N, T) bool, False where SGP4 reported an error

    @property
    def step_s(self) -> float:
        return float((self.t.tt[1] - self.t.tt[0]) * 86400.0) if len(self.t.tt) > 1 else 0.0

    @property
    def datetimes(self) -> list[datetime]:
        return list(self.t.utc_datetime())


def propagate(
    constellation: Constellation,
    start: datetime,
    hours: float = 24.0,
    step_s: float = 60.0,
    chunk_size: int = 1000,
) -> OrbitTrack:
    """Propagate every satellite over ``[start, start + hours]``.

    Satellites are processed in chunks with sgp4's vectorised ``SatrecArray``
    to keep memory bounded. Where SGP4 fails (typically a decayed satellite),
    positions are NaN, ``valid`` is False and ``sunlit`` is False.
    """
    t = time_grid(start, hours, step_s)
    eph = ephemeris()
    sun_gcrs = (eph["sun"] - eph["earth"]).at(t).position.km.T  # (T, 3)
    sun_teme = geometry.rotate(geometry.gcrs_to_teme_matrices(t), sun_gcrs)
    teme_to_itrs = geometry.teme_to_itrs_matrices(t)

    n_sat, n_t = len(constellation), len(t.tt)
    # float32 keeps a full Starlink day at 60 s steps around half a gigabyte;
    # its ~0.5 m resolution at LEO radius is far below SGP4's own error.
    r = np.empty((n_sat, n_t, 3), dtype=np.float32)
    v = np.empty((n_sat, n_t, 3), dtype=np.float32)
    lat, lon, alt = (np.empty((n_sat, n_t), dtype=np.float32) for _ in range(3))
    sunlit = np.empty((n_sat, n_t), dtype=bool)
    valid = np.empty((n_sat, n_t), dtype=bool)
    # sgp4 takes UTC Julian dates split into whole days and a fraction, for precision.
    jd_whole, jd_frac = _utc_julian_dates(start, n_t, step_s)
    for lo in range(0, n_sat, chunk_size):
        hi = min(lo + chunk_size, n_sat)
        err, r_c, v_c = SatrecArray(list(constellation.satrecs[lo:hi])).sgp4(jd_whole, jd_frac)
        ok = err == 0
        r_c[~ok] = np.nan
        v_c[~ok] = np.nan
        lat[lo:hi], lon[lo:hi], alt[lo:hi] = geometry.geodetic_from_itrs(
            geometry.rotate(teme_to_itrs, r_c)
        )
        with np.errstate(invalid="ignore"):
            sunlit[lo:hi] = geometry.sunlit_mask(r_c, sun_teme) & ok
        r[lo:hi], v[lo:hi], valid[lo:hi] = r_c, v_c, ok

    return OrbitTrack(
        constellation=constellation,
        t=t,
        r_teme_km=r,
        v_teme_km_s=v,
        sun_teme_km=sun_teme,
        lat_deg=lat,
        lon_deg=lon,
        alt_km=alt,
        sunlit=sunlit,
        valid=valid,
    )


def stale_satellites(constellation: Constellation, start: datetime, hours: float) -> np.ndarray:
    """Indices of satellites whose element-set epoch is far from the propagation window."""
    mid = start.astimezone(UTC) + timedelta(hours=hours / 2)
    whole, frac = _utc_julian_dates(mid, 1, 0.0)
    return np.flatnonzero(np.abs(constellation.epochs_jd - (whole + frac)) > STALE_ELEMENTS_DAYS)


def _utc_julian_dates(start: datetime, n: int, step_s: float) -> tuple[np.ndarray, np.ndarray]:
    start = start.astimezone(UTC)
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    jd0 = (midnight - _UNIX_EPOCH).days + 2440587.5
    day_frac = ((start - midnight).total_seconds() + np.arange(n) * step_s) / 86400.0
    whole_days = np.floor(day_frac)
    return jd0 + whole_days, day_frac - whole_days

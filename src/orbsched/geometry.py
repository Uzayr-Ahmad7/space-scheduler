"""Reference frames, geodetic coordinates and Earth-shadow geometry, vectorised with NumPy.

Skyfield does all of this per satellite. Doing it in bulk here lets a
10,000-satellite constellation propagate in seconds rather than minutes; the
tests check every function against Skyfield's own implementation.
"""

from __future__ import annotations

import numpy as np
from skyfield.framelib import itrs
from skyfield.sgp4lib import TEME
from skyfield.timelib import Time

# WGS84 ellipsoid, the reference for latitude, longitude and altitude.
WGS84_A_KM = 6378.137
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)
WGS84_B_KM = WGS84_A_KM * (1 - WGS84_F)

# Radius of the sphere used for Earth's shadow. Matches Skyfield's is_sunlit().
SHADOW_RADIUS_KM = 6378.137


def teme_to_itrs_matrices(t: Time) -> np.ndarray:
    """Rotation matrices, shape (3, 3, T), taking TEME vectors to ITRS (Earth-fixed).

    SGP4 outputs positions in TEME ("true equator, mean equinox"), an odd
    inertial-ish frame of its own. Latitude and longitude need ITRS, the frame
    that rotates with the Earth.
    """
    gcrs_to_teme = TEME.rotation_at(t)
    gcrs_to_itrs = itrs.rotation_at(t)
    # ITRS <- GCRS <- TEME, and the inverse of a rotation is its transpose.
    return np.einsum("ijt,kjt->ikt", gcrs_to_itrs, gcrs_to_teme)


def gcrs_to_teme_matrices(t: Time) -> np.ndarray:
    """Rotation matrices, shape (3, 3, T), taking GCRS vectors to TEME."""
    return TEME.rotation_at(t)


def rotate(matrices: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Apply per-time rotations (3, 3, T) to vectors shaped (..., T, 3)."""
    return np.einsum("ijt,...tj->...ti", matrices, vectors)


def geodetic_from_itrs(r_km: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Earth-fixed positions (..., 3) to WGS84 latitude, longitude (deg) and altitude (km).

    Latitude here is *geodetic*: the angle of the ellipsoid normal, not of the
    line to Earth's centre. The two differ by up to 0.19 degrees, which is why
    a ground track can peak slightly above the orbit's inclination.
    """
    x, y, z = r_km[..., 0], r_km[..., 1], r_km[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    # Bowring's initial guess, then a few fixed-point iterations; converges to
    # well under a millimetre for anything between the surface and GEO.
    lat = np.arctan2(z, p * (1 - WGS84_E2))
    for _ in range(4):
        sin_lat = np.sin(lat)
        n = WGS84_A_KM / np.sqrt(1 - WGS84_E2 * sin_lat**2)
        alt = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - WGS84_E2 * n / (n + alt)))
    sin_lat = np.sin(lat)
    n = WGS84_A_KM / np.sqrt(1 - WGS84_E2 * sin_lat**2)
    alt = p * np.cos(lat) + z * sin_lat - n * (1 - WGS84_E2 * sin_lat**2)
    return np.degrees(lat), np.degrees(lon), alt


def sunlit_mask(
    r_km: np.ndarray, sun_km: np.ndarray, radius_km: float = SHADOW_RADIUS_KM
) -> np.ndarray:
    """True where the straight line from a satellite to the Sun misses the Earth.

    ``r_km`` and ``sun_km`` are geocentric positions in the same frame and
    broadcast against each other, e.g. satellites (N, T, 3) and Sun (T, 3).

    This treats the Earth as a sphere and the Sun as a point, so there is no
    penumbra and no atmosphere. For LEO the penumbra lasts about 10 seconds per
    eclipse entry and exit, which is below the time steps used here.
    """
    d = sun_km - r_km
    # Parameter along the satellite->Sun segment of the point closest to Earth's centre.
    s = -np.sum(r_km * d, axis=-1) / np.sum(d * d, axis=-1)
    s = np.clip(s, 0.0, 1.0)
    closest = r_km + s[..., None] * d
    return np.sum(closest * closest, axis=-1) > radius_km**2


def beta_angle_deg(r_km: np.ndarray, v_km_s: np.ndarray, sun_km: np.ndarray) -> np.ndarray:
    """Solar beta angle: elevation of the Sun above the orbit plane, in degrees.

    At beta = 0 the Sun lies in the orbit plane and eclipses are longest. Above
    a critical beta (about 67 degrees at 550 km) the orbit never enters shadow.
    """
    h = np.cross(r_km, v_km_s)
    h_hat = h / np.linalg.norm(h, axis=-1, keepdims=True)
    s_hat = sun_km / np.linalg.norm(sun_km, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(np.sum(h_hat * s_hat, axis=-1), -1.0, 1.0)))


def analytic_eclipse_fraction(
    beta_deg: np.ndarray | float, radius_km: np.ndarray | float
) -> np.ndarray:
    """Fraction of a circular orbit spent in a cylindrical Earth shadow.

    The textbook result: f = arccos(sqrt(r^2 - R^2) / (r cos beta)) / pi when
    |beta| is below the critical angle arcsin(R / r), otherwise 0.
    """
    beta = np.radians(np.asarray(beta_deg, dtype=float))
    r = np.asarray(radius_km, dtype=float)
    ratio = np.sqrt(r**2 - SHADOW_RADIUS_KM**2) / (r * np.cos(beta))
    return np.where(ratio < 1.0, np.arccos(np.minimum(ratio, 1.0)) / np.pi, 0.0)


def geodetic_to_itrs(lat_deg, lon_deg, alt_km) -> np.ndarray:
    """WGS84 latitude, longitude (deg) and altitude (km) to Earth-fixed position, shape (..., 3)."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = WGS84_A_KM / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack(
        [
            (n + alt_km) * np.cos(lat) * np.cos(lon),
            (n + alt_km) * np.cos(lat) * np.sin(lon),
            (n * (1 - WGS84_E2) + alt_km) * np.sin(lat),
        ],
        axis=-1,
    )


def local_up(lat_deg, lon_deg) -> np.ndarray:
    """Unit vector along the ellipsoid normal (local vertical) at a geodetic location."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def elevation_deg(target_km: np.ndarray, site_km: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Elevation of targets (..., 3) above the horizon of a site, in degrees.

    The horizon is the plane perpendicular to the local vertical ``up``, so 90
    degrees is straight overhead and 0 is on the horizon. Returns NaN where the
    target position is NaN.
    """
    rel = target_km - site_km
    rng = np.linalg.norm(rel, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.degrees(np.arcsin(np.clip((rel @ up) / rng, -1.0, 1.0)))


def segment_clearance_km(a_km: np.ndarray, b_km: np.ndarray) -> np.ndarray:
    """Smallest distance from Earth's centre to the straight segment between a and b.

    Two satellites can see each other when this is larger than the Earth's
    radius plus a margin for the atmosphere (lasers and radio both degrade in
    the lower atmosphere), so a line that grazes the surface is not a link.
    """
    d = b_km - a_km
    dd = np.sum(d * d, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.clip(-np.sum(a_km * d, axis=-1) / dd, 0.0, 1.0)
    s = np.where(dd > 0, s, 0.0)
    closest = a_km + s[..., None] * d
    return np.linalg.norm(closest, axis=-1)

"""Loading a constellation: real element sets from CelesTrak, or synthetic Walker shells.

Element sets are *mean* elements fitted for the SGP4 propagator. They are not
osculating Keplerian elements, so only ever propagate them with SGP4.
"""

from __future__ import annotations

import http.client
import io
import math
import re
import ssl
import time
import urllib.parse
import urllib.request
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import certifi
import numpy as np
from sgp4 import omm
from sgp4.api import WGS72, Satrec

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"

# CelesTrak only refreshes GP data every few hours and blocks clients that
# re-download the same group too often, so cached files are reused for this long.
DEFAULT_CACHE_MAX_AGE_S = 2 * 3600

# CelesTrak asks automated clients to identify themselves.
USER_AGENT = "orbsched/0.1 (+https://github.com/Uzayr-Ahmad7/space-scheduler)"

# SGP4 is defined against the WGS72 gravity model, so synthetic elements use it too.
WGS72_MU_KM3_S2 = 398600.8
WGS72_RADIUS_KM = 6378.135


@dataclass(frozen=True)
class Constellation:
    """A set of satellites, each described by an SGP4 element set."""

    names: tuple[str, ...]
    satrecs: tuple[Satrec, ...]

    def __post_init__(self) -> None:
        if len(self.names) != len(self.satrecs):
            raise ValueError("names and satrecs must have the same length")

    def __len__(self) -> int:
        return len(self.satrecs)

    @property
    def catalog_numbers(self) -> np.ndarray:
        return np.array([s.satnum for s in self.satrecs])

    @property
    def epochs_jd(self) -> np.ndarray:
        """Element-set epochs as Julian dates (UTC)."""
        return np.array([s.jdsatepoch + s.jdsatepochF for s in self.satrecs])

    def subset(self, indices: Iterable[int]) -> Constellation:
        idx = list(indices)
        return Constellation(tuple(self.names[i] for i in idx), tuple(self.satrecs[i] for i in idx))


def load_omm_csv(source: str | Path | io.TextIOBase) -> Constellation:
    """Parse CelesTrak's OMM CSV format (``FORMAT=csv``).

    OMM is preferred over the legacy two-line format: TLEs only have room for
    five-digit catalog numbers, which run out in the next few years.
    """
    if isinstance(source, (str, Path)):
        with open(source, newline="") as f:
            return load_omm_csv(f)

    names, satrecs = [], []
    for fields in omm.parse_csv(source):
        sat = Satrec()
        omm.initialize(sat, fields)
        names.append(fields["OBJECT_NAME"].strip())
        satrecs.append(sat)
    if not satrecs:
        raise ValueError("no element sets found in OMM CSV")
    return Constellation(tuple(names), tuple(satrecs))


def fetch_celestrak(
    group: str,
    cache_dir: str | Path = "data/cache",
    max_age_s: float = DEFAULT_CACHE_MAX_AGE_S,
    *,
    _urlopen=None,
) -> Path:
    """Download a CelesTrak GP group as OMM CSV, reusing a recent cached copy.

    If the download fails (CelesTrak answers 403 to clients that re-download
    too often, or may simply be unreachable) and an older cached copy exists,
    that copy is used with a warning.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", group):
        raise ValueError(f"invalid CelesTrak group name {group!r}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{group}.csv"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_s:
        return path

    query = urllib.parse.urlencode({"GROUP": group, "FORMAT": "csv"})
    request = urllib.request.Request(
        f"{CELESTRAK_GP_URL}?{query}", headers={"User-Agent": USER_AGENT}
    )
    try:
        with (_urlopen or https_urlopen)(request, timeout=60) as resp:
            text = resp.read().decode("utf-8")
    # OSError covers URLError/HTTPError, timeouts and connections dropped
    # mid-read; HTTPException covers truncated responses.
    except (OSError, http.client.HTTPException, UnicodeDecodeError) as exc:
        return _stale_cache_or_raise(path, f"download failed ({exc})", exc)
    # CelesTrak answers HTTP 200 with a plain-text message for unknown groups and
    # may send other plain-text notices, so anything that isn't CSV falls back to
    # the cache if there is one.
    if not text.startswith("OBJECT_NAME"):
        error = ValueError(f"CelesTrak returned no data for group {group!r}: {text[:200]!r}")
        return _stale_cache_or_raise(path, f"returned no data ({text[:200]!r})", error)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)
    return path


def https_urlopen(request: urllib.request.Request, timeout: float):
    """``urlopen`` that verifies HTTPS against certifi's CA bundle."""
    # Use certifi's CA bundle rather than the system store: Python from the
    # python.org macOS installer trusts no certificates until a setup script runs.
    context = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.urlopen(request, timeout=timeout, context=context)


def _stale_cache_or_raise(path: Path, problem: str, error: Exception) -> Path:
    if not path.exists():
        raise error
    age_h = (time.time() - path.stat().st_mtime) / 3600
    warnings.warn(f"CelesTrak {problem}; using cached {path} from {age_h:.1f} h ago", stacklevel=3)
    return path


def load_celestrak(group: str = "starlink", cache_dir: str | Path = "data/cache") -> Constellation:
    """Load a CelesTrak GP group, e.g. ``"starlink"``, ``"oneweb"`` or ``"stations"``."""
    return load_omm_csv(fetch_celestrak(group, cache_dir))


def mean_motion_rad_per_min(altitude_km: float) -> float:
    """Two-body mean motion of a circular orbit at ``altitude_km`` above the WGS72 equator."""
    a = WGS72_RADIUS_KM + altitude_km
    return math.sqrt(WGS72_MU_KM3_S2 / a**3) * 60.0


def walker_delta(
    total: int,
    planes: int,
    phasing: int,
    inclination_deg: float,
    altitude_km: float,
    epoch: datetime,
    raan0_deg: float = 0.0,
    first_catalog_number: int = 90000,
    name_prefix: str = "WALKER",
) -> Constellation:
    """Build a Walker-delta shell ``i: total/planes/phasing``.

    ``planes`` orbital planes are spread evenly over 360 degrees of right
    ascension of the ascending node (RAAN), each holding ``total // planes``
    satellites evenly spaced in mean anomaly. Satellites in adjacent planes are
    offset by ``phasing * 360 / total`` degrees, which keeps them from bunching
    up where the planes cross. Starlink's first shell is roughly
    ``53: 1584/72/17`` at 550 km.

    The orbits are circular and drag-free (BSTAR = 0). Altitude is only
    approximate: SGP4 reinterprets the two-body mean motion with J2 corrections,
    shifting the mean radius by a few kilometres.
    """
    if planes < 1 or total < planes or total % planes:
        raise ValueError("total must be a positive multiple of planes")
    if not 0 <= phasing < planes:
        raise ValueError("phasing must be in [0, planes)")
    if epoch.tzinfo is None:
        raise ValueError("epoch must be timezone-aware (UTC)")

    per_plane = total // planes
    epoch_utc = epoch.astimezone(UTC)
    jd = (epoch_utc - datetime(1949, 12, 31, tzinfo=UTC)).total_seconds() / 86400.0
    n = mean_motion_rad_per_min(altitude_km)
    inc = math.radians(inclination_deg)

    names, satrecs = [], []
    for p in range(planes):
        raan = math.radians((raan0_deg + 360.0 * p / planes) % 360.0)
        for s in range(per_plane):
            mean_anomaly = math.radians(
                (360.0 * s / per_plane + 360.0 * phasing * p / total) % 360.0
            )
            k = p * per_plane + s
            sat = Satrec()
            sat.sgp4init(
                WGS72,
                "i",
                first_catalog_number + k,
                jd,
                0.0,
                0.0,
                0.0,  # bstar, ndot, nddot: no drag
                1e-4,
                0.0,
                inc,
                mean_anomaly,
                n,
                raan,
            )
            satrecs.append(sat)
            names.append(f"{name_prefix}-P{p:02d}-S{s:02d}")
    return Constellation(tuple(names), tuple(satrecs))

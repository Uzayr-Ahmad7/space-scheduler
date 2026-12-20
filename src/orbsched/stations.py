"""Ground stations: a built-in set of real sites, CSV files, or the SatNOGS network."""

from __future__ import annotations

import csv
import json
import time
import urllib.request
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orbsched import geometry
from orbsched.constellation import USER_AGENT, https_urlopen

SATNOGS_STATIONS_URL = "https://network.satnogs.org/api/stations/"
SATNOGS_CACHE_MAX_AGE_S = 24 * 3600

# Starlink's original FCC filings used a 25 degree minimum elevation for user terminals
# and gateways: below that the signal crosses too much atmosphere and is too
# likely to be blocked by terrain and buildings.
DEFAULT_MIN_ELEVATION_DEG = 25.0


@dataclass(frozen=True)
class Station:
    name: str
    lat_deg: float
    lon_deg: float
    alt_km: float = 0.0
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG

    def __post_init__(self) -> None:
        if not -90.0 <= self.lat_deg <= 90.0:
            raise ValueError(f"{self.name}: latitude {self.lat_deg} out of range")
        if not -180.0 <= self.lon_deg <= 180.0:
            raise ValueError(f"{self.name}: longitude {self.lon_deg} out of range")
        if not 0.0 <= self.min_elevation_deg < 90.0:
            raise ValueError(f"{self.name}: minimum elevation must be in [0, 90)")

    @property
    def itrs_km(self) -> np.ndarray:
        return geometry.geodetic_to_itrs(self.lat_deg, self.lon_deg, self.alt_km)

    @property
    def up(self) -> np.ndarray:
        return geometry.local_up(self.lat_deg, self.lon_deg)


# Well-known satellite ground-station sites, spread in latitude and longitude.
# Coordinates are approximate (to about 0.1 degree), which is plenty for
# coverage studies. These are Earth-observation and science ground stations,
# not Starlink gateways; they stand in for a realistic global network.
BUILTIN_STATIONS: tuple[Station, ...] = (
    Station("Svalbard", 78.23, 15.41, 0.50),
    Station("Kiruna", 67.88, 21.07, 0.40),
    Station("Fairbanks", 64.86, -147.85, 0.20),
    Station("Wallops", 37.94, -75.47, 0.00),
    Station("Hawaii", 19.01, -155.66, 0.40),
    Station("Malindi", -3.00, 40.19, 0.00),
    Station("Hartebeesthoek", -25.89, 27.69, 1.40),
    Station("Awarua", -46.53, 168.38, 0.00),
    Station("Punta Arenas", -52.94, -70.85, 0.00),
    Station("Troll", -72.01, 2.53, 1.30),
)


def with_min_elevation(stations: Iterable[Station], min_elevation_deg: float) -> list[Station]:
    """Copies of ``stations`` with a different elevation mask."""
    return [Station(s.name, s.lat_deg, s.lon_deg, s.alt_km, min_elevation_deg) for s in stations]


def load_stations_csv(path: str | Path) -> list[Station]:
    """Read stations from a CSV with columns name, lat_deg, lon_deg and optionally
    alt_km and min_elevation_deg."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    stations = [
        Station(
            row["name"].strip(),
            float(row["lat_deg"]),
            float(row["lon_deg"]),
            float(row.get("alt_km") or 0.0),
            float(row.get("min_elevation_deg") or DEFAULT_MIN_ELEVATION_DEG),
        )
        for row in rows
    ]
    if not stations:
        raise ValueError(f"no stations in {path}")
    return stations


def parse_satnogs(records: Iterable[dict], online_only: bool = True) -> list[Station]:
    """Turn SatNOGS station records (``/api/stations/`` JSON) into stations.

    SatNOGS is a volunteer network of amateur receive stations. Each record
    gives the station's own horizon mask (``min_horizon``), which is kept.
    """
    stations = []
    for rec in records:
        if online_only and rec.get("status") != "Online":
            continue
        try:
            stations.append(
                Station(
                    f"SatNOGS {rec['id']} {rec.get('name', '')}".strip(),
                    float(rec["lat"]),
                    float(rec["lng"]),
                    float(rec.get("altitude") or 0.0) / 1000.0,
                    float(rec.get("min_horizon") or 0.0),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue  # skip records with missing or nonsensical coordinates
    return stations


def fetch_satnogs(
    cache_dir: str | Path = "data/cache",
    max_age_s: float = SATNOGS_CACHE_MAX_AGE_S,
    *,
    _urlopen: Callable | None = None,
) -> Path:
    """Download the SatNOGS station list as JSON, reusing a recent cached copy.

    Follows ``next`` links if the API answers in pages. Falls back to an older
    cached copy, with a warning, if the download fails.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "satnogs_stations.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_s:
        return path

    records: list[dict] = []
    url: str | None = f"{SATNOGS_STATIONS_URL}?format=json"
    try:
        while url:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with (_urlopen or https_urlopen)(request, timeout=60) as resp:
                page = json.loads(resp.read().decode("utf-8"))
            if isinstance(page, dict):
                records.extend(page.get("results", []))
                url = page.get("next")
            else:
                records.extend(page)
                url = None
    except (OSError, ValueError) as exc:
        if not path.exists():
            raise
        age_h = (time.time() - path.stat().st_mtime) / 3600
        warnings.warn(
            f"SatNOGS download failed ({exc}); using cached {path} from {age_h:.1f} h ago",
            stacklevel=2,
        )
        return path
    if not records:
        raise ValueError("SatNOGS returned no stations")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records))
    tmp.replace(path)
    return path


def load_satnogs(cache_dir: str | Path = "data/cache", online_only: bool = True) -> list[Station]:
    stations = parse_satnogs(json.loads(fetch_satnogs(cache_dir).read_text()), online_only)
    if not stations:
        raise ValueError("no usable SatNOGS stations")
    return stations

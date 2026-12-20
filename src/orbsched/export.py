"""Export a scheduling run for the web dashboard (``web/``).

A run is written as two files side by side:

- ``run.json``: everything small. Metadata, ground stations, satellite names,
  the scorecard, the fleet timeline, and a table of contents for the binary
  file: each array's name, dtype, shape and byte offset.
- ``run.bin``: the big arrays, packed little-endian and 8-byte aligned, so the
  browser can wrap them in typed arrays without copying. Per-satellite arrays
  are frame-major, ``(frames, satellites, ...)``, so one frame is one slice.

Positions are Earth-fixed (ITRS), so the globe stays still and the
continents are drawn once; the Sun's direction is stored per frame for the
day/night shading. To keep the file small, values are quantised to what a
screen can show: positions to 1 km, compute to 100 W, battery to 0.5% and
temperature to 1 °C.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np

from orbsched import geometry, links
from orbsched.propagate import OrbitTrack
from orbsched.scheduler import STATUS_NAMES, ScheduleResult
from orbsched.stations import Station

FORMAT_VERSION = 1

# Per-satellite, per-frame flag bits.
FLAG_VALID, FLAG_SUNLIT, FLAG_ROUTED = 1, 2, 4

COMPUTE_UNIT_W = 100.0
SOC_STEPS = 200  # 0.5% per step


@dataclass
class ExportOptions:
    frame_every: int = 1  # write every n-th simulation step as a frame
    link_every: int = 10  # simulation steps between link-network snapshots
    max_jobs: int = 200_000

    def __post_init__(self) -> None:
        if self.frame_every < 1 or self.link_every < 1 or self.max_jobs < 0:
            raise ValueError("frame_every and link_every must be >= 1, max_jobs >= 0")


MEAN_EARTH_RADIUS_KM = 6371.0


def coverage_half_angle_deg(
    altitude_km: float, min_elevation_deg: float, earth_radius_km: float = MEAN_EARTH_RADIUS_KM
) -> float:
    """Angle at the Earth's centre between a ground station and the edge of its coverage.

    A satellite at ``altitude_km`` sees the station at or above
    ``min_elevation_deg`` exactly when it's within this angle of the point
    overhead. From the triangle Earth's centre, station, satellite:
    ``lambda = arccos(R cos(el) / (R + h)) - el``. A spherical Earth: good to
    a fraction of a degree, which is all a map circle needs.
    """
    if altitude_km <= 0 or not 0 <= min_elevation_deg < 90:
        raise ValueError("need altitude_km > 0 and 0 <= min_elevation_deg < 90")
    el = math.radians(min_elevation_deg)
    r = earth_radius_km
    return math.degrees(math.acos(r * math.cos(el) / (r + altitude_km)) - el)


class _Packer:
    """Collects arrays into one buffer and records where each one sits."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.size = 0
        self.index: dict[str, dict] = {}

    def add(self, name: str, array: np.ndarray) -> None:
        a = np.ascontiguousarray(array)
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        pad = -self.size % 8
        if pad:
            self.chunks.append(b"\0" * pad)
            self.size += pad
        self.index[name] = {
            "dtype": a.dtype.name,
            "shape": list(a.shape),
            "offset": self.size,
            "bytes": a.nbytes,
        }
        self.chunks.append(a.tobytes())
        self.size += a.nbytes


def _finite_or_none(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def export_run(
    track: OrbitTrack,
    stations: Sequence[Station],
    result: ScheduleResult,
    out_dir: str | Path,
    options: ExportOptions | None = None,
    link_options: dict | None = None,
    title: str = "",
) -> dict:
    """Write ``run.json`` and ``run.bin`` into ``out_dir``; returns the JSON metadata."""
    opt = options or ExportOptions()
    link_options = link_options or {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_sat, n_t = track.valid.shape
    frames = np.arange(0, n_t, opt.frame_every)
    step_s = track.step_s
    res = result.resources
    pack = _Packer()

    # Earth-fixed positions in whole km, as int16: fine up to ~26,000 km altitude.
    r = links.itrs_positions(track, frames)
    if np.nanmax(np.abs(r)) >= 32_767:
        raise ValueError("positions beyond 32,767 km can't be stored as int16 km")
    pack.add("position_km", np.nan_to_num(np.rint(r), nan=0.0).astype(np.int16).transpose(1, 0, 2))

    # The Sun's direction in the same Earth-fixed frame, one unit vector per frame.
    mats = geometry.teme_to_itrs_matrices(track.t[frames])
    sun = geometry.rotate(mats, track.sun_teme_km[frames].astype(float))
    sun /= np.linalg.norm(sun, axis=1, keepdims=True)
    pack.add("sun_dir", sun.astype(np.float32))

    compute = np.clip(np.rint(res.compute_w[:, frames] / COMPUTE_UNIT_W), 0, 65_535)
    pack.add("compute_hw", compute.astype(np.uint16).T)
    soc = np.clip(np.rint(res.state_of_charge[:, frames] * SOC_STEPS), 0, 255)
    pack.add("soc", soc.astype(np.uint8).T)
    temp = res.temperature_c
    has_thermal = temp is not None
    if has_thermal:
        pack.add("temp_c", np.clip(np.rint(temp[:, frames]), -128, 127).astype(np.int8).T)

    flags = (
        track.valid[:, frames] * FLAG_VALID
        + track.sunlit[:, frames] * FLAG_SUNLIT
        + result.routed[:, frames] * FLAG_ROUTED
    ).astype(np.uint8)
    pack.add("flags", flags.T)

    # Link snapshots: laser links between satellites and ground links to stations.
    snap_steps = np.arange(0, n_t, opt.link_every)
    isl, isl_start, gnd, gnd_start = [], [0], [], [0]
    use_isl = link_options.get("links_per_satellite", links.DEFAULT_ISL_LINKS) > 0
    for k in snap_steps:
        snap = links.snapshot(track, int(k), stations, **link_options)
        if use_isl:
            isl.append(snap.isl_edges.astype(np.uint16))
        isl_start.append(isl_start[-1] + (len(snap.isl_edges) if use_isl else 0))
        gnd.append(snap.ground_edges.astype(np.uint16))
        gnd_start.append(gnd_start[-1] + len(snap.ground_edges))
    empty = np.zeros((0, 2), np.uint16)
    pack.add("isl_edges", np.concatenate(isl) if isl else empty)
    pack.add("isl_start", np.array(isl_start, np.uint32))
    pack.add("ground_edges", np.concatenate(gnd) if gnd else empty)
    pack.add("ground_start", np.array(gnd_start, np.uint32))

    # Jobs that were placed on a satellite, for the satellite panel.
    jobs = result.jobs
    placed = jobs[jobs.satellite >= 0].head(opt.max_jobs)
    status_code = {name: i for i, name in enumerate(STATUS_NAMES)}
    pack.add("job_satellite", placed.satellite.to_numpy(np.int32))
    for col in ["arrival_s", "start_s", "finish_s", "delivered_s", "deadline_s", "power_w"]:
        pack.add(f"job_{col}", placed[col].to_numpy(np.float32))
    pack.add("job_status", placed.status.map(status_code).to_numpy(np.uint8))

    # Coverage circles are drawn for a satellite at the fleet's median altitude.
    alt = track.alt_km[track.valid]
    coverage_alt = float(np.median(alt)) if alt.size else 550.0

    start = track.datetimes[0]
    timeline = result.timeline
    meta = {
        "format": FORMAT_VERSION,
        "title": title,
        "policy": result.policy,
        "start_utc": start.isoformat().replace("+00:00", "Z"),
        "end_utc": (start + timedelta(seconds=(n_t - 1) * step_s))
        .isoformat()
        .replace("+00:00", "Z"),
        "step_s": step_s,
        "frame_step_s": step_s * opt.frame_every,
        "frames": len(frames),
        "link_step_s": step_s * opt.link_every,
        "link_snapshots": len(snap_steps),
        "satellites": list(track.constellation.names),
        "coverage_altitude_km": coverage_alt,
        "stations": [
            {
                "name": s.name,
                "lat_deg": s.lat_deg,
                "lon_deg": s.lon_deg,
                "min_elevation_deg": s.min_elevation_deg,
                "coverage_deg": coverage_half_angle_deg(coverage_alt, s.min_elevation_deg),
            }
            for s in stations
        ],
        "has_thermal": has_thermal,
        "max_temp_c": None,
        "units": {
            "position_km": "km, Earth-fixed (ITRS)",
            "compute_hw": f"{COMPUTE_UNIT_W:.0f} W",
            "soc": f"1/{SOC_STEPS} of battery capacity",
            "temp_c": "degrees C",
        },
        "flags": {"valid": FLAG_VALID, "sunlit": FLAG_SUNLIT, "routed": FLAG_ROUTED},
        "status_names": STATUS_NAMES,
        "jobs_total": len(jobs),
        "jobs_exported": len(placed),
        "scorecard": result.scorecard(),
        "timeline": {
            col: [_finite_or_none(v) for v in timeline[col].to_numpy()] for col in timeline.columns
        },
        "arrays": pack.index,
    }
    if res.node is not None:
        meta["max_temp_c"] = res.node.system.max_temp_c
    (out / "run.bin").write_bytes(b"".join(pack.chunks))
    (out / "run.json").write_text(json.dumps(meta, separators=(",", ":"), default=_json_default))
    return meta


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"can't serialise {type(o).__name__}")


def load_run(out_dir: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read an exported run back (what the browser does, in Python, for tests)."""
    out = Path(out_dir)
    meta = json.loads((out / "run.json").read_text())
    buf = (out / "run.bin").read_bytes()
    arrays = {
        name: np.frombuffer(
            buf,
            dtype=np.dtype(a["dtype"]).newbyteorder("<"),
            offset=a["offset"],
            count=math.prod(a["shape"]),
        ).reshape(a["shape"])
        for name, a in meta["arrays"].items()
    }
    return meta, arrays

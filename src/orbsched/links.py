"""Communication links: ground-station contact windows, inter-satellite links and the
time-varying network they form.

Links here are purely geometric: a link exists when the two ends can see each
other within the configured limits. There is no link budget (signal strength,
data rate), no antenna or laser slew limits and no acquisition time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from orbsched import geometry
from orbsched.constellation import WGS72_RADIUS_KM, Constellation
from orbsched.propagate import OrbitTrack
from orbsched.stations import Station

SPEED_OF_LIGHT_KM_S = 299_792.458

# Starlink satellites carry three or four laser terminals.
DEFAULT_ISL_LINKS = 4
# Optical terminals in service are quoted at up to about 5,000 km.
DEFAULT_ISL_MAX_RANGE_KM = 5000.0
# Keep laser paths above the dense lower atmosphere (refraction, absorption, clouds).
DEFAULT_GRAZING_ALT_KM = 80.0


# --- Positions ------------------------------------------------------------------------


def itrs_positions(track: OrbitTrack, times: slice | Sequence[int] | None = None) -> np.ndarray:
    """Earth-fixed satellite positions (N, T', 3) for the selected time indices."""
    sel = slice(None) if times is None else times
    matrices = geometry.teme_to_itrs_matrices(track.t[sel])
    return geometry.rotate(matrices, track.r_teme_km[:, sel].astype(float))


# --- Ground contacts --------------------------------------------------------------------


def runs_2d(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of True along each row of a 2-D boolean array.

    Returns ``(rows, starts, stops)``, one entry per run, with half-open
    ``[start, stop)`` sample indices. Equivalent to calling ``eclipse.runs`` on
    every row, but vectorised.
    """
    mask = np.asarray(mask, dtype=bool)
    n_rows = mask.shape[0]
    padded = np.zeros((n_rows, mask.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    rows_on, starts = np.nonzero(np.diff(padded, axis=1) == 1)
    _, stops = np.nonzero(np.diff(padded, axis=1) == -1)
    return rows_on, starts, stops


def _reduce_runs(values: np.ndarray, rows, starts, stops, ufunc) -> np.ndarray:
    """Apply ``ufunc.reduce`` to each run's slice of a 2-D array."""
    if len(rows) == 0:
        return np.empty(0, dtype=values.dtype)
    n_t = values.shape[1]
    flat = np.append(values.ravel(), values.dtype.type(0))
    idx = np.empty(2 * len(rows), dtype=np.intp)
    idx[0::2] = rows * n_t + starts
    idx[1::2] = rows * n_t + stops
    return ufunc.reduceat(flat, idx)[0::2]


def station_visibility(
    track: OrbitTrack, station: Station, chunk: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Elevation (deg) and slant range (km) of every satellite from a station, each (N, T).

    Slant range is the straight-line distance from the station to the satellite.
    """
    n, n_t = track.r_teme_km.shape[:2]
    elevation = np.empty((n, n_t), dtype=np.float32)
    slant = np.empty((n, n_t), dtype=np.float32)
    matrices = geometry.teme_to_itrs_matrices(track.t)
    site, up = station.itrs_km, station.up
    for lo in range(0, n, chunk):
        r = geometry.rotate(matrices, track.r_teme_km[lo : lo + chunk].astype(float))
        elevation[lo : lo + chunk] = geometry.elevation_deg(r, site, up)
        slant[lo : lo + chunk] = np.linalg.norm(r - site, axis=-1)
    return elevation, slant


def ground_contacts(
    track: OrbitTrack, stations: Sequence[Station]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Every pass of every satellite over every station above the station's elevation mask.

    Returns ``(contacts, any_visible)``. ``contacts`` has one row per pass:
    station, satellite, start and end time, duration, peak elevation and the
    slant range at closest approach. ``clipped`` marks passes cut off by the
    window edges or by SGP4 errors, whose true length is unknown. Times are only
    as precise as the time step. ``any_visible`` is (N, T), True where a
    satellite is above the mask of at least one station.
    """
    times = pd.DatetimeIndex(track.t.utc_datetime())
    step_min = track.step_s / 60.0
    names = np.asarray(track.constellation.names)
    # Pad so that the window edges count as invalid neighbours of a pass.
    valid_padded = np.pad(track.valid, ((0, 0), (1, 1)))
    any_visible = np.zeros(track.valid.shape, dtype=bool)
    frames = []
    for station in stations:
        elevation, slant = station_visibility(track, station)
        visible = track.valid & (elevation >= station.min_elevation_deg)
        any_visible |= visible
        rows, starts, stops = runs_2d(visible)
        if len(rows) == 0:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "station": station.name,
                    "satellite": names[rows],
                    "sat_index": rows,
                    "start": times[starts],
                    "end": times[stops - 1],
                    "duration_min": (stops - starts) * step_min,
                    "max_elevation_deg": _reduce_runs(
                        np.where(visible, elevation, -90), rows, starts, stops, np.maximum
                    ),
                    "min_range_km": _reduce_runs(
                        np.where(visible, slant, np.inf), rows, starts, stops, np.minimum
                    ),
                    "clipped": ~valid_padded[rows, starts] | ~valid_padded[rows, stops + 1],
                }
            )
        )
    columns = [
        "station",
        "satellite",
        "sat_index",
        "start",
        "end",
        "duration_min",
        "max_elevation_deg",
        "min_range_km",
        "clipped",
    ]
    if not frames:
        return pd.DataFrame(columns=columns), any_visible
    contacts = pd.concat(frames, ignore_index=True)
    return contacts.sort_values(["start", "station"], kind="stable", ignore_index=True), any_visible


def contact_summary(track: OrbitTrack, contacts: pd.DataFrame, any_visible: np.ndarray):
    """Per satellite: number of contacts, total contact time and the longest gap with no
    station in view (the longest a satellite would have to hold data before downlink)."""
    step_min = track.step_s / 60.0
    rows, starts, stops = runs_2d(track.valid & ~any_visible)
    gap = np.zeros(len(track.constellation))
    np.maximum.at(gap, rows, (stops - starts) * step_min)
    gap[~track.valid.any(axis=1)] = np.nan
    per_sat = contacts.groupby("sat_index").agg(
        contacts=("station", "size"), contact_min=("duration_min", "sum")
    )
    out = pd.DataFrame(
        {
            "satellite": track.constellation.names,
            "valid_fraction": track.valid.mean(axis=1),
            "visible_fraction": any_visible.sum(axis=1) / np.maximum(track.valid.sum(axis=1), 1),
            "longest_gap_min": gap,
        }
    )
    out = out.join(per_sat, how="left").fillna({"contacts": 0, "contact_min": 0.0})
    out["contacts"] = out["contacts"].astype(int)
    return out[
        [
            "satellite",
            "valid_fraction",
            "contacts",
            "contact_min",
            "visible_fraction",
            "longest_gap_min",
        ]
    ]


# --- Inter-satellite links ----------------------------------------------------------------


def line_of_sight(
    a_km: np.ndarray, b_km: np.ndarray, grazing_alt_km: float = DEFAULT_GRAZING_ALT_KM
) -> np.ndarray:
    """True where the straight line between a and b stays above ``grazing_alt_km``.

    The Earth is treated as a sphere of equatorial radius, which makes the
    check slightly optimistic over the poles (the polar radius is 21 km less).
    """
    radius = geometry.WGS84_A_KM + grazing_alt_km
    return geometry.segment_clearance_km(a_km, b_km) > radius


# Satellites count as the same shell (and may link) when their inclinations and
# orbit radii are this close.
SHELL_INCLINATION_TOL_DEG = 1.0
SHELL_RADIUS_TOL_KM = 20.0
# Partners must be moving in roughly the same direction: the same plane or a
# neighbouring one, not a plane crossing at a steep angle.
MAX_HEADING_DIFF_DEG = 30.0
# How many nearest satellites to consider as partners for each one.
ISL_CANDIDATES = 48

# A satellite counts as operational when its shell is both crowded and spread round
# the Earth: at least this many satellites share its orbit (inclination within 1 deg,
# mean altitude within 5 km) and their orbit planes leave no gap in right ascension
# of the ascending node wider than this. Working shells fill many evenly spaced
# planes; satellites raising or lowering their orbit are spread thinly in altitude,
# and a fresh launch batch sits in one or a few planes.
OPERATIONAL_SHELL_MIN_SIZE = 100
OPERATIONAL_ALTITUDE_TOL_KM = 5.0
OPERATIONAL_MAX_RAAN_GAP_DEG = 60.0


def _shells(inclination_deg: np.ndarray, radius_km: np.ndarray) -> list[np.ndarray]:
    """Group satellites into shells: chains of satellites whose inclination and orbit
    radius are each within tolerance of a neighbour's."""
    features = np.stack(
        [inclination_deg / SHELL_INCLINATION_TOL_DEG, radius_km / SHELL_RADIUS_TOL_KM], axis=1
    )
    pairs = cKDTree(features).query_pairs(r=1.0, p=np.inf, output_type="ndarray")
    n = len(features)
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = csgraph.connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def isl_edges(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    links_per_satellite: int = DEFAULT_ISL_LINKS,
    max_range_km: float = DEFAULT_ISL_MAX_RANGE_KM,
    grazing_alt_km: float = DEFAULT_GRAZING_ALT_KM,
) -> tuple[np.ndarray, np.ndarray]:
    """Inter-satellite links at one instant, in a grid like real laser meshes.

    ``r_km`` and ``v_km_s`` are (N, 3) positions and velocities in one inertial
    frame, with NaN rows for satellites that failed to propagate. Each satellite
    looks for one partner in each of four directions: ahead, behind, right and
    left of its direction of travel (in that order; ``links_per_satellite``
    below 4 drops the last ones). A partner must be:

    - in the same shell (similar inclination and orbit radius),
    - heading the same way (same or neighbouring orbit plane),
    - in range and in line of sight above ``grazing_alt_km``,

    and the nearest such satellite in that direction. A pair is linked only when
    both satellites choose each other, so no satellite uses more than
    ``links_per_satellite`` terminals. Returns ``(edges, range_km)``, edges (M, 2)
    with ``i < j``.

    Satellites outside any shell (orbit raising or decaying) usually find no
    partner and stay off the mesh.
    """
    n = len(r_km)
    ok = np.flatnonzero(np.isfinite(r_km).all(axis=1) & np.isfinite(v_km_s).all(axis=1))
    empty = np.empty((0, 2), dtype=np.int64), np.empty(0)
    links_per_satellite = min(links_per_satellite, 4)
    if len(ok) < 2 or links_per_satellite < 1:
        return empty
    pts, vel = r_km[ok], v_km_s[ok]
    radius = np.linalg.norm(pts, axis=1)
    heading = vel / np.linalg.norm(vel, axis=1, keepdims=True)
    normal = np.cross(pts, vel)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    inclination = np.degrees(np.arccos(np.clip(normal[:, 2], -1, 1)))

    # Search for partners within each shell separately, so a dense neighbouring
    # shell can't crowd out a sparse shell's own satellites.
    parts = []
    for members in _shells(inclination, radius):
        if len(members) < 2:
            continue
        k = min(len(members), ISL_CANDIDATES + 1)
        dist, nbr = cKDTree(pts[members]).query(
            pts[members], k=k, distance_upper_bound=max_range_km
        )
        local_src = np.repeat(np.arange(len(members)), k)
        local_dst, dist = nbr.ravel(), dist.ravel()
        keep = (local_dst < len(members)) & (local_dst != local_src)
        parts.append((members[local_src[keep]], members[local_dst[keep]], dist[keep]))
    if not parts:
        return empty
    src, dst, dist = (np.concatenate(x) for x in zip(*parts, strict=True))
    keep = (
        (np.abs(inclination[src] - inclination[dst]) <= SHELL_INCLINATION_TOL_DEG)
        & (np.abs(radius[src] - radius[dst]) <= SHELL_RADIUS_TOL_KM)
        & (np.sum(heading[src] * heading[dst], axis=1) >= np.cos(np.radians(MAX_HEADING_DIFF_DEG)))
    )
    src, dst, dist = src[keep], dst[keep], dist[keep]
    keep = line_of_sight(pts[src], pts[dst], grazing_alt_km)
    src, dst, dist = src[keep], dst[keep], dist[keep]

    # Direction of each candidate in the source's frame: along-track vs cross-track.
    rel = pts[dst] - pts[src]
    along = np.sum(rel * heading[src], axis=1)
    cross = np.sum(rel * normal[src], axis=1)
    slot = np.where(
        np.abs(along) >= np.abs(cross),
        np.where(along >= 0, 0, 1),  # ahead, behind
        np.where(cross >= 0, 2, 3),  # right, left (relative to the orbit normal)
    )
    use = slot < links_per_satellite
    src, dst, dist, slot = src[use], dst[use], dist[use], slot[use]
    # Nearest candidate per (source, slot).
    order = np.lexsort((dist, slot, src))
    src, dst, slot = src[order], dst[order], slot[order]
    first = np.r_[True, (np.diff(src) != 0) | (np.diff(slot) != 0)]
    src, dst = src[first], dst[first]

    # Keep a pair only if both ends chose it.
    keys = np.minimum(src, dst) * n + np.maximum(src, dst)
    uniq, counts = np.unique(keys, return_counts=True)
    mutual = uniq[counts == 2]
    lo, hi = ok[mutual // n], ok[mutual % n]
    edges = np.stack([np.minimum(lo, hi), np.maximum(lo, hi)], axis=1)
    return edges, np.linalg.norm(r_km[edges[:, 0]] - r_km[edges[:, 1]], axis=1)


# --- The network graph ----------------------------------------------------------------------


@dataclass
class LinkSnapshot:
    """The network at one instant. Satellites are nodes 0..N-1, stations N..N+S-1."""

    time_index: int
    isl_edges: np.ndarray  # (M, 2) satellite indices
    isl_range_km: np.ndarray  # (M,)
    ground_edges: np.ndarray  # (K, 2) as (station index, satellite index)
    ground_range_km: np.ndarray  # (K,)
    hops_to_ground: np.ndarray  # (N,) links on the shortest path to any station; -1 if none
    path_km_to_ground: np.ndarray  # (N,) length of the shortest path to a station; inf if none

    @property
    def latency_ms(self) -> np.ndarray:
        """One-way light time along the shortest path to the ground (no processing delay)."""
        return self.path_km_to_ground / SPEED_OF_LIGHT_KM_S * 1000.0


def snapshot(
    track: OrbitTrack,
    time_index: int,
    stations: Sequence[Station],
    links_per_satellite: int = DEFAULT_ISL_LINKS,
    max_range_km: float = DEFAULT_ISL_MAX_RANGE_KM,
    grazing_alt_km: float = DEFAULT_GRAZING_ALT_KM,
) -> LinkSnapshot:
    """Build the network at one time step and find each satellite's route to the ground."""
    n, s = len(track.constellation), len(stations)
    r = itrs_positions(track, [time_index])[:, 0]
    # Links are chosen in the inertial frame, where velocities mean direction of travel.
    edges, rng = isl_edges(
        track.r_teme_km[:, time_index].astype(float),
        track.v_teme_km_s[:, time_index].astype(float),
        links_per_satellite,
        max_range_km,
        grazing_alt_km,
    )

    g_station, g_sat, g_range = [], [], []
    for k, st in enumerate(stations):
        el = geometry.elevation_deg(r, st.itrs_km, st.up)
        sats = np.flatnonzero(el >= st.min_elevation_deg)
        g_station.append(np.full(len(sats), k))
        g_sat.append(sats)
        g_range.append(np.linalg.norm(r[sats] - st.itrs_km, axis=1))
    g_station = np.concatenate(g_station) if s else np.empty(0, dtype=int)
    g_sat = np.concatenate(g_sat) if s else np.empty(0, dtype=int)
    g_range = np.concatenate(g_range) if s else np.empty(0)

    u = np.concatenate([edges[:, 0], g_sat])
    v = np.concatenate([edges[:, 1], n + g_station])
    w = np.concatenate([rng, g_range])
    graph = sparse.coo_matrix((w, (u, v)), shape=(n + s, n + s)).tocsr()
    if s:
        sources = np.arange(n, n + s)
        dist = csgraph.dijkstra(graph, directed=False, indices=sources, min_only=True)
        hops = csgraph.dijkstra(
            graph, directed=False, indices=sources, unweighted=True, min_only=True
        )
        # Searching from all stations at once means a route never needs to pass
        # through a second station (that station's own route would be shorter),
        # so stations don't act as relays. The final ground link counts as a hop.
        dist, hops = dist[:n], hops[:n]
    else:
        dist, hops = np.full(n, np.inf), np.full(n, np.inf)
    hops = np.where(np.isfinite(hops), hops, -1).astype(int)
    return LinkSnapshot(
        time_index, edges, rng, np.stack([g_station, g_sat], axis=1), g_range, hops, dist
    )


def _max_circular_gap_deg(angles_deg: np.ndarray) -> float:
    """Widest empty arc between angles on a circle."""
    a = np.sort(np.mod(angles_deg, 360.0))
    return float(np.max(np.diff(np.append(a, a[0] + 360.0))))


def operational_mask(
    constellation: Constellation,
    min_shell_size: int = OPERATIONAL_SHELL_MIN_SIZE,
    altitude_tol_km: float = OPERATIONAL_ALTITUDE_TOL_KM,
    inclination_tol_deg: float = SHELL_INCLINATION_TOL_DEG,
    max_raan_gap_deg: float = OPERATIONAL_MAX_RAAN_GAP_DEG,
) -> np.ndarray:
    """Which satellites sit in a working shell, and so are probably operational.

    Uses each element set's mean semi-major axis, inclination and right
    ascension of the ascending node (RAAN), which are steady over an orbit,
    unlike the instantaneous radius. A satellite is operational when the
    satellites within ``altitude_tol_km`` and ``inclination_tol_deg`` of it
    (itself included) number at least ``min_shell_size`` and their orbit planes
    leave no RAAN gap wider than ``max_raan_gap_deg``.

    This is a heuristic. It flags satellites being raised to or lowered from a
    shell (including early Starlink v1.0 satellites, which have no laser
    terminals) and fresh launch batches still in a few low planes, so network
    metrics can be reported for the working fleet.
    """
    if len(constellation) == 0:
        return np.zeros(0, dtype=bool)
    sats = constellation.satrecs
    # satrec.a is the mean semi-major axis in WGS72 Earth radii.
    altitude = np.array([s.a for s in sats]) * WGS72_RADIUS_KM - WGS72_RADIUS_KM
    inclination = np.degrees([s.inclo for s in sats])
    raan = np.degrees([s.nodeo for s in sats])
    features = np.stack([altitude / altitude_tol_km, inclination / inclination_tol_deg], axis=1)
    neighbours = cKDTree(features).query_ball_point(features, r=1.0, p=np.inf)
    return np.array(
        [
            len(nb) >= min_shell_size and _max_circular_gap_deg(raan[nb]) <= max_raan_gap_deg
            for nb in neighbours
        ]
    )


def network_timeseries(
    track: OrbitTrack,
    stations: Sequence[Station],
    every: int = 10,
    **link_options,
) -> tuple[pd.DataFrame, list[LinkSnapshot]]:
    """Snapshots of the network every ``every`` time steps, with one row of metrics each.

    Metrics: number of laser links, mean links per satellite, number of
    connected groups of satellites (ignoring stations) and the size of the
    largest, the share of satellites in direct contact with a station, the
    share with any route to the ground, and the median and 95th-percentile
    one-way latency to the ground among those with a route. The
    ``operational_*`` columns repeat the route share for satellites in a crowded
    shell only (see :func:`operational_mask`), leaving out satellites raising or
    lowering their orbits, which aren't meant to be on the mesh.
    """
    rows, snaps = [], []
    operational = operational_mask(track.constellation)
    times = track.t.utc_datetime()
    n = len(track.constellation)
    for i in range(0, len(track.t.tt), every):
        snap = snapshot(track, i, stations, **link_options)
        valid = track.valid[:, i]
        n_valid = max(int(valid.sum()), 1)
        isl = sparse.coo_matrix(
            (np.ones(len(snap.isl_edges)), (snap.isl_edges[:, 0], snap.isl_edges[:, 1])),
            shape=(n, n),
        )
        _, labels = csgraph.connected_components(isl, directed=False)
        groups = np.bincount(labels[valid]) if valid.any() else np.zeros(1, dtype=int)
        reachable = valid & (snap.hops_to_ground >= 0)
        latency = snap.latency_ms[reachable]
        op_valid = valid & operational
        rows.append(
            {
                "time": times[i],
                "isl_links": len(snap.isl_edges),
                "mean_links_per_sat": 2 * len(snap.isl_edges) / n_valid,
                "groups": int((groups > 0).sum()),
                "largest_group_frac": groups.max() / n_valid,
                "direct_contact_frac": (valid & (snap.hops_to_ground == 1)).sum() / n_valid,
                "routed_to_ground_frac": reachable.sum() / n_valid,
                "operational_sats": int(op_valid.sum()),
                "operational_routed_frac": (
                    (reachable & operational).sum() / op_valid.sum() if op_valid.any() else np.nan
                ),
                "median_latency_ms": np.median(latency) if len(latency) else np.nan,
                "p95_latency_ms": np.percentile(latency, 95) if len(latency) else np.nan,
            }
        )
        snaps.append(snap)
    return pd.DataFrame(rows), snaps


def save_snapshots(path, snaps: Sequence[LinkSnapshot]) -> None:
    """Store snapshots compactly in one ``.npz`` file (edge lists concatenated with offsets)."""

    def pack(attr):
        arrays = [getattr(s, attr) for s in snaps]
        return np.concatenate(arrays), np.cumsum([0] + [len(a) for a in arrays])

    isl, isl_off = pack("isl_edges")
    isl_rng, _ = pack("isl_range_km")
    gnd, gnd_off = pack("ground_edges")
    gnd_rng, _ = pack("ground_range_km")
    np.savez_compressed(
        path,
        time_index=np.array([s.time_index for s in snaps]),
        isl_edges=isl.astype(np.int32),
        isl_offsets=isl_off,
        isl_range_km=isl_rng.astype(np.float32),
        ground_edges=gnd.astype(np.int32),
        ground_offsets=gnd_off,
        ground_range_km=gnd_rng.astype(np.float32),
        hops_to_ground=np.stack([s.hops_to_ground for s in snaps]).astype(np.int16),
    )

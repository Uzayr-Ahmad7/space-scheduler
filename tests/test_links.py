import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from orbsched import geometry, links, propagate, walker_delta
from orbsched.constellation import Constellation
from orbsched.eclipse import runs
from orbsched.stations import Station
from tests.conftest import START

R = geometry.WGS84_A_KM
unit = arrays(float, 3, elements=st.floats(-1, 1)).filter(lambda v: np.linalg.norm(v) > 1e-3)


# --- Geometry -------------------------------------------------------------------------------


def test_elevation_straight_up_and_on_horizon():
    site = Station("eq", 0.0, 0.0)
    up = site.up
    assert geometry.elevation_deg(site.itrs_km + 550 * up, site.itrs_km, up) == pytest.approx(90)
    east = np.array([0.0, 1.0, 0.0])
    assert geometry.elevation_deg(site.itrs_km + 1000 * east, site.itrs_km, up) == pytest.approx(0)
    assert geometry.elevation_deg(site.itrs_km - 10 * up, site.itrs_km, up) == pytest.approx(-90)


def test_elevation_matches_east_north_up_frame():
    """Elevation computed from the local vertical agrees with an explicit ENU rotation."""
    lat, lon = np.radians(47.3), np.radians(8.5)
    site = Station("x", 47.3, 8.5, 0.4)
    target = np.array([4000.0, 900.0, 5600.0])
    rel = target - site.itrs_km
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    zenith = np.cross(east, north)
    expected = np.degrees(np.arctan2(rel @ zenith, np.hypot(rel @ north, rel @ east)))
    assert geometry.elevation_deg(target, site.itrs_km, site.up) == pytest.approx(expected)


def test_line_of_sight_simple_cases():
    a = np.array([R + 550, 0.0, 0.0])
    assert links.line_of_sight(a, np.array([R + 550, 500.0, 0.0]))
    assert not links.line_of_sight(a, -a)  # opposite sides of the Earth
    # Two satellites 90 degrees apart at 550 km: the chord dips to r/sqrt(2) < R.
    assert not links.line_of_sight(a, np.array([0.0, R + 550, 0.0]))


@given(u=unit, v=unit, alt_a=st.floats(300, 2000), alt_b=st.floats(300, 2000))
def test_line_of_sight_is_symmetric(u, v, alt_a, alt_b):
    a = (R + alt_a) * u / np.linalg.norm(u)
    b = (R + alt_b) * v / np.linalg.norm(v)
    assert links.line_of_sight(a, b) == links.line_of_sight(b, a)


@given(u=unit, v=unit, alt=st.floats(300, 2000))
def test_line_of_sight_matches_central_angle(u, v, alt):
    """Two satellites at the same altitude see each other iff their central angle is below
    2 * arccos((R + grazing) / r)."""
    r = R + alt
    a, b = r * u / np.linalg.norm(u), r * v / np.linalg.norm(v)
    angle = np.arccos(np.clip(a @ b / r**2, -1, 1))
    limit = 2 * np.arccos((R + links.DEFAULT_GRAZING_ALT_KM) / r)
    if abs(angle - limit) < 1e-6:
        return
    assert links.line_of_sight(a, b) == (angle < limit)


# --- Runs and contacts --------------------------------------------------------------------


@given(arrays(bool, st.tuples(st.integers(1, 6), st.integers(0, 60))))
def test_runs_2d_matches_1d_runs(mask):
    rows, starts, stops = links.runs_2d(mask)
    got = sorted(zip(rows.tolist(), starts.tolist(), stops.tolist(), strict=True))
    expected = sorted((i, r.start, r.stop) for i in range(len(mask)) for r in runs(mask[i]))
    assert got == expected


def _single_satellite(altitude=550.0, inclination=53.0, hours=3.0, step=10.0):
    c = walker_delta(1, 1, 0, inclination, altitude, START)
    return propagate(c, START, hours=hours, step_s=step)


def test_overhead_pass_has_expected_peak_and_length():
    """A station placed under the ground track sees a pass near 90 deg, lasting about as long as
    two-body geometry predicts for a 25 deg mask (~4.5 min at 550 km)."""
    track = _single_satellite()
    i = 400  # somewhere mid-window
    station = Station("under", float(track.lat_deg[0, i]), float(track.lon_deg[0, i]))
    contacts, visible = links.ground_contacts(track, [station])
    best = contacts.loc[contacts.max_elevation_deg.idxmax()]
    assert best.max_elevation_deg > 85
    r = np.linalg.norm(track.r_teme_km[0, i])
    mask = np.radians(25.0)
    half_angle = np.arccos(R * np.cos(mask) / r) - mask
    period_min = 2 * np.pi / np.linalg.norm(track.v_teme_km_s[0, i]) * r / 60
    expected_min = 2 * half_angle / (2 * np.pi) * period_min
    assert best.duration_min == pytest.approx(expected_min, abs=0.6)
    assert best.min_range_km == pytest.approx(r - np.linalg.norm(station.itrs_km), abs=15)
    assert visible.sum() * track.step_s / 60 == pytest.approx(contacts.duration_min.sum())


def test_contacts_respect_mask_and_window():
    track = _single_satellite(hours=24, step=30)
    station = Station("mid", 30.0, 10.0, min_elevation_deg=10.0)
    contacts, _ = links.ground_contacts(track, [station])
    assert len(contacts) > 0
    assert (contacts.max_elevation_deg >= 10.0).all()
    assert (contacts.start >= track.datetimes[0]).all()
    assert (contacts.end <= track.datetimes[-1]).all()
    assert (contacts.end >= contacts.start).all()


def test_high_latitude_station_never_sees_53_degree_shell():
    """At 550 km and a 25 deg mask a station sees about 8.5 deg of latitude past the ground
    track, so Svalbard (78 N) never sees a 53 deg orbit."""
    track = _single_satellite(hours=24, step=60)
    contacts, _ = links.ground_contacts(track, [Station("Svalbard", 78.23, 15.41)])
    assert contacts.empty


def test_contacts_with_decayed_satellite_are_clipped(sample_track):
    i = sample_track.constellation.names.index("SAMPLE-REENTRY")
    lat, lon = sample_track.lat_deg[i], sample_track.lon_deg[i]
    last = np.flatnonzero(sample_track.valid[i])[-1]
    station = Station("under", float(lat[last]), float(lon[last]), min_elevation_deg=0.0)
    contacts, _ = links.ground_contacts(sample_track, [station])
    final = contacts[contacts.satellite == "SAMPLE-REENTRY"].iloc[-1]
    assert final.clipped


def test_contact_summary_gap(walker_track):
    stations = [Station("A", 0.0, 0.0), Station("B", -30.0, 120.0)]
    contacts, visible = links.ground_contacts(walker_track, stations)
    summary = links.contact_summary(walker_track, contacts, visible)
    assert len(summary) == 24
    assert (
        summary.contacts
        == contacts.groupby("sat_index").size().reindex(range(24), fill_value=0).to_numpy()
    ).all()
    assert (summary.longest_gap_min > 0).all()
    assert (summary.longest_gap_min <= 24 * 60).all()


# --- Inter-satellite links and the graph -------------------------------------------------


@pytest.fixture(scope="module")
def shell():
    """Starlink shell 1 for one hour."""
    c = walker_delta(1584, 72, 17, 53.0, 550.0, START)
    return propagate(c, START, hours=1, step_s=60)


def _state(track, t=0):
    return track.r_teme_km[:, t], track.v_teme_km_s[:, t]


def _ring(angles_deg, inclination_deg=0.0, alt_km=550.0):
    """Positions and velocities of satellites on one circular orbit."""
    u = np.radians(np.asarray(angles_deg, dtype=float))
    inc = np.radians(inclination_deg)
    radius = R + alt_km
    speed = np.sqrt(398600.4418 / radius)
    x_hat = np.array([1.0, 0.0, 0.0])
    y_hat = np.array([0.0, np.cos(inc), np.sin(inc)])
    r = radius * (np.cos(u)[:, None] * x_hat + np.sin(u)[:, None] * y_hat)
    v = speed * (-np.sin(u)[:, None] * x_hat + np.cos(u)[:, None] * y_hat)
    return r, v


def test_isl_degree_range_and_line_of_sight(shell):
    r, v = _state(shell)
    edges, rng = links.isl_edges(r, v, links_per_satellite=4, max_range_km=5000)
    degree = np.bincount(edges.ravel(), minlength=len(r))
    assert degree.max() <= 4
    assert (edges[:, 0] < edges[:, 1]).all()
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert (rng <= 5000).all()
    assert np.allclose(rng, np.linalg.norm(r[edges[:, 0]] - r[edges[:, 1]], axis=1))
    assert links.line_of_sight(r[edges[:, 0]], r[edges[:, 1]]).all()


def test_isl_walker_shell_forms_a_grid(shell):
    """A clean Walker shell links almost every satellite to its four grid neighbours."""
    r, v = _state(shell)
    edges, _ = links.isl_edges(r, v)
    degree = np.bincount(edges.ravel(), minlength=len(r))
    assert degree.min() >= 2
    assert np.mean(degree == 4) > 0.5


def test_isl_respects_short_range_limit(shell):
    r, v = _state(shell)
    edges, rng = links.isl_edges(r, v, links_per_satellite=4, max_range_km=200)
    assert (rng <= 200).all()
    assert len(edges) < len(links.isl_edges(r, v, 4, 5000)[0])


def test_isl_links_ahead_and_behind_in_plane():
    r, v = _ring([0, 3, 0, -3, 6])
    r[2] = v[2] = np.nan
    edges, _ = links.isl_edges(r, v, links_per_satellite=2)
    assert 2 not in edges
    assert {tuple(e) for e in edges} == {(0, 1), (0, 3), (1, 4)}


def test_isl_never_links_different_shells():
    """Satellites from other shells are close by but never partners."""
    r1, v1 = _ring(np.arange(0, 360, 4), inclination_deg=53.0, alt_km=550.0)
    r2, v2 = _ring(np.arange(1, 360, 4), inclination_deg=53.0, alt_km=600.0)
    r3, v3 = _ring(np.arange(2, 360, 4), inclination_deg=70.0, alt_km=550.0)
    r, v = np.vstack([r1, r2, r3]), np.vstack([v1, v2, v3])
    shell_of = np.repeat([0, 1, 2], [len(r1), len(r2), len(r3)])
    edges, _ = links.isl_edges(r, v)
    assert len(edges)
    assert (shell_of[edges[:, 0]] == shell_of[edges[:, 1]]).all()
    # Each ring is one chain: every satellite has a partner ahead and behind.
    assert (np.bincount(edges.ravel(), minlength=len(r)) == 2).all()


def test_isl_zero_links():
    r, v = _ring([0, 3, 6])
    edges, rng = links.isl_edges(r, v, links_per_satellite=0)
    assert edges.shape == (0, 2) and rng.shape == (0,)


def test_snapshot_routes_follow_laser_links(shell):
    stations = [Station("Equator", 0.0, 0.0)]
    snap = links.snapshot(shell, 0, stations)
    direct = set(snap.ground_edges[:, 1].tolist())
    assert direct and all(snap.hops_to_ground[i] == 1 for i in direct)
    # A satellite's hop count is one more than its best neighbour's.
    adj = {i: set() for i in range(len(shell.constellation))}
    for a, b in snap.isl_edges:
        adj[a].add(b)
        adj[b].add(a)
    for i, h in enumerate(snap.hops_to_ground):
        if h > 1:
            assert (
                min(snap.hops_to_ground[j] for j in adj[i] if snap.hops_to_ground[j] > 0) == h - 1
            )
    reachable = snap.hops_to_ground > 0
    assert (snap.latency_ms[reachable] > 0).all()
    # Light can't beat the straight line to the station.
    r = links.itrs_positions(shell, [0])[:, 0]
    straight = np.linalg.norm(r - stations[0].itrs_km, axis=1)
    assert (snap.path_km_to_ground[reachable] >= straight[reachable] - 1e-6).all()


def test_no_stations_means_no_routes(shell):
    snap = links.snapshot(shell, 0, [])
    assert (snap.hops_to_ground == -1).all()


def test_network_timeseries_connected_shell(shell):
    series, snaps = links.network_timeseries(shell, [Station("Equator", 0.0, 0.0)], every=30)
    assert len(series) == len(snaps) == 3
    assert (series.groups == 1).all()  # the whole shell is one connected mesh
    assert (series.routed_to_ground_frac == 1.0).all()
    assert (series.operational_sats == len(shell.constellation)).all()
    assert (series.operational_routed_frac == 1.0).all()
    assert (series.direct_contact_frac < 0.1).all()
    assert (series.median_latency_ms.between(3, 60)).all()


def test_save_snapshots_round_trip(shell, tmp_path):
    _, snaps = links.network_timeseries(shell, [Station("Equator", 0.0, 0.0)], every=30)
    links.save_snapshots(tmp_path / "g.npz", snaps)
    data = np.load(tmp_path / "g.npz")
    off = data["isl_offsets"]
    assert np.array_equal(data["isl_edges"][off[1] : off[2]], snaps[1].isl_edges)
    assert data["hops_to_ground"].shape == (3, len(shell.constellation))


def test_isl_links_disabled_leaves_only_direct_routes(shell):
    series, _ = links.network_timeseries(
        shell, [Station("Equator", 0.0, 0.0)], every=60, links_per_satellite=0
    )
    row = series.iloc[0]
    assert row.isl_links == 0
    assert row.routed_to_ground_frac == pytest.approx(row.direct_contact_frac)


def _decaying(n=30):
    """Satellites spread thinly between 330 and 440 km, like ones being deorbited."""
    parts = [walker_delta(1, 1, 0, 53.0, 330.0 + 110.0 * k / n, START) for k in range(n)]
    return Constellation(tuple(f"DECAY-{k}" for k in range(n)), tuple(p.satrecs[0] for p in parts))


def _combine(*constellations):
    return Constellation(
        sum((c.names for c in constellations), ()),
        sum((c.satrecs for c in constellations), ()),
    )


def test_operational_mask_separates_shells_from_stragglers():
    shell_a = walker_delta(400, 20, 1, 53.0, 550.0, START)
    shell_b = walker_delta(120, 12, 1, 97.6, 560.0, START)
    tiny = walker_delta(40, 4, 1, 70.0, 570.0, START)
    low = walker_delta(300, 20, 1, 43.0, 350.0, START)  # crowded and spread, but too low
    mask = links.operational_mask(_combine(shell_a, shell_b, tiny, _decaying(), low))
    assert mask[:520].all()
    assert not mask[520:].any()


def test_operational_mask_rejects_a_descending_stream():
    """Hundreds of satellites spread evenly from 400 to 500 km never look like a shell."""
    stream = _combine(*(walker_delta(3, 3, 0, 53.0, 400.0 + k / 3, START) for k in range(300)))
    assert not links.operational_mask(stream).any()


def test_operational_mask_keeps_shell_edges():
    """Satellites a few km off their shell's altitude still belong to it."""
    shell = walker_delta(400, 20, 1, 53.0, 550.0, START)
    edge = walker_delta(20, 20, 1, 53.0, 554.0, START)
    assert links.operational_mask(_combine(shell, edge)).all()


def test_operational_mask_empty():
    assert links.operational_mask(Constellation((), ())).shape == (0,)


def test_network_metrics_exclude_decaying_satellites():
    c = _combine(walker_delta(1584, 72, 17, 53.0, 550.0, START), _decaying())
    track = propagate(c, START, hours=0.5, step_s=60)
    series, _ = links.network_timeseries(track, [Station("Equator", 0.0, 0.0)], every=30)
    assert (series.operational_sats == 1584).all()
    assert (series.operational_routed_frac == 1.0).all()
    # Stragglers never join the shell's mesh, so most have no route.
    assert (series.routed_to_ground_frac < 1.0).all()

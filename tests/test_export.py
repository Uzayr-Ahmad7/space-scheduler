"""The dashboard export: what the browser reads must match the simulation."""

import json
import re
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from orbsched import export, links, power, propagate, scheduler, thermal, walker_delta
from orbsched.cli import WEB_DIR, dashboard_server, main
from orbsched.stations import BUILTIN_STATIONS
from tests.conftest import START

POWER = power.PowerSystem()
HEAT = thermal.ThermalSystem()


@pytest.fixture(scope="module")
def track():
    return propagate(walker_delta(36, 6, 1, 53.0, 550.0, START), START, hours=3, step_s=60)


@pytest.fixture(scope="module")
def result(track):
    routed = scheduler.route_mask(track, BUILTIN_STATIONS, every=10)
    jobs = scheduler.generate_jobs(scheduler.Workload(jobs_per_hour=300), hours=3, seed=2)
    return scheduler.greedy_schedule(track, jobs, routed, POWER, HEAT)


@pytest.fixture(scope="module")
def exported(track, result, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    meta = export.export_run(track, BUILTIN_STATIONS, result, out, title="test run")
    return out, meta, *export.load_run(out)


def test_arrays_are_aligned_and_fill_the_file(exported):
    out, meta, _, _ = exported
    size = (out / "run.bin").stat().st_size
    ends = []
    for a in meta["arrays"].values():
        assert a["offset"] % 8 == 0
        assert a["bytes"] == np.dtype(a["dtype"]).itemsize * int(np.prod(a["shape"]))
        ends.append(a["offset"] + a["bytes"])
    assert max(ends) == size
    # Plain JSON (no NaN), so browsers can parse it.
    json.loads((out / "run.json").read_text(), parse_constant=pytest.fail)


def test_satellite_state_round_trips(track, result, exported):
    _, meta, back, arrays = exported
    n, t = track.valid.shape
    assert back["frames"] == t and meta["satellites"] == list(track.constellation.names)
    r = links.itrs_positions(track).transpose(1, 0, 2)
    assert np.abs(arrays["position_km"] - r).max() <= 0.5 + 1e-6
    # Altitude from the stored positions is about 550 km (spherical Earth, oblate shell).
    alt = np.linalg.norm(arrays["position_km"].astype(float), axis=2) - 6371.0
    assert np.all((alt > 520) & (alt < 590))
    res = result.resources
    np.testing.assert_allclose(arrays["compute_hw"] * 100.0, res.compute_w.T, atol=50 + 1e-6)
    np.testing.assert_allclose(arrays["soc"] / 200.0, res.state_of_charge.T, atol=0.0025 + 1e-9)
    np.testing.assert_allclose(arrays["temp_c"], res.temperature_c.T, atol=0.5 + 1e-6)
    f = arrays["flags"]
    assert np.array_equal(f & export.FLAG_SUNLIT > 0, track.sunlit.T)
    assert np.array_equal(f & export.FLAG_ROUTED > 0, result.routed.T)
    assert np.array_equal(f & export.FLAG_VALID > 0, track.valid.T)
    assert back["max_temp_c"] == HEAT.max_temp_c


def test_sun_direction_matches_the_sunlit_flags(track, exported):
    # Satellites on the Sun's side of the Earth are always in sunlight.
    _, _, _, arrays = exported
    sun, pos = arrays["sun_dir"], arrays["position_km"].astype(float)
    np.testing.assert_allclose(np.linalg.norm(sun, axis=1), 1.0, atol=1e-5)
    day_side = np.einsum("tnk,tk->tn", pos, sun) > 0
    assert (arrays["flags"][day_side] & export.FLAG_SUNLIT).all()


def test_link_snapshots_index_real_satellites_and_stations(track, exported):
    _, meta, _, arrays = exported
    n_snap = meta["link_snapshots"]
    assert n_snap == len(range(0, track.valid.shape[1], 10))
    for kind, upper in [("isl", len(track.constellation)), ("ground", len(BUILTIN_STATIONS))]:
        start, edges = arrays[f"{kind}_start"], arrays[f"{kind}_edges"]
        assert len(start) == n_snap + 1 and start[-1] == len(edges)
        assert np.all(np.diff(start.astype(int)) >= 0)
        assert edges[:, 0].max() < upper
    assert arrays["isl_edges"].max() < len(track.constellation)
    assert arrays["ground_edges"][:, 1].max() < len(track.constellation)
    snap = links.snapshot(track, 10, BUILTIN_STATIONS)
    got = arrays["isl_edges"][arrays["isl_start"][1] : arrays["isl_start"][2]]
    assert {tuple(e) for e in got} == {tuple(e) for e in snap.isl_edges}


def test_jobs_and_timeline_match(result, exported):
    _, meta, _, arrays = exported
    placed = result.jobs[result.jobs.satellite >= 0]
    assert meta["jobs_exported"] == len(placed) == len(arrays["job_satellite"])
    np.testing.assert_array_equal(arrays["job_satellite"], placed.satellite)
    names = [meta["status_names"][c] for c in arrays["job_status"]]
    assert names == list(placed.status)
    assert meta["timeline"]["waiting"] == list(result.timeline.waiting)
    assert meta["scorecard"]["on_time"] == result.scorecard()["on_time"]


def test_frames_can_be_thinned_and_thermal_is_optional(track, tmp_path):
    routed = np.ones(track.valid.shape, dtype=bool)
    jobs = scheduler.generate_jobs(scheduler.Workload(jobs_per_hour=50), hours=3, seed=1)
    res = scheduler.greedy_schedule(track, jobs, routed, POWER, None)
    meta = export.export_run(
        track,
        BUILTIN_STATIONS,
        res,
        tmp_path,
        export.ExportOptions(frame_every=5),
        link_options={"links_per_satellite": 0},
    )
    meta, arrays = export.load_run(tmp_path)
    assert meta["frames"] == len(range(0, track.valid.shape[1], 5))
    assert meta["frame_step_s"] == pytest.approx(300, abs=1e-3)
    assert arrays["position_km"].shape == (meta["frames"], len(track.constellation), 3)
    assert "temp_c" not in arrays and not meta["has_thermal"]
    assert len(arrays["isl_edges"]) == 0


@pytest.mark.parametrize("alt", [350.0, 550.0, 1200.0])
@pytest.mark.parametrize("min_el", [0.0, 10.0, 25.0, 40.0])
def test_coverage_edge_is_seen_at_exactly_the_minimum_elevation(alt, min_el):
    from orbsched import geometry

    lam = np.radians(export.coverage_half_angle_deg(alt, min_el))
    r = export.MEAN_EARTH_RADIUS_KM
    up = np.array([0.0, 0.0, 1.0])
    site = r * up
    edge = (r + alt) * np.array([np.sin(lam), 0.0, np.cos(lam)])
    inside = (r + alt) * np.array([np.sin(0.9 * lam), 0.0, np.cos(0.9 * lam)])
    outside = (r + alt) * np.array([np.sin(1.1 * lam), 0.0, np.cos(1.1 * lam)])
    assert geometry.elevation_deg(edge, site, up) == pytest.approx(min_el, abs=1e-9)
    assert geometry.elevation_deg(inside, site, up) > min_el
    assert geometry.elevation_deg(outside, site, up) < min_el


def test_coverage_radius_for_a_starlink_like_shell():
    # 550 km and a 25 deg mask: a footprint about 940 km in radius on the ground.
    lam = export.coverage_half_angle_deg(550.0, 25.0)
    assert np.radians(lam) * export.MEAN_EARTH_RADIUS_KM == pytest.approx(940, abs=15)
    with pytest.raises(ValueError):
        export.coverage_half_angle_deg(550.0, 90.0)


def test_stations_carry_their_coverage(exported):
    _, meta, _, _ = exported
    assert meta["coverage_altitude_km"] == pytest.approx(550, abs=15)
    for st, src in zip(meta["stations"], BUILTIN_STATIONS, strict=True):
        assert st["min_elevation_deg"] == src.min_elevation_deg
        expected = export.coverage_half_angle_deg(
            meta["coverage_altitude_km"], src.min_elevation_deg
        )
        assert st["coverage_deg"] == pytest.approx(expected)


def test_options_are_validated():
    with pytest.raises(ValueError):
        export.ExportOptions(frame_every=0)


# --- The web page and the dashboard command -----------------------------------------


def test_web_page_references_files_that_exist():
    html = (WEB_DIR / "index.html").read_text()
    for ref in re.findall(r'(?:src|href)="([^"]+)"', html) + ["vendor/three.module.min.js"]:
        assert (WEB_DIR / ref).exists(), ref
    app = (WEB_DIR / "app.js").read_text()
    for ref in re.findall(r'from "(\./[^"]+)"', app):
        assert (WEB_DIR / ref).exists(), ref
    assert (WEB_DIR / "data" / "land.json").exists()
    # Every array the page reads is one the exporter writes.
    used = set(re.findall(r"arrays\.(\w+)", app))
    written = {"position_km", "sun_dir", "compute_hw", "soc", "temp_c", "flags", "isl_edges",
               "isl_start", "ground_edges", "ground_start", "job_satellite", "job_arrival_s",
               "job_start_s", "job_finish_s", "job_delivered_s", "job_deadline_s", "job_power_w",
               "job_status"}  # fmt: skip
    assert used <= written


def test_dashboard_server_serves_page_and_run(exported):
    out, _, _, _ = exported
    server = dashboard_server(WEB_DIR, Path(out), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert b"Orbital Compute Scheduler" in r.read()
        with urllib.request.urlopen(f"{base}/run/run.json") as r:
            assert json.loads(r.read())["title"] == "test run"
        with urllib.request.urlopen(f"{base}/run/run.bin") as r:
            assert len(r.read()) == (out / "run.bin").stat().st_size
    finally:
        server.shutdown()
        server.server_close()


def test_schedule_command_exports_for_the_dashboard(tmp_path, capsys):
    dash = tmp_path / "dash"
    args = ["schedule", "--source", "walker", "--walker", "53:36/6/1", "--start"]
    args += ["2026-12-20T00:00Z", "--hours", "2", "--jobs-per-hour", "100"]
    args += ["--out", str(tmp_path / "out"), "--export", str(dash), "--frame-every", "2"]
    assert main(args) == 0
    meta, arrays = export.load_run(dash)
    assert meta["frames"] == 61 and meta["title"].startswith("36 satellites (Walker 53°")
    assert "orbsched dashboard" in capsys.readouterr().out


def test_dashboard_command_explains_a_missing_run(tmp_path):
    with pytest.raises(SystemExit, match="No exported run"):
        main(["dashboard", str(tmp_path), "--no-browser"])

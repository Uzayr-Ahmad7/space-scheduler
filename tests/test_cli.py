import pandas as pd
import pytest

from orbsched.cli import main
from tests.conftest import DATA


def test_orbits_command_with_walker_shell(tmp_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "orbits",
            "--source",
            "walker",
            "--walker",
            "53:24/6/1",
            "--start",
            "2026-10-29T00:00Z",
            "--hours",
            "6",
            "--step",
            "120",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    for name in [
        "eclipse_summary.csv",
        "ground_tracks.png",
        "sunlit_snapshot.png",
        "eclipse_vs_beta.png",
    ]:
        assert (out / name).stat().st_size > 0, name
    assert len(pd.read_csv(out / "eclipse_summary.csv")) == 24
    assert "Propagated 24" in capsys.readouterr().out


def test_orbits_command_with_omm_file(tmp_path, capsys):
    code = main(
        [
            "orbits",
            "--source",
            "file",
            "--file",
            str(DATA / "starlink_sample.csv"),
            "--start",
            "2026-10-29T00:00Z",
            "--hours",
            "3",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "1 satellites had SGP4 errors" in printed
    assert "Warning" not in printed


@pytest.mark.parametrize("pattern", ["53-1584/72/17", "53:1584/72", "x:1/1/0"])
def test_malformed_walker_is_a_usage_error(pattern, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["orbits", "--source", "walker", "--walker", pattern])
    assert exc.value.code == 2
    assert "i:total/planes/phasing" in capsys.readouterr().err


def test_invalid_walker_geometry_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit, match="multiple of planes"):
        main(["orbits", "--source", "walker", "--walker", "53:10/3/0", "--out", str(tmp_path)])


@pytest.mark.parametrize("limit", ["0", "-3"])
def test_limit_below_one_is_rejected(limit, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["orbits", "--source", "walker", "--limit", limit])
    assert exc.value.code == 2


def test_all_invalid_satellites_reports_clearly(tmp_path, capsys):
    # The sample re-entry satellite stops propagating within its first hour.
    code = main(
        [
            "orbits",
            "--source",
            "file",
            "--file",
            str(DATA / "reentry_only.csv"),
            "--start",
            "2026-10-29T06:00Z",
            "--hours",
            "1",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 1
    printed = capsys.readouterr().out
    assert "No satellite propagated cleanly" in printed
    assert "nan" not in printed


def test_celestrak_failure_without_cache_is_a_one_line_error(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("certificate verify failed")

    monkeypatch.setattr("orbsched.constellation.https_urlopen", refuse)
    with pytest.raises(SystemExit, match="Could not load CelesTrak group 'starlink'"):
        main(
            [
                "orbits",
                "--source",
                "celestrak",
                "--cache-dir",
                str(tmp_path / "cache"),
                "--out",
                str(tmp_path / "out"),
            ]
        )


def test_links_command_with_walker_shell(tmp_path, capsys):
    out = tmp_path / "links"
    code = main(
        [
            "links",
            "--source",
            "walker",
            "--walker",
            "53:72/6/1",
            "--start",
            "2026-12-17T00:00Z",
            "--hours",
            "2",
            "--step",
            "60",
            "--graph-step",
            "1800",
            "--save-graph",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    for name in [
        "contacts.csv",
        "contact_summary.csv",
        "network_timeseries.csv",
        "network_map.png",
        "network_over_time.png",
        "network.npz",
    ]:
        assert (out / name).stat().st_size > 0, name
    assert len(pd.read_csv(out / "network_timeseries.csv")) == 5
    printed = capsys.readouterr().out
    assert "No passes above the mask at:" in printed and "Svalbard" in printed


def test_links_command_with_station_file_and_mask(tmp_path, capsys):
    stations = tmp_path / "s.csv"
    stations.write_text("name,lat_deg,lon_deg\nEquator,0,0\n")
    code = main(
        [
            "links",
            "--source",
            "walker",
            "--walker",
            "53:72/6/1",
            "--start",
            "2026-12-17T00:00Z",
            "--hours",
            "1",
            "--stations",
            str(stations),
            "--min-elevation",
            "10",
            "--isl-links",
            "0",
            "--out",
            str(tmp_path / "o"),
        ]
    )
    assert code == 0
    contacts = pd.read_csv(tmp_path / "o" / "contacts.csv")
    assert set(contacts.station) <= {"Equator"}
    assert (contacts.max_elevation_deg >= 10).all()


def test_links_command_bad_station_file(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("name,lat\nX,1\n")
    with pytest.raises(SystemExit, match="Could not read stations"):
        main(["links", "--source", "walker", "--stations", str(bad), "--out", str(tmp_path)])


def test_power_command_with_walker_shell(tmp_path, capsys):
    out = tmp_path / "power"
    code = main(
        [
            "power",
            "--source",
            "walker",
            "--walker",
            "53:24/6/1",
            "--start",
            "2026-12-20T00:00Z",
            "--hours",
            "6",
            "--compute-load",
            "6000",
            "--save-timeseries",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    for name in ["power_summary.csv", "power_timeline.png", "compute_vs_beta.png", "power.npz"]:
        assert (out / name).stat().st_size > 0, name
    summary = pd.read_csv(out / "power_summary.csv")
    assert len(summary) == 24
    printed = capsys.readouterr().out
    assert "Sustainable compute per satellite" in printed
    assert "With 6.00 kW of compute asked" in printed
    assert "Radiator: 16 m^2" in printed
    assert {"thermal_limit_w", "max_temp_c", "power_limit_w"} <= set(summary.columns)
    assert summary.max_temp_c.max() <= 45.0 + 1e-6


def test_power_command_without_thermal(tmp_path, capsys):
    code = main(
        [
            "power",
            "--source",
            "walker",
            "--walker",
            "53:24/6/1",
            "--start",
            "2026-12-20T00:00Z",
            "--hours",
            "3",
            "--no-thermal",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert "Radiator" not in capsys.readouterr().out
    assert "thermal_limit_w" not in pd.read_csv(tmp_path / "power_summary.csv").columns


def test_power_command_refuses_steps_too_long_for_thermal(tmp_path):
    with pytest.raises(SystemExit, match="too long for the thermal model"):
        main(
            [
                "power",
                "--source",
                "walker",
                "--walker",
                "53:24/6/1",
                "--hours",
                "3",
                "--step",
                "900",
                "--out",
                str(tmp_path),
            ]
        )


def test_power_command_rejects_bad_system(tmp_path):
    with pytest.raises(SystemExit, match="Invalid power system"):
        main(["power", "--source", "walker", "--min-soc", "1.5", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="Invalid thermal system"):
        main(["power", "--source", "walker", "--radiator-area", "0", "--out", str(tmp_path)])


def test_schedule_command_with_walker_shell(tmp_path, capsys):
    import json

    out = tmp_path / "schedule"
    code = main(
        [
            "schedule",
            "--source",
            "walker",
            "--walker",
            "53:72/6/1",
            "--start",
            "2026-12-20T00:00Z",
            "--hours",
            "3",
            "--jobs-per-hour",
            "500",
            "--seed",
            "7",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    for name in ["jobs.csv", "schedule_timeline.csv", "scorecard.json", "schedule.png"]:
        assert (out / name).stat().st_size > 0, name
    card = json.loads((out / "scorecard.json").read_text())
    jobs = pd.read_csv(out / "jobs.csv")
    assert card["jobs"] == len(jobs)
    assert 0 <= card["on_time_frac"] <= 1
    printed = capsys.readouterr().out
    assert "On time:" in printed and "Routes to the ground" in printed


def test_schedule_command_rejects_bad_workload(tmp_path):
    with pytest.raises(SystemExit, match="Invalid workload"):
        main(["schedule", "--source", "walker", "--jobs-per-hour", "-5", "--out", str(tmp_path)])


def test_schedule_command_compares_both_policies(tmp_path, capsys):
    pytest.importorskip("ortools")
    out = tmp_path / "compare"
    args = ["schedule", "--source", "walker", "--walker", "53:36/6/1"]
    args += ["--start", "2026-12-20T00:00Z", "--hours", "2", "--jobs-per-hour", "100"]
    args += ["--policy", "all", "--plan-time-limit", "1", "--out", str(out)]
    assert main(args) == 0
    for policy in ["greedy", "greedy-delivery", "cpsat"]:
        assert (out / policy / "scorecard.json").stat().st_size > 0
    assert (out / "cpsat" / "plans.csv").stat().st_size > 0
    comparison = pd.read_csv(out / "comparison.csv", index_col=0)
    assert {"greedy", "greedy-delivery", "cpsat"} <= set(comparison.columns)
    assert "cpsat" in capsys.readouterr().out


def test_schedule_command_explains_missing_ortools(tmp_path, monkeypatch):
    from orbsched import cpsat

    monkeypatch.setattr(cpsat, "cp_model", None)
    with pytest.raises(SystemExit, match="OR-Tools"):
        main(["schedule", "--source", "walker", "--policy", "cpsat", "--out", str(tmp_path)])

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

    monkeypatch.setattr("orbsched.constellation._https_urlopen", refuse)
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

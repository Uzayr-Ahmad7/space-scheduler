import pandas as pd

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

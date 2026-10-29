import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from orbsched.eclipse import eclipse_summary, runs, sunlit_fraction_over_time

bool_arrays = arrays(bool, st.integers(0, 200))


def test_runs_simple():
    found = runs(np.array([1, 1, 0, 0, 1, 0, 1], dtype=bool))
    assert [(r.start, r.stop) for r in found] == [(0, 2), (4, 5), (6, 7)]
    assert [r.complete for r in found] == [False, True, False]


def test_runs_rejects_2d():
    with pytest.raises(ValueError):
        runs(np.zeros((2, 2), dtype=bool))


@given(bool_arrays)
def test_runs_reconstruct_the_mask(mask):
    rebuilt = np.zeros_like(mask)
    for r in runs(mask):
        rebuilt[r.start : r.stop] = True
    assert np.array_equal(rebuilt, mask)


@given(bool_arrays)
def test_runs_are_maximal_sorted_and_disjoint(mask):
    found = runs(mask)
    for a, b in zip(found, found[1:], strict=False):
        assert a.stop < b.start  # a gap of at least one False between runs
    for r in found:
        assert r.stop > r.start
        assert r.start == 0 or not mask[r.start - 1]
        assert r.stop == len(mask) or not mask[r.stop]
        assert r.clipped_start == (r.start == 0)
        assert r.clipped_stop == (r.stop == len(mask))


def test_summary_for_walker_shell(walker_track):
    df = eclipse_summary(walker_track)
    assert len(df) == 24
    assert (df.valid_fraction == 1.0).all()
    # 53 deg shell at 550 km: around 15 orbits a day, eclipses up to ~36 min.
    assert df.eclipses.between(14, 17).all()
    assert df.max_eclipse_min.max() == pytest.approx(36, abs=1.5)
    assert df.eclipse_fraction.between(0.0, 0.4).all()
    assert (df.min_eclipse_min <= df.mean_eclipse_min).all()
    assert (df.mean_eclipse_min <= df.max_eclipse_min).all()


def test_summary_handles_decayed_satellite(sample_track):
    df = eclipse_summary(sample_track).set_index("name")
    assert df.loc["SAMPLE-REENTRY", "valid_fraction"] < 0.05
    assert df.drop("SAMPLE-REENTRY").valid_fraction.eq(1.0).all()


def test_sunlit_fraction_over_time(walker_track):
    frac = sunlit_fraction_over_time(walker_track)
    assert frac.shape == (walker_track.sunlit.shape[1],)
    assert np.all((frac >= 0) & (frac <= 1))
    assert frac.mean() == pytest.approx(walker_track.sunlit.mean())

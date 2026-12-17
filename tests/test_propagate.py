from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from orbsched import geometry, propagate, walker_delta
from orbsched.constellation import mean_motion_rad_per_min
from orbsched.propagate import _utc_julian_dates, stale_satellites, time_grid
from tests.conftest import START


def test_shapes_and_dtypes(walker_track):
    n, t = 24, 24 * 120 + 1
    assert walker_track.r_teme_km.shape == (n, t, 3)
    assert walker_track.lat_deg.shape == walker_track.sunlit.shape == (n, t)
    assert walker_track.sunlit.dtype == bool
    assert walker_track.step_s == pytest.approx(30.0)


def test_time_grid_is_inclusive_and_utc(start):
    t = time_grid(start, hours=1, step_s=600)
    assert len(t.tt) == 7
    assert t[0].utc_datetime() == start
    assert t[-1].utc_datetime() == start + timedelta(hours=1)


def test_naive_start_is_rejected():
    with pytest.raises(ValueError, match="timezone"):
        time_grid(datetime(2026, 1, 1), 1, 60)


def test_julian_dates_split_across_midnight():
    whole, frac = _utc_julian_dates(datetime(2026, 10, 29, 23, 30, tzinfo=UTC), 3, 1800)
    assert np.all((frac >= 0) & (frac < 1))
    assert (whole + frac).tolist() == pytest.approx(
        [2461343.479166667, 2461343.5, 2461343.520833333]
    )


def test_ground_track_latitude_is_bounded_by_inclination(walker_track):
    # A satellite's ground track reaches latitudes up to its inclination, no
    # further, apart from the small geodetic-vs-geocentric latitude difference.
    lat = walker_track.lat_deg
    assert np.abs(lat).max() <= 53.0 + 0.2
    assert np.abs(lat).max(axis=1).min() >= 53.0 - 0.5


def test_orbit_radius_is_nearly_constant_for_circular_orbit(walker_track):
    radius = np.linalg.norm(walker_track.r_teme_km, axis=-1)
    expected = geometry.WGS84_A_KM + 550.0
    # SGP4's J2 terms shift the mean radius a few km from the two-body value.
    assert np.abs(radius - expected).max() < 15.0
    assert np.ptp(radius, axis=1).max() < 15.0


def test_speed_is_orbital_speed(walker_track):
    speed = np.linalg.norm(walker_track.v_teme_km_s, axis=-1)
    assert speed.min() > 7.5 and speed.max() < 7.65  # ~7.59 km/s at 550 km


def test_decayed_satellite_is_marked_invalid(sample_track):
    reentry = sample_track.constellation.names.index("SAMPLE-REENTRY")
    valid = sample_track.valid[reentry]
    assert valid[0] and not valid[-1]
    assert np.isnan(sample_track.lat_deg[reentry][~valid]).all()
    assert not sample_track.sunlit[reentry][~valid].any()
    others = np.delete(sample_track.valid, reentry, axis=0)
    assert others.all()


def test_chunking_does_not_change_results(sample_constellation, start):
    a = propagate(sample_constellation, start, hours=2, step_s=120, chunk_size=2)
    b = propagate(sample_constellation, start, hours=2, step_s=120, chunk_size=1000)
    assert np.array_equal(a.r_teme_km, b.r_teme_km, equal_nan=True)
    assert np.array_equal(a.sunlit, b.sunlit)


def test_stale_satellites(sample_constellation):
    assert len(stale_satellites(sample_constellation, START, 24)) == 0
    later = START + timedelta(days=10)
    assert len(stale_satellites(sample_constellation, later, 24)) == len(sample_constellation)


# --- Physics checks: simulated eclipses against theory ----------------------------------


def _single_orbit_track(inclination, raan, altitude, start, hours=24.0, step_s=20.0):
    c = walker_delta(1, 1, 0, inclination, altitude, start, raan0_deg=raan)
    return propagate(c, start, hours=hours, step_s=step_s)


@given(
    inclination=st.floats(0.0, 120.0),
    raan=st.floats(0.0, 360.0, exclude_max=True),
    altitude=st.floats(350.0, 1500.0),
    day=st.integers(0, 364),
)
def test_eclipse_fraction_matches_cylindrical_theory(inclination, raan, altitude, day):
    """Over whole orbits, time in shadow should match the textbook formula for the beta angle."""
    start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=day)
    three_orbits_h = 3 * 2 * np.pi / mean_motion_rad_per_min(altitude) / 60
    track = _single_orbit_track(inclination, raan, altitude, start, hours=three_orbits_h, step_s=10)
    beta = geometry.beta_angle_deg(track.r_teme_km[0], track.v_teme_km_s[0], track.sun_teme_km)
    radius = np.linalg.norm(track.r_teme_km[0], axis=-1).mean()
    critical = np.degrees(np.arcsin(geometry.SHADOW_RADIUS_KM / radius))
    # Near the critical angle the eclipse fraction is infinitely steep in beta.
    if np.abs(np.abs(beta) - critical).min() < 3.0:
        return
    expected = geometry.analytic_eclipse_fraction(beta, radius).mean()
    measured = 1.0 - track.sunlit[0].mean()
    # Tolerance covers time-step quantisation, the window not being exactly
    # three SGP4 orbits, and the Earth's oblateness (the theory uses a sphere).
    assert measured == pytest.approx(expected, abs=0.01)


def test_dawn_dusk_sun_synchronous_orbit_never_enters_shadow():
    """The orbit Starcloud-style data centres favour: the plane faces the Sun, so no eclipses.

    Near an equinox the Sun sits close to the equator, so an orbit whose
    ascending node is 90 deg from the Sun's right ascension sees beta near 82 deg.
    """
    start = datetime(2026, 3, 20, 12, tzinfo=UTC)
    track = _single_orbit_track(97.6, 0.0, 550.0, start, hours=1.0, step_s=60.0)
    sun_ra = np.degrees(np.arctan2(track.sun_teme_km[0, 1], track.sun_teme_km[0, 0]))
    track = _single_orbit_track(97.6, sun_ra + 90.0, 550.0, start)
    assert track.sunlit.all()


def test_noon_midnight_orbit_has_longest_eclipses():
    start = datetime(2026, 3, 20, 12, tzinfo=UTC)
    probe = _single_orbit_track(97.6, 0.0, 550.0, start, hours=1.0, step_s=60.0)
    sun_ra = np.degrees(np.arctan2(probe.sun_teme_km[0, 1], probe.sun_teme_km[0, 0]))
    track = _single_orbit_track(97.6, sun_ra, 550.0, start)
    assert 1.0 - track.sunlit.mean() == pytest.approx(0.37, abs=0.02)

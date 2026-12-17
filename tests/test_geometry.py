"""Geometry is cross-checked against Skyfield and against properties that must always hold."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from skyfield.api import EarthSatellite, wgs84

from orbsched import geometry
from orbsched.propagate import ephemeris, timescale

AU_KM = 1.495978707e8
finite = st.floats(-1.0, 1.0, allow_nan=False)


def unit_vectors(n: int):
    return (
        arrays(float, (n, 3), elements=finite)
        .filter(lambda a: np.all(np.linalg.norm(a, axis=-1) > 1e-3))
        .map(lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True))
    )


# --- Cross-checks against Skyfield ----------------------------------------------------


@pytest.mark.parametrize("index", range(5))
def test_sunlit_matches_skyfield(sample_track, sample_constellation, index):
    sat = EarthSatellite.from_satrec(sample_constellation.satrecs[index], timescale())
    expected = sat.at(sample_track.t).is_sunlit(ephemeris())
    valid = sample_track.valid[index]
    assert valid.any()
    assert np.array_equal(sample_track.sunlit[index][valid], expected[valid])


@pytest.mark.parametrize("index", range(4))
def test_ground_track_matches_skyfield(sample_track, sample_constellation, index):
    sat = EarthSatellite.from_satrec(sample_constellation.satrecs[index], timescale())
    pos = sat.at(sample_track.t)
    lat, lon = wgs84.latlon_of(pos)
    # float32 storage limits us to roughly 1e-5 deg and a few metres.
    assert np.abs(sample_track.lat_deg[index] - lat.degrees).max() < 1e-4
    dlon = (sample_track.lon_deg[index] - lon.degrees + 180) % 360 - 180
    assert np.abs(dlon).max() < 1e-4
    assert np.abs(sample_track.alt_km[index] - wgs84.height_of(pos).km).max() < 5e-3


@given(
    lat=st.floats(-89.9, 89.9),
    lon=st.floats(-179.9, 179.9),
    alt=st.floats(-5.0, 40000.0),
)
def test_geodetic_round_trip(lat, lon, alt):
    xyz = wgs84.latlon(lat, lon, alt * 1000.0).itrs_xyz.km
    lat2, lon2, alt2 = geometry.geodetic_from_itrs(np.asarray(xyz))
    assert lat2 == pytest.approx(lat, abs=1e-9)
    assert lon2 == pytest.approx(lon, abs=1e-9)
    assert alt2 == pytest.approx(alt, abs=1e-6)


# --- Shadow geometry properties --------------------------------------------------------


@given(sun_dir=unit_vectors(1), sat_dir=unit_vectors(1), radius=st.floats(6500.0, 50000.0))
def test_satellite_on_sun_side_is_always_sunlit(sun_dir, sat_dir, radius):
    # Any satellite whose position has a non-negative component towards the Sun sees it.
    if float(sun_dir[0] @ sat_dir[0]) < 0:
        sat_dir = -sat_dir
    assert geometry.sunlit_mask(radius * sat_dir[0], AU_KM * sun_dir[0])


@given(sun_dir=unit_vectors(1), radius=st.floats(6400.0, 1e6))
def test_point_directly_behind_earth_is_eclipsed(sun_dir, radius):
    assert not geometry.sunlit_mask(-radius * sun_dir[0], AU_KM * sun_dir[0])


@given(
    sun_dir=unit_vectors(1),
    offset=st.floats(0.0, 2 * geometry.SHADOW_RADIUS_KM),
    behind=st.floats(10.0, 40000.0),
)
def test_shadow_is_a_cylinder_for_distant_sun(sun_dir, offset, behind):
    """Behind the Earth, a point is in shadow iff its distance from the Earth-Sun axis is < R.

    The real umbra is a cone, but with the Sun as a point at 1 AU it narrows by
    under 0.03% over these distances, so skip a thin band around the boundary.
    """
    s = sun_dir[0]
    perp = np.cross(s, [0.0, 0.0, 1.0] if abs(s[2]) < 0.9 else [1.0, 0.0, 0.0])
    perp /= np.linalg.norm(perp)
    r = -behind * s + offset * perp
    if abs(offset - geometry.SHADOW_RADIUS_KM) < 5.0:
        return
    assert geometry.sunlit_mask(r, AU_KM * s) == (offset > geometry.SHADOW_RADIUS_KM)


def test_sunlit_mask_broadcasts():
    sun = np.array([[AU_KM, 0, 0], [-AU_KM, 0, 0]])  # (T=2, 3)
    sats = np.array([[[7000.0, 0, 0], [7000.0, 0, 0]], [[0, 7000.0, 0], [0, 7000.0, 0]]])
    assert geometry.sunlit_mask(sats, sun).tolist() == [[True, False], [True, True]]


# --- Beta angle and the analytic eclipse model ----------------------------------------


def test_beta_angle_extremes():
    r, v = np.array([7000.0, 0, 0]), np.array([0, 7.5, 0])  # orbit normal is +z
    assert geometry.beta_angle_deg(r, v, np.array([0, 0, AU_KM])) == pytest.approx(90.0)
    assert geometry.beta_angle_deg(r, v, np.array([AU_KM, 0, 0])) == pytest.approx(0.0)
    assert geometry.beta_angle_deg(r, v, np.array([0, 0, -AU_KM])) == pytest.approx(-90.0)


def test_analytic_eclipse_fraction_known_values():
    r = geometry.SHADOW_RADIUS_KM + 550.0
    # About 37% of a 550 km orbit is in shadow at beta = 0 ...
    assert geometry.analytic_eclipse_fraction(0.0, r) == pytest.approx(0.372, abs=0.002)
    # ... and none above the critical beta angle of about 67 degrees.
    critical = np.degrees(np.arcsin(geometry.SHADOW_RADIUS_KM / r))
    assert critical == pytest.approx(67.0, abs=0.2)
    assert geometry.analytic_eclipse_fraction(critical + 0.1, r) == 0.0


@given(beta=st.floats(-89.0, 89.0), alt=st.floats(200.0, 2000.0), d_alt=st.floats(1.0, 500.0))
def test_analytic_eclipse_fraction_properties(beta, alt, d_alt):
    r = geometry.SHADOW_RADIUS_KM + alt
    f = geometry.analytic_eclipse_fraction(beta, r)
    assert 0.0 <= f < 0.5
    assert geometry.analytic_eclipse_fraction(-beta, r) == pytest.approx(f)
    # Higher orbits spend a smaller share of each revolution in shadow.
    assert geometry.analytic_eclipse_fraction(beta, r + d_alt) <= f + 1e-12


def test_teme_to_itrs_is_a_rotation(sample_track):
    m = geometry.teme_to_itrs_matrices(sample_track.t[:10])
    for k in range(10):
        assert np.allclose(m[:, :, k] @ m[:, :, k].T, np.eye(3), atol=1e-12)
        assert np.linalg.det(m[:, :, k]) == pytest.approx(1.0)

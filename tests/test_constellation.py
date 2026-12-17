import io
import urllib.error
import urllib.request
from datetime import UTC, datetime

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from orbsched.constellation import (
    Constellation,
    fetch_celestrak,
    load_celestrak,
    load_omm_csv,
    mean_motion_rad_per_min,
    walker_delta,
)
from tests.conftest import DATA, START


def test_load_omm_csv_reads_every_row(sample_constellation):
    assert len(sample_constellation) == 5
    assert sample_constellation.names[0] == "SAMPLE-53DEG"
    assert list(sample_constellation.catalog_numbers) == [90001, 90002, 90003, 90004, 90005]
    assert np.degrees(sample_constellation.satrecs[0].inclo) == pytest.approx(53.054)


def test_load_omm_csv_rejects_empty_file():
    with pytest.raises(ValueError, match="no element sets"):
        load_omm_csv(io.StringIO("OBJECT_NAME,OBJECT_ID\n"))


def test_epochs_are_julian_dates(sample_constellation):
    # 2026-10-28T18:00Z
    assert sample_constellation.epochs_jd[0] == pytest.approx(2461342.25, abs=1e-6)


def test_subset_keeps_names_and_satrecs_aligned(sample_constellation):
    sub = sample_constellation.subset([3, 1])
    assert sub.names == ("SAMPLE-SSO", "SAMPLE-43DEG")
    assert sub.satrecs[0] is sample_constellation.satrecs[3]


def test_constellation_rejects_mismatched_lengths(sample_constellation):
    with pytest.raises(ValueError):
        Constellation(("a",), sample_constellation.satrecs[:2])


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_celestrak_downloads_then_uses_cache(tmp_path):
    calls = []
    body = (DATA / "starlink_sample.csv").read_bytes()

    def fake_urlopen(request, timeout):
        calls.append(request)
        return _FakeResponse(body)

    path = fetch_celestrak("starlink", tmp_path, _urlopen=fake_urlopen)
    again = fetch_celestrak("starlink", tmp_path, _urlopen=fake_urlopen)
    assert path == again == tmp_path / "starlink.csv"
    assert len(calls) == 1, "second call should hit the cache, not CelesTrak"
    assert isinstance(calls[0], urllib.request.Request)
    assert "GROUP=starlink" in calls[0].full_url and "FORMAT=csv" in calls[0].full_url
    assert calls[0].get_header("User-agent").startswith("orbsched/")
    assert len(load_omm_csv(path)) == 5


def test_fetch_celestrak_refreshes_stale_cache(tmp_path):
    body = (DATA / "starlink_sample.csv").read_bytes()
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        return _FakeResponse(body)

    fetch_celestrak("starlink", tmp_path, _urlopen=fake_urlopen)
    fetch_celestrak("starlink", tmp_path, max_age_s=0, _urlopen=fake_urlopen)
    assert len(calls) == 2


def test_fetch_celestrak_rejects_error_text(tmp_path):
    def fake_urlopen(request, timeout):
        return _FakeResponse(b"Invalid query: GROUP=nope")

    with pytest.raises(ValueError, match="no data"):
        fetch_celestrak("nope", tmp_path, _urlopen=fake_urlopen)
    assert not (tmp_path / "nope.csv").exists()


def _refused(request, timeout):
    raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)


def test_fetch_celestrak_falls_back_to_stale_cache(tmp_path):
    cached = tmp_path / "starlink.csv"
    cached.write_bytes((DATA / "starlink_sample.csv").read_bytes())
    with pytest.warns(UserWarning, match="using cached"):
        path = fetch_celestrak("starlink", tmp_path, max_age_s=0, _urlopen=_refused)
    assert path == cached


@pytest.mark.parametrize(
    "failure",
    [ConnectionResetError("reset by peer"), TimeoutError("timed out")],
)
def test_fetch_celestrak_falls_back_on_dropped_connection(tmp_path, failure):
    cached = tmp_path / "starlink.csv"
    cached.write_bytes((DATA / "starlink_sample.csv").read_bytes())

    def drop(request, timeout):
        raise failure

    with pytest.warns(UserWarning, match="using cached"):
        assert fetch_celestrak("starlink", tmp_path, max_age_s=0, _urlopen=drop) == cached


def test_fetch_celestrak_falls_back_on_plain_text_notice(tmp_path):
    cached = tmp_path / "starlink.csv"
    cached.write_bytes((DATA / "starlink_sample.csv").read_bytes())

    def notice(request, timeout):
        return _FakeResponse(b"GP data has not updated since your last download")

    with pytest.warns(UserWarning, match="returned no data"):
        assert fetch_celestrak("starlink", tmp_path, max_age_s=0, _urlopen=notice) == cached
    assert cached.read_bytes() == (DATA / "starlink_sample.csv").read_bytes()


def test_fetch_celestrak_raises_without_cache(tmp_path):
    with pytest.raises(urllib.error.HTTPError):
        fetch_celestrak("starlink", tmp_path, _urlopen=_refused)


@pytest.mark.parametrize("group", ["../etc", "a/b", "", "star link"])
def test_fetch_celestrak_rejects_unsafe_group_names(tmp_path, group):
    with pytest.raises(ValueError, match="invalid CelesTrak group"):
        fetch_celestrak(group, tmp_path, _urlopen=_refused)


@pytest.mark.network
def test_live_starlink_download(tmp_path):
    constellation = load_celestrak("starlink", tmp_path)
    assert len(constellation) > 1000


def test_mean_motion_matches_known_orbit():
    # A 550 km circular orbit has a period of about 95.6 minutes.
    period_min = 2 * np.pi / mean_motion_rad_per_min(550.0)
    assert period_min == pytest.approx(95.6, abs=0.2)


@given(
    planes=st.integers(1, 24),
    per_plane=st.integers(1, 30),
    phasing_seed=st.integers(0, 1000),
    inclination=st.floats(0.0, 179.0),
    altitude=st.floats(300.0, 2000.0),
)
def test_walker_delta_geometry(planes, per_plane, phasing_seed, inclination, altitude):
    total = planes * per_plane
    phasing = phasing_seed % planes
    c = walker_delta(total, planes, phasing, inclination, altitude, START)

    assert len(c) == total
    assert len(set(c.catalog_numbers)) == total
    raan = np.degrees([s.nodeo for s in c.satrecs])
    expected = sorted({round((360.0 * p / planes) % 360.0, 6) for p in range(planes)})
    assert sorted({round(x % 360.0, 6) for x in raan}) == pytest.approx(expected)
    assert np.allclose(np.degrees([s.inclo for s in c.satrecs]), inclination)
    # Within each plane the satellites are evenly spaced in mean anomaly.
    for p in range(planes):
        m = np.sort(np.degrees([s.mo for s in c.satrecs[p * per_plane : (p + 1) * per_plane]]))
        gaps = np.diff(np.r_[m, m[0] + 360.0])
        assert np.allclose(gaps, 360.0 / per_plane)


@pytest.mark.parametrize("total, planes, phasing", [(10, 3, 0), (12, 4, 4), (12, 4, -1), (0, 1, 0)])
def test_walker_delta_rejects_bad_patterns(total, planes, phasing):
    with pytest.raises(ValueError):
        walker_delta(total, planes, phasing, 53.0, 550.0, START)


def test_walker_delta_requires_aware_epoch():
    with pytest.raises(ValueError, match="timezone"):
        walker_delta(4, 2, 0, 53.0, 550.0, datetime(2026, 1, 1))


def test_walker_delta_epoch(start):
    c = walker_delta(4, 2, 0, 53.0, 550.0, start.astimezone(UTC))
    assert c.epochs_jd == pytest.approx(2461342.5)


def test_https_uses_certifi_bundle(monkeypatch):
    import certifi

    from orbsched import constellation

    seen = {}

    def fake_urlopen(request, timeout, context):
        seen["context"] = context
        return _FakeResponse(b"")

    loaded = []
    real = constellation.ssl.create_default_context

    def spy(cafile=None, **kw):
        loaded.append(cafile)
        return real(cafile=cafile, **kw)

    monkeypatch.setattr(constellation.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(constellation.ssl, "create_default_context", spy)
    constellation._https_urlopen(urllib.request.Request("https://example.invalid"), 5)
    assert loaded == [certifi.where()]
    assert seen["context"] is not None

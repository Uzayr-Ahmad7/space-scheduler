import io
import json
import urllib.error

import pytest

from orbsched import geometry
from orbsched.stations import (
    BUILTIN_STATIONS,
    Station,
    fetch_satnogs,
    load_stations_csv,
    parse_satnogs,
    with_min_elevation,
)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_builtin_stations_are_valid_and_spread_out():
    lats = [s.lat_deg for s in BUILTIN_STATIONS]
    assert len(BUILTIN_STATIONS) == 10
    assert max(lats) > 70 and min(lats) < -70
    assert len({s.name for s in BUILTIN_STATIONS}) == len(BUILTIN_STATIONS)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(lat_deg=91, lon_deg=0),
        dict(lat_deg=0, lon_deg=181),
        dict(lat_deg=0, lon_deg=0, min_elevation_deg=90),
    ],
)
def test_station_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        Station("bad", **kwargs)


def test_station_position_and_up_vector():
    pole = Station("pole", 90.0, 0.0)
    assert pole.itrs_km == pytest.approx([0, 0, geometry.WGS84_B_KM], abs=1e-6)
    assert pole.up == pytest.approx([0, 0, 1], abs=1e-12)
    lat, lon, alt = geometry.geodetic_from_itrs(Station("x", 37.9, -75.5, 0.2).itrs_km)
    assert (lat, lon, alt) == pytest.approx((37.9, -75.5, 0.2), abs=1e-6)


def test_with_min_elevation():
    changed = with_min_elevation(BUILTIN_STATIONS[:2], 10.0)
    assert [s.min_elevation_deg for s in changed] == [10.0, 10.0]
    assert changed[0].name == BUILTIN_STATIONS[0].name


def test_load_stations_csv(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("name,lat_deg,lon_deg,alt_km,min_elevation_deg\nA,10,20,0.1,15\nB,-5,30,,\n")
    a, b = load_stations_csv(path)
    assert (a.name, a.lat_deg, a.lon_deg, a.alt_km, a.min_elevation_deg) == ("A", 10, 20, 0.1, 15)
    assert b.alt_km == 0.0 and b.min_elevation_deg == 25.0


SATNOGS = [
    {
        "id": 1,
        "name": "Alpha",
        "lat": 51.5,
        "lng": -0.1,
        "altitude": 35,
        "min_horizon": 10,
        "status": "Online",
    },
    {
        "id": 2,
        "name": "Beta",
        "lat": 40.0,
        "lng": 20.0,
        "altitude": 100,
        "min_horizon": 0,
        "status": "Offline",
    },
    {"id": 3, "name": "Broken", "lat": None, "lng": 5.0, "status": "Online"},
]


def test_parse_satnogs_keeps_online_stations_with_coordinates():
    stations = parse_satnogs(SATNOGS)
    assert [s.name for s in stations] == ["SatNOGS 1 Alpha"]
    assert stations[0].alt_km == pytest.approx(0.035)
    assert stations[0].min_elevation_deg == 10
    assert len(parse_satnogs(SATNOGS, online_only=False)) == 2


def test_fetch_satnogs_follows_pages_and_caches(tmp_path):
    pages = {
        "https://network.satnogs.org/api/stations/?format=json": {
            "results": SATNOGS[:1],
            "next": "https://network.satnogs.org/api/stations/?page=2",
        },
        "https://network.satnogs.org/api/stations/?page=2": {"results": SATNOGS[1:], "next": None},
    }
    calls = []

    def fake(request, timeout):
        calls.append(request.full_url)
        return _FakeResponse(json.dumps(pages[request.full_url]).encode())

    path = fetch_satnogs(tmp_path, _urlopen=fake)
    assert len(json.loads(path.read_text())) == 3
    assert len(calls) == 2
    fetch_satnogs(tmp_path, _urlopen=fake)
    assert len(calls) == 2, "second call should use the cache"


def test_fetch_satnogs_falls_back_to_stale_cache(tmp_path):
    cached = tmp_path / "satnogs_stations.json"
    cached.write_text(json.dumps(SATNOGS))

    def refuse(request, timeout):
        raise urllib.error.URLError("offline")

    with pytest.warns(UserWarning, match="using cached"):
        assert fetch_satnogs(tmp_path, max_age_s=0, _urlopen=refuse) == cached
    with pytest.raises(urllib.error.URLError):
        fetch_satnogs(tmp_path / "empty", _urlopen=refuse)

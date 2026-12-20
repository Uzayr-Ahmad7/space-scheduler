"""Command-line entry point: ``orbsched orbits ...`` and ``orbsched links ...``."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from orbsched import links, plot_links, plotting
from orbsched.constellation import Constellation, load_celestrak, load_omm_csv, walker_delta
from orbsched.eclipse import eclipse_summary
from orbsched.propagate import OrbitTrack, propagate, stale_satellites
from orbsched.stations import (
    BUILTIN_STATIONS,
    Station,
    load_satnogs,
    load_stations_csv,
    with_min_elevation,
)


def _parse_time(text: str) -> datetime:
    when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _load(args: argparse.Namespace, start: datetime) -> Constellation:
    if args.source == "celestrak":
        try:
            return load_celestrak(args.group, args.cache_dir)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Could not load CelesTrak group {args.group!r}: {exc}") from exc
    if args.source == "file":
        if not args.file:
            raise SystemExit("--file is required with --source file")
        return load_omm_csv(args.file)
    inc, total, planes, phasing = args.walker
    try:
        return walker_delta(total, planes, phasing, inc, args.altitude, epoch=start)
    except ValueError as exc:
        raise SystemExit(f"--walker {inc:g}:{total}/{planes}/{phasing}: {exc}") from exc


def _walker_pattern(text: str) -> tuple[float, int, int, int]:
    """Parse Walker notation ``i:total/planes/phasing``, e.g. ``53:1584/72/17``."""
    try:
        inc, rest = text.split(":")
        total, planes, phasing = (int(x) for x in rest.split("/"))
        return float(inc), total, planes, phasing
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} must look like i:total/planes/phasing, e.g. 53:1584/72/17"
        ) from None


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _pick_tracks(track, n: int) -> list[int]:
    """Spread the example ground tracks across the constellation's inclinations."""
    valid = np.flatnonzero(track.valid.all(axis=1))
    if len(valid) == 0:
        return []
    incl = np.array([track.constellation.satrecs[i].inclo for i in valid])
    order = valid[np.argsort(incl, kind="stable")]
    return [int(order[k]) for k in np.linspace(0, len(order) - 1, min(n, len(order))).astype(int)]


def _load_and_propagate(args: argparse.Namespace) -> OrbitTrack:
    start = (
        _parse_time(args.start)
        if args.start
        else datetime.now(UTC).replace(second=0, microsecond=0)
    )
    constellation = _load(args, start)
    if args.limit is not None:
        constellation = constellation.subset(range(min(args.limit, len(constellation))))
    print(f"Loaded {len(constellation)} satellites")

    stale = stale_satellites(constellation, start, args.hours)
    if len(stale):
        print(
            f"Warning: {len(stale)} element sets are more than 3 days from the window; "
            "SGP4 error grows quickly away from epoch."
        )

    t0 = time.perf_counter()
    track = propagate(constellation, start, args.hours, args.step)
    print(
        f"Propagated {len(constellation)} x {len(track.t.tt)} steps "
        f"in {time.perf_counter() - t0:.1f} s"
    )
    return track


def cmd_orbits(args: argparse.Namespace) -> int:
    track = _load_and_propagate(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = eclipse_summary(track)
    summary.to_csv(out / "eclipse_summary.csv", index=False, float_format="%.4f")
    ok = summary[summary.valid_fraction == 1.0]
    if ok.empty:
        print(
            "No satellite propagated cleanly over the whole window (all had SGP4 errors, "
            f"usually decay or re-entry). Wrote {out / 'eclipse_summary.csv'} only."
        )
        return 1
    plotting.plot_ground_tracks(track, _pick_tracks(track, 3), out / "ground_tracks.png", hours=3)
    plotting.plot_sunlit_snapshot(track, out / "sunlit_snapshot.png")
    plotting.plot_eclipse_vs_beta(track, out / "eclipse_vs_beta.png")

    print(
        f"Mean time in eclipse: {100 * ok.eclipse_fraction.mean():.1f}% "
        f"(range {100 * ok.eclipse_fraction.min():.1f}-{100 * ok.eclipse_fraction.max():.1f}%)"
    )
    print(f"Longest eclipse: {ok.max_eclipse_min.max():.0f} min")
    if bad := len(summary) - len(ok):
        print(f"{bad} satellites had SGP4 errors (usually decayed or re-entering)")
    print(f"Wrote results to {out}/")
    return 0


def _stations(args: argparse.Namespace) -> list[Station]:
    if args.stations == "builtin":
        stations = list(BUILTIN_STATIONS)
    elif args.stations == "satnogs":
        try:
            stations = load_satnogs(args.cache_dir)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Could not load SatNOGS stations: {exc}") from exc
    else:
        try:
            stations = load_stations_csv(args.stations)
        except (OSError, KeyError, ValueError) as exc:
            raise SystemExit(f"Could not read stations from {args.stations}: {exc}") from exc
    if args.min_elevation is not None:
        stations = with_min_elevation(stations, args.min_elevation)
    return stations


def cmd_links(args: argparse.Namespace) -> int:
    stations = _stations(args)
    track = _load_and_propagate(args)
    if not track.valid.any():
        print("No satellite propagated successfully; nothing to link.")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    contacts, any_visible = links.ground_contacts(track, stations)
    summary = links.contact_summary(track, contacts, any_visible)
    contacts.to_csv(out / "contacts.csv", index=False, float_format="%.3f")
    summary.to_csv(out / "contact_summary.csv", index=False, float_format="%.4f")
    print(
        f"Found {len(contacts)} passes over {len(stations)} stations "
        f"in {time.perf_counter() - t0:.1f} s"
    )
    if len(contacts):
        print(
            f"Median pass: {contacts.duration_min.median():.0f} min, "
            f"peak elevation {contacts.max_elevation_deg.median():.0f} deg"
        )
    silent = sorted({s.name for s in stations} - set(contacts.station))
    if silent:
        print(f"No passes above the mask at: {', '.join(silent)}")
    ok = summary[summary.valid_fraction == 1.0]
    if not ok.empty:
        print(
            "Longest wait for a ground station (median over satellites): "
            f"{ok.longest_gap_min.median():.0f} min"
        )

    every = max(1, round(args.graph_step / track.step_s))
    t0 = time.perf_counter()
    series, snaps = links.network_timeseries(
        track,
        stations,
        every=every,
        links_per_satellite=args.isl_links,
        max_range_km=args.isl_max_range,
        grazing_alt_km=args.grazing_alt,
    )
    series.to_csv(out / "network_timeseries.csv", index=False, float_format="%.4f")
    print(f"Built {len(snaps)} network snapshots in {time.perf_counter() - t0:.1f} s")
    print(
        f"Laser links per satellite: {series.mean_links_per_sat.mean():.2f}; "
        f"satellites with a route to the ground: "
        f"{100 * series.routed_to_ground_frac.min():.1f}-"
        f"{100 * series.routed_to_ground_frac.max():.1f}% "
        f"(operational shells: {100 * series.operational_routed_frac.min():.1f}-"
        f"{100 * series.operational_routed_frac.max():.1f}% of "
        f"{series.operational_sats.max()}); "
        f"median one-way latency {series.median_latency_ms.median():.1f} ms"
    )
    if args.save_graph:
        links.save_snapshots(out / "network.npz", snaps)

    plot_links.plot_network_map(track, snaps[0], stations, out / "network_map.png")
    plot_links.plot_network_over_time(series, out / "network_over_time.png")
    print(f"Wrote results to {out}/")
    return 0


def _add_constellation_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", choices=["celestrak", "file", "walker"], default="celestrak")
    p.add_argument("--group", default="starlink", help="CelesTrak GP group (default: starlink)")
    p.add_argument("--file", help="OMM CSV file for --source file")
    p.add_argument(
        "--walker",
        type=_walker_pattern,
        default="53:1584/72/17",
        help="Walker-delta shell i:total/planes/phasing (default: Starlink shell 1)",
    )
    p.add_argument("--altitude", type=float, default=550.0, help="Walker shell altitude in km")
    p.add_argument("--start", help="window start, ISO 8601 UTC (default: now)")
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--step", type=float, default=60.0, help="time step in seconds")
    p.add_argument("--limit", type=_positive_int, help="only use the first N satellites")
    p.add_argument("--cache-dir", default="data/cache")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orbsched", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("orbits", help="propagate a constellation and compute sunlight/eclipse")
    _add_constellation_args(p)
    p.add_argument("--out", default="outputs/orbits")
    p.set_defaults(func=cmd_orbits)

    p = sub.add_parser("links", help="ground-station contacts and the inter-satellite network")
    _add_constellation_args(p)
    p.add_argument(
        "--stations",
        default="builtin",
        help="'builtin' (10 real sites), 'satnogs' (download), or a CSV path",
    )
    p.add_argument(
        "--min-elevation", type=float, help="override every station's elevation mask, in degrees"
    )
    p.add_argument(
        "--isl-links",
        type=int,
        default=links.DEFAULT_ISL_LINKS,
        help="laser links per satellite (0 disables them)",
    )
    p.add_argument(
        "--isl-max-range",
        type=float,
        default=links.DEFAULT_ISL_MAX_RANGE_KM,
        help="maximum laser link range in km",
    )
    p.add_argument(
        "--grazing-alt",
        type=float,
        default=links.DEFAULT_GRAZING_ALT_KM,
        help="lowest altitude a laser path may pass, in km",
    )
    p.add_argument(
        "--graph-step", type=float, default=600.0, help="seconds between network snapshots"
    )
    p.add_argument(
        "--save-graph", action="store_true", help="also write every snapshot's edges to network.npz"
    )
    p.add_argument("--out", default="outputs/links")
    p.set_defaults(func=cmd_links)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

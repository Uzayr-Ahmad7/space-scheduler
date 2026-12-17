"""Command-line entry point: ``orbsched orbits ...``."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from orbsched import plotting
from orbsched.constellation import Constellation, load_celestrak, load_omm_csv, walker_delta
from orbsched.eclipse import eclipse_summary
from orbsched.propagate import propagate, stale_satellites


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


def cmd_orbits(args: argparse.Namespace) -> int:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orbsched", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("orbits", help="propagate a constellation and compute sunlight/eclipse")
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
    p.add_argument("--out", default="outputs/orbits")
    p.set_defaults(func=cmd_orbits)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

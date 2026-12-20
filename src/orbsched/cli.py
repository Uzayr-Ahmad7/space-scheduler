"""Command-line entry point: ``orbsched orbits``, ``links``, ``power`` and ``schedule``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from orbsched import (
    cpsat,
    export,
    links,
    plot_links,
    plot_power,
    plot_schedule,
    plotting,
    power,
    scheduler,
    thermal,
)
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


def _power_system(args: argparse.Namespace) -> power.PowerSystem:
    try:
        return power.PowerSystem(
            array_area_m2=args.array_area,
            cell_efficiency=args.cell_efficiency,
            array_losses=args.array_losses,
            pointing=args.pointing,
            battery_capacity_wh=args.battery_wh,
            min_state_of_charge=args.min_soc,
            base_load_w=args.base_load,
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid power system: {exc}") from exc


def _thermal_system(args: argparse.Namespace) -> thermal.ThermalSystem | None:
    if args.no_thermal:
        return None
    try:
        return thermal.ThermalSystem(
            radiator_area_m2=args.radiator_area,
            emissivity=args.emissivity,
            max_temp_c=args.max_temp,
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid thermal system: {exc}") from exc


def cmd_power(args: argparse.Namespace) -> int:
    system = _power_system(args)
    heat = _thermal_system(args)
    if args.compute_load < 0:
        raise SystemExit("--compute-load must not be negative")
    track = _load_and_propagate(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    temps = None
    if heat is None:
        result = power.simulate(track, system, args.compute_load)
        summary = power.power_summary(track, system, result)
    else:
        try:
            result, temps = thermal.simulate(track, system, heat, args.compute_load)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        summary = thermal.resource_summary(track, system, heat, result, temps)
    summary.to_csv(out / "power_summary.csv", index=False, float_format="%.4f")
    what = "power" if heat is None else "power and heat"
    print(f"Simulated {what} for {len(summary)} satellites in {time.perf_counter() - t0:.1f} s")
    if args.save_timeseries:
        arrays = {
            "state_of_charge": result.state_of_charge.astype(np.float32),
            "generated_w": result.generated_w.astype(np.float32),
            "compute_w": result.compute_w.astype(np.float32),
        }
        if temps is not None:
            arrays["temperature_c"] = temps.temperature_c.astype(np.float32)
        np.savez_compressed(out / "power.npz", step_s=track.step_s, **arrays)

    ok = summary[summary.valid_fraction == 1.0]
    if ok.empty:
        print("No satellite propagated cleanly over the whole window; wrote the summary only.")
        return 1
    print(
        f"Array: {system.peak_array_w / 1000:.1f} kW peak ({system.pointing}); "
        f"battery {system.battery_capacity_wh / 1000:.1f} kWh, floor "
        f"{100 * system.min_state_of_charge:.0f}%; bus load {system.base_load_w / 1000:.1f} kW"
    )
    if heat is not None:
        print(
            f"Radiator: {heat.radiator_area_m2:g} m^2, rejects "
            f"{heat.max_rejection_w / 1000:.1f} kW at its {heat.max_temp_c:g} C limit; "
            f"hottest satellite reached {ok.max_temp_c.max():.1f} C"
        )
    q = ok.sustainable_compute_w.quantile([0.05, 0.5, 0.95]) / 1000
    print(
        f"Sustainable compute per satellite: median {q[0.5]:.2f} kW "
        f"(5-95%: {q[0.05]:.2f}-{q[0.95]:.2f} kW); limited by "
        + ", ".join(f"{k} {v}" for k, v in ok.limited_by.value_counts().items())
    )
    if args.compute_load > 0:
        served = (ok.compute_delivered_frac >= 0.999).mean()
        print(
            f"With {args.compute_load / 1000:.2f} kW of compute asked: "
            f"{100 * ok.compute_delivered_frac.mean():.1f}% delivered on average; "
            f"{100 * served:.0f}% of satellites served in full"
        )
    if (dipped := (ok.min_state_of_charge < system.min_state_of_charge - 1e-9).sum()) > 0:
        print(
            f"{dipped} satellites dipped below the battery floor to carry the bus load "
            f"(lowest {100 * ok.min_state_of_charge.min():.0f}%)"
        )
    if (short := (ok.base_load_shortfall_wh > 1e-6).sum()) > 0:
        print(f"Warning: {short} satellites could not power their bus load at some point")

    sample = int(ok.eclipse_fraction.idxmax())
    plot_power.plot_power_timeline(
        track,
        result,
        system,
        sample,
        out / "power_timeline.png",
        thermal_result=temps,
        thermal_system=heat,
    )
    plot_power.plot_compute_vs_beta(track, summary, system, out / "compute_vs_beta.png")
    print(f"Wrote results to {out}/")
    return 0


def cmd_schedule(args: argparse.Namespace) -> int:
    stations = _stations(args)
    system = _power_system(args)
    heat = _thermal_system(args)
    try:
        workload = scheduler.Workload(
            jobs_per_hour=args.jobs_per_hour, slack_min=(args.slack_min, args.slack_max)
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid workload: {exc}") from exc
    settings = None
    policies = {
        "both": ["greedy", "cpsat"],
        "all": ["greedy", "greedy-delivery", "cpsat"],
    }.get(args.policy, [args.policy])
    if "cpsat" in policies:
        if not cpsat.available():
            raise SystemExit(
                '--policy cpsat needs OR-Tools: pip install -e ".[cpsat]" '
                "(on Python 3.15 add --pre until a stable release supports it)"
            )
        try:
            settings = cpsat.CpSatSettings(
                replan_s=args.plan_every,
                horizon_s=args.plan_horizon,
                time_limit_s=args.plan_time_limit,
            )
        except ValueError as exc:
            raise SystemExit(f"Invalid CP-SAT settings: {exc}") from exc
    track = _load_and_propagate(args)
    if heat is not None and track.step_s > 0.5 * heat.time_constant_s():
        raise SystemExit(
            f"--step {track.step_s:.0f} is too long for the thermal model; use at most "
            f"{0.5 * heat.time_constant_s():.0f} s or --no-thermal"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    every = max(1, round(args.route_step / track.step_s))
    routed = scheduler.route_mask(
        track,
        stations,
        every=every,
        links_per_satellite=args.isl_links,
        max_range_km=args.isl_max_range,
        grazing_alt_km=args.grazing_alt,
    )
    print(
        f"Routes to the ground: {100 * routed.mean():.1f}% of satellite-steps "
        f"({time.perf_counter() - t0:.1f} s)"
    )

    hours = len(track.t.tt) * track.step_s / 3600.0
    jobs = scheduler.generate_jobs(workload, hours, seed=args.seed)
    cards = {}
    for name in policies:
        folder = out / name if len(policies) > 1 else out
        folder.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if name == "greedy":
            result = scheduler.greedy_schedule(track, jobs, routed, system, heat)
        elif name == "greedy-delivery":
            result = scheduler.delivery_greedy_schedule(track, jobs, routed, system, heat)
        else:
            result = cpsat.cpsat_schedule(track, jobs, routed, system, heat, settings)
        print(f"\n[{name}] scheduled {len(jobs)} jobs in {time.perf_counter() - t0:.1f} s")
        if name == "cpsat":
            solves = pd.DataFrame(result.solves)
            solves.to_csv(folder / "plans.csv", index=False, float_format="%.3f")
            solved = solves[solves.status.isin(["OPTIMAL", "FEASIBLE"])]
            print(
                f"{len(solves)} plans; {len(solved)} solved "
                f"({(solves.status == 'OPTIMAL').sum()} proven optimal), median "
                f"{solved.wall_s.median() if len(solved) else float('nan'):.2f} s each"
            )
        card = result.scorecard()
        cards[name] = card
        result.jobs.to_csv(folder / "jobs.csv", index=False, float_format="%.1f")
        result.timeline.to_csv(folder / "schedule_timeline.csv", index=False, float_format="%.3f")
        (folder / "scorecard.json").write_text(json.dumps(card, indent=2) + "\n")
        _print_scorecard(card)
        plot_schedule.plot_schedule_timeline(result, folder / "schedule.png")
        if args.export:
            frames = -(-len(track.t.tt) // args.frame_every)
            est_mb = len(track.constellation) * frames * 11 / 1e6
            if est_mb > 300:
                raise SystemExit(
                    f"Dashboard data would be about {est_mb:.0f} MB; use --frame-every "
                    f"{int(est_mb // 150) + 1} or more, fewer --hours, or --limit"
                )
            target = Path(args.export) / name if len(policies) > 1 else Path(args.export)
            t0 = time.perf_counter()
            meta = export.export_run(
                track,
                stations,
                result,
                target,
                export.ExportOptions(frame_every=args.frame_every, link_every=every),
                link_options={
                    "links_per_satellite": args.isl_links,
                    "max_range_km": args.isl_max_range,
                    "grazing_alt_km": args.grazing_alt,
                },
                title=_run_title(args, track),
            )
            size = (target / "run.bin").stat().st_size / 1e6
            print(
                f"Dashboard data: {meta['frames']} frames, {size:.1f} MB, in "
                f"{time.perf_counter() - t0:.1f} s -> {target}/ "
                f"(view with: orbsched dashboard {target})"
            )
    if len(cards) > 1:
        table = pd.DataFrame(
            {
                name: {
                    "on_time_frac": c["on_time_frac"],
                    "on_time": c["on_time"],
                    "decided": c["decided"],
                    "dropped": sum(c["dropped"].values()),
                    "median_wait_min": c["median_wait_min"],
                    "jobs_paused_frac": c["jobs_paused_frac"],
                    "compute_delivered_kwh": c["compute_delivered_kwh"],
                }
                for name, c in cards.items()
            }
        )
        table.to_csv(out / "comparison.csv", float_format="%.4f")
        print("\nComparison:\n" + table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"Wrote results to {out}/")
    return 0


def _run_title(args: argparse.Namespace, track: OrbitTrack) -> str:
    n = len(track.constellation)
    if args.source == "walker":
        inc, total, planes, phasing = args.walker
        shell = f"Walker {inc:g}°: {total}/{planes}/{phasing} at {args.altitude:g} km"
    else:
        shell = args.source
    lasers = "no laser links" if args.isl_links == 0 else f"{args.isl_links} laser links each"
    return f"{n} satellites ({shell}), {args.jobs_per_hour:g} jobs/h, {lasers}"


WEB_DIR = Path(__file__).resolve().parents[2] / "web"


def dashboard_server(web: Path, run: Path, port: int = 0):
    """An HTTP server for the dashboard files in ``web``, with ``run`` mounted at /run/."""
    import functools
    import http.server

    class Handler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):
            clean = path.split("?", 1)[0].split("#", 1)[0]
            if clean.startswith("/run/"):
                # Only plain file names inside the run folder.
                return str(run / Path(clean[len("/run/") :]).name)
            return super().translate_path(path)

        def log_message(self, *a):  # keep the terminal quiet
            pass

    handler = functools.partial(Handler, directory=str(web))
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Serve the web dashboard, with an exported run mounted at /run/."""
    import webbrowser

    web = Path(args.web_dir) if args.web_dir else WEB_DIR
    run = Path(args.run)
    if not (web / "index.html").exists():
        raise SystemExit(f"No dashboard at {web}; run from a source checkout or pass --web-dir")
    if not (run / "run.json").exists():
        raise SystemExit(
            f"No exported run in {run}/. Make one with, e.g.:\n"
            "  orbsched schedule --source walker --walker 53:288/24/1 --jobs-per-hour 2500 "
            f"--export {run}"
        )

    server = dashboard_server(web, run, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Dashboard at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _print_scorecard(card: dict) -> None:
    print(
        f"On time: {card['on_time']} of {card['decided']} jobs "
        f"({100 * card['on_time_frac']:.1f}%); {card['still_in_flight']} still in flight "
        "when the window closed"
    )
    if card["dropped"]:
        print("Dropped: " + ", ".join(f"{v} {k}" for k, v in card["dropped"].items()))
    print(
        f"Median wait {card['median_wait_min']:.1f} min (95th percentile "
        f"{card['p95_wait_min']:.1f}); {100 * card['jobs_paused_frac']:.0f}% of finished jobs "
        f"were paused at some point; {card['compute_delivered_kwh'] / 1000:.1f} MWh of compute"
    )


def _add_station_args(p: argparse.ArgumentParser) -> None:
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


def _add_resource_args(p: argparse.ArgumentParser) -> None:
    d = power.PowerSystem()
    p.add_argument("--array-area", type=float, default=d.array_area_m2, help="solar array, m^2")
    p.add_argument("--cell-efficiency", type=float, default=d.cell_efficiency)
    p.add_argument(
        "--array-losses",
        type=float,
        default=d.array_losses,
        help="fraction kept after packing, wiring, temperature and ageing",
    )
    p.add_argument("--pointing", choices=power.POINTING_MODES, default=d.pointing)
    p.add_argument("--battery-wh", type=float, default=d.battery_capacity_wh)
    p.add_argument(
        "--min-soc",
        type=float,
        default=d.min_state_of_charge,
        help="battery floor as a fraction of capacity (cycle life)",
    )
    p.add_argument("--base-load", type=float, default=d.base_load_w, help="bus load in W")
    t = thermal.ThermalSystem()
    p.add_argument("--radiator-area", type=float, default=t.radiator_area_m2, help="radiator, m^2")
    p.add_argument("--emissivity", type=float, default=t.emissivity, help="radiator surface")
    p.add_argument(
        "--max-temp", type=float, default=t.max_temp_c, help="radiator temperature limit, C"
    )
    p.add_argument("--no-thermal", action="store_true", help="power limit only, no heat model")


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
    _add_station_args(p)
    p.add_argument(
        "--graph-step", type=float, default=600.0, help="seconds between network snapshots"
    )
    p.add_argument(
        "--save-graph", action="store_true", help="also write every snapshot's edges to network.npz"
    )
    p.add_argument("--out", default="outputs/links")
    p.set_defaults(func=cmd_links)

    p = sub.add_parser(
        "power", help="solar power, battery, radiator heat and the compute they sustain"
    )
    _add_constellation_args(p)
    _add_resource_args(p)
    p.add_argument(
        "--compute-load", type=float, default=5000.0, help="compute power asked for, in W"
    )
    p.add_argument(
        "--save-timeseries", action="store_true", help="also write per-step arrays to power.npz"
    )
    p.add_argument("--out", default="outputs/power")
    p.set_defaults(func=cmd_power)

    p = sub.add_parser("schedule", help="generate compute jobs and schedule them")
    _add_constellation_args(p)
    _add_station_args(p)
    _add_resource_args(p)
    p.add_argument("--jobs-per-hour", type=float, default=2000.0, help="mean job arrival rate")
    p.add_argument("--seed", type=int, default=0, help="workload random seed")
    p.add_argument("--slack-min", type=float, default=30.0, help="shortest deadline slack, minutes")
    p.add_argument("--slack-max", type=float, default=240.0, help="longest deadline slack, minutes")
    p.add_argument(
        "--policy",
        choices=["greedy", "greedy-delivery", "cpsat", "both", "all"],
        default="greedy",
        help="scheduler; 'both' compares greedy and cpsat on the same jobs, 'all' adds "
        "greedy-delivery (greedy that checks the result can be sent down in time)",
    )
    c = cpsat.CpSatSettings()
    p.add_argument(
        "--plan-every", type=float, default=c.replan_s, help="CP-SAT: seconds between plans"
    )
    p.add_argument(
        "--plan-horizon", type=float, default=c.horizon_s, help="CP-SAT: seconds each plan covers"
    )
    p.add_argument(
        "--plan-time-limit",
        type=float,
        default=c.time_limit_s,
        help="CP-SAT: solver time limit per plan, seconds",
    )
    p.add_argument(
        "--route-step",
        type=float,
        default=600.0,
        help="seconds between laser-mesh snapshots (direct passes are checked every step)",
    )
    p.add_argument("--out", default="outputs/schedule")
    p.add_argument(
        "--export",
        metavar="DIR",
        help="also write the run for the web dashboard (with several policies, one folder each)",
    )
    p.add_argument(
        "--frame-every",
        type=_positive_int,
        default=1,
        help="dashboard: keep every n-th time step (larger = smaller file)",
    )
    p.set_defaults(func=cmd_schedule)

    p = sub.add_parser("dashboard", help="open the 3D web dashboard on an exported run")
    p.add_argument("run", nargs="?", default="outputs/dashboard", help="folder made by --export")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    p.add_argument("--web-dir", help="dashboard files (default: web/ in the source checkout)")
    p.set_defaults(func=cmd_dashboard)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

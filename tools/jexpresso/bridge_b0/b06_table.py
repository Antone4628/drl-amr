"""Bridge roadmap B0.6: the run files of b06_model read into signals, fits and the throughput model's table.

    python b06_table.py --run m04 py RUNS/m04_py1.txt --run m04 py RUNS/m04_py2.txt --run m04 jl RUNS/m04_jl.txt \
        --run m08 py RUNS/m08_py1.txt --run m08 thin RUNS/m08_thin.txt

It imports no juliacall and starts no process. Each `--run` is a mesh's label,
a kind (`py` a sequence from Python, `jl` the same from plain Julia, `thin` a
sequence from Python whose segments write no frame) and the file of that
process's stdout. From every file it reads:

    episode_begin / episode   the episode's label and mode, its wall time, time
                              in collection, pauses, full sweeps and live heap
    Total elements: N         the element count after an adapt (p4est's line)
    #  dt=...                 the step after an adapt, so a segment's substeps
    the three timer pairs     Jexpresso's `amr_strategy!`, `solve` and
                              `build_metric_terms!` lines, each followed by
                              `S seconds (max across ranks, K allocs, M MiB)`
    mem / value / gc          the footprint and the bare collections

The footprint the model uses is the one read after E2, before any episode
with the collector off: an off episode keeps what it allocated, and macOS
does not show that memory returned after the next collection. What a held-off
interval defers is printed beside it (`deferred_mib_per_interval_off`, the
rounds times what one adapt allocates).

It prints tab-separated lines: `episode` and `mesh` (what was measured),
`check` (signals Z4, Z5, T1 and T2 of the explanation file's B0.6, with the
bound B computed by its rule), `fit` (least-squares lines against the element
count, recorded and not declared) and `model` (seconds per interval, per
timestep and hours per `--timesteps`, with the collector on and held off).

A `model` row at an element count above the largest measured is marked
`extrapolated`; a row whose level no run reached is marked `level_computed`.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

TIMER = re.compile(r"^\s*([0-9.eE+-]+) seconds \(max across ranks, (\d+) allocs, ([0-9.eE+-]+) (\w+)\)")
ELEMENTS = re.compile(r"^Total elements: (\d+)")
STEP = re.compile(r"#\s+dt=([0-9.eE+-]+)")
KINDS = {"amr_strategy!(inputs": "adapt", "solution = solve(prob": "solve", "build_metric_terms!(metrics": "metric"}
TO_MIB = {"bytes": 1.0 / 1048576, "KiB": 1.0 / 1024, "MiB": 1.0, "GiB": 1024.0}
OFF_PAIRS = (("E2", "E3"), ("E4", "E5"))


def say(*parts: object) -> None:
    print(*parts, sep="\t", flush=True)


def num(value: float, digits: int = 6) -> str:
    return "-" if value != value else f"{value:.{digits}f}"


def read_run(path: Path, interval: float) -> dict:
    """One process's episodes, each with its counters and its timer rows, and its bare collections."""
    run: dict = {"episodes": {}, "values": {}, "order": []}
    episode = None
    kind = ""
    n = 0
    dt = float("nan")
    with open(path, errors="replace") as handle:
        for raw in handle:
            row = raw.rstrip("\n")
            parts = row.split("\t")
            head = parts[0]
            if head == "episode_begin" and len(parts) >= 3:
                episode = {"mode": parts[2], "adapt": [], "solve": [], "metric": [], "fields": {}, "mem": {}}
                run["episodes"][parts[1]] = episode
                run["order"].append(parts[1])
                kind = ""
                dt = float("nan")
                continue
            if head == "episode" and len(parts) >= 3 and parts[1] in run["episodes"]:
                run["episodes"][parts[1]]["fields"] = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
                continue
            if head == "episode_end":
                episode = None
                continue
            if head == "mem" and len(parts) >= 3 and parts[1] in run["episodes"]:
                run["episodes"][parts[1]]["mem"] = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
                continue
            if head == "value" and len(parts) == 4:
                run["values"][(parts[1], parts[2])] = parts[3]
                continue
            if episode is None:
                continue
            found = ELEMENTS.match(row)
            if found:
                n = int(found.group(1))
                continue
            found = STEP.search(row)
            if found:
                dt = float(found.group(1))
                continue
            named = next((name for text, name in KINDS.items() if text in row), "")
            if named:
                kind = named
                continue
            found = TIMER.match(row)
            if found and kind:
                seconds = float(found.group(1))
                mib = float(found.group(3)) * TO_MIB.get(found.group(4), float("nan"))
                substeps = round(interval / dt) if dt == dt and dt > 0 else 0
                episode[kind].append({"n": n, "s": seconds, "mib": mib, "substeps": substeps})
                kind = ""
    return run


def line_fit(points: list[tuple[float, float]]) -> tuple[float, float, int]:
    """Least squares y = a + b x: (a, b, how many points); nan where x does not vary."""
    count = len(points)
    if count < 2 or len({x for x, _ in points}) < 2:
        return float("nan"), float("nan"), count
    mx = sum(x for x, _ in points) / count
    my = sum(y for _, y in points) / count
    sxx = sum((x - mx) ** 2 for x, _ in points)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    slope = sxy / sxx
    return my - slope * mx, slope, count


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def field(episode: dict, name: str) -> float:
    try:
        return float(episode["fields"][name])
    except (KeyError, ValueError):
        return float("nan")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", nargs=3, action="append", required=True, metavar=("MESH", "KIND", "FILE"))
    parser.add_argument("--interval", type=float, default=0.5, help="one remesh interval, amr_freq times the base step")
    parser.add_argument("--amr-freq", type=int, default=20)
    parser.add_argument("--counts", type=int, nargs="+", default=[64, 256, 1024, 4096])
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--worker-factor", type=float, default=6.0, help="throughput of --workers against one (B0.4)")
    parser.add_argument("--agent-rate", type=float, default=840.0, help="the agent side's timesteps per second")
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--budget-gib", type=float, default=32.0)
    args = parser.parse_args(argv)

    runs = []
    for mesh, kind, name in args.run:
        if kind not in ("py", "jl", "thin"):
            raise SystemExit(f"no such kind: {kind}")
        runs.append({"mesh": mesh, "kind": kind, "file": Path(name).name, **read_run(Path(name), args.interval)})
    meshes = list(dict.fromkeys(run["mesh"] for run in runs))
    failures = 0

    def check(signal: str, name: str, ok: bool, *detail: object) -> None:
        nonlocal failures
        failures += not ok
        say("check", signal, name, "OK" if ok else "FAIL", *detail)

    # ------------------------------------------------------ what was measured
    for run in runs:
        for label in run["order"]:
            ep = run["episodes"][label]
            counts = [row["n"] for row in ep["adapt"]]
            say(
                "episode",
                run["mesh"],
                run["kind"],
                run["file"],
                label,
                ep["mode"],
                f"adapts={len(ep['adapt'])}",
                f"solves={len(ep['solve'])}",
                f"metrics={len(ep['metric'])}",
                f"n_min={min(counts, default=0)}",
                f"n_max={max(counts, default=0)}",
                f"adapt_sum_s={num(sum(r['s'] for r in ep['adapt']))}",
                f"solve_sum_s={num(sum(r['s'] for r in ep['solve']))}",
                f"alloc_sum_mib={num(sum(r['mib'] for r in ep['adapt']), 1)}",
                f"wall_ms={ep['fields'].get('wall_ms', '-')}",
                f"gc_ms={ep['fields'].get('gc_ms', '-')}",
                f"pauses={ep['fields'].get('pauses', '-')}",
                f"full_sweeps={ep['fields'].get('full_sweeps', '-')}",
                f"live_after_mib={ep['fields'].get('live_after_mib', '-')}",
                f"footprint_mib={ep['mem'].get('footprint_mib', '-')}",
            )

    # ------------------------------------------------------- Z4, Z5, T1, T2
    bound: dict[str, float] = {}
    for mesh in meshes:
        mine = [run for run in runs if run["mesh"] == mesh]
        sequences = {
            (run["file"], label): tuple(row["n"] for row in run["episodes"][label]["adapt"])
            for run in mine
            for label in run["order"]
        }
        distinct = set(sequences.values())
        lengths = sorted({len(s) for s in distinct})
        check(
            "Z4",
            f"{mesh}:one_element_sequence",
            len(distinct) == 1 and lengths != [0],
            f"episodes={len(sequences)} distinct={len(distinct)} adapts={lengths}",
        )
        for run in mine:
            for label in run["order"]:
                ep = run["episodes"][label]
                if ep["mode"] == "off":
                    quiet = ep["fields"].get("pauses") == "0" and ep["fields"].get("full_sweeps") == "0"
                    check(
                        "Z5",
                        f"{mesh}:{run['file']}:{label}",
                        quiet,
                        f"pauses={ep['fields'].get('pauses')} full_sweeps={ep['fields'].get('full_sweeps')}",
                    )
        off_walls = [
            field(run["episodes"][label], "wall_ms")
            for run in mine
            if run["kind"] == "py"
            for label in run["order"]
            if run["episodes"][label]["mode"] == "off"
        ]
        off_walls = [w for w in off_walls if w == w]
        if len(off_walls) >= 2:
            spread = (max(off_walls) - min(off_walls)) / median(off_walls)
            bound[mesh] = max(0.05, 3.0 * spread)
            say(
                "value",
                mesh,
                "B",
                num(bound[mesh], 4),
                f"off_walls_ms={' '.join(num(w, 1) for w in off_walls)}",
                f"range_over_median={num(spread, 4)}",
            )
        else:
            say("value", mesh, "B", "-", "fewer than two collector-off episodes from Python")
        for run in mine:
            if run["kind"] != "py" or mesh not in bound:
                continue
            eps = run["episodes"]
            if not all(label in eps for label in ("E2", "E3")):
                continue
            on, off = eps["E2"], eps["E3"]
            b = bound[mesh]
            pauses, gc, wall_on, wall_off = (
                field(on, "pauses"),
                field(on, "gc_ms"),
                field(on, "wall_ms"),
                field(off, "wall_ms"),
            )
            if len(on["adapt"]) == len(off["adapt"]) and on["adapt"] and pauses > 0:
                paired = 1000.0 * sum(a["s"] - c["s"] for a, c in zip(on["adapt"], off["adapt"], strict=True))
                target = gc - gc / pauses
                check(
                    "T1",
                    f"{mesh}:{run['file']}",
                    abs(paired - target) <= b * target,
                    f"paired_ms={num(paired, 1)} gc_less_one_pause_ms={num(target, 1)}",
                    f"relative={num((paired - target) / target, 4)} B={num(b, 4)}",
                )
            else:
                check("T1", f"{mesh}:{run['file']}", False, "the two episodes' adapts do not pair")
            target = wall_on - gc
            check(
                "T2",
                f"{mesh}:{run['file']}",
                abs(wall_off - target) <= b * wall_on,
                f"E3_wall_ms={num(wall_off, 1)} E2_wall_less_gc_ms={num(target, 1)}",
                f"difference_over_E2_wall={num((wall_off - target) / wall_on, 4)} B={num(b, 4)}",
            )

    # ------------------------------------------------- the terms, mesh by mesh
    rebuild: dict[str, list] = {"py": [], "jl": []}
    collection: list[tuple[float, float]] = []
    allocation: list[tuple[float, float]] = []
    substep: dict[str, list] = {"full": [], "thin": []}
    footprint: list[tuple[float, float]] = []
    largest = 0
    for mesh in meshes:
        mine = [run for run in runs if run["mesh"] == mesh]
        per: dict[str, list[float]] = {
            key: []
            for key in (
                "n",
                "off_py",
                "off_jl",
                "on_py",
                "pair",
                "mib",
                "solve_full",
                "solve_thin",
                "sub_full",
                "sub_thin",
                "foot",
                "foot_on",
                "live",
                "end_gc",
            )
        }
        for run in mine:
            eps = run["episodes"]
            kind = run["kind"]
            for label in run["order"]:
                ep = eps[label]
                if label == "E1":
                    continue
                for row in ep["adapt"]:
                    per["n"].append(row["n"])
                    if ep["mode"] == "off" and kind in ("py", "jl"):
                        per["off_" + kind].append(row["s"])
                        rebuild[kind].append((row["n"], row["s"]))
                        if kind == "py":
                            per["mib"].append(row["mib"])
                            allocation.append((row["n"], row["mib"]))
                    if ep["mode"] == "on" and kind == "py":
                        per["on_py"].append(row["s"])
                if ep["mode"] == "off" and kind in ("py", "thin"):
                    which = "full" if kind == "py" else "thin"
                    for row in ep["solve"]:
                        per["solve_" + which].append(row["s"])
                        if row["substeps"] > 0:
                            per["sub_" + which].append(row["s"] / row["substeps"])
                            substep[which].append((row["n"], row["s"] / row["substeps"]))
                if kind == "py":
                    try:
                        per["foot"].append(float(ep["mem"]["footprint_mib"]))
                        if label == "E2":
                            per["foot_on"].append(float(ep["mem"]["footprint_mib"]))
                    except (KeyError, ValueError):
                        pass
                    if ep["mode"] == "on":
                        per["live"].append(field(ep, "live_after_mib"))
            if kind == "py":
                for on_label, off_label in OFF_PAIRS:
                    if (
                        on_label in eps
                        and off_label in eps
                        and len(eps[on_label]["adapt"]) == len(eps[off_label]["adapt"])
                    ):
                        for a, c in zip(eps[on_label]["adapt"], eps[off_label]["adapt"], strict=True):
                            per["pair"].append(a["s"] - c["s"])
                            collection.append((a["n"], a["s"] - c["s"]))
                try:
                    per["end_gc"].append(float(run["values"][("end", "full_median_ms")]))
                except (KeyError, ValueError):
                    pass
        top = max(per["n"], default=0)
        largest = max(largest, int(top))
        if per["foot_on"] and top:
            footprint.append((top, max(per["foot_on"])))
        say(
            "mesh",
            mesh,
            f"n_min={int(min(per['n'], default=0))}",
            f"n_median={num(median(per['n']), 1)}",
            f"n_max={int(top)}",
            f"rebuild_py_ms={num(1000 * median(per['off_py']), 3)}",
            f"rebuild_jl_ms={num(1000 * median(per['off_jl']), 3)}",
            f"adapt_on_py_ms={num(1000 * median(per['on_py']), 3)}",
            f"collection_paired_ms={num(1000 * median(per['pair']), 3)}",
            f"end_bare_gc_ms={num(median(per['end_gc']), 3)}",
            f"live_after_on_mib={num(median(per['live']), 1)}",
            f"alloc_per_adapt_mib={num(median(per['mib']), 3)}",
            f"solve_full_ms={num(1000 * median(per['solve_full']), 3)}",
            f"solve_thin_ms={num(1000 * median(per['solve_thin']), 3)}",
            f"substep_full_us={num(1e6 * median(per['sub_full']), 3)}",
            f"substep_thin_us={num(1e6 * median(per['sub_thin']), 3)}",
            f"footprint_before_any_off_mib={num(max(per['foot_on'], default=float('nan')), 1)}",
            f"footprint_peak_mib={num(max(per['foot'], default=float('nan')), 1)}",
        )

    # ------------------------------------------------------------- the fits
    fits = {
        "rebuild_py_s": line_fit(rebuild["py"]),
        "rebuild_jl_s": line_fit(rebuild["jl"]),
        "collection_s": line_fit(collection),
        "alloc_mib": line_fit(allocation),
        "substep_full_s": line_fit(substep["full"]),
        "substep_thin_s": line_fit(substep["thin"]),
        "footprint_on_mib": line_fit(footprint),
    }
    for name, (a, b, count) in fits.items():
        say("fit", name, f"fixed={a:.6g}", f"per_element={b:.6g}", f"points={count}")
    step_name = "substep_thin_s" if fits["substep_thin_s"][0] == fits["substep_thin_s"][0] else "substep_full_s"
    say("value", "model", "advance_from", step_name)
    say("value", "model", "largest_measured_n", largest)

    def at(name: str, n: int) -> float:
        a, b, _ = fits[name]
        return a + b * n

    # ------------------------------------------------------------ the model
    budget_s = args.hours * 3600.0
    for n in args.counts:
        for rounds in args.rounds:
            level = rounds
            rebuild_s = at("rebuild_py_s", n)
            collection_s = at("collection_s", n)
            one_substep = at(step_name, n)
            advance_s = args.amr_freq * 2**level * one_substep
            indicator_s = one_substep / 3.0
            off_s = rounds * (rebuild_s + indicator_s) + advance_s
            on_s = off_s + rounds * collection_s
            steps = rounds * n
            hours = {}
            for key, seconds in (("on", on_s), ("off", off_s)):
                per_step = seconds / steps + 1.0 / args.agent_rate
                hours[key] = args.timesteps * per_step / args.worker_factor / 3600.0
            foot = args.workers * at("footprint_on_mib", n) / 1024.0
            deferred = rounds * at("alloc_mib", n)
            marks = [m for m, flag in (("extrapolated", n > largest), ("level_computed", level > 2)) if flag]
            say(
                "model",
                f"n={n}",
                f"R={rounds}",
                f"level={level}",
                f"rebuild_ms={num(1000 * rebuild_s, 2)}",
                f"collection_ms={num(1000 * collection_s, 2)}",
                f"advance_ms={num(1000 * advance_s, 2)}",
                f"indicator_bound_ms={num(1000 * indicator_s, 3)}",
                f"interval_on_s={num(on_s, 4)}",
                f"interval_off_s={num(off_s, 4)}",
                f"solver_ms_per_step_on={num(1000 * on_s / steps, 4)}",
                f"solver_ms_per_step_off={num(1000 * off_s / steps, 4)}",
                f"hours_on={num(hours['on'], 3)}",
                f"hours_off={num(hours['off'], 3)}",
                f"fits_on={hours['on'] * 3600 <= budget_s}",
                f"fits_off={hours['off'] * 3600 <= budget_s}",
                f"footprint_on_{args.workers}_gib={num(foot, 1)}",
                f"deferred_mib_per_interval_off={num(deferred, 1)}",
                f"memory_fits={foot <= args.budget_gib}",
                ",".join(marks) or "measured_range",
            )

    say("result", "table", "OK" if failures == 0 else "FAIL", failures)
    return 0


if __name__ == "__main__":
    sys.exit(main())

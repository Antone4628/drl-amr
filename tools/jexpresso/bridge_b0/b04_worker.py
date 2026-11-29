"""Bridge roadmap B0.4: N worker processes, each its own Julia runtime, started together and measured.

With the `rl-amr` environment active and, for the kinds that hold Julia, the
variables of REQUIRED set (the workers inherit them):

    python b04_worker.py --n 4 --kind case --root SCRATCH --label n4 --meshes MESHES \
        --case AdvDiff advection2d_dg_insolve_native --reference REFERENCE_DIR
    python b04_worker.py --n 1 --kind bare --root SCRATCH --label bare
    python b04_worker.py --n 1 --kind python --root SCRATCH --label python
    python b04_worker.py --n 4 --kind case ... --kill-one
    python b04_worker.py --n 4 --kind case ... --torch-in-parent

The parent never imports juliacall. It makes one directory per worker,
`ROOT/LABEL/w<k>`, links `meshes` into it, and spawns the workers at once. A
worker changes into its directory, sends its stdout and stderr to `worker.log`
there, and works through its stages, reporting after each:

    python  start, numpy
    bare    start, juliacall
    case    start, juliacall, jexpresso, episode1 ... episode<n>

A stage report holds the seconds since the parent started that worker (`t`),
the seconds since the worker's last report (`dt`), the memory readings of
b04_mem.py, the worker's CPU seconds and thread count and, once Julia is up,
Julia's live heap and JIT bytes. A `case` worker runs `Jexpresso.run_case`
from its own directory, so its output lands under that directory. When every
worker is idle the parent reads the machine's memory, then stops them.

`--kill-one` kills worker 0 with SIGKILL once its first episode has written
five frames, and starts a replacement in a new directory. `--reference` is a
directory every finished episode must equal by `diff -rq`. The parent kills
every worker and fails if the machine's available memory falls under
`--min-available-gib` or its swap in use grows by more than 1 GiB.

Signals of the explanation file's B0.4 checked here: P1, P2, P3, P5, P6.
The Julia functions are b03_snippets.jl, beside this file.
"""

from __future__ import annotations

import argparse
import multiprocessing
import multiprocessing.connection
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import b04_mem

HERE = Path(__file__).resolve().parent
SNIPPETS_JL = HERE / "b03_snippets.jl"

REQUIRED = (
    "PYTHON_JULIACALL_EXE",
    "PYTHON_JULIACALL_PROJECT",
    "JULIA_LOAD_PATH",
    "JULIA_CONDAPKG_BACKEND",
    "PYTHON_JULIACALL_STARTUP_FILE",
    "PYTHON_JULIACALL_THREADS",
)
EXPECTED_JULIACALL = "0.9.36"
WATCHED = ("juliacall", "numpy", "torch", "stable_baselines3", "juliapkg")
KINDS = ("python", "bare", "case")
GIB = 1024**3
KILL_FRAMES = 5
HEAP_JL = "() -> (Int(Base.gc_live_bytes()), isdefined(Base, :jit_total_bytes) ? Int(Base.jit_total_bytes()) : -1)"


def say(*parts: object) -> None:
    """Print one tab-separated line and flush."""
    print(*parts, sep="\t", flush=True)


def thread_count() -> int | None:
    try:
        import psutil

        return psutil.Process().num_threads()
    except Exception:
        return None


def frame_count(directory: Path) -> int:
    try:
        return sum(1 for p in directory.iterdir() if p.is_dir() and p.name.startswith("iter_"))
    except OSError:
        return 0


def episode_dirs(cwd: Path, benchmark: str, case: str) -> list[Path]:
    """The dated output directories a worker's episodes wrote under its own directory, oldest first."""
    try:
        return sorted(p for p in (cwd / "output" / benchmark / case).iterdir() if p.is_dir())
    except OSError:
        return []


def same_tree(reference: Path, directory: Path) -> tuple[bool, str]:
    """`diff -rq reference directory`: (identical, the first line of what differs)."""
    done = subprocess.run(["diff", "-rq", str(reference), str(directory)], capture_output=True, text=True)
    text = (done.stdout + done.stderr).strip()
    return done.returncode == 0 and not text, text.splitlines()[0][:200] if text else ""


def make_worker_dir(root: Path, name: str, meshes: Path | None) -> Path:
    """A new directory for one worker, with `meshes` linked into it."""
    cwd = root / name
    cwd.mkdir(parents=True, exist_ok=False)
    if meshes is not None:
        (cwd / "meshes").symlink_to(meshes, target_is_directory=True)
    return cwd


# -------------------------------------------------------------- the worker


def mpi_dict(text: object) -> dict[str, str]:
    out = {}
    for line in str(text).splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] == "mpi":
            out[parts[1]] = parts[2]
    return out


def serve(conn, spec: dict) -> None:
    """The worker's entry: its own directory, its own log, then the stages."""
    os.chdir(spec["cwd"])
    log = os.open("worker.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.close(log)
    try:
        stages(conn, spec)
    except BaseException as exc:
        try:
            conn.send({"type": "error", "index": spec["index"], "text": f"{type(exc).__name__}: {exc}"[:400]})
        except Exception:
            pass
        raise


def stages(conn, spec: dict) -> None:
    index, kind, t0 = spec["index"], spec["kind"], spec["t0"]
    clock = {"last": t0}
    julia: dict = {}

    def stage(name: str, **extra: object) -> None:
        now = time.time()
        times = os.times()
        message = {
            "type": "stage",
            "index": index,
            "name": name,
            "t": now - t0,
            "dt": now - clock["last"],
            "cpu": times.user + times.system,
            "threads": thread_count(),
            "mem": b04_mem.read(),
        }
        if "heap" in julia:
            live, jit = julia["heap"]()
            message["julia_live"], message["julia_jit"] = int(live), int(jit)
        message.update(extra)
        clock["last"] = now
        conn.send(message)

    stage("start", pid=os.getpid())
    version = None
    if kind == "python":
        import numpy

        stage("numpy", numpy=numpy.__version__)
    else:
        missing = [name for name in REQUIRED if not os.environ.get(name)]
        if missing:
            raise SystemExit("refusing to import juliacall; not set: " + ", ".join(missing))
        import juliacall
        import numpy  # noqa: F401

        version = juliacall.__version__
        jl = juliacall.Main
        jl.seval(f'Base.include(Main, raw"{SNIPPETS_JL}")')
        b03 = jl.B03
        julia["heap"] = jl.seval(HEAP_JL)
        stage("juliacall", add_ok=int(b03.add(40, 2)) == 42, runtime=str(b03.runtime_text()).replace("\n", " | "))
    if kind == "case":
        benchmark, case = spec["case"]
        jl.seval("using Jexpresso")
        stage("jexpresso", mpi=mpi_dict(b03.mpi_text()))
        for i in range(1, spec["episodes"] + 1):
            jl.seval(f'Jexpresso.run_case("{benchmark}", "{case}")')
            jl.seval("flush(stdout)")
            stage(f"episode{i}", mpi=mpi_dict(b03.mpi_text()))
    conn.send({"type": "idle", "index": index})
    conn.recv()
    conn.send(
        {
            "type": "bye",
            "index": index,
            "modules": {name: name in sys.modules for name in WATCHED},
            "juliacall_version": version,
            "main_thread": threading.current_thread() is threading.main_thread(),
            "env_set": all(os.environ.get(name) for name in REQUIRED),
            "mem": b04_mem.read(),
        }
    )
    conn.close()


# -------------------------------------------------------------- the parent


class Worker:
    """What the parent keeps about one worker."""

    def __init__(self, ctx, index: int, cwd: Path, spec: dict) -> None:
        self.index = index
        self.cwd = cwd
        self.stages: dict[str, dict] = {}
        self.idle = False
        self.ended = False
        self.killed = False
        self.error: str | None = None
        self.bye: dict | None = None
        self.conn, child_conn = ctx.Pipe()
        spec = dict(spec, index=index, cwd=str(cwd), t0=time.time())
        self.proc = ctx.Process(target=serve, args=(child_conn, spec))
        self.proc.start()
        child_conn.close()
        say("spawned", f"w{index}", "pid", self.proc.pid, "cwd", cwd)

    @property
    def waiting(self) -> bool:
        return not (self.idle or self.ended)


def print_stage(message: dict) -> None:
    parts = [
        "stage",
        f"w{message['index']}",
        message["name"],
        f"t={message['t']:.2f}",
        f"dt={message['dt']:.2f}",
        f"cpu={message['cpu']:.2f}",
        f"threads={message['threads']}",
        *b04_mem.fields(message["mem"]),
    ]
    if "julia_live" in message:
        parts.append(f"julia_live_mib={message['julia_live'] / b04_mem.MIB:.1f}")
        parts.append(f"julia_jit_mib={message['julia_jit'] / b04_mem.MIB:.1f}")
    for key in ("pid", "numpy", "add_ok", "runtime", "mpi"):
        if key in message:
            parts.append(f"{key}={message[key]}")
    say(*parts)


class Checks:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, signal: str, name: str, ok: bool, detail: object = "") -> None:
        ok = bool(ok)
        if not ok:
            self.failures += 1
        say("check", signal, name, "OK" if ok else "FAIL", detail)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--kind", choices=KINDS, default="case")
    parser.add_argument("--root", type=Path, required=True, help="an existing scratch directory outside the clone")
    parser.add_argument("--label", required=True, help="a new directory under --root")
    parser.add_argument("--meshes", type=Path, help="the directory each worker links as ./meshes")
    parser.add_argument("--case", nargs=2, metavar=("BENCHMARK", "CASE"))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--reference", type=Path, help="every finished episode must equal it by diff -rq")
    parser.add_argument("--frames", type=int, default=41)
    parser.add_argument("--torch-in-parent", action="store_true")
    parser.add_argument("--kill-one", action="store_true")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--min-available-gib", type=float, default=8.0)
    args = parser.parse_args(argv)

    if args.n < 1:
        raise SystemExit("--n is at least 1")
    if args.kind != "python":
        missing = [name for name in REQUIRED if not os.environ.get(name)]
        if missing:
            raise SystemExit("the workers would refuse to import juliacall; not set: " + ", ".join(missing))
    if args.kind == "case":
        if args.case is None or args.meshes is None:
            raise SystemExit("--kind case needs --case BENCHMARK CASE and --meshes")
        for name in args.case:
            if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                raise SystemExit(f"not a plain case name: {name!r}")
        if not args.meshes.is_dir():
            raise SystemExit(f"--meshes is not a directory: {args.meshes}")
    if args.kill_one and (args.kind != "case" or args.n < 2):
        raise SystemExit("--kill-one needs --kind case and --n of at least 2")
    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"--root is not a directory: {root}")
    for place in (root, *root.parents):
        if (place / "Project.toml").exists():
            raise SystemExit(f"--root is inside a Julia project: {place}")
    rung = root / args.label
    if rung.exists():
        raise SystemExit(f"the rung's directory exists already: {rung}")
    meshes = args.meshes.resolve() if args.meshes is not None else None
    reference = args.reference.resolve() if args.reference is not None else None
    if reference is not None and not reference.is_dir():
        raise SystemExit(f"--reference is not a directory: {reference}")

    say("mode", "workers", "n", args.n, "kind", args.kind, "label", args.label, "pid", os.getpid())
    say("python", sys.version.split()[0], sys.executable)
    say("rung_directory", rung)
    if args.torch_in_parent:
        import numpy  # noqa: F401
        import torch

        say("parent_torch", torch.__version__, "threads", torch.get_num_threads(), float(torch.zeros(1).sum()))

    checks = Checks()
    system_before = b04_mem.system()
    say("system", "before", *b04_mem.fields(system_before, b04_mem.SYSTEM_KEYS))
    say("parent_mem", "before", *b04_mem.fields(b04_mem.read()))

    ctx = multiprocessing.get_context("spawn")
    spec = {"kind": args.kind, "case": args.case, "episodes": args.episodes}
    t_begin = time.monotonic()
    workers = [Worker(ctx, k, make_worker_dir(rung, f"w{k}", meshes), spec) for k in range(args.n)]
    say("all_spawned_seconds", f"{time.monotonic() - t_begin:.2f}")

    victim = workers[0] if args.kill_one else None
    replacement: Worker | None = None
    stopped_by = ""
    last_guard = 0.0
    while any(w.waiting for w in workers):
        by_conn = {w.conn: w for w in workers if w.waiting}
        for conn in multiprocessing.connection.wait(list(by_conn), timeout=0.05):
            w = by_conn[conn]
            try:
                message = conn.recv()
            except (EOFError, ConnectionError) as exc:
                w.ended = True
                say("pipe_ended", f"w{w.index}", type(exc).__name__, f"{time.monotonic() - t_begin:.2f}")
                continue
            if message["type"] == "stage":
                w.stages[message["name"]] = message
                print_stage(message)
            elif message["type"] == "idle":
                w.idle = True
                say("idle", f"w{w.index}", f"{time.monotonic() - t_begin:.2f}")
            elif message["type"] == "error":
                w.error = message["text"]
                say("worker_error", f"w{w.index}", message["text"])
        if victim is not None and not victim.killed and "jexpresso" in victim.stages:
            for directory in episode_dirs(victim.cwd, *args.case):
                frames = frame_count(directory)
                if frames >= KILL_FRAMES:
                    victim.proc.kill()
                    victim.killed = True
                    say("killed", f"w{victim.index}", "frames_at_signal", frames, directory.name)
                    replacement = Worker(ctx, args.n, make_worker_dir(rung, f"w{args.n}", meshes), spec)
                    workers.append(replacement)
                    break
        now = time.monotonic()
        if now - last_guard >= 1.0:
            last_guard = now
            current = b04_mem.system()
            if current["available"] is not None and current["available"] < args.min_available_gib * GIB:
                stopped_by = "available_memory"
            elif None not in (current["swap_used"], system_before["swap_used"]) and (
                current["swap_used"] - system_before["swap_used"] > GIB
            ):
                stopped_by = "swap_growth"
        if not stopped_by and now - t_begin >= args.timeout:
            stopped_by = "timeout"
        if stopped_by:
            say("stopped", stopped_by, *b04_mem.fields(b04_mem.system(), b04_mem.SYSTEM_KEYS))
            for w in workers:
                if w.proc.is_alive():
                    w.proc.kill()
            break
    say("all_idle_seconds", f"{time.monotonic() - t_begin:.2f}")

    system_alive = b04_mem.system()
    say("system", "all_alive", *b04_mem.fields(system_alive, b04_mem.SYSTEM_KEYS))
    if None not in (system_alive["used"], system_before["used"]):
        say("system", "used_delta_mib", f"{(system_alive['used'] - system_before['used']) / b04_mem.MIB:.1f}")
    say("parent_mem", "all_alive", *b04_mem.fields(b04_mem.read()))

    for w in workers:
        if w.idle and not w.ended:
            try:
                w.conn.send("stop")
                if w.conn.poll(60.0):
                    w.bye = w.conn.recv()
            except (EOFError, ConnectionError, OSError) as exc:
                say("stop_failed", f"w{w.index}", type(exc).__name__)
    for w in workers:
        w.proc.join(60.0)
        if w.proc.is_alive():
            w.proc.kill()
            w.proc.join(10.0)
        say("exit", f"w{w.index}", "exitcode", w.proc.exitcode, "killed", w.killed)
        if w.bye is not None:
            say("bye", f"w{w.index}", *b04_mem.fields(w.bye["mem"]), f"modules={w.bye['modules']}")
    say("system", "after", *b04_mem.fields(b04_mem.system(), b04_mem.SYSTEM_KEYS))

    # ---------------------------------------------------------- the checks
    checks.check("run", "not_stopped", not stopped_by, stopped_by)
    finished = [w for w in workers if not w.killed]
    for w in finished:
        tag = f"w{w.index}"
        bye = w.bye or {}
        checks.check("P3", f"{tag}:exit_0", w.proc.exitcode == 0, w.proc.exitcode)
        checks.check("run", f"{tag}:no_error", w.error is None and w.bye is not None, w.error or "")
        if args.kind == "python" or not bye:
            continue
        modules = bye["modules"]
        checks.check("P1", f"{tag}:juliacall_version", bye["juliacall_version"] == EXPECTED_JULIACALL)
        checks.check("P1", f"{tag}:variables_set", bye["env_set"])
        checks.check("P1", f"{tag}:juliapkg_never_imported", not modules["juliapkg"])
        checks.check("P1", f"{tag}:torch_absent", not modules["torch"])
        checks.check("P1", f"{tag}:main_thread", bye["main_thread"])
        if args.kind != "case":
            continue
        mpi = w.stages.get(f"episode{args.episodes}", {}).get("mpi", {})
        ok = mpi.get("initialized") == "true" and mpi.get("size") == "1" and mpi.get("rank") == "0"
        checks.check("P3", f"{tag}:mpi_one_rank", ok, mpi)
        directories = episode_dirs(w.cwd, *args.case)
        checks.check("P2", f"{tag}:directory_count", len(directories) == args.episodes, len(directories))
        for directory in directories:
            frames = frame_count(directory)
            checks.check("P2", f"{tag}:{directory.name}:frames", frames == args.frames, frames)
            if reference is not None:
                same, detail = same_tree(reference, directory)
                checks.check("P2", f"{tag}:{directory.name}:identical", same, detail)
        say("record", tag, "mesh_log_in_own_directory", (w.cwd / "mesh.log").exists())
    checks.check("P1", "juliacall_absent_from_parent", "juliacall" not in sys.modules)
    if args.torch_in_parent:
        checks.check("P6", "torch_in_parent", "torch" in sys.modules)
    if victim is not None:
        checks.check("P5", "victim_killed", victim.killed)
        checks.check("P5", "victim_pipe_ended", victim.ended)
        checks.check("P5", "victim_ended_by_sigkill", victim.proc.exitcode == -9, victim.proc.exitcode)
        partial = [(d.name, frame_count(d)) for d in episode_dirs(victim.cwd, *args.case)]
        say("record", "P5", "victim_directories", partial)
        done = replacement is not None and replacement.bye is not None
        checks.check("P5", "replacement_finished", done)

    # --------------------------------------------------------- the summary
    names = [name for name in workers[0].stages] if not workers[0].killed else [name for name in workers[-1].stages]
    for name in names:
        rows = [w.stages[name] for w in finished if name in w.stages]
        if not rows:
            continue
        parts = ["summary", name, f"workers={len(rows)}"]
        for key in ("t", "dt", "cpu"):
            values = [row[key] for row in rows]
            parts.append(f"{key}_min={min(values):.2f}")
            parts.append(f"{key}_median={statistics.median(values):.2f}")
            parts.append(f"{key}_max={max(values):.2f}")
        for key in ("footprint", "uss", "rss"):
            values = [row["mem"][key] for row in rows if row["mem"][key] is not None]
            if len(values) == len(rows):
                parts.append(f"{key}_sum_mib={sum(values) / b04_mem.MIB:.1f}")
                parts.append(f"{key}_max_mib={max(values) / b04_mem.MIB:.1f}")
        say(*parts)
    say("modules_at_end", *(f"{m}={m in sys.modules}" for m in WATCHED))
    say("result", "workers", "OK" if checks.failures == 0 else "FAIL", checks.failures)
    say("mode_done", "workers")
    return 0 if checks.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

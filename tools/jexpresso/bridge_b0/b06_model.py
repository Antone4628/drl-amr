"""Bridge roadmap B0.6: bare collections over a ballast, and five episodes of one case with the collector on and off.

With the `rl-amr` environment active and the variables of REQUIRED set:

    python b06_model.py ballast --root SCRATCH --label ballast1
    python b06_model.py sequence --root SCRATCH --label m04_py1 --meshes MESHES \
        --case AdvDiff advection2d_dg_insolve_native --reference REFERENCE_DIR --frames 41 --adapts 39

One mode per process. The process makes the directory `ROOT/LABEL`, links
`meshes` into it and changes into it, so a case's output lands there; it then
imports juliacall and numpy, includes b06_model.jl and loads Jexpresso.

    ballast   ten bare full collections with nothing added, over `--mib` MiB
              of large numeric arrays, over about as much in small arrays, and
              with nothing again (signal Z6)
    sequence  ten bare collections, then E1 (cold, collector on), E2 (on),
              E3 (off), E4 (on), E5 (off), then ten bare collections

Around each episode Julia reads `Base.gc_num()` (collections, time in
collection, full sweeps) and the live heap; after it this process reads its
own memory (b04_mem.py) and compares the episode's new directory, file by
file and without starting a child process, with `--reference` if one is given
and otherwise with the first episode's own directory. Episodes are kept more
than a second apart, since an output directory is named to the second. A
watchdog process, started before juliacall is imported, kills this one if the
machine's available memory falls under `--min-available-gib`.

A case's deck may read INSOLVE_TEND and INSOLVE_DT_OUT from the environment;
they are this process's, set in front of `python`, and printed.

Julia's own output shares this process's stdout; the lines to read are
`runtime`, `gc`, `episode`, `mem`, `value`, `check` and `result`, and
Jexpresso's own timer lines, which b06_table.py pairs with the element count
printed above each.

Signals of the explanation file's B0.6 checked here: Z1, Z2 or Z3 (within
this process), Z5, Z6. The Julia functions are b06_model.jl, beside this file.
"""

from __future__ import annotations

import argparse
import filecmp
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import b04_mem

HERE = Path(__file__).resolve().parent
MODEL_JL = HERE / "b06_model.jl"

REQUIRED = (
    "PYTHON_JULIACALL_EXE",
    "PYTHON_JULIACALL_PROJECT",
    "JULIA_LOAD_PATH",
    "JULIA_CONDAPKG_BACKEND",
    "PYTHON_JULIACALL_STARTUP_FILE",
    "PYTHON_JULIACALL_THREADS",
)
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "INSOLVE_TEND", "INSOLVE_DT_OUT")
EXPECTED_JULIACALL = "0.9.36"
WATCHED = ("juliacall", "numpy", "torch", "stable_baselines3", "juliapkg")
# The sequence of the explanation file's B0.6; b06_model.jl holds the same list.
SEQUENCE = (("E1", "on"), ("E2", "on"), ("E3", "off"), ("E4", "on"), ("E5", "off"))
GAP_SECONDS = 1.1
GC_CALLS = 10
GIB = 1024**3

WATCHDOG = """
import os, signal, sys, time
import psutil
pid, floor = int(sys.argv[1]), float(sys.argv[2])
while True:
    try:
        os.kill(pid, 0)
    except OSError:
        break
    if psutil.virtual_memory().available < floor:
        sys.stderr.write("b06 watchdog: available memory under the floor; killing %d\\n" % pid)
        sys.stderr.flush()
        os.kill(pid, signal.SIGKILL)
        break
    time.sleep(1.0)
"""


def say(*parts: object) -> None:
    """Print one tab-separated line and flush."""
    print(*parts, sep="\t", flush=True)


class Checks:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, signal: str, name: str, ok: bool, detail: object = "") -> None:
        ok = bool(ok)
        if not ok:
            self.failures += 1
        say("check", signal, name, "OK" if ok else "FAIL", detail)


def frame_count(directory: Path) -> int:
    try:
        return sum(1 for p in directory.iterdir() if p.is_dir() and p.name.startswith("iter_"))
    except OSError:
        return 0


def episode_dirs(cwd: Path, benchmark: str, case: str) -> set[Path]:
    try:
        return {p for p in (cwd / "output" / benchmark / case).iterdir() if p.is_dir()}
    except OSError:
        return set()


def tree_difference(reference: Path, directory: Path) -> str:
    """The first difference between two directory trees, byte for byte, or the empty string."""
    pending = [(reference, directory)]
    while pending:
        left, right = pending.pop()
        pair = filecmp.dircmp(left, right, ignore=[])
        if pair.left_only:
            return f"only in {left}: {sorted(pair.left_only)[0]}"
        if pair.right_only:
            return f"only in {right}: {sorted(pair.right_only)[0]}"
        if pair.common_funny:
            return f"not comparable in {left}: {sorted(pair.common_funny)[0]}"
        _, mismatch, errors = filecmp.cmpfiles(left, right, pair.common_files, shallow=False)
        if mismatch or errors:
            return f"differs: {left / sorted(mismatch + errors)[0]}"
        pending.extend((left / name, right / name) for name in pair.common_dirs)
    return ""


def fields_of(text: str, kind: str) -> dict[str, str]:
    """The `key=value` fields of the last line of `text` whose first field is `kind`."""
    out: dict[str, str] = {}
    for row in text.splitlines():
        parts = row.split("\t")
        if parts and parts[0] == kind:
            out = dict(part.split("=", 1) for part in parts[1:] if "=" in part)
    return out


def runtime_of(text: str) -> dict[str, str]:
    out = {}
    for row in text.splitlines():
        parts = row.split("\t")
        if len(parts) == 3 and parts[0] == "runtime":
            out[parts[1]] = parts[2]
    return out


def emit(checks: Checks, text: str) -> None:
    """Print Julia's lines, counting any `check` line that failed."""
    for row in text.splitlines():
        parts = row.split("\t")
        if len(parts) >= 4 and parts[0] == "check" and parts[3] != "OK":
            checks.failures += 1
        print(row, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("ballast", "sequence"))
    parser.add_argument("--root", type=Path, required=True, help="an existing scratch directory outside the clone")
    parser.add_argument("--label", required=True, help="a new directory under --root; the process runs in it")
    parser.add_argument("--meshes", type=Path, help="the directory linked as ./meshes")
    parser.add_argument("--case", nargs=2, metavar=("BENCHMARK", "CASE"))
    parser.add_argument("--reference", type=Path, help="every episode's directory must equal it (Z2)")
    parser.add_argument("--frames", type=int, default=41, help="the frames every episode must write")
    parser.add_argument("--mib", type=int, default=512, help="the ballast's size")
    parser.add_argument("--min-available-gib", type=float, default=8.0)
    args = parser.parse_args(argv)

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        raise SystemExit("refusing to import juliacall; not set: " + ", ".join(missing))
    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"--root is not a directory: {root}")
    for place in (root, *root.parents):
        if (place / "Project.toml").exists():
            raise SystemExit(f"--root is inside a Julia project: {place}")
    cwd = root / args.label
    if cwd.exists():
        raise SystemExit(f"the directory exists already: {cwd}")
    reference = None
    if args.mode == "sequence":
        if args.case is None or args.meshes is None:
            raise SystemExit("sequence needs --case BENCHMARK CASE and --meshes")
        for name in args.case:
            if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                raise SystemExit(f"not a plain case name: {name!r}")
        if not args.meshes.is_dir():
            raise SystemExit(f"--meshes is not a directory: {args.meshes}")
        if args.reference is not None:
            reference = args.reference.resolve()
            if not reference.is_dir():
                raise SystemExit(f"--reference is not a directory: {reference}")

    cwd.mkdir(parents=True)
    if args.meshes is not None:
        (cwd / "meshes").symlink_to(args.meshes.resolve(), target_is_directory=True)
    os.chdir(cwd)
    say("mode", args.mode, "label", args.label, "pid", os.getpid())
    say("python", sys.version.split()[0], sys.executable)
    say("cwd", cwd)
    for name in (*REQUIRED, *RECORDED):
        say("env", name, os.environ.get(name, "<unset>"))

    watchdog = subprocess.Popen(
        [sys.executable, "-c", WATCHDOG, str(os.getpid()), str(args.min_available_gib * GIB)],
        stdin=subprocess.DEVNULL,
    )
    say("watchdog", "pid", watchdog.pid, "floor_gib", args.min_available_gib)

    t0 = time.perf_counter()
    import juliacall
    import numpy  # noqa: F401

    say("imported", "juliacall", juliacall.__version__, f"{time.perf_counter() - t0:.2f}")
    jl = juliacall.Main
    jl.seval(f'Base.include(Main, raw"{MODEL_JL}")')
    b06 = jl.B06
    gc_text, ballast_text = b06.gc_text, b06.ballast_text
    episode_text, runtime_text = b06.episode_text, b06.runtime_text
    t0 = time.perf_counter()
    jl.seval("using Jexpresso")
    say("loaded", "jexpresso", f"{time.perf_counter() - t0:.2f}")
    runtime = str(runtime_text())
    print(runtime, flush=True)
    say("mem", "loaded", *b04_mem.fields(b04_mem.read()))

    checks = Checks()
    episodes: dict[str, dict[str, str]] = {}
    if args.mode == "ballast":
        emit(checks, str(ballast_text(args.mib)))
        say("mem", "ballast_done", *b04_mem.fields(b04_mem.read()))
    else:
        benchmark, case = args.case
        emit(checks, str(gc_text("start", GC_CALLS)))
        signal = "Z2" if reference is not None else "Z3"
        first: Path | None = None
        for label, mode in SEQUENCE:
            time.sleep(GAP_SECONDS)
            before = episode_dirs(cwd, benchmark, case)
            say("episode_begin", label, mode)
            text = str(episode_text(benchmark, case, label, mode))
            print(text, flush=True)
            say("episode_end", label)
            episodes[label] = fields_of(text, "episode")
            say("mem", label, *b04_mem.fields(b04_mem.read()))
            new = sorted(episode_dirs(cwd, benchmark, case) - before)
            checks.check(signal, f"{label}:one_new_directory", len(new) == 1, [p.name for p in new])
            for directory in new:
                say("directory", label, directory)
                frames = frame_count(directory)
                checks.check(signal, f"{label}:{directory.name}:frames", frames == args.frames, frames)
                against = reference if reference is not None else first
                if against is None:
                    say("record", signal, f"{label}:{directory.name}", "the process's first directory")
                else:
                    detail = tree_difference(against, directory)
                    checks.check(signal, f"{label}:{directory.name}:identical_to:{against.name}", not detail, detail)
                if first is None:
                    first = directory
        emit(checks, str(gc_text("end", GC_CALLS)))

    # ---------------------------------------------------------- the checks
    seen = runtime_of(runtime)
    checks.check("Z1", "juliacall_version", juliacall.__version__ == EXPECTED_JULIACALL, juliacall.__version__)
    checks.check("Z1", "variables_set", all(os.environ.get(name) for name in REQUIRED))
    checks.check("Z1", "openblas_num_threads_env", os.environ.get("OPENBLAS_NUM_THREADS") == "1")
    checks.check("Z1", "blas_threads_in_julia", seen.get("blas_threads") == "1", seen.get("blas_threads"))
    checks.check("Z1", "juliapkg_never_imported", "juliapkg" not in sys.modules)
    checks.check("Z1", "torch_absent", "torch" not in sys.modules)
    checks.check("Z1", "main_thread", threading.current_thread() is threading.main_thread())

    for label, mode in SEQUENCE:
        row = episodes.get(label)
        if row is None:
            continue
        pauses, sweeps = int(row["pauses"]), int(row["full_sweeps"])
        wall, gc = float(row["wall_ms"]), float(row["gc_ms"])
        if mode == "off":
            checks.check("Z5", f"{label}_no_pause", pauses == 0, pauses)
            checks.check("Z5", f"{label}_no_full_sweep", sweeps == 0, sweeps)
        else:
            per = gc / sweeps if sweeps else float("nan")
            say("value", label, "gc_ms_per_full_sweep", f"{per:.3f}")
            say("value", label, "pauses_less_full_sweeps", pauses - sweeps)
        say("value", label, "wall_less_gc_ms", f"{wall - gc:.3f}")

    if watchdog.poll() is None:
        watchdog.terminate()
    watchdog.wait(10.0)
    say("modules_at_end", *(f"{m}={m in sys.modules}" for m in WATCHED))
    say("result", args.mode, "OK" if checks.failures == 0 else "FAIL", checks.failures)
    say("mode_done", args.mode)
    return 0 if checks.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

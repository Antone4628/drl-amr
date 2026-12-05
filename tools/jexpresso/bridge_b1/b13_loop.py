"""Bridge B1.3: the glue's own loop, from Python.

Starts Julia through juliacall on Jexpresso's own project and runs
``b13_loop.jl``: the sequence a plain Julia process runs as a script. It judges
signal L2 itself, as ``b12_case.py`` does (juliacall's version, the six
variables, juliapkg never imported, numpy and torch absent, the main thread),
and takes the count of failed checks from the Julia side.

``--mode`` says who composes the run:

  replay   the Julia file, inside one function body
  steps    the Julia file, one call at a time
  calls    this script: every call of the glue (load, build, start, and then
           advance, flags, adapt until the run is finished) is made from
           Python on a handle it keeps, the way an adapter will, and each
           result is handed to a reporter the Julia file defines

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in, and with INSOLVE_TEND=2.0 for the declared signals. It
refuses to import juliacall unless the six variables of
JEXPRESSO_RUN_RECIPES.md section 8.21 are set.

    python b13_loop.py --mode calls --julia-file /path/to/b13_loop.jl \
        --case-dir /path/to/case --control-mesh-log /path/to/mesh.log
"""

import argparse
import os
import sys
import threading
import time

REQUIRED = (
    "PYTHON_JULIACALL_EXE",
    "PYTHON_JULIACALL_PROJECT",
    "JULIA_LOAD_PATH",
    "JULIA_CONDAPKG_BACKEND",
    "PYTHON_JULIACALL_STARTUP_FILE",
    "PYTHON_JULIACALL_THREADS",
)
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "INSOLVE_TEND")
JULIACALL_VERSION = "0.9.36"
MODES = {"replay": "replay", "steps": "steps", "calls": "host"}

# Written here and not read from the glue: git's tree hash of the case
# directory in drl-amr and git's blob hash of the mesh file.
TREE = "4d878ee8d4880433418f6ca7766aec9f7b77d04a"
BLOB = "79072abf9e7a58d37833bc038737ba9ddb9bf53e"
EQUATIONS = "AdvDiff"

# The most segments a run driven from here may take before it is stopped: the
# deck's default end time gives 40.
SEGMENT_LIMIT = 100


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def drive(jl, case_dir):
    """Make every call of the glue from Python, reporting each to the Julia file."""
    glue = {
        name: jl.seval("JexpressoGlue." + name)
        for name in ("load_case", "build_mesh", "start_run", "advance!", "case_flags", "adapt!", "finished")
    }
    report = {
        name: jl.seval("Main.b13_" + name)
        for name in ("report_build", "report_start", "report_segment", "report_flags", "report_adapt", "close")
    }

    start = time.perf_counter()
    case = glue["load_case"](case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=BLOB)
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    built = glue["build_mesh"](case)
    report["report_build"](case, built, load_s, time.perf_counter() - start)

    start = time.perf_counter()
    run = glue["start_run"](built)
    report["report_start"](run, time.perf_counter() - start)

    for _ in range(SEGMENT_LIMIT):
        start = time.perf_counter()
        solution = glue["advance!"](run)
        report["report_segment"](run, solution, time.perf_counter() - start)
        if glue["finished"](run):
            break
        start = time.perf_counter()
        flags = glue["case_flags"](run)
        report["report_flags"](run, flags, time.perf_counter() - start)
        start = time.perf_counter()
        glue["adapt!"](run, flags)
        report["report_adapt"](run, time.perf_counter() - start)
    else:
        raise RuntimeError(f"the run was not finished after {SEGMENT_LIMIT} segments")
    report["close"](run)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=sorted(MODES))
    parser.add_argument("--julia-file", required=True, help="absolute path of b13_loop.jl")
    parser.add_argument("--case-dir", required=True, help="the case directory to load")
    parser.add_argument("--control-mesh-log", required=True, help="mesh.log of the native control")
    args = parser.parse_args()

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        line("refused", "missing", ",".join(missing))
        return 2
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2
    if not os.path.isdir(args.case_dir):
        line("refused", "no_case_dir", args.case_dir)
        return 2
    if not os.path.isdir("meshes"):
        line("refused", "no_meshes_in_cwd", os.getcwd())
        return 2

    # The Julia file reads these three from the environment.
    os.environ["B13_MODE"] = MODES[args.mode]
    os.environ["B13_CASE_DIR"] = os.path.abspath(args.case_dir)
    os.environ["B13_CONTROL_MESH_LOG"] = os.path.abspath(args.control_mesh_log)

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mode", args.mode)
    for name in REQUIRED:
        line("record", "env", name, os.environ[name])
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "unset"))

    start = time.perf_counter()
    import juliacall
    from juliacall import Main as jl

    version = getattr(juliacall, "__version__", "unknown")
    line("record", "juliacall_up_s", round(time.perf_counter() - start, 2))
    check("L2", version == JULIACALL_VERSION, "juliacall", version)

    import psutil

    process = psutil.Process()
    line("record", "threads_after_juliacall", process.num_threads())

    # In every mode the Julia file is included first: in `replay` and `steps`
    # it runs the case; in `calls` it defines the reporters and runs nothing.
    julia_error = ""
    include = jl.seval("f -> Base.include(Main, f)")
    try:
        include(os.path.abspath(args.julia_file))
        if args.mode == "calls":
            drive(jl, os.environ["B13_CASE_DIR"])
    except Exception as err:  # a Julia error arrives as juliacall.JuliaError
        julia_error = " | ".join(str(err).splitlines()[:8])
    sys.stdout.flush()

    julia_failed = int(jl.seval("isdefined(Main, :B13_FAILED) ? Main.B13_FAILED[] : -1"))
    line("record", "julia_failed_checks", julia_failed)
    if julia_error:
        line("record", "julia_error", julia_error)
    check("L1", not julia_error and julia_failed == 0, "julia_sequence_clean")

    line("record", "threads_after_sequence", process.num_threads())
    check("L2", "juliapkg" not in sys.modules, "juliapkg_never_imported")
    check("L2", "numpy" not in sys.modules, "numpy_absent")
    check("L2", "torch" not in sys.modules, "torch_absent")
    check("L2", threading.current_thread() is threading.main_thread(), "main_thread")

    line("result", "python", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "loop")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

"""The replay regression, the Python leg: every call of the glue made from Python.

Starts Julia through juliacall on Jexpresso's own project, includes
``replay_glue.jl`` in its ``host`` mode (which defines reporters and runs
nothing), and then makes every call of JexpressoGlue itself, on handles it
keeps, the way the adapter will: load, build, start, and then advance, flags,
adapt until the run is finished. Each result is handed to a reporter.

``replay_regression.py`` runs this file in a directory of its own with
``meshes`` linked in, with the six variables of JEXPRESSO_RUN_RECIPES.md
section 8.21 set. The script refuses to import juliacall without them.

    python replay_glue.py --julia-file /path/to/replay_glue.jl --case-dir /path/to/case \
        --equations AdvDiff --tree <tree hash> --blob <blob hash>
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

# The most segments a run driven from here may take before it is stopped: the
# deck's default end time gives 40.
SEGMENT_LIMIT = 100


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def drive(jl, args):
    """Make every call of the glue from Python, reporting each to the Julia file."""
    glue = {
        name: jl.seval("JexpressoGlue." + name)
        for name in ("load_case", "build_mesh", "start_run", "advance!", "case_flags", "adapt!", "finished")
    }
    report = {
        name: jl.seval("Main.rg_" + name) for name in ("report_start", "report_segment", "report_adapt", "close")
    }

    start = time.perf_counter()
    case = glue["load_case"](
        args.case_dir, equations=args.equations, expected_tree=args.tree, expected_mesh_blob=args.blob
    )
    built = glue["build_mesh"](case)
    run = glue["start_run"](built)
    report["report_start"](run)

    for _ in range(SEGMENT_LIMIT):
        solution = glue["advance!"](run)
        report["report_segment"](run, solution)
        if glue["finished"](run):
            break
        flags = glue["case_flags"](run)
        glue["adapt!"](run, flags)
        report["report_adapt"](run)
    else:
        raise RuntimeError(f"the run was not finished after {SEGMENT_LIMIT} segments")
    line("record", "run_seconds", round(time.perf_counter() - start, 2))
    report["close"](run)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--julia-file", required=True, help="absolute path of replay_glue.jl")
    parser.add_argument("--case-dir", required=True, help="the case directory to load")
    parser.add_argument("--equations", required=True, help="the equations name, e.g. AdvDiff")
    parser.add_argument("--tree", required=True, help="git's tree hash of the case directory")
    parser.add_argument("--blob", required=True, help="git's blob hash of the mesh file")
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
    args.case_dir = os.path.abspath(args.case_dir)

    # The Julia file reads these five from the environment.
    os.environ["REPLAY_MODE"] = "host"
    os.environ["REPLAY_CASE_DIR"] = args.case_dir
    os.environ["REPLAY_EQUATIONS"] = args.equations
    os.environ["REPLAY_TREE"] = args.tree
    os.environ["REPLAY_BLOB"] = args.blob

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    line("record", "leg", "glue_python")
    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    for name in REQUIRED:
        line("record", "env", name, os.environ[name])
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "(unset)"))

    start = time.perf_counter()
    import juliacall
    from juliacall import Main as jl

    version = getattr(juliacall, "__version__", "unknown")
    line("record", "juliacall_up_s", round(time.perf_counter() - start, 2))
    check("G2", version == JULIACALL_VERSION, "juliacall", version)

    julia_error = ""
    include = jl.seval("f -> Base.include(Main, f)")
    try:
        include(os.path.abspath(args.julia_file))
        drive(jl, args)
    except Exception as err:  # a Julia error arrives as juliacall.JuliaError
        julia_error = " | ".join(str(err).splitlines()[:8])
    sys.stdout.flush()

    julia_failed = int(jl.seval("isdefined(Main, :RG_FAILED) ? Main.RG_FAILED[] : -1"))
    line("record", "julia_failed_checks", julia_failed)
    if julia_error:
        line("record", "julia_error", julia_error)
    check("G2", not julia_error and julia_failed == 0, "julia_sequence_clean")
    check("G2", "juliapkg" not in sys.modules, "juliapkg_never_imported")
    check("G2", "numpy" not in sys.modules, "numpy_absent")
    check("G2", "torch" not in sys.modules, "torch_absent")
    check("G2", threading.current_thread() is threading.main_thread(), "main_thread")

    line("result", "python", "OK" if failed == 0 else "FAIL", failed)
    line("python_done")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

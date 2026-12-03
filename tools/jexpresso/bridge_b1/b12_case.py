"""Bridge B1.2: the glue's loader and build, from Python.

Starts Julia through juliacall on Jexpresso's own project and runs
``b12_case.jl``: the sequence a plain Julia process runs as a script. It judges
signal L2 itself, as ``b11_glue.py`` does (juliacall's version, the six
variables, juliapkg never imported, numpy and torch absent, the main thread),
and takes the count of failed checks from the Julia side.

``--mode`` says who composes the load and the build:

  statements   the Julia file, as two of its top-level statements
  function     the Julia file, inside one function body (signal W1)
  calls        this script, as two calls through juliacall on handles it keeps,
               the way an adapter will; the Julia file then reports on what it
               is given. Here this script also judges M1 before the load and
               O1's listing of the output directory between the two calls.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in. It refuses to import juliacall unless the six variables
of JEXPRESSO_RUN_RECIPES.md section 8.21 are set.

    python b12_case.py --mode calls --julia-file /path/to/b12_case.jl \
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
MODES = {"statements": "statements", "function": "function", "calls": "given"}

# Written here and not read from the glue: git's tree hash of the case
# directory in drl-amr and git's blob hash of the mesh file.
TREE = "4d878ee8d4880433418f6ca7766aec9f7b77d04a"
BLOB = "79072abf9e7a58d37833bc038737ba9ddb9bf53e"
EQUATIONS = "AdvDiff"


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=sorted(MODES))
    parser.add_argument("--julia-file", required=True, help="absolute path of b12_case.jl")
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
    os.environ["B12_MODE"] = MODES[args.mode]
    os.environ["B12_CASE_DIR"] = os.path.abspath(args.case_dir)
    os.environ["B12_CONTROL_MESH_LOG"] = os.path.abspath(args.control_mesh_log)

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

    julia_error = ""
    if args.mode == "calls":
        # The adapter's shape: load the packages once, keep handles, call twice.
        try:
            jl.seval("using Jexpresso")
            jl.seval("using JexpressoGlue")
            glue = jl.JexpressoGlue
            load_case = glue.load_case
            build_mesh = glue.build_mesh
            # A Julia Pair arrives in Python as a 2-tuple.
            state = {str(name): str(value) for name, value in glue.mpi_state()}
            check("M1", state.get("initialized") == "false", "mpi_initialized_before_load", state.get("initialized"))

            start = time.perf_counter()
            case_dir = os.environ["B12_CASE_DIR"]
            case = load_case(case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=BLOB)
            line("record", "load_case_s", round(time.perf_counter() - start, 2))
            sys.stdout.flush()
            listing = sorted(os.listdir(str(case.output_dir)))
            check("O1", listing == ["user_inputs.jl"], "output_dir_holds_the_deck_alone", ",".join(listing))

            start = time.perf_counter()
            built = build_mesh(case)
            line("record", "first_build_s", round(time.perf_counter() - start, 2))
            sys.stdout.flush()
            check("W1", True, "two_calls_from_python_returned")

            give = jl.seval("(c, b) -> (global B12_GIVEN_CASE = c; global B12_GIVEN_BUILT = b; nothing)")
            give(case, built)
        except Exception as err:  # a Julia error arrives as juliacall.JuliaError
            julia_error = " | ".join(str(err).splitlines()[:6])
            check("W1", False, "two_calls_from_python_raised")

    if not julia_error:
        include = jl.seval("f -> Base.include(Main, f)")
        try:
            include(os.path.abspath(args.julia_file))
        except Exception as err:
            julia_error = " | ".join(str(err).splitlines()[:6])
    sys.stdout.flush()

    julia_failed = int(jl.seval("isdefined(Main, :B12_FAILED) ? Main.B12_FAILED[] : -1"))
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
    line("mode_done", "case")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

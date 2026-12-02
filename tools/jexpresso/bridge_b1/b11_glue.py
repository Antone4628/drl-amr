"""Bridge B1.1: the glue package loaded from Python.

Starts Julia through juliacall on Jexpresso's own project and includes
``b11_glue.jl`` into Main: the sequence a plain Julia process runs as a script.
It judges signal L2 itself (juliacall's version, the six variables, juliapkg
never imported, numpy and torch absent, the main thread) and takes the count
of failed checks from the Julia side. It loads no case. It refuses to import
juliacall unless the six variables of JEXPRESSO_RUN_RECIPES.md section 8.15
are set.

    python b11_glue.py --julia-file /path/to/b11_glue.jl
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
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED")
JULIACALL_VERSION = "0.9.36"


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--julia-file", required=True, help="absolute path of b11_glue.jl")
    args = parser.parse_args()

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        line("refused", "missing", ",".join(missing))
        return 2
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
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
    check("L2", True, "six_variables_set")

    import psutil

    process = psutil.Process()
    line("record", "threads_after_juliacall", process.num_threads())

    include = jl.seval("f -> Base.include(Main, f)")
    julia_error = ""
    try:
        include(os.path.abspath(args.julia_file))
    except Exception as err:  # a Julia error arrives as juliacall.JuliaError
        julia_error = " | ".join(str(err).splitlines()[:3])
    sys.stdout.flush()

    julia_failed = int(jl.seval("isdefined(Main, :B11_FAILED) ? Main.B11_FAILED[] : -1"))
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
    line("mode_done", "glue")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

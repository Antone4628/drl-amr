"""Bridge B1.1, the route control, from Python.

Starts Julia through juliacall on Jexpresso's own project and includes
``b11_control.jl`` into Main: the same sequence a plain Julia process runs. It
loads no case, imports neither numpy nor torch, and calls Julia from the main
thread only. It refuses to import juliacall unless the six variables of
JEXPRESSO_RUN_RECIPES.md section 8.15 are set.

    python b11_control.py --julia-file /path/to/b11_control.jl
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
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--julia-file", required=True, help="absolute path of b11_control.jl")
    args = parser.parse_args()

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        line("refused", "missing", ",".join(missing))
        return 2
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2

    line("python", "version", sys.version.split()[0])
    line("python", "cwd", os.getcwd())
    for name in REQUIRED:
        line("python", "env", name, os.environ[name])
    for name in RECORDED:
        line("python", "env", name, os.environ.get(name, "unset"))

    start = time.perf_counter()
    import juliacall
    from juliacall import Main as jl

    line("python", "juliacall", getattr(juliacall, "__version__", "unknown"))
    line("python", "juliacall_up_s", round(time.perf_counter() - start, 2))

    import psutil

    process = psutil.Process()
    line("python", "threads_after_juliacall", process.num_threads())

    include = jl.seval("f -> Base.include(Main, f)")
    include(os.path.abspath(args.julia_file))
    sys.stdout.flush()

    line("python", "threads_after_control", process.num_threads())
    line("python", "juliapkg_imported", "juliapkg" in sys.modules)
    line("python", "numpy_imported", "numpy" in sys.modules)
    line("python", "torch_imported", "torch" in sys.modules)
    line("python", "main_thread", threading.current_thread() is threading.main_thread())
    line("mode_done", "control")
    return 0


if __name__ == "__main__":
    sys.exit(main())

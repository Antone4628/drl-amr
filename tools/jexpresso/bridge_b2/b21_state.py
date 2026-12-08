"""Bridge B2.1: the glue's ``mesh_state``, from Python.

Starts Julia through juliacall on Jexpresso's own project, includes
``b21_state.jl`` for its reporters, and makes every call of the glue itself on
handles it keeps, the way an adapter will: load, build, start, and then
advance, flags and adapt until the run is finished. The state is read at the
start, after every adapt and after the last segment.

Each reading is handed to the Julia file's reporter, which judges the signals
that live on the Julia side. This script judges the ones that live here:

  S1   a ``contract.state.SolverState`` is constructed from the views, with
       ``neighbors`` and ``family`` left empty, and the views are views
  U1   ``uniform_base_violations`` returns the one finding an empty family
       array must give, counting the elements in complete families
  U2   with one level altered, ``uniform_base.h`` fires
  F1   the state built at the start is unchanged after the run

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in, with OPENBLAS_NUM_THREADS=1 and, for the declared
signals, INSOLVE_TEND=2.0. It refuses to import juliacall unless the six
variables of JEXPRESSO_RUN_RECIPES.md section 8.21 are set, and needs
``drl-amr`` on ``PYTHONPATH`` for the ``contract`` package.

    PYTHONPATH=/path/to/drl-amr python b21_state.py \
        --julia-file /path/to/b21_state.jl --case-dir /path/to/case
"""

import argparse
import dataclasses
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


def to_contract(np, solver_state, state):
    """The contract's SolverState from a MeshState: the glue's arrays as views, the rest empty."""
    n = int(state.n_active)
    views = {
        name: np.asarray(getattr(state, name))
        for name in ("level", "centroid", "h", "attributes", "domain_lo", "domain_hi", "periodic")
    }
    built = solver_state(
        neighbors=np.full((n, 4, 2), -1, dtype=np.int32),
        neighbor_wrap=np.zeros((n, 4), dtype=bool),
        family=np.full((n, 4), -1, dtype=np.int32),
        can_refine=np.zeros(n, dtype=bool),
        can_coarsen=np.zeros(n, dtype=bool),
        n_active=n,
        ndim=int(state.ndim),
        nvar=int(state.nvar),
        max_level=int(state.max_level),
        mesh_epoch=0,
        time=float(state.time),
        interval_T=float(state.interval_T),
        dt_base=float(state.dt_base),
        amr_freq=int(state.amr_freq),
        dt_stable=float(state.dt_stable),
        **views,
    )
    return built, views


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--julia-file", required=True, help="absolute path of b21_state.jl")
    parser.add_argument("--case-dir", required=True, help="the case directory to load")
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

    # The Julia file reads these two from the environment.
    os.environ["B21_MODE"] = "host"
    os.environ["B21_CASE_DIR"] = os.path.abspath(args.case_dir)
    declared = os.environ.get("INSOLVE_TEND", "") == "2.0"

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    def judge(signal, ok, *detail):
        """A check that is judged only on the declared run length."""
        if declared:
            check(signal, ok, *detail)
        else:
            line("undeclared", signal, ok, *detail)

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

    import numpy as np

    from contract.checks import uniform_base_violations
    from contract.state import SolverState

    line("record", "numpy", np.__version__)

    def read(glue, report, run, label):
        """One reading: the glue's state, the Julia reporter, then S1, U1 and U2 here."""
        begin = time.perf_counter()
        state = glue["mesh_state"](run)
        line("record", "mesh_state_s_from_python", label, round(time.perf_counter() - begin, 6))
        report["report_state"](label, run, state)

        begin = time.perf_counter()
        try:
            built, views = to_contract(np, SolverState, state)
        except ValueError as err:
            check("S1", False, label, "constructor_refused", err)
            return None
        line("record", "to_contract_s", label, round(time.perf_counter() - begin, 6))
        check("S1", True, label, "solver_state_constructed", built.n_active)
        check("S1", all(not v.flags.owndata for v in views.values()), label, "every_array_is_a_view")
        check("S1", all(not v.flags.writeable for v in views.values()), label, "every_view_is_frozen")
        line("record", "dtypes", label, " ".join(f"{k}={v.dtype}{v.shape}" for k, v in views.items()))

        found = uniform_base_violations(built)
        expected = 8 if label == "start" else 16
        only = len(found) == 1 and found[0].startswith(f"uniform_base.family_complete: {expected},")
        judge("U1", only, label, "the_one_expected_finding", found)

        level = built.level.copy()
        level[0] += 1
        found = uniform_base_violations(dataclasses.replace(built, level=level))
        check("U2", any(f.startswith("uniform_base.h:") for f in found), label, "an_altered_level_fires", found)
        return built

    def drive(case_dir):
        """Make every call of the glue from Python."""
        glue = {
            name: jl.seval("JexpressoGlue." + name)
            for name in (
                "load_case",
                "build_mesh",
                "start_run",
                "advance!",
                "case_flags",
                "adapt!",
                "finished",
                "mesh_state",
            )
        }
        report = {name: jl.seval("Main.b21_" + name) for name in ("report_state", "report_segment", "close")}

        case = glue["load_case"](case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=BLOB)
        built = glue["build_mesh"](case)
        run = glue["start_run"](built)
        first = read(glue, report, run, "start")
        kept = None if first is None else (first.level.copy(), first.centroid.copy(), first.h.copy())

        for _ in range(SEGMENT_LIMIT):
            glue["advance!"](run)
            report["report_segment"](run)
            if glue["finished"](run):
                break
            flags = glue["case_flags"](run)
            glue["adapt!"](run, flags)
            read(glue, report, run, f"adapt {int(run.adapts)}")
        else:
            raise RuntimeError(f"the run was not finished after {SEGMENT_LIMIT} segments")
        read(glue, report, run, "end")

        if first is not None:
            same = (
                np.array_equal(first.level, kept[0])
                and np.array_equal(first.centroid, kept[1])
                and np.array_equal(first.h, kept[2])
            )
            check("F1", same, "end", "the_start's_solver_state_is_unchanged")
            holds = first.n_active == 22 and first.level.shape == (22,)
            judge("F1", holds, "end", "the_start's_solver_state_holds", first.n_active)
        report["close"](run)

    julia_error = ""
    include = jl.seval("f -> Base.include(Main, f)")
    try:
        include(os.path.abspath(args.julia_file))
        drive(os.environ["B21_CASE_DIR"])
    except Exception as err:  # a Julia error arrives as juliacall.JuliaError
        julia_error = " | ".join(str(err).splitlines()[:8])
    sys.stdout.flush()

    julia_failed = int(jl.seval("isdefined(Main, :B21_FAILED) ? Main.B21_FAILED[] : -1"))
    line("record", "julia_failed_checks", julia_failed)
    if julia_error:
        line("record", "julia_error", julia_error)
    check("L1", not julia_error and julia_failed == 0, "julia_sequence_clean")

    check("L2", "juliapkg" not in sys.modules, "juliapkg_never_imported")
    check("L2", "torch" not in sys.modules, "torch_absent")
    check("L2", threading.current_thread() is threading.main_thread(), "main_thread")

    line("result", "python", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "state")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

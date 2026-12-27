"""Bridge B2.4: the Jexpresso backend, live, from Python.

Starts Julia through ``backends.jexpresso.session``, includes ``b24_reset.jl``
in host mode for its reporters, builds a ``JexpressoBackend`` on the bridge's
own case and walks it: describe, the refusals, three resets and the scripted
harness with a script of no steps. Every call into the glue is the backend's.

The Julia reporter prints the ``state`` lines and judges R4 at four readings
(``zero``, ``reset 1``, ``reset 2``, ``reset 3``), so the lines can be compared
with the plain-Julia process's. This script judges the signals that live here:

  P1   the backend is a SolverBackend, and describe() before any reset is
       ndim 2, nvar 1, max_level 3, the two indicators, the two reductions and
       dry_run and get_snapshot the two optional verbs offered
  P2   get_state and compute_error before the first reset raise RuntimeError,
       get_snapshot before a reset raises RuntimeError too, and
       reinitialize_ic raises NotImplementedError
  P3   reset refuses a non-empty ic, an amr_freq of 0 and an initial_level of
       -1 or 4 with ValueError, and none of the four moves mesh_epoch
  S4   reset returns a contract SolverState whose arrays are frozen views;
       three resets return epochs 1, 2 and 3; get_state returns equal arrays
       at the same epoch
  V3   topology_violations returns nothing on every state
  Q3   from here too: reset 2 equals reset 1, and amr_freq 1 reads 0.025
  F4   reset 1's state is unchanged after the later resets
  H2   run_script with a script of no steps returns no finding, no skipped
       check and a leaf block of 16 level-0 cells

``--mesh`` names one of three meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES.md section 8.21 set, and ``drl-amr`` on ``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b24_adapter.py --mesh periodic \
        --julia-file /path/to/b24_reset.jl --cases /path/to/cases
"""

import argparse
import os
import sys
import threading
import time

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file, git's blob hash of it and whether each
# axis is periodic.
TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
IC_BOUNDS = {"xc": (-5.0, 5.0), "yc": (0.0, 20.0), "sx": (0.5, 2.0), "sy": (0.5, 2.0), "A": (-2.0, 2.0),
             "hat": (0.0, 1.0)}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", (True, True)),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", (False, False)),
    "channel": ("gate2d_4x4_channel_native.msh", "dc462d1d17d2d52794c500a407bdec8823d45c0f", (True, False)),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
NOT_BUILT = ("reinitialize_ic",)


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def expected_leaves(name):
    """The leaf file of a script of no steps on a 4x4 base grid at max_level 3."""
    rows = [f"0 {ix} {iy}" for ix in range(4) for iy in range(4)]
    return f"script {name} nx 4 ny 4 max_level 3\n" + "adapt 0 n_active 16\n" + "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the three meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b24_reset.jl")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2

    # The deck and the Julia file read these from the environment.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B24_MODE"] = "host"
    os.environ["B24_MESH"] = args.mesh
    os.environ["B24_CASES"] = os.path.abspath(args.cases)

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    def raised(call):
        """The name of what `call` raised, or the empty string if it returned."""
        try:
            call()
        except Exception as error:
            return type(error).__name__
        return ""

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "unset"))

    # Julia first, before numpy: the session module imports neither.
    from backends.jexpresso import session

    start = time.perf_counter()
    try:
        jl = session.start_julia()
    except RuntimeError as error:
        line("refused", "start_julia", error)
        return 2
    line("record", "juliacall_up_s", round(time.perf_counter() - start, 2))

    import numpy as np

    from backends.jexpresso.backend import ARRAYS, JexpressoBackend
    from contract.backend import SolverBackend
    from contract.checks import topology_violations
    from contract.state import SolverState
    from tools.scripted_harness import Script, run_script

    line("record", "numpy", np.__version__)

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        reading = jl.seval("Main.b24_host_reading")
        close = jl.seval("Main.b24_close")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        begin = time.perf_counter()
        backend = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        # --- P1: the protocol and describe, before any reset ---
        check("P1", isinstance(backend, SolverBackend), "is_a_solver_backend")
        info = backend.describe()
        check("P1", (info.ndim, info.nvar, info.max_level) == (2, 1, 3), "ndim_nvar_max_level",
              info.ndim, info.nvar, info.max_level)
        nothing_offered = (info.indicators, info.reductions, dict(info.ic_params), info.optional_verbs) == (
            ("modal", "face_jump"), ("scalar", "per_variable"), IC_BOUNDS, frozenset({"dry_run", "get_snapshot"}))
        check("P1", nothing_offered, "two_indicators_six_ic_params_two_reductions_and_the_two_optional_verbs")
        check("P1", int(reading("zero", backend._run)) == 0, "the_constructor's_start_is_epoch_0")

        # --- P2: no episode yet, and the verbs not built ---
        check("P2", raised(backend.get_state) == "RuntimeError", "get_state_before_reset", raised(backend.get_state))
        marks = np.zeros(16, dtype=np.int8)
        calls = {
            "compute_error": lambda: backend.compute_error(["ind"], "scalar"),
            "dry_run": lambda: backend.dry_run(marks),
            "apply_marks": lambda: backend.apply_marks(marks),
            "get_snapshot": lambda: backend.get_snapshot(),
            "reinitialize_ic": lambda: backend.reinitialize_ic(),
        }
        check("P2", raised(calls["compute_error"]) == "RuntimeError", "compute_error_before_reset",
              raised(calls["compute_error"]))
        for name in NOT_BUILT:
            check("P2", raised(calls[name]) == "NotImplementedError", name, raised(calls[name]))
        check("P2", raised(calls["get_snapshot"]) == "RuntimeError", "get_snapshot_before_reset",
              raised(calls["get_snapshot"]))

        # --- P3: refused resets, which move nothing ---
        def refusals(label, epoch):
            check("P3", raised(lambda: backend.reset({"x0": 0.5}, 1, 0)) == "ValueError", label, "a_non_empty_ic")
            check("P3", raised(lambda: backend.reset(DEFAULT_IC, 0, 0)) == "ValueError", label, "amr_freq_0")
            check("P3", raised(lambda: backend.reset(DEFAULT_IC, 1, -1)) == "ValueError", label, "level_below_0")
            check("P3", raised(lambda: backend.reset(DEFAULT_IC, 1, 4)) == "ValueError", label, "level_above_3")
            check("P3", int(epoch_now()) == epoch, label, "mesh_epoch_not_moved", int(epoch_now()))

        refusals("before_any_reset", 0)
        check("P3", raised(backend.get_state) == "RuntimeError", "before_any_reset", "still_no_episode")

        def judge(label, state, epoch):
            """S4 and V3 on one state the backend returned."""
            check("S4", isinstance(state, SolverState), label, "a_contract_solver_state")
            check("S4", state.mesh_epoch == epoch, label, "mesh_epoch", state.mesh_epoch)
            arrays = [getattr(state, name) for name in ARRAYS]
            check("S4", all(not a.flags.owndata for a in arrays), label, "every_array_is_a_view")
            check("S4", all(not a.flags.writeable for a in arrays), label, "every_view_is_frozen")
            found = topology_violations(state)
            check("V3", found == [], label, "no_finding", found)

        def same_arrays(a, b):
            return all(np.array_equal(getattr(a, name), getattr(b, name)) for name in ARRAYS)

        # --- Three resets ---
        begin = time.perf_counter()
        first = backend.reset(DEFAULT_IC, 20, 0)
        line("record", "reset_s", "reset 1", round(time.perf_counter() - begin, 4))
        judge("reset 1", first, 1)
        check("S4", int(reading("reset 1", backend._run)) == 1, "reset 1", "the_glue's_run_is_at_epoch_1")
        kept = {name: getattr(first, name).copy() for name in ARRAYS}
        again = backend.get_state()
        check("S4", again.mesh_epoch == 1 and same_arrays(again, first), "reset 1",
              "get_state_equals_what_reset_returned")
        check("S4", tuple(first.periodic.tolist()) == periodic, "reset 1", "periodic", first.periodic.tolist())
        refusals("after_reset_1", 1)
        check("P3", backend.get_state().mesh_epoch == 1, "after_reset_1", "the_episode_stands")

        begin = time.perf_counter()
        second = backend.reset(DEFAULT_IC, 20, 0)
        line("record", "reset_s", "reset 2", round(time.perf_counter() - begin, 4))
        judge("reset 2", second, 2)
        check("S4", int(reading("reset 2", backend._run)) == 2, "reset 2", "the_glue's_run_is_at_epoch_2")
        check("Q3", same_arrays(second, first) and second.interval_T == first.interval_T == 0.5, "reset 2",
              "equals_reset_1", second.interval_T)

        begin = time.perf_counter()
        third = backend.reset(DEFAULT_IC, 1, 0)
        line("record", "reset_s", "reset 3", round(time.perf_counter() - begin, 4))
        judge("reset 3", third, 3)
        check("S4", int(reading("reset 3", backend._run)) == 3, "reset 3", "the_glue's_run_is_at_epoch_3")
        check("Q3", (third.amr_freq, third.interval_T) == (1, 0.025), "reset 3", "amr_freq_1_reads_0.025",
              third.amr_freq, third.interval_T)

        unchanged = all(np.array_equal(getattr(first, name), kept[name]) for name in ARRAYS)
        check("F4", unchanged and first.mesh_epoch == 1 and first.amr_freq == 20, "reset 1",
              "its_state_is_unchanged_after_two_more_resets")

        # --- H2: the harness, with a script of no steps ---
        script = Script(name="base", nx=4, ny=4, periodic=periodic, max_level=3, steps=())
        begin = time.perf_counter()
        result = run_script(backend, script)
        line("record", "run_script_s", round(time.perf_counter() - begin, 4))
        check("H2", result.findings == (), "no_finding", list(result.findings))
        check("H2", result.skipped == (), "no_skipped_check", list(result.skipped))
        check("H2", result.leaves == expected_leaves("base"), "a_leaf_block_of_16_level_0_cells", len(result.leaves))
        after = backend.get_state()
        check("H2", (after.mesh_epoch, after.amr_freq) == (4, 1), "the_harness_reset_once_at_amr_freq_1",
              after.mesh_epoch, after.amr_freq)
        judge("after the harness", after, 4)
        return int(close())

    julia_failed = -1
    error_text = ""
    try:
        julia_failed = drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()

    line("record", "julia_failed_checks", julia_failed)
    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text and julia_failed == 0, "the_sequence_ran_and_the_julia_side_is_clean")
    check("L2", threading.current_thread() is threading.main_thread(), "main_thread")
    check("L2", "juliapkg" not in sys.modules, "juliapkg_never_imported")

    line("result", "python", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "adapter")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

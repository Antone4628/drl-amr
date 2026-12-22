"""Bridge B3.1: the Jexpresso backend's private adapt, live, from Python.

Starts Julia through ``backends.jexpresso.session``, includes ``b31_marks.jl``
in host mode for its reporter, builds a ``JexpressoBackend`` on the bridge's
own case and walks the rounds that file's header lists, each one a call of
``backend._adapt``. Every call into the glue is the backend's.

The Julia reporter prints the ``state`` lines and judges E2, R6, G1 and G2
after every reset and every round, so the lines can be compared with the
plain-Julia process's. This script judges the signals that live here:

  P4   _adapt returns a contract SolverState whose arrays are frozen views at
       the next epoch, for marks of dtype int64, read-only int8, int32,
       strided int8 and a list, and get_state then returns equal arrays
  P5   a wrong shape, a float dtype, a bool dtype and a value outside the
       vocabulary each raise ValueError and move nothing (the public apply_marks
       is built from bridge roadmap B3.2, and b32_adapter.py judges it)
  V4   topology_violations returns nothing on every state, level 3 among them
  H3   the harness's cells places every centroid on its level's grid, and
       locate finds the marked element by its address
  W1   the caller's marks are not written

``--mesh`` names one of three meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b31_adapter.py --mesh periodic \
        --julia-file /path/to/b31_marks.jl --cases /path/to/cases
"""

import argparse
import os
import sys
import threading
import time

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file and git's blob hash of it.
TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af"),
    "channel": ("gate2d_4x4_channel_native.msh", "dc462d1d17d2d52794c500a407bdec8823d45c0f"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# The control's fixed point and its level-0 element, as fractions of the domain.
POINT = (0.26, 0.26)
OTHER = (0.76, 0.76)
BASE = (4, 4)


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the three meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b31_marks.jl")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2

    # The deck and the Julia file read these from the environment.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B31_MODE"] = "host"
    os.environ["B31_MESH"] = args.mesh
    os.environ["B31_CASES"] = os.path.abspath(args.cases)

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
    from contract.checks import topology_violations
    from contract.state import SolverState
    from tools.scripted_harness import cells, fractions, locate

    line("record", "numpy", np.__version__)

    def containing(state, at):
        """The position of the one element that holds the point at fractions `at` of the domain."""
        point = state.domain_lo + np.asarray(at) * (state.domain_hi - state.domain_lo)
        inside = (np.abs(state.centroid - point) < state.h / 2).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {point}; the probe expects one")
        return int(found[0])

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        after = jl.seval("Main.b31_after")
        close = jl.seval("Main.b31_close")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        begin = time.perf_counter()
        backend = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        def judge(label, state, epoch):
            """P4, V4 and H3 on one state the backend returned."""
            check("P4", isinstance(state, SolverState) and state.mesh_epoch == epoch, label,
                  "a_contract_solver_state_at_the_epoch", state.mesh_epoch)
            arrays = [getattr(state, name) for name in ARRAYS]
            check("P4", all(not a.flags.owndata and not a.flags.writeable for a in arrays), label,
                  "every_array_is_a_frozen_view")
            again = backend.get_state()
            same = all(np.array_equal(getattr(again, name), getattr(state, name)) for name in ARRAYS)
            check("P4", same and again.mesh_epoch == epoch, label, "get_state_equals_what_was_returned")
            found = topology_violations(state)
            check("V4", found == [], label, "no_finding", found)
            keys = cells(state, BASE)
            check("H3", keys is not None and len(keys) == state.n_active, label, "every_centroid_is_a_cell_center")
            if keys is not None:
                check("H3", np.array_equal(keys[:, 0], state.level), label, "the_cells'_levels_are_the_state's")

        def one_round(label, key, epoch, marks, marked):
            """One _adapt: W1, the Julia reading, then the Python judgments."""
            before = backend.get_state()
            address = fractions(before)[marked] if marked is not None else None
            if address is not None:
                check("H3", locate(before, address) == marked, label, "locate_finds_the_marked_element", marked)
            kept = np.array(marks, copy=True)
            begin = time.perf_counter()
            state = backend._adapt(marks)
            line("record", "adapt_s", label, round(time.perf_counter() - begin, 4))
            check("W1", np.array_equal(np.asarray(marks), kept), label, "the_marks_are_not_written",
                  getattr(marks, "dtype", type(marks).__name__))
            check("P4", int(after(label, backend._run, key, epoch)) == epoch, label, "the_glue's_run_is_at_the_epoch")
            judge(label, state, epoch)
            return state

        # --- The first episode ---
        state = backend.reset(DEFAULT_IC, 20, 0)
        check("P4", int(after("reset 1", backend._run, "reset", 1)) == 1, "reset 1", "the_glue's_run_is_at_epoch_1")
        judge("reset 1", state, 1)
        n = state.n_active

        # --- P5: refusals, which move nothing ---
        refusals = {
            "one_mark_too_many": np.zeros(n + 1, dtype=np.int8),
            "two_dimensional": np.zeros((n, 1), dtype=np.int8),
            "a_float_dtype": np.zeros(n, dtype=np.float64),
            "a_bool_dtype": np.zeros(n, dtype=bool),
            "a_value_of_2": np.full(n, 2, dtype=np.int8),
        }
        for name, bad in refusals.items():
            check("P5", raised(lambda bad=bad: backend._adapt(bad)) == "ValueError", name,
                  raised(lambda bad=bad: backend._adapt(bad)))
        check("P5", int(epoch_now()) == 1 and backend.get_state().mesh_epoch == 1,
              "the_refusals_did_not_move_the_epoch", int(epoch_now()))
        check("P5", all(np.array_equal(getattr(backend.get_state(), a), getattr(state, a)) for a in ARRAYS),
              "the_state's_arrays_are_what_they_were")

        # --- hold: int64 ---
        state = one_round("hold", "hold", 2, np.zeros(n, dtype=np.int64), None)

        # --- refine: read-only int8 ---
        p = containing(state, POINT)
        marks = np.zeros(state.n_active, dtype=np.int8)
        marks[p] = 1
        marks.setflags(write=False)
        state = one_round("refine", "refine", 3, marks, p)

        # --- coarsen0: int32, on a level-0 element ---
        q = containing(state, OTHER)
        marks = np.zeros(state.n_active, dtype=np.int32)
        marks[q] = -1
        check("P4", int(state.level[q]) == 0 and not state.can_coarsen[q], "coarsen0",
              "the_marked_element_is_at_level_0_and_cannot_coarsen")
        state = one_round("coarsen0", "coarsen0", 4, marks, q)

        # --- three: strided int8, on three members of the family ---
        members = np.flatnonzero(state.level == 1)
        wide = np.zeros(2 * state.n_active, dtype=np.int8)
        marks = wide[::2]
        marks[members[:3]] = -1
        check("P4", len(members) == 4 and not marks.flags.c_contiguous, "three", "four_members_and_strided_marks",
              len(members))
        state = one_round("three", "three", 5, marks, int(members[0]))

        # --- four: a list, on all four ---
        marks = [0] * state.n_active
        for member in np.flatnonzero(state.level == 1):
            marks[int(member)] = -1
        state = one_round("four", "four", 6, marks, None)

        # --- The second episode: the chain to level 3 ---
        state = backend.reset(DEFAULT_IC, 20, 0)
        check("P4", int(after("reset 2", backend._run, "reset", 7)) == 7, "reset 2", "the_glue's_run_is_at_epoch_7")
        judge("reset 2", state, 7)
        for step, epoch in ((1, 8), (2, 9), (3, 10)):
            p = containing(state, POINT)
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[p] = 1
            state = one_round(f"chain{step}", f"chain{step}", epoch, marks, p)

        # --- max: REFINE on the level-3 element ---
        p = containing(state, POINT)
        marks = np.zeros(state.n_active, dtype=np.int8)
        marks[p] = 1
        check("P4", int(state.level[p]) == 3 and not state.can_refine[p], "max",
              "the_marked_element_is_at_max_level_and_cannot_refine", int(state.level[p]))
        state = one_round("max", "max", 11, marks, p)
        check("V4", int(state.level.max()) == 3 and state.n_active == 43, "max", "43_elements_and_none_above_level_3",
              state.n_active, int(state.level.max()))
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

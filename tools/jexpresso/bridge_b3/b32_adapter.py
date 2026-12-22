"""Bridge B3.2: the Jexpresso backend's public apply_marks, live, from Python.

Starts Julia through ``backends.jexpresso.session``, includes ``b32_report.jl``
in host mode for its reporter (which includes ``b31_marks.jl`` for B3.1's),
builds a ``JexpressoBackend`` on the bridge's own case and walks the rounds
that file's header lists, each one a call of ``backend.apply_marks``. Every
call that changes the mesh is the backend's.

The Julia reporter prints the ``state`` and ``report`` lines and judges E3,
F5, R7, L3, G3 and Q4 after every round, from a report it makes itself from
the glue's two states, so the lines can be compared with the plain-Julia
process's. This script judges the signals that live here:

  P6   apply_marks returns a contract SolverState and an AdaptReport: int8,
       int32 of shape (n_new, 4) and int8, each a frozen view, with the two
       states' epochs, equal to the report the reporter made; and _adapt
       returns a state equal to get_state's
  P7   the harness's report_violations returns nothing at every round, with
       the cells from the harness's cells
  P8   a wrong shape, a float dtype, a bool dtype and a value outside the
       vocabulary each raise ValueError from apply_marks and move nothing
  V5   topology_violations returns nothing on every state
  W1   the caller's marks are not written

``--mesh`` names one of three meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b32_adapter.py --mesh periodic \
        --julia-file /path/to/b32_report.jl --cases /path/to/cases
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
# The scripted harness's two families.
INNER = ((0.3125, 0.3125), (0.4375, 0.3125), (0.3125, 0.4375), (0.4375, 0.4375))
CORNER = ((0.0625, 0.0625), (0.1875, 0.0625), (0.0625, 0.1875), (0.1875, 0.1875))
BASE = (4, 4)


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the three meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b32_report.jl")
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
    os.environ["B32_MODE"] = "host"
    os.environ["B32_MESH"] = args.mesh
    os.environ["B32_CASES"] = os.path.abspath(args.cases)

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

    from backends.jexpresso.backend import ARRAYS, REPORT_ARRAYS, JexpressoBackend, check_marks
    from contract.checks import topology_violations
    from contract.reports import AdaptReport
    from contract.state import SolverState
    from tools.scripted_harness import cells, report_violations

    line("record", "numpy", np.__version__)

    def containing(state, at):
        """The position of the one element that holds the point at fractions `at` of the domain."""
        point = state.domain_lo + np.asarray(at) * (state.domain_hi - state.domain_lo)
        inside = (np.abs(state.centroid - point) < state.h / 2).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {point}; the probe expects one")
        return int(found[0])

    def marks_at(state, everywhere, where):
        """A round of int8 marks: `everywhere` on every element, then each address's mark."""
        marks = np.full(state.n_active, everywhere, dtype=np.int8)
        for address, mark in where.items():
            marks[containing(state, address)] = mark
        return marks

    def keys_of(state):
        """Each element's (level, ix, iy), as the harness's report rules take them, or None."""
        found = cells(state, BASE)
        return None if found is None else [tuple(int(x) for x in row) for row in found]

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        after_b31 = jl.seval("Main.b31_after")
        after = jl.seval("Main.b32_after")
        after_reset = jl.seval("Main.b32_after_reset")
        close = jl.seval("Main.b32_close")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        begin = time.perf_counter()
        backend = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        def judge_state(label, state, epoch):
            """P6 and V5 on one state the backend returned."""
            check("P6", isinstance(state, SolverState) and state.mesh_epoch == epoch, label,
                  "a_contract_solver_state_at_the_epoch", state.mesh_epoch)
            arrays = [getattr(state, name) for name in ARRAYS]
            check("P6", all(not a.flags.owndata and not a.flags.writeable for a in arrays), label,
                  "every_state_array_is_a_frozen_view")
            again = backend.get_state()
            same = all(np.array_equal(getattr(again, name), getattr(state, name)) for name in ARRAYS)
            check("P6", same and again.mesh_epoch == epoch, label, "get_state_equals_what_was_returned")
            found = topology_violations(state)
            check("V5", found == [], label, "no_finding", found)

        def one_round(label, key, epoch, marks):
            """One apply_marks: W1, the Julia reading, then the Python judgments."""
            before = backend.get_state()
            before_glue = glue["mesh_state"](backend._run)
            kept = np.array(marks, copy=True)
            begin = time.perf_counter()
            state, report = backend.apply_marks(marks)
            line("record", "apply_marks_s", label, round(time.perf_counter() - begin, 4))
            check("W1", np.array_equal(np.asarray(marks), kept), label, "the_marks_are_not_written",
                  getattr(marks, "dtype", type(marks).__name__))
            record = after(label, backend._run, before_glue, check_marks(kept, before.n_active), key, epoch)
            judge_state(label, state, epoch)

            check("P6", isinstance(report, AdaptReport), label, "an_adapt_report", type(report).__name__)
            check("P6", (report.epoch_old, report.epoch_new) == (before.mesh_epoch, state.mesh_epoch), label,
                  "the_report's_epochs_are_the_states'", report.epoch_old, report.epoch_new)
            check("P6", report.realized.dtype == np.int8 and report.realized.shape == (before.n_active,)
                  and report.new_to_old.dtype == np.int32 and report.new_to_old.shape == (state.n_active, 4)
                  and report.new_kind.dtype == np.int8 and report.new_kind.shape == (state.n_active,), label,
                  "the_report's_dtypes_and_shapes", report.new_to_old.shape)
            views = [getattr(report, name) for name in REPORT_ARRAYS]
            check("P6", all(not a.flags.owndata and not a.flags.writeable for a in views), label,
                  "every_report_array_is_a_frozen_view")
            check("P6", all(np.array_equal(getattr(report, name), np.asarray(getattr(record, name)))
                            for name in REPORT_ARRAYS), label, "the_report_equals_the_reporter's")

            old_keys, new_keys = keys_of(before), keys_of(state)
            if old_keys is None or new_keys is None:
                check("P7", False, label, "a_centroid_is_not_a_cell_center")
            else:
                found = report_violations(before, state, report, old_keys, new_keys)
                check("P7", found == [], label, "no_finding", found)
            return state

        def reset(label, epoch, b31_key):
            """A reset and its reading: B3.1's reporter for B3.1's two, this item's for the rest."""
            state = backend.reset(DEFAULT_IC, 20, 0)
            got = after_b31(label, backend._run, b31_key, epoch) if b31_key else after_reset(label, backend._run, epoch)
            check("P6", int(got) == epoch, label, "the_glue's_run_is_at_the_epoch", int(got))
            judge_state(label, state, epoch)
            return state

        # --- B3.1's first episode ---
        state = reset("reset 1", 1, "reset")
        n = state.n_active

        # --- P8: refusals, which move nothing ---
        refusals = {
            "one_mark_too_many": np.zeros(n + 1, dtype=np.int8),
            "two_dimensional": np.zeros((n, 1), dtype=np.int8),
            "a_float_dtype": np.zeros(n, dtype=np.float64),
            "a_bool_dtype": np.zeros(n, dtype=bool),
            "a_value_of_2": np.full(n, 2, dtype=np.int8),
        }
        for name, bad in refusals.items():
            check("P8", raised(lambda bad=bad: backend.apply_marks(bad)) == "ValueError", name,
                  raised(lambda bad=bad: backend.apply_marks(bad)))
        check("P8", int(epoch_now()) == 1 and backend.get_state().mesh_epoch == 1,
              "the_refusals_did_not_move_the_epoch", int(epoch_now()))
        check("P8", all(np.array_equal(getattr(backend.get_state(), a), getattr(state, a)) for a in ARRAYS),
              "the_state's_arrays_are_what_they_were")

        # --- hold: int64 ---
        state = one_round("hold", "hold", 2, np.zeros(n, dtype=np.int64))

        # --- refine: read-only int8 ---
        marks = marks_at(state, 0, {POINT: 1})
        marks.setflags(write=False)
        state = one_round("refine", "refine", 3, marks)

        # --- coarsen0: int32, on a level-0 element ---
        state = one_round("coarsen0", "coarsen0", 4, marks_at(state, 0, {OTHER: -1}).astype(np.int32))

        # --- three: strided int8, on three members of the family ---
        members = np.flatnonzero(state.level == 1)
        wide = np.zeros(2 * state.n_active, dtype=np.int8)
        marks = wide[::2]
        marks[members[:3]] = -1
        state = one_round("three", "three", 5, marks)

        # --- four: a list, on all four ---
        marks = [0] * state.n_active
        for member in np.flatnonzero(state.level == 1):
            marks[int(member)] = -1
        state = one_round("four", "four", 6, marks)

        # --- B3.1's second episode: the chain to level 3, then a cleared refine ---
        state = reset("reset 2", 7, "reset")
        for step, epoch in ((1, 8), (2, 9), (3, 10)):
            state = one_round(f"chain{step}", f"chain{step}", epoch, marks_at(state, 0, {POINT: 1}))
        state = one_round("max", "max", 11, marks_at(state, 0, {POINT: 1}))

        inner = {address: -1 for address in INNER}
        # --- Episode C: a complete family's coarsen undone by balance ---
        state = reset("reset C", 12, "")
        state = one_round("C all_refine", "", 13, marks_at(state, 1, {}))
        state = one_round("C undone", "", 14, marks_at(state, 0, {**inner, (0.5625, 0.5625): 1}))

        # --- Episode D: a COARSEN mark that comes back REFINE ---
        state = reset("reset D", 15, "")
        state = one_round("D all_refine", "", 16, marks_at(state, 1, {}))
        state = one_round("D one_refine", "", 17, marks_at(state, 0, {(0.5625, 0.3125): 1}))
        state = one_round("D coarsen_to_refine", "", 18, marks_at(state, 0, {**inner, (0.53125, 0.28125): 1}))

        # --- Episode E: a partly marked family beside a refine, then a merge and a refine together ---
        state = reset("reset E", 19, "")
        state = one_round("E all_refine", "", 20, marks_at(state, 1, {}))
        three = {address: -1 for address in INNER[:3]}
        state = one_round("E partial", "", 21, marks_at(state, 0, {**three, INNER[3]: 1}))
        corner = {address: -1 for address in CORNER}
        state = one_round("E mixed", "", 22, marks_at(state, 0, {**corner, (0.5625, 0.5625): 1}))
        julia_failed = int(close())

        # --- _adapt: the state alone, after the reporter has closed ---
        alone = backend._adapt(np.zeros(state.n_active, dtype=np.int8))
        judge_state("_adapt", alone, 23)
        check("P6", alone.n_active == state.n_active and np.array_equal(alone.level, state.level), "_adapt",
              "a_round_of_all_hold_through_the_private_method")
        return julia_failed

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

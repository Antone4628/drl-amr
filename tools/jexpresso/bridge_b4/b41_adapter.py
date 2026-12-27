"""Bridge B4.1: the Jexpresso backend's dry_run, live, from Python.

Starts Julia through ``backends.jexpresso.session``, includes ``b41_dry_run.jl``
in host mode for its reporter (which includes B3.2's and B3.1's for theirs),
builds a ``JexpressoBackend`` on the bridge's own case and walks B3.2's rounds,
each one a ``backend.dry_run`` followed by a ``backend.apply_marks`` with the
same marks. Every call into the glue that predicts or changes the mesh is the
backend's.

The Julia reporter prints the ``state``, ``report`` and ``dry`` lines and
judges N3, D4, G5 and A6 at every round, from snapshots it takes itself, so
the lines can be compared with the plain-Julia process's and with B3.2's
evidence. This script judges the signals that live here:

  P9   dry_run returns an int and an int8 array of shape (n_active,) that is
       a read-only view; before a reset it raises RuntimeError; a wrong
       shape, a float dtype, a bool dtype and a value outside the vocabulary
       each raise ValueError and move nothing; describe() lists dry_run and
       get_snapshot, and the backend is a SolverBackend
  W4   the caller's marks are not written; marks of dtype int8 and int64,
       read-only, strided and given as a list return equal predictions
  A6   from here too: apply_marks returns the count dry_run returned, and
       its report's realized equals dry_run's
  R9   fifty dry_run calls in a row return 79 and equal flags each time, and
       nothing has moved after the last or after a forced collection

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b41_adapter.py --mesh periodic \
        --julia-file /path/to/b41_dry_run.jl --cases /path/to/cases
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
TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# The control's fixed point and its level-0 element, as fractions of the domain.
POINT = (0.26, 0.26)
OTHER = (0.76, 0.76)
# The scripted harness's two families.
INNER = ((0.3125, 0.3125), (0.4375, 0.3125), (0.3125, 0.4375), (0.4375, 0.4375))
CORNER = ((0.0625, 0.0625), (0.1875, 0.0625), (0.0625, 0.1875), (0.1875, 0.1875))
REPEATS = 50


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b41_dry_run.jl")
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
    os.environ["B41_MODE"] = "host"
    os.environ["B41_MESH"] = args.mesh
    os.environ["B41_CASES"] = os.path.abspath(args.cases)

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

    from backends.jexpresso.backend import ARRAYS, JexpressoBackend, check_marks
    from contract.backend import SolverBackend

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

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        after_b31 = jl.seval("Main.b31_after")
        after = jl.seval("Main.b32_after")
        after_reset = jl.seval("Main.b32_after_reset")
        snap = jl.seval("Main.b41_snap")
        unmoved = jl.seval("Main.b41_unmoved")
        predicted = jl.seval("Main.b41_predicted")
        agreed = jl.seval("Main.b41_agreed")
        pure = jl.seval("Main.b41_check_pure")
        close = jl.seval("Main.b41_close")
        collect = jl.seval("GC.gc")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        begin = time.perf_counter()
        backend = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        # --- C4 on the Julia side, and P9 before any reset ---
        pure()
        check("P9", isinstance(backend, SolverBackend), "the_backend_is_a_solver_backend")
        check("P9", backend.describe().optional_verbs == frozenset({"dry_run", "get_snapshot"}),
              "describe_lists_dry_run_and_get_snapshot", sorted(backend.describe().optional_verbs))
        early = raised(lambda: backend.dry_run(np.zeros(16, dtype=np.int8)))
        check("P9", early == "RuntimeError", "dry_run_before_a_reset", early)

        def judge_prediction(label, n_old, n_new, realized):
            """P9 on what one dry_run returned."""
            check("P9", type(n_new) is int, label, "the_count_is_an_int", type(n_new).__name__)
            check("P9", isinstance(realized, np.ndarray) and realized.dtype == np.int8 and realized.shape == (n_old,),
                  label, "realized_is_int8_of_shape_(n_active,)", getattr(realized, "shape", None))
            check("P9", not realized.flags.writeable and not realized.flags.owndata, label,
                  "realized_is_a_read_only_view")

        def one_round(label, key, epoch, marks):
            """One dry_run and the apply_marks that follows it, with both readings."""
            before = backend.get_state()
            before_glue = glue["mesh_state"](backend._run)
            kept = np.array(marks, copy=True)
            checked = check_marks(kept, before.n_active)
            snap0 = snap(backend._run)
            n_new, realized = backend.dry_run(marks)
            check("W4", np.array_equal(np.asarray(marks), kept), label, "dry_run_does_not_write_the_marks",
                  getattr(marks, "dtype", type(marks).__name__))
            judge_prediction(label, before.n_active, n_new, realized)
            predicted(label, backend._run, snap0, checked, n_new, realized)

            state, report = backend.apply_marks(marks)
            record = after(label, backend._run, before_glue, checked, key, epoch)
            agreed(label, record)
            check("A6", n_new == state.n_active, label, "apply_marks_returns_the_predicted_count", n_new,
                  state.n_active)
            check("A6", np.array_equal(realized, report.realized), label, "the_report's_realized_equals_dry_run's")
            return state

        def reset(label, epoch, b31_key):
            """A reset and its reading: B3.1's reporter for B3.1's two, B3.2's for the rest."""
            state = backend.reset(DEFAULT_IC, 20, 0)
            got = after_b31(label, backend._run, b31_key, epoch) if b31_key else after_reset(label, backend._run, epoch)
            check("P9", int(got) == epoch and state.mesh_epoch == epoch, label, "the_reset_is_at_the_epoch", int(got))
            return state

        # --- B3.1's first episode ---
        state = reset("reset 1", 1, "reset")
        n = state.n_active

        # --- P9: refusals, which move nothing ---
        snap0 = snap(backend._run)
        refusals = {
            "one_mark_too_many": np.zeros(n + 1, dtype=np.int8),
            "two_dimensional": np.zeros((n, 1), dtype=np.int8),
            "a_float_dtype": np.zeros(n, dtype=np.float64),
            "a_bool_dtype": np.zeros(n, dtype=bool),
            "a_value_of_2": np.full(n, 2, dtype=np.int8),
        }
        for name, bad in refusals.items():
            what = raised(lambda bad=bad: backend.dry_run(bad))
            check("P9", what == "ValueError", name, what)
        check("P9", int(epoch_now()) == 1 and backend.get_state().mesh_epoch == 1,
              "the_refusals_did_not_move_the_epoch", int(epoch_now()))
        check("P9", all(np.array_equal(getattr(backend.get_state(), a), getattr(state, a)) for a in ARRAYS),
              "the_state's_arrays_are_what_they_were")
        unmoved("P9 refusals", snap0, backend._run)

        # --- W4: one round of marks in five forms, none of them applied ---
        plain = marks_at(state, 0, {POINT: 1})
        frozen = plain.copy()
        frozen.setflags(write=False)
        wide = np.zeros(2 * n, dtype=np.int8)
        strided = wide[::2]
        strided[:] = plain
        forms = {
            "int8": plain,
            "int64": plain.astype(np.int64),
            "read_only_int8": frozen,
            "strided_int8": strided,
            "a_list": [int(mark) for mark in plain],
        }
        first = None
        for name, marks in forms.items():
            kept = np.array(marks, copy=True)
            n_new, realized = backend.dry_run(marks)
            judge_prediction("forms " + name, n, n_new, realized)
            first = (n_new, realized) if first is None else first
            check("W4", n_new == first[0] == 19 and np.array_equal(realized, first[1]), name,
                  "the_same_prediction_in_every_form", n_new)
            check("W4", np.array_equal(np.asarray(marks), kept), name, "the_marks_are_not_written")
        unmoved("W4 forms", snap0, backend._run)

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
        for link, epoch in ((1, 8), (2, 9), (3, 10)):
            state = one_round(f"chain{link}", f"chain{link}", epoch, marks_at(state, 0, {POINT: 1}))
        state = one_round("max", "max", 11, marks_at(state, 0, {POINT: 1}))

        inner = {address: -1 for address in INNER}
        # --- Episode C: a complete family's coarsen undone by balance ---
        state = reset("reset C", 12, "")
        state = one_round("C all_refine", "", 13, marks_at(state, 1, {}))
        state = one_round("C undone", "", 14, marks_at(state, 0, {**inner, (0.5625, 0.5625): 1}))

        # --- Episode D: the repeated calls, then a COARSEN mark that comes back REFINE ---
        state = reset("reset D", 15, "")
        state = one_round("D all_refine", "", 16, marks_at(state, 1, {}))
        state = one_round("D one_refine", "", 17, marks_at(state, 0, {(0.5625, 0.3125): 1}))
        marks = marks_at(state, 0, {**inner, (0.53125, 0.28125): 1})

        snap0 = snap(backend._run)
        wanted_n, wanted = backend.dry_run(marks)
        same = 0
        seconds = []
        for _ in range(REPEATS):
            begin = time.perf_counter()
            n_new, realized = backend.dry_run(marks)
            seconds.append(time.perf_counter() - begin)
            same += n_new == wanted_n and np.array_equal(realized, wanted) and not np.shares_memory(realized, wanted)
        check("R9", same == REPEATS and wanted_n == 79, "D repeat", "every_call_returns_79_and_equal_fresh_flags",
              same, wanted_n)
        line("record", "dry_run_s_not_a_signal", "least", min(seconds), "middle", sorted(seconds)[REPEATS // 2],
             "most", max(seconds), "at_n_active", state.n_active)
        unmoved("D repeat after_the_last", snap0, backend._run)
        collect()
        unmoved("D repeat after_a_collection", snap0, backend._run)

        state = one_round("D coarsen_to_refine", "", 18, marks)

        # --- Episode E: a partly marked family beside a refine, then a merge and a refine together ---
        state = reset("reset E", 19, "")
        state = one_round("E all_refine", "", 20, marks_at(state, 1, {}))
        three = {address: -1 for address in INNER[:3]}
        state = one_round("E partial", "", 21, marks_at(state, 0, {**three, INNER[3]: 1}))
        corner = {address: -1 for address in CORNER}
        state = one_round("E mixed", "", 22, marks_at(state, 0, {**corner, (0.5625, 0.5625): 1}))
        check("P9", int(epoch_now()) == 22, "end", "twenty-two_epochs_and_no_dry_run_raised_one", int(epoch_now()))
        check("P9", backend.describe().optional_verbs == frozenset({"dry_run", "get_snapshot"}), "end",
              "describe_still_lists_the_two")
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

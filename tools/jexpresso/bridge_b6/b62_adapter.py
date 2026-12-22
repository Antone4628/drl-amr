"""Bridge B6.2 through the adapter: an accumulated interval by ``JexpressoBackend._accumulated``.

It walks the intervals ``b62_accumulate.jl`` walks in its steps mode, in the
same order and with the same labels, with every call made through the
adapter: ``reset``, ``apply_marks``, ``_advance``, ``_accumulated``,
``get_state`` and ``compute_error``. The Julia file is included in its host
mode for its reporter, so the ``interval`` and ``acc`` lines here can be set
beside the plain-Julia process's line for line. B6.1's reporter judges each
interval (its A1, A2, A3 and A9, which are this item's S3 and S5) and this
item's reporter judges S1 and S8, by the same lines of code in both hosts.

Judged here, beside the reporters' checks:

    S5   the adapter's state after an interval carries the time returned, the
         time and the step count are Python numbers, and each array of acc is
         a read-only (n_active, 1) float64 view
    S4   no name, and ``_advance``: no array
    S6   at a cadence of n or more acc is the elementwise maximum of
         ``compute_error`` before and after, bit for bit
    S7   refused, with the run as it was: ``_accumulated`` before a reset, a
         cadence of 0, a cadence that is not an integer, a name that is not
         registered and a reduction that is not registered
    S9   a second interval with no round between, accumulated, is not refused,
         and its acc at two samples is the maximum of the readings at its own
         two ends

The sample count (S2) is not judged here: the adapter does not return it.

Checks declared: 208 on the periodic mesh and 183 on the walled, of which the
reporters judge 167 and 142.

Lines, tab-separated: ``check``, ``record``, ``interval``, ``acc``, then
``result accumulate`` (the reporters' count of failures), ``result python``
(this file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b62_adapter.py --mesh periodic \\
        --julia-file /path/to/b62_accumulate.jl --cases /path/to/cases \\
        --control /path/to/b62_control_lines.txt --b61 /path/to/b61_control_lines.txt
"""

import argparse
import hashlib
import os
import sys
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
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
INDICATORS = ("modal", "face_jump")
# Base steps per interval: the deck's own value, which b62_accumulate.jl reads from the deck.
FREQ = 20
# As B62_STATES in b62_accumulate.jl: sequence, state, the finest level of the
# interval, the refines at time 0, and whether an interval and one more refine follow.
STATES = (("base", "L0", 0, 0, False), ("level1", "L1", 1, 1, False), ("level1", "t1_L2", 2, 1, True),
          ("level2", "L2", 2, 2, False), ("level3", "L3", 3, 3, False))
REPORTER = ("b61_before", "b61_after", "b62_acc_report", "b62_held", "b62_close")

failed = 0


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def check(signal, ok, *detail):
    global failed
    failed += 0 if ok else 1
    line("check", signal, "OK" if ok else "FAIL", *detail)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--julia-file", required=True, help="b62_accumulate.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the lines file of b62_controls.py on this mesh")
    parser.add_argument("--b61", required=True, help="the lines file of b61_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    julia_file = os.path.abspath(args.julia_file)
    control = os.path.abspath(args.control)
    b61 = os.path.abspath(args.b61)
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_julia_file", julia_file, os.path.isfile),
                             ("no_control", control, os.path.isfile), ("no_b61_control", b61, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2

    # Julia reads these when it starts and when the file is included.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B62_MODE"] = "host"
    os.environ["B62_MESH"] = args.mesh
    os.environ["B62_CASES"] = os.path.abspath(args.cases)
    os.environ["B62_CONTROL"] = control
    os.environ["B62_B61"] = b61

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "unset"))

    # Julia first, before numpy: the session module imports neither.
    from backends.jexpresso import session

    try:
        jl = session.start_julia()
    except RuntimeError as error:
        line("refused", "start_julia", error)
        return 2

    import numpy as np

    from backends.jexpresso.backend import JexpressoBackend
    from contract.solver_contract import REFINE
    from tools.scripted_harness import fractions

    line("record", "numpy", np.__version__)
    names = list(INDICATORS)

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the probe expects one")
        return int(found[0])

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]

    def same_bits(a, b):
        return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()

    def drive():
        glue = session.glue_handles(jl)
        # The reporter, with B6.1's, B4.1's, B3.2's and B3.1's helpers: it runs nothing in host mode.
        jl.seval("include(" + '"' + julia_file.replace("\\", "\\\\").replace('"', '\\"') + '"' + ")")
        j = {name: jl.seval(name) for name in REPORTER}

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)

        def refused(what, call, kind, start):
            """Check that `call` raises `kind` with a message that begins `start`."""
            try:
                call()
                text = "returned"
            except Exception as error:  # the check names what was raised
                text = f"{type(error).__name__}: {error}"
            return check("S7", text.startswith(f"{kind.__name__}: {start}"), what, " | ".join(text.splitlines()[:2]))

        # --- S7: before any reset ---
        refused("accumulated_before_a_reset_raises", lambda: adapter._accumulated(names, "scalar", 1),
                RuntimeError, "no episode: call reset first")

        def report(label, sequence, state_name, cadence, name, array, signal):
            """The reporter's acc line and its check, from figures read here: the array itself does not cross."""
            j["b62_acc_report"](label, sequence, state_name, cadence, name, int(array.shape[0]), float(array.min()),
                                float(array.max()), digest(array), signal)

        def refine(state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            return adapter.apply_marks(marks)[0]

        def fresh(rounds):
            state = adapter.reset(DEFAULT_IC, FREQ, 0)
            for _ in range(rounds):
                state = refine(state)
            return state

        def after(label, kept, when, n_substeps, acc, level, sequence, state_name):
            """B6.1's reading of the interval, then S5 through the adapter."""
            j["b61_after"](label, adapter._run, kept, when, n_substeps, level, sequence, state_name)
            state = adapter.get_state()
            arrays = all(a.shape == (state.n_active, 1) and a.dtype == np.float64 and not a.flags.writeable
                         for a in acc.values())
            check("S5", state.time == when and type(when) is float and type(n_substeps) is int and arrays, label,
                  "the_adapter's_state_carries_the_time_and_acc_is_read_only_views", repr(state.time), repr(when))

        def interval(label, level, sequence, state_name, cadence, reduction="scalar", signal="S1"):
            """One accumulated interval through the adapter, read by both reporters."""
            n = FREQ * 2**level
            before = adapter.compute_error(names, reduction) if cadence >= n else None
            kept = j["b61_before"](adapter._run)
            begin = time.perf_counter()
            when, n_substeps, acc = adapter._accumulated(names, reduction, cadence)
            line("record", "seconds", label, round(time.perf_counter() - begin, 4))
            after(label, kept, when, n_substeps, acc, level, sequence, state_name)
            for name in names:
                report(label, sequence, state_name, cadence, name, acc[name], signal)
            if before is not None:
                later = adapter.compute_error(names, reduction)
                ok = list(acc) == names and all(
                    same_bits(acc[name], np.maximum(before[name], later[name])) for name in names)
                check("S6", ok, label, "acc_is_the_maximum_of_the_two_end_readings")

        # --- The grid: five states, four cadences each ---
        for sequence, state_name, level, rounds, later in STATES:
            n = FREQ * 2**level
            for cadence in (1, 7, n, n + 1):
                fresh(rounds)
                if later:
                    adapter._advance()
                    refine(adapter.get_state())
                interval(f"{state_name}_c{cadence}", level, sequence, state_name, cadence)

        # --- S4: no name, and the method with no accumulation ---
        fresh(0)
        kept = j["b61_before"](adapter._run)
        when, n_substeps, acc = adapter._accumulated([], "scalar", 1)
        j["b61_after"]("L0_none", adapter._run, kept, when, n_substeps, 0, "base", "L0")
        check("S4", acc == {} and adapter.get_state().time == when, "L0_none", "no_array", len(acc))
        fresh(0)
        kept = j["b61_before"](adapter._run)
        when, n_substeps = adapter._advance()
        j["b61_after"]("L0_one_argument", adapter._run, kept, when, n_substeps, 0, "base", "L0")
        check("S4", adapter.get_state().time == when, "L0_one_argument", "advance_is_as_it_was", repr(when))

        # --- S8: per_variable on this case ---
        fresh(0)
        interval("L0_per_variable", 0, "base", "L0", 7, reduction="per_variable", signal="S8")

        # --- S7 and S9: the refusals on a run whose problem is stale, then a second interval ---
        fresh(0)
        kept = j["b61_before"](adapter._run)
        when, n_substeps = adapter._advance()
        j["b61_after"]("L0_first", adapter._run, kept, when, n_substeps, 0, "base", "L0")
        held = str(j["b62_held"](adapter._run))
        refused("a_cadence_of_zero_is_refused", lambda: adapter._accumulated(names, "scalar", 0),
                ValueError, "cadence: ")
        refused("a_cadence_that_is_not_an_integer_is_refused", lambda: adapter._accumulated(names, "scalar", 1.5),
                ValueError, "cadence: ")
        refused("a_name_that_is_not_registered_is_refused", lambda: adapter._accumulated(["modal", "zz"], "scalar", 1),
                ValueError, "accumulate: unknown names ['zz']")
        refused("a_reduction_that_is_not_registered_is_refused", lambda: adapter._accumulated(names, "sum", 1),
                ValueError, "reduction: 'sum'")
        now = str(j["b62_held"](adapter._run))
        check("S7", now == held, "the_refusals_changed_nothing", now)

        before = adapter.compute_error(names, "scalar")
        kept = j["b61_before"](adapter._run)
        try:
            when, n_substeps, acc = adapter._accumulated(names, "scalar", FREQ + 1)
            text = ""
        except Exception as error:  # a Julia error arrives as juliacall.JuliaError
            text = " | ".join(str(error).splitlines()[:3])
        check("S9", text == "", "L0_again", "a_second_accumulated_interval_with_no_round_is_not_refused", text)
        if text == "":
            j["b61_after"]("L0_again", adapter._run, kept, when, n_substeps, 0, "base", "t1_L0")
            for name in names:
                report("L0_again", "base", "t1_L0", FREQ + 1, name, acc[name], "")
            later = adapter.compute_error(names, "scalar")
            ok = all(same_bits(acc[name], np.maximum(before[name], later[name])) for name in names)
            check("S9", ok, "L0_again", "acc_is_the_maximum_of_the_readings_at_its_own_two_ends")

        # --- S14: the time of a call through the adapter, recorded. Take nothing from visit 1. ---
        fresh(0)
        for visit in (1, 2, 3):
            begin = time.perf_counter()
            adapter._accumulated(names, "scalar", 1)
            line("record", "time", "both_at_cadence_1", "visit", visit, repr(time.perf_counter() - begin))
        fresh(0)
        for visit in (1, 2, 3):
            begin = time.perf_counter()
            adapter._advance()
            line("record", "time", "nothing_accumulated", "visit", visit, repr(time.perf_counter() - begin))
        return int(j["b62_close"]())

    error_text = ""
    reporter_failed = -1
    try:
        reporter_failed = drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    bad = failed + (0 if reporter_failed == 0 else 1) + (1 if error_text else 0)
    line("result", "python", "OK" if bad == 0 else "FAIL", failed)
    line("mode_done", "adapter")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

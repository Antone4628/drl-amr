"""Bridge B6.4 through the adapter: the true error in ``JexpressoBackend.step_interval``'s aux.

It walks the grid ``b64_exact.jl`` walks in its steps mode, in the same order
and with the same labels, with every call made through the adapter's public
verbs: ``reset``, ``apply_marks``, ``step_interval``, ``compute_error`` and
``get_state``. Both indicators are asked in ``accumulate`` and ``true_error``
in ``aux``. The Julia file is included in its host mode for its reporters, so
the ``interval``, ``acc`` and ``true`` lines here can be set beside the
plain-Julia process's line for line. B6.1's reporter judges each interval (its
A1, A2, A3 and A9), B6.2's judges the indicators' acc against B6.2's control
(T5), and this item's judges the true error against this item's control (T2),
by the same lines of code in both hosts.

Judged here, beside the reporters' checks:

    T6   the report is whole: acc holds the indicators asked and no auxiliary
         field, aux is an AuxFields that holds true_error as a read-only
         (n_active, 1) float64 view, mass is (1,) and snapshot is the frame written at the report's time; under
         per_variable the column is the scalar one; an indicator asked in
         both lists is one array in both
    T7   refused, with the run as it was and the glue not called: the verb
         before a reset, true_error in accumulate, true_error in
         compute_error, and a name in aux that nothing has
    T9   describe() lists the two indicators as they were and true_error
         among its aux_fields

Checks declared, block by block:

    block                                 periodic           walled
    before a reset, and describe()        2                  2
    the grid, 20 intervals                20 * 9 = 180       20 * 8 = 160
      each: b61_after 5 (4 walled), b62_acc_report 2, b64_true 1, T6 1
    the refusals                          4                  4
    per_variable: b61_after, b64_true, T6 5 + 1 + 1 = 7      4 + 1 + 1 = 6
    an indicator in both lists:           5 + 1 + 1 + 2 = 9  4 + 1 + 1 + 2 = 8
      b61_after, b62_acc_report, b64_true, T6 twice
    total                                 202                180

of which the reporters judge 173 and 151.

Lines, tab-separated: ``check``, ``record``, ``interval``, ``acc``, ``true``,
then ``result exact`` (the reporters' count of failures), ``result python``
(this file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b64_adapter.py --mesh periodic \\
        --julia-file /path/to/b64_exact.jl --cases /path/to/cases \\
        --control /path/to/b64_control_lines.txt --b62 /path/to/b62_control_lines.txt \\
        --b61 /path/to/b61_control_lines.txt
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
TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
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
FIELD = "true_error"
# Base steps per interval: the deck's own value, which b64_exact.jl reads from the deck.
FREQ = 20
# As B62_STATES in b62_accumulate.jl: sequence, state, the finest level of the
# interval, the refines at time 0, and whether an interval and one more refine follow.
STATES = (("base", "L0", 0, 0, False), ("level1", "L1", 1, 1, False), ("level1", "t1_L2", 2, 1, True),
          ("level2", "L2", 2, 2, False), ("level3", "L3", 3, 3, False))
REPORTER = ("b61_before", "b61_after", "b62_acc_report", "b62_held", "b64_true", "b64_close")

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
    parser.add_argument("--julia-file", required=True, help="b64_exact.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the lines file of b64_controls.py on this mesh")
    parser.add_argument("--b62", required=True, help="the lines file of b62_controls.py on this mesh")
    parser.add_argument("--b61", required=True, help="the lines file of b61_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    julia_file = os.path.abspath(args.julia_file)
    control, b62, b61 = (os.path.abspath(path) for path in (args.control, args.b62, args.b61))
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_julia_file", julia_file, os.path.isfile),
                             ("no_control", control, os.path.isfile), ("no_b62_control", b62, os.path.isfile),
                             ("no_b61_control", b61, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2

    # Julia reads these when it starts and when the file is included.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B64_MODE"] = "host"
    os.environ["B64_MESH"] = args.mesh
    os.environ["B64_CASES"] = os.path.abspath(args.cases)
    os.environ["B64_CONTROL"] = control
    os.environ["B64_B62"] = b62
    os.environ["B64_B61"] = b61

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
    from contract.reports import AuxFields, IntervalReport, PathSnapshot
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

    def drive():
        glue = session.glue_handles(jl)
        # The reporters, with B6.2's, B6.1's, B4.1's, B3.2's and B3.1's helpers: nothing runs in host mode.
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
            return check("T7", text.startswith(f"{kind.__name__}: {start}"), what, " | ".join(text.splitlines()[:2]))

        # --- T7 and T9: before any reset ---
        refused("the_verb_before_a_reset_raises", lambda: adapter.step_interval(names, "scalar", 1, aux=[FIELD]),
                RuntimeError, "no episode: call reset first")
        info = adapter.describe()
        check("T9", info.indicators == INDICATORS and info.aux_fields == (FIELD,),
              "describe_lists_the_indicators_and_true_error_apart", info.indicators, info.aux_fields)

        def acc_line(label, sequence, state_name, cadence, name, array, signal):
            """B6.2's acc line and its check, from figures read here: the array itself does not cross."""
            j["b62_acc_report"](label, sequence, state_name, cadence, name, int(array.shape[0]), float(array.min()),
                                float(array.max()), digest(array), signal)

        def refine(state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            return adapter.apply_marks(marks)[0]

        def fresh(rounds, later):
            """A reset, the refines, and with `later` an interval and one more refine."""
            state = adapter.reset(DEFAULT_IC, FREQ, 0)
            for _ in range(rounds):
                state = refine(state)
            if later:
                adapter.step_interval([], "scalar", 1)
                refine(adapter.get_state())

        def interval(label, level, sequence, state_name, cadence, accumulate, aux, reduction="scalar", signal="T2"):
            """One interval through the public verb, read by the three reporters, then T6."""
            kept = j["b61_before"](adapter._run)
            begin = time.perf_counter()
            report = adapter.step_interval(accumulate, reduction, cadence, aux)
            line("record", "seconds", label, round(time.perf_counter() - begin, 4))
            j["b61_after"](label, adapter._run, kept, report.time, report.n_substeps, level, sequence, state_name)
            for name in accumulate:
                acc_line(label, sequence, state_name, cadence, name, report.acc[name], "T5")
            fields = report.aux.fields if isinstance(report.aux, AuxFields) else {}
            if FIELD in fields:
                j["b64_true"](label, sequence, state_name, cadence, np.ascontiguousarray(fields[FIELD][:, 0]), signal)
            state = adapter.get_state()
            arrays = list(report.acc.values()) + list(fields.values())
            whole = (
                isinstance(report, IntervalReport)
                and type(report.time) is float and state.time == report.time
                and list(report.acc) == list(dict.fromkeys(accumulate))
                and FIELD not in report.acc
                and list(fields) == list(dict.fromkeys(aux))
                and all(a.shape == (state.n_active, 1) and a.dtype == np.float64 and not a.flags.writeable
                        for a in arrays)
                and report.mass.shape == (1,) and isinstance(report.snapshot, PathSnapshot)
                and report.snapshot.time == report.time
            )
            check("T6", whole, label, "the_report_is_whole_and_true_error_is_in_aux_alone", list(report.acc),
                  list(fields))
            return report

        # --- The grid: five states, four cadences each, both indicators and the true error ---
        for sequence, state_name, level, rounds, later in STATES:
            n = FREQ * 2**level
            for cadence in (1, 7, n, n + 1):
                fresh(rounds, later)
                interval(f"{state_name}_c{cadence}", level, sequence, state_name, cadence, names, [FIELD])

        # --- T7: the refusals, on a run that has advanced ---
        fresh(0, False)
        adapter.step_interval([], "scalar", 1)
        held = str(j["b62_held"](adapter._run))
        refused("true_error_in_accumulate_is_refused",
                lambda: adapter.step_interval(["modal", FIELD], "scalar", 1), ValueError,
                "accumulate: unknown names ['true_error'], expected names from ['modal', 'face_jump']")
        refused("compute_error_refuses_true_error",
                lambda: adapter.compute_error([FIELD], "scalar"), ValueError,
                "indicators: unknown names ['true_error']")
        refused("a_name_in_aux_that_nothing_has_is_refused",
                lambda: adapter.step_interval(names, "scalar", 1, aux=[FIELD, "zz"]), ValueError,
                "aux: unknown names ['zz'], expected names from ['modal', 'face_jump', 'true_error']")
        now = str(j["b62_held"](adapter._run))
        check("T7", now == held, "the_refusals_changed_nothing", now)

        # --- T6: per_variable, with nothing accumulated ---
        fresh(0, False)
        interval("L0_per_variable", 0, "base", "L0", 7, [], [FIELD], reduction="per_variable", signal="T6")

        # --- T6: an indicator asked in both lists, beside the true error ---
        fresh(0, False)
        report = interval("L0_both", 0, "base", "L0", 7, ["modal"], ["modal", FIELD])
        fields = report.aux.fields if isinstance(report.aux, AuxFields) else {}
        same = "modal" in fields and fields["modal"] is report.acc["modal"]
        check("T6", same, "L0_both", "an_indicator_in_both_lists_is_one_array_in_both")

        # --- T15: the time of a call through the adapter, recorded. Take nothing from visit 1. ---
        for what, asked in (("nothing", []), (FIELD, [FIELD])):
            for visit in (1, 2, 3):
                fresh(0, False)
                begin = time.perf_counter()
                adapter.step_interval([], "scalar", 1, aux=asked)
                line("record", "time", what, "at_cadence_1", "visit", visit, repr(time.perf_counter() - begin))
        return int(j["b64_close"]())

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

"""Bridge B6.3 through the adapter: a whole IntervalReport by ``JexpressoBackend.step_interval``.

It walks the fourteen intervals ``b63_mass.jl`` walks in its steps mode, in
the same order and with the same labels, with every call made through the
adapter's public verbs: ``reset``, ``apply_marks``, ``step_interval`` and
``get_state``. The Julia file is included in its host mode for its reporters,
so the ``interval``, ``acc`` and ``mass`` lines here can be set beside the
plain-Julia process's line for line. B6.1's reporter judges each interval
(its A1, A2, A3 and A9), B6.2's judges every array of acc against B6.2's
control, and this item's judges the mass (M1, M2), by the same lines of code
in both hosts.

Judged here, beside the reporters' checks:

    M4   the report is whole: an IntervalReport whose time is a float and the
         state's, whose step count is an int, whose acc holds the names asked
         as read-only (n_active, 1) float64 views, whose mass is a read-only
         (1,) float64 view, whose aux is None exactly when none is asked, and
         whose snapshot is the frame the interval's output wrote, at the report's time
    M6   a name in aux comes back in AuxFields with the bits acc has for it in
         the same call, and a name in aux alone is absent from acc
    M7   refused, with the run as it was: the verb before a reset, a name that
         is not registered in accumulate or in aux, a reduction that
         is not registered, a cadence of 0 and a cadence that is not an
         integer

Checks declared: 161 on the periodic mesh and 119 on the walled, of which the
reporters judge 138 and 96.

Lines, tab-separated: ``check``, ``record``, ``interval``, ``acc``, ``mass``,
then ``result mass`` (the reporters' count of failures), ``result python``
(this file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b63_adapter.py --mesh periodic \\
        --julia-file /path/to/b63_mass.jl --cases /path/to/cases \\
        --control /path/to/b63_control_lines.txt --b62 /path/to/b62_control_lines.txt \\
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
# Base steps per interval: the deck's own value, which b63_mass.jl reads from the deck.
FREQ = 20
# The cadence of the accumulated intervals, as B63_CADENCE in b63_mass.jl.
CADENCE = 7
# As B62_STATES in b62_accumulate.jl: sequence, state, the finest level of the
# interval, the refines at time 0, and whether an interval and one more refine follow.
STATES = (("base", "L0", 0, 0, False), ("level1", "L1", 1, 1, False), ("level1", "t1_L2", 2, 1, True),
          ("level2", "L2", 2, 2, False), ("level3", "L3", 3, 3, False))
REPORTER = ("b61_before", "b61_after", "b62_acc_report", "b62_held", "b63_summary", "b63_mass_report", "b63_close")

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
    parser.add_argument("--julia-file", required=True, help="b63_mass.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the lines file of b63_controls.py on this mesh")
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
    os.environ["B63_MODE"] = "host"
    os.environ["B63_MESH"] = args.mesh
    os.environ["B63_CASES"] = os.path.abspath(args.cases)
    os.environ["B63_CONTROL"] = control
    os.environ["B63_B62"] = b62
    os.environ["B63_B61"] = b61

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
            return check("M7", text.startswith(f"{kind.__name__}: {start}"), what, " | ".join(text.splitlines()[:2]))

        # --- M7: before any reset ---
        refused("the_verb_before_a_reset_raises", lambda: adapter.step_interval(names, "scalar", 1),
                RuntimeError, "no episode: call reset first")

        def acc_line(label, sequence, state_name, name, array, signal):
            """B6.2's acc line and its check, from figures read here: the array itself does not cross."""
            j["b62_acc_report"](label, sequence, state_name, CADENCE, name, int(array.shape[0]), float(array.min()),
                                float(array.max()), digest(array), signal)

        def refine(state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            return adapter.apply_marks(marks)[0]

        def fresh(rounds, later):
            """A reset, the mass at it, the refines, and with `later` an interval and one more refine."""
            state = adapter.reset(DEFAULT_IC, FREQ, 0)
            origin = str(j["b63_summary"](adapter._run))
            for _ in range(rounds):
                state = refine(state)
            if later:
                adapter.step_interval([], "scalar", 1)
                refine(adapter.get_state())
            return origin

        def interval(label, origin, level, sequence, state_name, accumulate, aux=()):
            """One interval through the public verb, read by the three reporters, then M4."""
            kept = j["b61_before"](adapter._run)
            begin = time.perf_counter()
            report = adapter.step_interval(accumulate, "scalar", CADENCE if accumulate or aux else 1, aux)
            line("record", "seconds", label, round(time.perf_counter() - begin, 4))
            j["b61_after"](label, adapter._run, kept, report.time, report.n_substeps, level, sequence, state_name)
            for name in names:
                if name in report.acc:
                    acc_line(label, sequence, state_name, name, report.acc[name], "M5")
                elif report.aux is not None and name in report.aux.fields:
                    acc_line(label, sequence, state_name, name, report.aux.fields[name], "M6")
            j["b63_mass_report"](label, adapter._run, int(report.mass.shape[0]), float(report.mass[0]), kept, origin,
                                 state_name)
            state = adapter.get_state()
            arrays = list(report.acc.values()) + (list(report.aux.fields.values()) if report.aux else [])
            whole = (
                isinstance(report, IntervalReport)
                and type(report.time) is float and state.time == report.time
                and type(report.n_substeps) is int
                and list(report.acc) == list(dict.fromkeys(accumulate))
                and all(a.shape == (state.n_active, 1) and a.dtype == np.float64 and not a.flags.writeable
                        for a in arrays)
                and report.mass.shape == (1,) and report.mass.dtype == np.float64
                and not report.mass.flags.writeable
                and (report.aux is None) == (len(aux) == 0)
                and isinstance(report.snapshot, PathSnapshot) and report.snapshot.time == report.time
            )
            check("M4", whole, label, "the_report_is_whole", repr(report.time), report.n_substeps, len(report.acc))
            return report

        # --- The grid: five states, with no name and with both indicators ---
        for sequence, state_name, level, rounds, later in STATES:
            origin = fresh(rounds, later)
            interval(f"{state_name}_none", origin, level, sequence, state_name, [])
            origin = fresh(rounds, later)
            interval(f"{state_name}_c{CADENCE}", origin, level, sequence, state_name, names)

        # --- Two intervals with no round between, with the refusals between them ---
        origin = fresh(0, False)
        interval("L0_first", origin, 0, "base", "L0", [])
        held = str(j["b62_held"](adapter._run))
        refused("a_name_that_is_not_registered_is_refused",
                lambda: adapter.step_interval(["modal", "zz"], "scalar", 1), ValueError,
                "accumulate: unknown names ['zz']")
        refused("a_name_in_aux_that_is_not_registered_is_refused",
                lambda: adapter.step_interval(names, "scalar", 1, aux=["zz"]), ValueError,
                "aux: unknown names ['zz']")
        refused("a_reduction_that_is_not_registered_is_refused",
                lambda: adapter.step_interval(names, "sum", 1), ValueError, "reduction: 'sum'")
        refused("a_cadence_of_zero_is_refused",
                lambda: adapter.step_interval(names, "scalar", 0), ValueError, "cadence: ")
        refused("a_cadence_that_is_not_an_integer_is_refused",
                lambda: adapter.step_interval(names, "scalar", 1.5), ValueError, "cadence: ")
        now = str(j["b62_held"](adapter._run))
        check("M7", now == held, "the_refusals_changed_nothing", now)
        interval("L0_again", origin, 0, "base", "t1_L0", [])

        # --- No name once more, and aux ---
        origin = fresh(0, False)
        interval("L0_bare", origin, 0, "base", "L0", [])
        origin = fresh(0, False)
        report = interval("L0_aux", origin, 0, "base", "L0", ["modal"], aux=["face_jump", "modal"])
        fields = report.aux.fields if isinstance(report.aux, AuxFields) else {}
        check("M6", list(report.acc) == ["modal"] and list(fields) == ["face_jump", "modal"], "L0_aux",
              "aux_holds_its_names_and_acc_its_own", list(report.acc), list(fields))
        same = "modal" in fields and fields["modal"].tobytes() == report.acc["modal"].tobytes()
        check("M6", same, "L0_aux", "a_name_in_both_has_the_same_bits_in_both")

        # --- M14: the time of a call through the adapter, recorded. Take nothing from visit 1. ---
        fresh(0, False)
        for visit in (1, 2, 3):
            begin = time.perf_counter()
            adapter.step_interval(names, "scalar", 1)
            line("record", "time", "both_at_cadence_1", "visit", visit, repr(time.perf_counter() - begin))
        return int(j["b63_close"]())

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

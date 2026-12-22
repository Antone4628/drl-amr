"""Bridge B6.5 through the adapter: a failed interval as the contract's ``BackendFailure``.

It walks the twelve failures ``b65_failure.jl`` walks in its steps mode, in the
same order and with the same labels, with every call made through the
adapter's public verbs: ``reset``, ``step_interval``, ``get_state``,
``compute_error``, ``apply_marks``, ``dry_run`` and ``describe``. The Julia file
is included in its host mode for its plants and its reporters, so the
``failure``, ``interval`` and ``acc`` lines here can be set beside the
plain-Julia process's line for line. A plant is armed, or written into the
run the adapter holds, by the Julia file's own functions.

Judged here, beside the reporters' checks:

    F7   each failure is a BackendFailure, which is a RuntimeError, raised
         from the Julia error that carried the glue's RunFailure; afterward
         get_state, compute_error, apply_marks, dry_run and step_interval raise
         for no episode, and describe returns
    F8   the reset after each failure, read through the adapter
    F9   the adapter's refusals are ValueErrors and no failures, and the
         episode goes on

Checks declared, block by block:

    block                                 periodic           walled
    the twelve failures                   12 * 13 = 156      12 * 12 = 144
      each: F7 2, the failure 1, the broken run 2, the reset 1,
      b61_after 5 (4 walled), b62_acc_report 2
    the refusals                          11                 10
      three refusals, the episode kept, b61_after 5 (4 walled),
      b62_acc_report 2
    total                                 167                154

of which the reporters judge 139 and 126.

Lines, tab-separated: ``check``, ``record``, ``failure``, ``interval``,
``acc``, then ``result failure`` (the reporters' count of failures),
``result python`` (this file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b65_adapter.py --mesh periodic \\
        --julia-file /path/to/b65_failure.jl --cases /path/to/cases \\
        --b62 /path/to/b62_control_lines.txt --b61 /path/to/b61_control_lines.txt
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
INDICATORS = ("modal", "face_jump")
PLANT = "b65_plant"
FIELD = "true_error"
TEXT = "B65 planted"
# Base steps per interval: the deck's own value, which b65_failure.jl reads from the deck.
FREQ = 20
BIG = "stopped at time 0.02500000037252903 of a span that ends at 0.5 with the return code Unstable"
ONE = "reached its span's end, 0.025, with the return code Success"
BAD = "is not finite: 1 of its"
# As B65_SCENARIOS in b65_failure.jl, in its order: the label, the signal, the
# stage and the text the failure must name, then what is asked and how the
# failure is made. `freq` 0 is the deck's own, and `time` is the run's time
# after the failure.
SCENARIOS = (
    dict(label="indicator_throws", signal="F1", stage="solve", fragment=TEXT, names=[PLANT],
         indicator=("throw", 3)),
    dict(label="indicator_nan", signal="F1", stage="solve", fragment="returned NaN", names=[PLANT],
         indicator=("nan", 3)),
    dict(label="last_sample", signal="F1", stage="last sample", fragment=TEXT, names=[PLANT], cadence=7,
         indicator=("throw", 4), time=0.5),
    dict(label="big", signal="F3", stage="segment", fragment=BIG, state="big"),
    dict(label="big_one_step", signal="F3", stage="segment", fragment=ONE, freq=1, state="big"),
    dict(label="nan", signal="F4", stage="start", fragment=BAD, state="nan"),
    dict(label="nan_sampled", signal="F4", stage="start", fragment=BAD, names=list(INDICATORS), state="nan"),
    dict(label="big_sampled", signal="F4", stage="start", fragment="returned Inf", names=list(INDICATORS),
         state="big"),
    dict(label="exact_throws", signal="F2", stage="solve", fragment=TEXT, names=[FIELD], exact=("throw", 0.26)),
    dict(label="exact_nan", signal="F2", stage="solve", fragment="returned NaN", names=[FIELD],
         exact=("nan", 0.26)),
    dict(label="exact_throws_at_start", signal="F2", stage="start", fragment=TEXT, names=[FIELD],
         exact=("throw", 0.0)),
    dict(label="exact_nan_at_start", signal="F2", stage="start", fragment="returned NaN", names=[FIELD],
         exact=("nan", 0.0)),
)
REPORTER = ("b61_before", "b61_after", "b62_acc_report", "b62_held", "b65_arm", "b65_arm_exact", "b65_disarm",
            "b65_plant_state!", "b65_report", "b65_broken", "b65_base", "b65_close")
NO_EPISODE = "RuntimeError: no episode: call reset first"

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
    parser.add_argument("--julia-file", required=True, help="b65_failure.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--b62", required=True, help="the lines file of b62_controls.py on this mesh")
    parser.add_argument("--b61", required=True, help="the lines file of b61_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    julia_file = os.path.abspath(args.julia_file)
    b62, b61 = (os.path.abspath(path) for path in (args.b62, args.b61))
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_julia_file", julia_file, os.path.isfile),
                             ("no_b62_control", b62, os.path.isfile), ("no_b61_control", b61, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2

    # Julia reads these when it starts and when the file is included.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B65_MODE"] = "host"
    os.environ["B65_MESH"] = args.mesh
    os.environ["B65_CASES"] = os.path.abspath(args.cases)
    os.environ["B65_B62"] = b62
    os.environ["B65_B61"] = b61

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
    from contract.backend import BackendFailure

    line("record", "numpy", np.__version__)
    names = list(INDICATORS)

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]

    def drive():
        glue = session.glue_handles(jl)
        # The plants and the reporters, with B6.2's, B6.1's, B4.1's, B3.2's and B3.1's helpers. The file
        # registers its planted indicator here, before the adapter reads the glue's names.
        jl.seval("include(" + '"' + julia_file.replace("\\", "\\\\").replace('"', '\\"') + '"' + ")")
        j = {name: jl.seval(name) for name in REPORTER}

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "indicators", adapter.describe().indicators, "aux_fields", adapter.describe().aux_fields)

        def raised(call):
            """What `call` raised, as `Type: text` on one line, or `returned`."""
            try:
                call()
            except Exception as error:  # the check names what was raised
                return " | ".join(f"{type(error).__name__}: {error}".splitlines()[:2])
            return "returned"

        def acc_line(label, name, array):
            """B6.2's acc line and its check, from figures read here: the array itself does not cross."""
            j["b62_acc_report"](label, "base", "L0", 1, name, int(array.shape[0]), float(array.min()),
                                float(array.max()), digest(array), "F8")

        def interval(label):
            """An interval with both indicators at cadence 1 from the base mesh, read by the two reporters."""
            kept = j["b61_before"](adapter._run)
            report = adapter.step_interval(names, "scalar", 1)
            j["b61_after"](label, adapter._run, kept, report.time, report.n_substeps, 0, "base", "L0")
            for name in names:
                acc_line(label, name, report.acc[name])

        def scenario(s):
            """One failure through the public verb: F7, the reporters' F5, then the reset and F8."""
            label = s["label"]
            state = adapter.reset(DEFAULT_IC, s.get("freq", 0) or FREQ, 0)
            epoch = int(state.mesh_epoch)
            asked = s.get("names", [])
            accumulate = [name for name in asked if name != FIELD]
            aux = [name for name in asked if name == FIELD]
            if "state" in s:
                j["b65_plant_state!"](adapter._run, s["state"])
            j["b65_arm"](*s.get("indicator", ("off", 0)))
            if "exact" in s:
                j["b65_arm_exact"](*s["exact"])
            caught = None
            try:
                adapter.step_interval(accumulate, "scalar", s.get("cadence", 1), aux)
            except Exception as error:  # the checks below say what it must be
                caught = error
            j["b65_disarm"]()

            cause = getattr(caught, "__cause__", None)
            check("F7", isinstance(caught, BackendFailure) and isinstance(caught, RuntimeError)
                  and getattr(cause, "exception", None) is not None, label,
                  "a_backend_failure_raised_from_the_julia_error", type(caught).__name__, type(cause).__name__)
            j["b65_report"](label, None if caught is None else str(caught), s["stage"], s["fragment"], s["signal"])
            j["b65_broken"](label, adapter._run, s.get("time", 0.0), epoch)
            hold = np.zeros(16, dtype=np.int8)
            after = [raised(call) for call in (
                adapter.get_state, lambda: adapter.compute_error(names, "scalar"),
                lambda: adapter.apply_marks(hold), lambda: adapter.dry_run(hold),
                lambda: adapter.step_interval([], "scalar", 1))]
            check("F7", all(text == NO_EPISODE for text in after) and adapter.describe().indicators[-1] == PLANT,
                  label, "every_verb_but_describe_and_reset_raises_for_no_episode", after.count(NO_EPISODE))

            state = adapter.reset(DEFAULT_IC, FREQ, 0)
            j["b65_base"](label, int(state.n_active), int((state.level > 0).sum()), float(state.time),
                          int(state.mesh_epoch), epoch)
            interval(label)

        for s in SCENARIOS:
            scenario(s)

        # --- F9: the adapter's refusals, on a fresh episode ---
        adapter.reset(DEFAULT_IC, FREQ, 0)
        held = str(j["b62_held"](adapter._run))
        for what, call, start in (
                ("a_name_nothing_has", lambda: adapter.step_interval(["modal", "zz"], "scalar", 1),
                 "ValueError: accumulate: unknown names ['zz']"),
                ("a_reduction_nothing_has", lambda: adapter.step_interval(["modal"], "sum", 1),
                 "ValueError: reduction: 'sum'"),
                ("a_cadence_of_0", lambda: adapter.step_interval(["modal"], "scalar", 0),
                 "ValueError: cadence: 0")):
            text = raised(call)
            check("F9", text.startswith(start), what, "is_refused_and_is_no_failure", text)
        now = str(j["b62_held"](adapter._run))
        check("F9", now == held and raised(adapter.get_state) == "returned", "the_refusals_left_the_episode_whole",
              now)
        interval("after_the_refusals")

        # --- F14: the time of a call through the adapter, recorded. Take nothing from visit 1. ---
        for visit in (1, 2, 3):
            adapter.reset(DEFAULT_IC, FREQ, 0)
            begin = time.perf_counter()
            adapter.step_interval(names, "scalar", 1)
            line("record", "time", "both_at_cadence_1", "visit", visit, repr(time.perf_counter() - begin))
        return int(j["b65_close"]())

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

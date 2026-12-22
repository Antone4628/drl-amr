"""Bridge B7.1 through the adapter: a reset that takes the case's initial-condition parameters.

It walks what ``b71_reset.jl`` walks in its steps mode, with every call made
through the adapter: ``describe``, ``reset``, ``step_interval`` and
``compute_error``. The Julia file is included in its host mode for its
reporters, so the ``reset``, ``interval``, ``true`` and ``sign`` lines here
can be set beside the plain-Julia process's, and the checks of S3, S4 and S5
are judged by the same lines of code in both hosts. Everything a reset is
judged against is read by the reporter from the control's lines.

Judged here, beside the reporter's checks:

    S1   ``describe()`` lists the six names in the table's order with the
         table's bounds
    S6   an unknown name, a missing name, a value below its bound, one above
         it and a NaN each raise ``ValueError`` with the mock's text, and
         after the five the epoch, the state and the solution are as they
         were
    S13  the ``negative`` set gives the default set's digests

Checks declared: 59, of which the reporter judges 51.

Lines, tab-separated: ``check``, ``record``, ``reset``, ``interval``,
``true``, ``sign``, then ``result reset`` (the reporter's count of failures),
``result python`` (this file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b71_adapter.py --mesh periodic \\
        --julia-file /path/to/b71_reset.jl --cases /path/to/cases --control /path/to/control_lines.txt
"""

import argparse
import os
import sys

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file and git's blob hash of it.
TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# The case's table, as the item's beat 1 states it.
IC_BOUNDS = {"xc": (-5.0, 5.0), "yc": (0.0, 20.0), "sx": (0.5, 2.0), "sy": (0.5, 2.0), "A": (-2.0, 2.0),
             "hat": (0.0, 1.0)}
INDICATORS = ("modal", "face_jump")
# Base steps per interval, the deck's own, and a cadence past any interval's
# step count: two samples, the interval's ends.
FREQ = 20
ENDS_ONLY = 10**6
REPORTER = ("b71_sets", "b71_numbers", "b71_solution", "b71_reading", "b71_interval", "b71_sign", "b71_close")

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
    parser.add_argument("--julia-file", required=True, help="b71_reset.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the lines file of b71_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    julia_file = os.path.abspath(args.julia_file)
    control = os.path.abspath(args.control)
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_julia_file", julia_file, os.path.isfile),
                             ("no_control", control, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2

    # Julia reads these when it starts and when the file is included.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B71_MODE"] = "host"
    os.environ["B71_MESH"] = args.mesh
    os.environ["B71_CASES"] = os.path.abspath(args.cases)
    os.environ["B71_CONTROL"] = control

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

    line("record", "numpy", np.__version__)

    def drive():
        glue = session.glue_handles(jl)
        # The reporters: the file runs nothing in host mode.
        jl.seval("include(" + '"' + julia_file.replace("\\", "\\\\").replace('"', '\\"') + '"' + ")")
        j = {name: jl.seval(name) for name in REPORTER}
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)

        # --- S1: what describe() publishes ---
        published = {name: tuple(bounds) for name, bounds in adapter.describe().ic_params.items()}
        check("S1", published == IC_BOUNDS and list(published) == list(IC_BOUNDS),
              "describe_lists_the_six_names_in_order_with_their_bounds", list(published))

        names = list(IC_BOUNDS)
        sets = {str(name): dict(zip(names, (float(v) for v in j["b71_numbers"](name)), strict=True))
                for name in j["b71_sets"]()}
        line("record", "sets", *sets)

        # --- The nine sets: a reset, then an interval with its true error ---
        for name, ic in sets.items():
            adapter.reset(ic, FREQ, 0)
            j["b71_reading"]("set", name, adapter._run, True)
            report = adapter.step_interval((), "scalar", ENDS_ONLY, aux=("true_error",))
            errors = np.array(report.aux.fields["true_error"][:, 0])
            j["b71_interval"]("set", name, adapter._run, report.n_substeps, report.time, errors)

        # --- S13: what the agent is handed does not read the sign ---
        seen = []
        for name in ("default", "negative"):
            adapter.reset(sets[name], FREQ, 0)
            now = adapter.compute_error(list(INDICATORS), "scalar")
            report = adapter.step_interval(INDICATORS, "scalar", 1, aux=("true_error",))
            arrays = [now["modal"], now["face_jump"], report.acc["modal"], report.acc["face_jump"],
                      report.aux.fields["true_error"]]
            seen.append(str(j["b71_sign"](name, *(np.array(a) for a in arrays))))
        check("S13", len(seen) == 2 and seen[0] == seen[1], "the_negative_set_gives_the_default_set's_digests", *seen)

        # --- S6: refusals, which move nothing ---
        state = adapter.reset(sets["center"], FREQ, 0)
        before = str(j["b71_reading"]("refusals", "center", adapter._run, True))
        epoch = int(epoch_now())
        good = sets["default"]
        refusals = (
            ("an_unknown_name", {**good, "x0": 0.5}, "ic: unknown names ['x0'], missing names []"),
            ("a_missing_name", {k: v for k, v in good.items() if k != "hat"},
             "ic: unknown names [], missing names ['hat']"),
            ("a_value_below_its_bound", {**good, "xc": -5.5}, "ic['xc']: -5.5, expected within [-5.0, 5.0]"),
            ("a_value_above_its_bound", {**good, "hat": 1.5}, "ic['hat']: 1.5, expected within [0.0, 1.0]"),
            ("a_value_that_is_not_a_number", {**good, "A": float("nan")}, "ic['A']: nan, expected within"),
        )
        for what, ic, text in refusals:
            try:
                adapter.reset(ic, FREQ, 0)
                found = "returned"
            except ValueError as error:
                found = str(error)
            check("S6", found.startswith(text), what, found)
        after = adapter.get_state()
        same = (int(epoch_now()) == epoch and after.mesh_epoch == state.mesh_epoch
                and str(j["b71_solution"](adapter._run)) == before)
        check("S6", same, "the_refusals_moved_nothing", int(epoch_now()), epoch)

        # --- S8: the defaults given after other values ---
        adapter.reset(sets["mixed"], FREQ, 0)
        adapter.reset(sets["default"], FREQ, 0)
        j["b71_reading"]("defaults_again", "default", adapter._run, True)
        return int(j["b71_close"]())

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

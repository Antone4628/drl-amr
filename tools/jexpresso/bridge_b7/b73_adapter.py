"""Bridge B7.3 through the adapter: a second episode compared with the first by bits.

It runs the 25 episodes ``b73_reentry.jl`` runs in its steps mode, with every
call made through the adapter: ``reset``, ``step_interval`` and
``apply_marks``. The Julia file is included in its host mode for its
reporters, so the ``episode`` and ``other`` lines here can be set beside the
plain-Julia process's, and the checks of R1 to R4, R6 and R7 are judged by
the same lines of code in both hosts. The reporters read the run the adapter
holds. The three sampled fields of an interval exist only in the adapter's
report, so this file digests them and hands the reporter the digests.

Judged here, beside the reporter's checks:

    R2   the state of every reset has no topology finding (25 checks)
    R4   the adapter's report of every round holds the arrays and the epochs
         of the report the reporter makes from the two states (24 checks)

Checks declared: 202, of which the reporter judges 153.

Lines, tab-separated: ``check``, ``record``, ``episode``, ``other``, then
``result reentry`` (the reporter's count of failures), ``result python``
(this file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b73_adapter.py --mesh periodic \\
        --julia-file /path/to/b73_reentry.jl --cases /path/to/cases \\
        --b71 /path/to/b71_control_lines.txt --b72 /path/to/b72_control_lines.txt
"""

import argparse
import hashlib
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
NAMES = ("xc", "yc", "sx", "sy", "A", "hat")
# Base steps per remesh interval: the deck's own count, and the count of the
# one episode that uses another.
FREQ = 20
OTHER_FREQ = 10
# The indicators and the auxiliary field sampled at every step of an interval.
ACCUMULATE = ("modal", "face_jump")
AUX = ("true_error",)
REPORTER = ("b73_walks", "b73_repeats", "b73_numbers", "b73_reset", "b73_interval", "b73_marks", "b73_before",
            "b73_round", "b73_last_report", "b73_end", "b73_other", "b73_finish", "b73_close")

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
    parser.add_argument("--julia-file", required=True, help="b73_reentry.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--b71", required=True, help="the lines file of b71_controls.py on this mesh")
    parser.add_argument("--b72", required=True, help="the lines file of b72_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    julia_file = os.path.abspath(args.julia_file)
    b71, b72 = os.path.abspath(args.b71), os.path.abspath(args.b72)
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_julia_file", julia_file, os.path.isfile),
                             ("no_b71_lines", b71, os.path.isfile), ("no_b72_lines", b72, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2

    # Julia reads these when it starts and when the file is included.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B73_MODE"] = "host"
    os.environ["B73_MESH"] = args.mesh
    os.environ["B73_CASES"] = os.path.abspath(args.cases)
    os.environ["B73_B71"] = b71
    os.environ["B73_B72"] = b72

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
    from contract.checks import topology_violations

    line("record", "numpy", np.__version__)

    def digest(array):
        """The reporter's digest of an array: SHA-256 of its float64 values in Julia's order, 16 hex digits."""
        return hashlib.sha256(np.asarray(array, dtype=np.float64).tobytes(order="F")).hexdigest()[:16]

    def drive():
        glue = session.glue_handles(jl)
        # The reporters: the file runs nothing in host mode.
        jl.seval("include(" + '"' + julia_file.replace("\\", "\\\\").replace('"', '\\"') + '"' + ")")
        j = {name: jl.seval(name) for name in REPORTER}

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)

        def pairs(listed):
            return [(name, int(level)) for name, level in (str(item).split("\t") for item in listed)]

        walks, repeats = pairs(j["b73_walks"]()), pairs(j["b73_repeats"]())
        sets = {name: dict(zip(NAMES, (float(v) for v in j["b73_numbers"](name)), strict=True))
                for name in dict.fromkeys(name for name, _ in walks)}
        line("record", "walks", len(walks), "repeats", len(repeats))

        def clean(state, tag, name, level):
            found = topology_violations(state)
            check("R2", found == [], tag, name, level, "no_topology_finding", found[:3])

        def interval(tag, name, level, k):
            report = adapter.step_interval(ACCUMULATE, "scalar", 1, AUX)
            j["b73_interval"](tag, name, level, k, adapter._run, report.time, report.n_substeps,
                              float(report.mass[0]), digest(report.acc["modal"]), digest(report.acc["face_jump"]),
                              digest(report.aux.fields["true_error"]))

        def episode(tag, name, level):
            """One whole episode through the adapter, every stage reported."""
            clean(adapter.reset(sets[name], FREQ, level), tag, name, level)
            j["b73_reset"](tag, name, level, adapter._run)
            interval(tag, name, level, 1)
            j["b73_before"](adapter._run)
            marks = np.array(j["b73_marks"](adapter._run), dtype=np.int8)
            _, report = adapter.apply_marks(marks)
            j["b73_round"](tag, name, level, adapter._run)
            made = j["b73_last_report"]()
            same = (np.array_equal(report.realized, np.asarray(made.realized))
                    and np.array_equal(report.new_to_old, np.asarray(made.new_to_old))
                    and np.array_equal(report.new_kind, np.asarray(made.new_kind))
                    and (report.epoch_old, report.epoch_new) == (int(made.epoch_old), int(made.epoch_new)))
            check("R4", same, tag, name, level, "round", "the_adapter's_report_is_the_reporter's")
            interval(tag, name, level, 2)
            j["b73_end"](tag, name, level, adapter._run)

        # --- Pass a: every walk once ---
        for name, level in walks:
            episode("a", name, level)

        # --- One episode at another interval, with no round ---
        clean(adapter.reset(sets["default"], OTHER_FREQ, 1), "other", "default", 1)
        report = adapter.step_interval((), "scalar", 1)
        j["b73_other"](adapter._run, report.time, report.n_substeps)

        # --- Pass b: the walks in reverse order ---
        for name, level in reversed(walks):
            episode("b", name, level)

        # --- Two walks, each twice in a row ---
        for name, level in repeats:
            for tag in ("again1", "again2"):
                episode(tag, name, level)
        j["b73_finish"](adapter._run)
        return int(j["b73_close"]())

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

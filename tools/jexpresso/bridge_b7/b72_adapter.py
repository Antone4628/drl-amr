"""Bridge B7.2 through the adapter: a reset that starts an episode at a uniform level.

It walks what ``b72_level.jl`` walks in its steps mode, with every call made
through the adapter: ``reset``, ``step_interval`` and ``apply_marks``. The
Julia file is included in its host mode for its reporters, so the ``level``,
``interval``, ``transfer`` and ``base`` lines here can be set beside the
plain-Julia process's, and the checks of L1 to L5, L7, L9 and L10 are judged
by the same lines of code in both hosts. Everything a reset is judged against
is read by the reporter from the control's lines.

Judged here, beside the reporter's checks:

    L1   the state of every reset at a level has no topology finding, and a
         reset with no level given starts at level 1
    L8   a level of -1 and a level of 4 raise ``ValueError`` with the mock's
         text, a ``bool`` and a float raise ``ValueError`` too, and after the
         four the epoch, the state and the solution are as they were
    L9   a round of all COARSEN after a reset to level 1 returns the base
         mesh, with every new element a merged parent

Checks declared: 116, of which the reporter judges 96.

Lines, tab-separated: ``check``, ``record``, ``level``, ``interval``,
``transfer``, ``base``, then ``result level`` (the reporter's count of
failures), ``result python`` (this file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b72_adapter.py --mesh periodic \\
        --julia-file /path/to/b72_level.jl --cases /path/to/cases --control /path/to/control_lines.txt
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
NAMES = ("xc", "yc", "sx", "sy", "A", "hat")
# The base mesh's element count, the deck's maximum level and its base steps
# per interval.
BASE_N = 16
MAX_LEVEL = 3
FREQ = 20
REPORTER = ("b72_walks", "b72_numbers", "b72_solution", "b72_reading", "b72_interval", "b72_transferred",
            "b72_base", "b72_close")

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
    parser.add_argument("--julia-file", required=True, help="b72_level.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the lines file of b72_controls.py on this mesh")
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
    os.environ["B72_MODE"] = "host"
    os.environ["B72_MESH"] = args.mesh
    os.environ["B72_CASES"] = os.path.abspath(args.cases)
    os.environ["B72_CONTROL"] = control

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

    def drive():
        glue = session.glue_handles(jl)
        # The reporters: the file runs nothing in host mode.
        jl.seval("include(" + '"' + julia_file.replace("\\", "\\\\").replace('"', '\\"') + '"' + ")")
        j = {name: jl.seval(name) for name in REPORTER}
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)

        walks = [(name, int(level)) for name, level in (str(walk).split("\t") for walk in j["b72_walks"]())]
        sets = {name: dict(zip(NAMES, (float(v) for v in j["b72_numbers"](name)), strict=True))
                for name in dict.fromkeys(name for name, _ in walks)}
        line("record", "walks", len(walks))
        default = sets["default"]

        # --- The thirteen walks: a reset at a level, then an interval ---
        for name, level in walks:
            epoch = int(epoch_now())
            state = adapter.reset(sets[name], FREQ, level)
            found = topology_violations(state)
            check("L1", found == [], "walk", name, level, "no_topology_finding", found)
            j["b72_reading"]("walk", name, level, adapter._run, epoch)
            report = adapter.step_interval((), "scalar", 1)
            j["b72_interval"]("walk", name, level, adapter._run, report.n_substeps, report.time)

        # --- L10 and L4: level 0 again, then rounds of all REFINE ---
        state = adapter.reset(default, FREQ, 0)
        j["b72_base"]("after_the_walks", adapter._run)
        for level in range(1, MAX_LEVEL + 1):
            state, _ = adapter.apply_marks(np.ones(state.n_active, dtype=np.int8))
            j["b72_transferred"]("rounds", "default", level, adapter._run)

        # --- L1: with no level given an episode starts at level 1 ---
        state = adapter.reset(default, FREQ)
        check("L1", state.n_active == BASE_N * 4 and bool((np.asarray(state.level) == 1).all()),
              "the_default_level_is_1", state.n_active)

        # --- L8: refusals, which move nothing ---
        before = str(j["b72_solution"](adapter._run))
        epoch = int(epoch_now())
        refusals = (
            ("a_level_below_0", -1, "initial_level: -1, expected 0 to max_level = 3"),
            ("a_level_above_the_maximum", 4, "initial_level: 4, expected 0 to max_level = 3"),
            ("a_boolean", True, "initial_level: True, expected an integer"),
            ("a_float", 1.5, "initial_level: 1.5, expected an integer"),
        )
        for what, level, text in refusals:
            try:
                adapter.reset(default, FREQ, level)
                found = "returned"
            except ValueError as error:
                found = str(error)
            check("L8", found == text, what, found)
        after = adapter.get_state()
        same = (int(epoch_now()) == epoch and after.mesh_epoch == state.mesh_epoch
                and str(j["b72_solution"](adapter._run)) == before)
        check("L8", same, "the_refusals_moved_nothing", int(epoch_now()), epoch)

        # --- L9: a round of all COARSEN returns the base mesh ---
        coarse, report = adapter.apply_marks(np.full(after.n_active, -1, dtype=np.int8))
        merged = (coarse.n_active == BASE_N and bool((np.asarray(coarse.level) == 0).all())
                  and bool((np.asarray(report.realized) == -1).all())
                  and bool((np.asarray(report.new_kind) == 2).all()))
        check("L9", merged, "a_round_of_all_coarsen_returns_the_base_mesh", coarse.n_active)

        # --- L10: level 0 after a level ---
        adapter.reset(default, FREQ, 0)
        j["b72_base"]("after_a_level", adapter._run)
        return int(j["b72_close"]())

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

"""Bridge B3.3, the control: the marks of the harness's scripts, walked by hand.

Run before the item's probe is designed. For each script named below it resets
a backend onto the base mesh, places each step's marks with the harness's own
``step_marks`` and hands them to ``apply_marks``, and prints what came back:
the element count, the count at each level, every element whose realized flag
is not its mark, and a hash of the leaf set. It calls no ``run_script`` on
Jexpresso, builds no factory and judges nothing. The first script is then
walked a second time, after every reset the process has made.

``--mock`` walks the mock quad backend instead, with no Julia, and also runs
one planted script through ``run_script`` on the mock: a script whose pins
belong to the other kind of boundary. The mock's ``walk`` and ``again`` lines
are the expectation, so the two files are compared by diff.

The scripts are the ones the control of B3.2 did not run:

    periodic   corner, merge, wrap_partial, wrap_corner, wrap_undone
    walled     wall_corner, wall_coarsen

Lines, tab-separated:

    walk   script, step, n_active, levels, departures, leaves
    again  the same, for the first script walked a second time
    plant  (mock only) the planted script's findings
    record everything that is not compared: epochs, seconds, element order

A departure is (u, v, mark, realized) with (u, v) the element's address on the
mesh before the adapt. ``levels`` counts the elements at levels 0 to 3.

A live process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``. The mock needs ``PYTHONPATH`` alone.

    PYTHONPATH=/path/to/drl-amr python b33_controls.py --mesh periodic --mock
    PYTHONPATH=/path/to/drl-amr python b33_controls.py --mesh periodic --cases /path/to/cases
"""

import argparse
import dataclasses
import hashlib
import os
import sys
import time

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file, git's blob hash of it and whether each
# axis is periodic.
TREE = "124c19d32eeffa453e4896b11ac6efc0c4b926b6"
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", (True, True)),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", (False, False)),
}
WALKS = {
    "periodic": ("corner", "merge", "wrap_partial", "wrap_corner", "wrap_undone"),
    "walled": ("wall_corner", "wall_coarsen"),
}
# The script whose pins are planted on each mesh: its marks are legal there,
# and its pins are the other boundary's.
PLANTS = {"periodic": "wall_corner", "walled": "wrap_corner"}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
BASE = (4, 4)


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def short_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--mock", action="store_true", help="walk the mock quad backend, with no Julia")
    parser.add_argument("--cases", help="the bank's cases directory (a live run)")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "backend", "mock" if args.mock else "jexpresso")

    jl = None
    case_dir = ""
    if not args.mock:
        if not args.cases:
            line("refused", "no_cases_directory")
            return 2
        case_dir = os.path.join(os.path.abspath(args.cases), CASE)
        if not os.path.isdir(case_dir):
            line("refused", "no_case_dir", case_dir)
            return 2
        # The deck reads this from the environment when the case is loaded.
        os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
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

    from tools.scripted_harness import SCRIPTS, cells, fractions, make_mock, run_script, step_marks

    line("record", "numpy", np.__version__)
    by_name = {script.name: script for script in SCRIPTS}

    def leaves_of(state):
        """A hash of the sorted (level, ix, iy) rows, or a word when a centroid is off its grid."""
        keys = cells(state, BASE)
        if keys is None:
            return "off_grid"
        rows = sorted(tuple(int(x) for x in row) for row in keys)
        return short_sha("\n".join(" ".join(str(x) for x in row) for row in rows))

    def levels_of(state):
        return np.bincount(state.level, minlength=4).tolist()

    def order_of(state):
        """A hash of the levels and the addresses in element order."""
        return short_sha(state.level.tobytes().hex() + np.round(fractions(state), 9).tobytes().hex())

    def walk(tag, backend, script):
        """One script's marks through apply_marks. Returns the rows printed and the element orders."""
        rows = []
        info = backend.describe()
        ic = {name: (low + high) / 2 for name, (low, high) in info.ic_params.items()}
        state = backend.reset(ic, 1, 0)
        epochs = [state.mesh_epoch]
        seconds = []
        orders = [order_of(state)]
        rows.append((script.name, 0, "n_active", state.n_active, "levels", levels_of(state),
                     "departures", [], "leaves", leaves_of(state)))
        for k, step in enumerate(script.steps, start=1):
            marks, missing = step_marks(state, step)
            if marks is None:
                rows.append((script.name, k, "no_address", missing))
                break
            begin = time.perf_counter()
            new, report = backend.apply_marks(marks)
            seconds.append(round(time.perf_counter() - begin, 4))
            if len(report.realized) != state.n_active:
                rows.append((script.name, k, "realized_length", len(report.realized), state.n_active))
                break
            at = fractions(state)
            departures = sorted(
                (round(float(at[p, 0]), 8), round(float(at[p, 1]), 8), int(marks[p]), int(report.realized[p]))
                for p in np.flatnonzero(report.realized != marks)
            )
            rows.append((script.name, k, "n_active", new.n_active, "levels", levels_of(new),
                         "departures", departures, "leaves", leaves_of(new)))
            state = new
            epochs.append(state.mesh_epoch)
            orders.append(order_of(state))
        # The solver's own output can end without a newline.
        print(flush=True)
        for row in rows:
            line(tag, *row)
        line("record", "epochs", tag, script.name, *epochs)
        line("record", "apply_marks_s", tag, script.name, *seconds)
        line("record", "order", tag, script.name, *orders)
        return rows, orders

    def drive():
        if args.mock:
            def backend_for(script):
                return make_mock(script.grid())
        else:
            from backends.jexpresso.backend import JexpressoBackend

            glue = session.glue_handles(jl)
            begin = time.perf_counter()
            adapter = JexpressoBackend(
                glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob
            )
            line("record", "constructor_s", round(time.perf_counter() - begin, 2))

            def backend_for(script):
                return adapter

        names = WALKS[args.mesh]
        kept = {}
        for name in names:
            script = by_name[name]
            if tuple(script.periodic) != periodic:
                raise RuntimeError(f"{name} is not a script of the {args.mesh} mesh")
            kept[name] = walk("walk", backend_for(script), script)

        # The first script again, after every reset this process has made.
        first = by_name[names[0]]
        rows, orders = walk("again", backend_for(first), first)
        line("record", "repeat_same_rows", rows == kept[first.name][0])
        line("record", "repeat_same_order", orders == kept[first.name][1])

        if args.mock:
            plant = dataclasses.replace(by_name[PLANTS[args.mesh]], periodic=periodic)
            result = run_script(make_mock(plant.grid()), plant)
            line("plant", plant.name, "on", args.mesh, "findings", list(result.findings))
            line("plant", plant.name, "on", args.mesh, "skipped", list(result.skipped))

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Bridge B3.3: the scripted harness's scripts on the Jexpresso backend, live.

Starts Julia through ``backends.jexpresso.session``, builds one
``JexpressoBackend`` on the bridge's own case and hands the harness's
``run_scripts`` a factory that returns that adapter for every script of this
process's mesh. One adapter per process, so the eight periodic scripts run in
one process and the two walled ones in another. Every call into the glue is
the backend's, made by the harness.

Each script runs on the mock quad backend first, in this process, and the
mock's leaf text is what the adapter's is compared with. After the scripts the
first one runs again, and then one planted script: a script of the other kind
of boundary, whose marks are legal here and whose pins are not this mesh's.

  K0   on the mock each script is clean with nothing skipped and its leaf
       file is the pinned one, and the planted script is found by three rules
       at step 2
  H4   run_scripts on the adapter returns no finding for any script
  D1   no script has a skipped check: dry_run is offered since bridge roadmap
       B4.2, and until then every script's one skip was the dry_run line
  F6   the factory is called once per script, with this mesh's grid, and
       mesh_epoch at each call is the resets and rounds made before it
  L4   each leaf text equals the mock's, its SHA-256 is the pinned one, the
       file written holds it, and harness.json lists the scripts with no
       finding and no skip
  N1   the first script, run again after all the others, is clean with the
       same leaf text
  T1   the planted script is found on the adapter by the rules that find it
       on the mock, and its leaf blocks are those of this mesh's own corner
       script
  G4   get_state then answers at the last epoch with a clean topology

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. ``--pins`` is
tests/tools/test_scripted_harness.py, read as text for its LEAF_SHA table.
``--out`` is a directory that does not exist yet, for the leaf files and
harness.json. The process must run in a directory of its own, outside the
clone, with ``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six
variables of JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and
``drl-amr`` on ``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b33_harness.py --mesh periodic \
        --cases /path/to/cases --pins /path/to/test_scripted_harness.py --out /path/to/new_dir
"""

import argparse
import ast
import dataclasses
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file, git's blob hash of it and whether each
# axis is periodic.
TREE = "21975615b8eb336ce32e3a6f055ebdf9e22c6b7f"
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", (True, True)),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", (False, False)),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# How many scripts each mesh has.
COUNTS = {"periodic": 8, "walled": 2}
# The planted script on each mesh, and this mesh's own script with the same marks.
PLANTS = {"periodic": "wall_corner", "walled": "wrap_corner"}
TWINS = {"periodic": "wrap_corner", "walled": "wall_corner"}
# mesh_epoch after the scripts, after the first script again, and after the
# planted one: one per reset and one per round, counted by hand.
EPOCHS = {"periodic": (28, 32, 35), "walled": (6, 9, 12)}
# The element count the planted script leaves.
LAST_COUNT = {"periodic": 31, "walled": 22}
PLANT_RULES = [(2, "counter.overshoot"), (2, "script.n_active"), (2, "script.departures")]
# Nothing is skipped: describe() lists dry_run since bridge roadmap B4.2.
SKIP = ()


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def body(leaves):
    """A leaf file's blocks, without its first line, which names the script."""
    return leaves.split("\n", 1)[1]


def rules(result):
    """(step, rule) of each finding: 'step 2: report.rows: ...' -> (2, 'report.rows')."""
    parts = [finding.split(": ") for finding in result.findings]
    return [(int(p[0].removeprefix("step ")), p[1]) for p in parts]


def pinned_sums(path):
    """The LEAF_SHA table of the harness's test file, read without importing it."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "LEAF_SHA" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"no LEAF_SHA table in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--pins", required=True, help="tests/tools/test_scripted_harness.py")
    parser.add_argument("--out", required=True, help="a directory that does not exist, for the leaf files")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    out_dir = Path(args.out).resolve()
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2
    if not os.path.isfile(args.pins):
        line("refused", "no_pins_file", args.pins)
        return 2
    if out_dir.exists():
        line("refused", "the_out_directory_exists", out_dir)
        return 2
    pins = pinned_sums(args.pins)

    # The deck reads this from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "out", out_dir)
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

    from backends.jexpresso.backend import JexpressoBackend
    from contract.checks import topology_violations
    from tools.scripted_harness import SCRIPTS, make_mock, run_script, run_scripts

    line("record", "numpy", np.__version__)

    by_name = {script.name: script for script in SCRIPTS}
    mine = [script for script in SCRIPTS if tuple(script.periodic) == periodic]
    grid_here = {"nx": 4, "ny": 4, "periodic": list(periodic), "max_level": 3}
    plant = dataclasses.replace(by_name[PLANTS[args.mesh]], periodic=periodic)
    check("F6", len(mine) == COUNTS[args.mesh] and all(s.grid() == grid_here for s in mine),
          "this_mesh's_scripts", [s.name for s in mine])

    # --- K0: the mock first, with no Julia call ---
    mock_leaves = {}
    for script in mine:
        on_mock = run_script(make_mock(script.grid()), script)
        check("K0", on_mock.findings == () and on_mock.skipped == (), script.name, "clean_on_the_mock",
              list(on_mock.findings), list(on_mock.skipped))
        check("K0", sha(on_mock.leaves) == pins[script.name], script.name, "the_mock's_leaf_file_is_the_pinned_one")
        mock_leaves[script.name] = on_mock.leaves
    mock_plant = run_script(make_mock(plant.grid()), plant)
    check("K0", rules(mock_plant) == PLANT_RULES, plant.name, "planted_here_is_found_on_the_mock_by_three_rules",
          rules(mock_plant))
    check("K0", body(mock_plant.leaves) == body(mock_leaves[TWINS[args.mesh]]), plant.name,
          "its_leaf_blocks_on_the_mock_are_this_mesh's_corner_script's")

    def drive():
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        built = []

        def factory(grid):
            """The one adapter of this process, for a script on its grid."""
            if grid != grid_here:
                raise ValueError(f"this process holds the {args.mesh} mesh, not {grid}")
            built.append(int(epoch_now()))
            return adapter

        # --- The scripts, through run_scripts ---
        begin = time.perf_counter()
        results = run_scripts(factory, out_dir, scripts=mine)
        print(flush=True)
        line("record", "run_scripts_s", round(time.perf_counter() - begin, 2))

        sums = [0]
        for script in mine:
            sums.append(sums[-1] + 1 + len(script.steps))
        after_scripts, after_again, after_plant = EPOCHS[args.mesh]
        check("F6", built == sums[:-1], "mesh_epoch_at_each_factory_call", built, sums[:-1])
        check("F6", int(epoch_now()) == sums[-1] == after_scripts, "mesh_epoch_after_the_scripts", int(epoch_now()))

        by_result = {}
        for script, item in zip(mine, results, strict=True):
            by_result[script.name] = item
            for finding in item.findings:
                line("finding", script.name, finding)
            line("leaf", script.name, sha(item.leaves), len(item.leaves.splitlines()))
            check("H4", item.name == script.name and item.findings == (), script.name, "no_finding",
                  len(item.findings))
            check("D1", item.skipped == SKIP, script.name, "nothing_skipped", list(item.skipped))
            check("L4", item.leaves == mock_leaves[script.name], script.name, "the_leaf_text_equals_the_mock's")
            check("L4", sha(item.leaves) == pins[script.name], script.name, "its_sha_256_is_the_pinned_one")
            written = out_dir / f"{script.name}.leaves.txt"
            check("L4", written.is_file() and written.read_text() == item.leaves, script.name,
                  "the_file_written_holds_it")

        summary = json.loads((out_dir / "harness.json").read_text())
        entries = summary["scripts"]
        check("L4", [e["name"] for e in entries] == [s.name for s in mine], "harness.json", "lists_the_scripts")
        check("L4", all(e["findings"] == [] and e["skipped"] == list(SKIP) for e in entries), "harness.json",
              "no_finding_and_no_skip")
        check("L4", (summary["rtol"], summary["replay_rule"]) == (1e-9, "unanimous"), "harness.json",
              "rtol_and_the_replay_rule", summary["rtol"], summary["replay_rule"])
        check("L4", len(list(out_dir.iterdir())) == len(mine) + 1, "the_out_directory", "a_file_per_script_and_one")

        # --- N1: the first script again, after every reset so far ---
        first = mine[0]
        again = run_script(adapter, first)
        print(flush=True)
        for finding in again.findings:
            line("finding", "again " + first.name, finding)
        check("N1", again.findings == () and again.skipped == SKIP, first.name, "again_clean",
              len(again.findings))
        check("N1", again.leaves == by_result[first.name].leaves, first.name, "again_the_same_leaf_text")
        check("N1", int(epoch_now()) == after_again, first.name, "mesh_epoch_after_it", int(epoch_now()))

        # --- T1: the planted script ---
        live = run_script(adapter, plant)
        print(flush=True)
        for finding in live.findings:
            line("finding", "plant " + plant.name, finding)
        check("T1", rules(live) == rules(mock_plant) == PLANT_RULES, plant.name, "found_by_the_mock's_rules",
              rules(live))
        check("T1", live.findings[:2] == mock_plant.findings[:2], plant.name,
              "the_count_findings_read_as_the_mock's", list(live.findings[:2]))
        check("T1", live.skipped == SKIP, plant.name, "nothing_skipped", list(live.skipped))
        check("T1", body(live.leaves) == body(by_result[TWINS[args.mesh]].leaves), plant.name,
              "its_leaf_blocks_are_this_mesh's_corner_script's")
        check("T1", int(epoch_now()) == after_plant, plant.name, "mesh_epoch_after_it", int(epoch_now()))

        # --- G4: the adapter still answers ---
        state = adapter.get_state()
        check("G4", (state.mesh_epoch, state.n_active) == (after_plant, LAST_COUNT[args.mesh]),
              "get_state_at_the_last_epoch", state.mesh_epoch, state.n_active)
        found = topology_violations(state)
        check("G4", found == [], "no_topology_finding", found)

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text, "the_sequence_ran")
    check("L2", threading.current_thread() is threading.main_thread(), "main_thread")
    check("L2", "juliapkg" not in sys.modules, "juliapkg_never_imported")

    line("result", "harness", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "harness")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

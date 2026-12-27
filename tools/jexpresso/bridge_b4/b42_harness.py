"""Bridge B4.2: the scripted harness on the Jexpresso backend with dry_run offered, live.

Starts Julia through ``backends.jexpresso.session``, includes ``b41_dry_run.jl``
in host mode for B4.1's snapshot of a run, builds one ``JexpressoBackend`` on
the bridge's own case and walks this mesh's harness scripts three times. The
backend's ``describe()`` lists ``dry_run``, so at every step the harness calls
``dry_run`` and ``get_state`` before ``apply_marks`` and judges the prediction
against the round by its three rules.

Each script runs on the mock quad backend first, in this process.

  Pass 1   ``run_scripts`` with a factory that returns the adapter itself,
           into ``--out``.
  Pass 2   every script again through a wrapper that forwards each verb,
           counts the calls, keeps what each ``dry_run`` and each
           ``apply_marks`` returned, and takes B4.1's snapshot before each
           ``dry_run`` and compares after it (``b41_unmoved``, which prints a
           ``check N3`` line of its own).
  Pass 3   three tampered backends on this mesh's corner script: a predicted
           count 3 too high, predicted flags all HOLD, and a ``dry_run`` that
           adapts.

  K1   on the mock each script is clean with nothing skipped and its leaf
       file is the pinned one, and the three tampered mocks are found by
       dry_run.count, by dry_run.realized, and by dry_run.changed with
       report.epochs, each at both steps
  O2   describe().optional_verbs is dry_run and get_snapshot, before any reset and at
       the end, and the backend is a SolverBackend
  H6   run_scripts on the adapter returns no finding for any script
  D5   no script has a skipped check, and harness.json lists none
  L5   each leaf text equals the mock's, its SHA-256 is the pinned one and
       the file written holds it
  F7   the factory is called once per script with this mesh's grid, and
       mesh_epoch at each call is the resets and rounds made before it: no
       dry_run raised one
  C6   through the wrapper a script of n steps makes 1 describe, 1 reset, n
       dry_run, n apply_marks and 2n get_state calls, is clean, and writes
       the leaf text of pass 1
  A8   at every step the kept prediction equals the kept realization, in the
       count and in every flag
  N4   the snapshot comparison was made around every dry_run of pass 2, and
       the Julia reporter counts no failed check
  T3   the three tampered backends are found on the adapter by the rules that
       find them on the mock
  G6   get_state then answers at the last epoch with a clean topology

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. ``--pins`` is
tests/tools/test_scripted_harness.py, read as text for its LEAF_SHA table.
``--out`` is a directory that does not exist yet. The process must run in a
directory of its own, outside the clone, with ``meshes`` linked in and with
OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b42_harness.py --mesh periodic \
        --julia-file /path/to/b41_dry_run.jl --cases /path/to/cases \
        --pins /path/to/test_scripted_harness.py --out /path/to/new_dir
"""

import argparse
import ast
import collections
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
TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", (True, True)),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", (False, False)),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# How many scripts each mesh has, and how many steps they have together.
COUNTS = {"periodic": 8, "walled": 2}
STEPS = {"periodic": 20, "walled": 4}
# The script the three tampered backends walk on each mesh, and the element
# count its last step leaves.
CORNERS = {"periodic": "corner", "walled": "wall_corner"}
LAST_COUNT = {"periodic": 31, "walled": 22}
# mesh_epoch after pass 1, after pass 2 and after pass 3: one per reset and
# one per round, counted by hand. Pass 3 is three walks of a two-step script
# and the two adapts the third tampered backend makes.
EPOCHS = {"periodic": (28, 56, 67), "walled": (6, 12, 23)}
# What each tampered backend is found by, as (step, rule).
TAMPER_RULES = {
    "count_off": [(1, "dry_run.count"), (2, "dry_run.count")],
    "flags_off": [(1, "dry_run.realized"), (2, "dry_run.realized")],
    "adapting": [(1, "dry_run.changed"), (1, "report.epochs"), (2, "dry_run.changed"), (2, "report.epochs")],
}
VERBS = frozenset({"dry_run", "get_snapshot"})


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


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


class Recording:
    """Forward every verb, count the calls, and keep what dry_run and apply_marks returned.

    Before each dry_run it takes B4.1's snapshot of the run the backend holds,
    and after it has the Julia reporter compare.
    """

    def __init__(self, inner, snap, unmoved, label, copy):
        self.inner = inner
        self.snap = snap
        self.unmoved = unmoved
        self.label = label
        self.copy = copy
        self.calls = collections.Counter()
        self.predictions = []
        self.realizations = []
        self.watched = 0

    def describe(self):
        self.calls["describe"] += 1
        return self.inner.describe()

    def reset(self, *args):
        self.calls["reset"] += 1
        return self.inner.reset(*args)

    def get_state(self):
        self.calls["get_state"] += 1
        return self.inner.get_state()

    def dry_run(self, marks):
        self.calls["dry_run"] += 1
        before = self.snap(self.inner._run)
        n_new, realized = self.inner.dry_run(marks)
        self.unmoved(f"{self.label} step{self.calls['dry_run']}", before, self.inner._run)
        self.watched += 1
        self.predictions.append((int(n_new), self.copy(realized)))
        return n_new, realized

    def apply_marks(self, marks):
        self.calls["apply_marks"] += 1
        state, report = self.inner.apply_marks(marks)
        self.realizations.append((int(state.n_active), self.copy(report.realized)))
        return state, report


class Tampered:
    """Forward every verb, and pass what dry_run returns through a function first."""

    def __init__(self, inner, change):
        self.inner = inner
        self.change = change

    def describe(self):
        return self.inner.describe()

    def reset(self, *args):
        return self.inner.reset(*args)

    def get_state(self):
        return self.inner.get_state()

    def apply_marks(self, marks):
        return self.inner.apply_marks(marks)

    def dry_run(self, marks):
        return self.change(*self.inner.dry_run(marks))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b41_dry_run.jl")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--pins", required=True, help="tests/tools/test_scripted_harness.py")
    parser.add_argument("--out", required=True, help="a directory that does not exist, for the leaf files")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    out_dir = Path(args.out).resolve()
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2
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
    from backends.mock_quad.backend import MockQuadBackend
    from contract.backend import SolverBackend
    from contract.checks import topology_violations
    from tools.scripted_harness import SCRIPTS, make_mock, run_script, run_scripts

    line("record", "numpy", np.__version__)

    by_name = {script.name: script for script in SCRIPTS}
    mine = [script for script in SCRIPTS if tuple(script.periodic) == periodic]
    grid_here = {"nx": 4, "ny": 4, "periodic": list(periodic), "max_level": 3}
    corner = by_name[CORNERS[args.mesh]]
    check("F7", len(mine) == COUNTS[args.mesh] and all(s.grid() == grid_here for s in mine)
          and sum(len(s.steps) for s in mine) == STEPS[args.mesh], "this_mesh's_scripts", [s.name for s in mine])

    def tampers(raw):
        """The three changes to what dry_run returns; `raw` is the backend the third one adapts."""

        def adapting(n_new, realized):
            raw.apply_marks(np.zeros(len(realized), dtype=np.int8))
            return n_new, realized

        return {
            "count_off": lambda n_new, realized: (n_new + 3, realized),
            "flags_off": lambda n_new, realized: (n_new, np.zeros_like(realized)),
            "adapting": adapting,
        }

    # --- K1: the mock first, with no Julia call ---
    mock_leaves = {}
    for script in mine:
        on_mock = run_script(make_mock(script.grid()), script)
        check("K1", on_mock.findings == () and on_mock.skipped == (), script.name,
              "clean_on_the_mock_with_nothing_skipped", list(on_mock.findings), list(on_mock.skipped))
        check("K1", sha(on_mock.leaves) == pins[script.name], script.name, "the_mock's_leaf_file_is_the_pinned_one")
        mock_leaves[script.name] = on_mock.leaves
    mock_found = {}
    for name, wanted in TAMPER_RULES.items():
        raw = MockQuadBackend(nx=4, ny=4, periodic=periodic, max_level=3, rotate_cells=False)
        found = run_script(Tampered(raw, tampers(raw)[name]), corner)
        mock_found[name] = rules(found)
        check("K1", rules(found) == wanted, corner.name, name, "found_on_the_mock_by_its_rule", rules(found))

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        snap = jl.seval("Main.b41_snap")
        unmoved = jl.seval("Main.b41_unmoved")
        close = jl.seval("Main.b41_close")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        # --- O2: what the backend offers, before any reset ---
        check("O2", isinstance(adapter, SolverBackend), "the_backend_is_a_solver_backend")
        check("O2", adapter.describe().optional_verbs == VERBS, "describe_lists_dry_run_and_get_snapshot",
              sorted(adapter.describe().optional_verbs))

        after_one, after_two, after_three = EPOCHS[args.mesh]

        # --- Pass 1: the scripts, through run_scripts, on the adapter itself ---
        built = []

        def factory(grid):
            """The one adapter of this process, for a script on its grid."""
            if grid != grid_here:
                raise ValueError(f"this process holds the {args.mesh} mesh, not {grid}")
            built.append(int(epoch_now()))
            return adapter

        begin = time.perf_counter()
        results = run_scripts(factory, out_dir, scripts=mine)
        print(flush=True)
        line("record", "run_scripts_s", round(time.perf_counter() - begin, 2))

        sums = [0]
        for script in mine:
            sums.append(sums[-1] + 1 + len(script.steps))
        check("F7", built == sums[:-1], "mesh_epoch_at_each_factory_call", built, sums[:-1])
        check("F7", int(epoch_now()) == sums[-1] == after_one, "mesh_epoch_after_the_scripts", int(epoch_now()))

        first_pass = {}
        for script, item in zip(mine, results, strict=True):
            first_pass[script.name] = item
            for finding in item.findings:
                line("finding", script.name, finding)
            line("leaf", script.name, sha(item.leaves), len(item.leaves.splitlines()))
            check("H6", item.name == script.name and item.findings == (), script.name, "no_finding",
                  len(item.findings))
            check("D5", item.skipped == (), script.name, "nothing_skipped", list(item.skipped))
            check("L5", item.leaves == mock_leaves[script.name], script.name, "the_leaf_text_equals_the_mock's")
            check("L5", sha(item.leaves) == pins[script.name], script.name, "its_sha_256_is_the_pinned_one")
            written = out_dir / f"{script.name}.leaves.txt"
            check("L5", written.is_file() and written.read_text() == item.leaves, script.name,
                  "the_file_written_holds_it")

        summary = json.loads((out_dir / "harness.json").read_text())
        entries = summary["scripts"]
        check("L5", [e["name"] for e in entries] == [s.name for s in mine], "harness.json", "lists_the_scripts")
        check("D5", all(e["findings"] == [] and e["skipped"] == [] for e in entries), "harness.json",
              "no_finding_and_nothing_skipped")
        check("L5", len(list(out_dir.iterdir())) == len(mine) + 1, "the_out_directory", "a_file_per_script_and_one")

        # --- Pass 2: the scripts again, through the recording wrapper ---
        watched = 0
        agreed = 0
        for script in mine:
            n = len(script.steps)
            wrapper = Recording(adapter, snap, unmoved, script.name, lambda a: np.array(a, copy=True))
            result = run_script(wrapper, script)
            print(flush=True)
            for finding in result.findings:
                line("finding", "pass2 " + script.name, finding)
            wanted = {"describe": 1, "reset": 1, "dry_run": n, "apply_marks": n, "get_state": 2 * n}
            check("C6", dict(wrapper.calls) == wanted, script.name, "the_calls_by_verb",
                  dict(sorted(wrapper.calls.items())))
            check("C6", result.findings == () and result.skipped == (), script.name,
                  "clean_with_nothing_skipped", len(result.findings), list(result.skipped))
            check("C6", result.leaves == first_pass[script.name].leaves, script.name, "the_leaf_text_of_pass_1")
            pairs = list(zip(wrapper.predictions, wrapper.realizations, strict=False))
            check("A8", len(wrapper.predictions) == len(wrapper.realizations) == n, script.name,
                  "a_prediction_and_a_realization_at_every_step", len(wrapper.predictions),
                  len(wrapper.realizations))
            same_count = sum(p[0] == r[0] for p, r in pairs)
            same_flags = sum(bool(np.array_equal(p[1], r[1])) for p, r in pairs)
            check("A8", same_count == n, script.name, "the_predicted_count_is_the_realized_count", same_count, n)
            check("A8", same_flags == n, script.name, "the_predicted_flags_are_the_realized_flags", same_flags, n)
            watched += wrapper.watched
            agreed += min(same_count, same_flags)
        check("A8", agreed == STEPS[args.mesh], "every_step_of_every_script", agreed, STEPS[args.mesh])
        check("N4", watched == STEPS[args.mesh], "a_snapshot_comparison_around_every_dry_run", watched,
              STEPS[args.mesh])
        julia_failed = int(close())
        check("N4", julia_failed == 0, "the_julia_reporter_counts_no_failed_check", julia_failed)
        check("F7", int(epoch_now()) == after_two, "mesh_epoch_after_pass_2", int(epoch_now()))

        # --- Pass 3: the three tampered backends, on the adapter ---
        for name, wanted in TAMPER_RULES.items():
            found = run_script(Tampered(adapter, tampers(adapter)[name]), corner)
            print(flush=True)
            for finding in found.findings:
                line("finding", "tampered " + name, finding)
            check("T3", rules(found) == wanted == mock_found[name], corner.name, name,
                  "found_on_the_adapter_by_the_mock's_rule", rules(found))
            check("T3", found.skipped == (), corner.name, name, "nothing_skipped", list(found.skipped))
        check("F7", int(epoch_now()) == after_three, "mesh_epoch_after_pass_3", int(epoch_now()))

        # --- O2 and G6: the backend at the end ---
        check("O2", adapter.describe().optional_verbs == VERBS, "end", "describe_still_lists_the_two")
        state = adapter.get_state()
        check("G6", (state.mesh_epoch, state.n_active) == (after_three, LAST_COUNT[args.mesh]),
              "get_state_at_the_last_epoch", state.mesh_epoch, state.n_active)
        found = topology_violations(state)
        check("G6", found == [], "no_topology_finding", found)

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

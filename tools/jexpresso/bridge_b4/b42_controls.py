"""Bridge B4.2, the control: the harness with dry_run listed, and what a prediction costs.

Run before the item's probes are designed and before ``backend.py`` lists the
verb. It builds one ``JexpressoBackend`` on the bridge's own case and does two
things. It judges nothing of its own: every line is a record, and the ``check
N3`` lines are B4.1's reporter's, printed by ``b41_unmoved``.

Part A, the harness. The adapter is wrapped in a stand-in whose ``describe()``
lists ``dry_run`` and which forwards every verb, so the harness's
``run_script`` makes its ``dry_run`` call and its second ``get_state`` call at
every step with no production code changed. The stand-in counts the calls,
keeps what each ``dry_run`` and each ``apply_marks`` returned, and takes
B4.1's snapshot of the run before each ``dry_run`` and compares after it.
Each script of this mesh runs on the mock first. Then three tampered backends
walk this mesh's corner script, on the mock and on the adapter: a predicted
count that is 3 off, predicted flags that are all HOLD, and a ``dry_run``
that adapts.

Part B, the cost. From a reset the mesh is refined everywhere three times:
16, 64, 256 and 1,024 elements. At each rung four rounds of marks are
predicted (all HOLD, one REFINE, all REFINE, all COARSEN), and each is timed
in three layers, ``K`` calls a block, in two visits with the other blocks
between them: ``backend.dry_run`` from Python, and the glue's ``dry_run`` and
``forest_dry_run`` in a Julia loop. ``mesh_state`` is timed alone. Three
rounds of all HOLD are then applied and timed. The ladder is climbed a second
time for a second visit to each mesh-changing round. Last, B4.1's episode D
is walked to 67 and 79 elements and timed the same way.

Lines, tab-separated:

    mock     script, findings, skipped, whether the leaf file is the pinned one
    walk     script, the same from the adapter behind the stand-in, whether
             the leaf text equals the mock's, the calls by verb, mesh_epoch
             at the start, and at how many steps the kept prediction equals
             the kept realization in the count and in the flags
    finding  script, one finding
    plant    backend, script, tamper, the (step, rule) of each finding
    rung     tag, n_active, the count at each level, topology findings
    predict  tag, marks, the predicted count, the expected count, how many
             flags of each kind
    time     tag, marks, layer, visit, least, middle and most in microseconds,
             the number of calls
    round    tag, label, visit, the counts before and after, seconds
    agree    tag, whether the round gave the predicted count and flags
    record   everything else

Take no timing from a ``round`` line at visit 1.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b42_controls.py --mesh periodic \
        --julia-file /path/to/b41_dry_run.jl --cases /path/to/cases \
        --pins /path/to/test_scripted_harness.py
"""

import argparse
import ast
import collections
import dataclasses
import hashlib
import os
import sys
import time
from pathlib import Path

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file, git's blob hash of it and whether each
# axis is periodic.
TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", (True, True)),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", (False, False)),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# The script the three tampered backends walk on each mesh.
CORNERS = {"periodic": "corner", "walled": "wall_corner"}
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
# Calls in one timed block.
K = 200

# Timing loops, evaluated once in Julia's Main. They call the glue's own
# functions on the run the adapter holds and keep nothing.
JULIA = r'''
module B42Time
using JexpressoGlue
const G = JexpressoGlue
function state_ns(run, k)
    out = Vector{Int64}(undef, k)
    for i in 1:k
        t0 = time_ns()
        G.mesh_state(run)
        out[i] = Int64(time_ns() - t0)
    end
    return out
end
function glue_ns(run, marks, k)
    mine = Vector{Int8}(marks)
    out = Vector{Int64}(undef, k)
    for i in 1:k
        t0 = time_ns()
        G.dry_run(run, mine)
        out[i] = Int64(time_ns() - t0)
    end
    return out
end
function forest_ns(run, marks, k)
    mine = Vector{Int8}(marks)
    state = G.mesh_state(run)
    asked = G.eligible_flags(G.solver_flags(mine, state.n_active), state.can_refine, state.can_coarsen)
    flags = copy(asked)
    model = run.partitioned_model
    out = Vector{Int64}(undef, k)
    for i in 1:k
        copyto!(flags, asked)
        t0 = time_ns()
        G.forest_dry_run(model, flags)
        out[i] = Int64(time_ns() - t0)
    end
    return out
end
end
'''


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


class Listed:
    """A backend whose describe() lists dry_run, forwarding every verb.

    It counts the calls and keeps what each dry_run and each apply_marks
    returned. With ``snap`` and ``unmoved`` (B4.1's reporter) it compares the
    run across every dry_run.
    """

    def __init__(self, inner, snap=None, unmoved=None, label=""):
        self.inner = inner
        self.snap = snap
        self.unmoved = unmoved
        self.label = label
        self.calls = collections.Counter()
        self.predictions = []
        self.realizations = []
        self.listed_already = None

    def describe(self):
        self.calls["describe"] += 1
        info = self.inner.describe()
        self.listed_already = "dry_run" in info.optional_verbs
        return dataclasses.replace(info, optional_verbs=frozenset(info.optional_verbs | {"dry_run"}))

    def reset(self, *args):
        self.calls["reset"] += 1
        return self.inner.reset(*args)

    def get_state(self):
        self.calls["get_state"] += 1
        return self.inner.get_state()

    def dry_run(self, marks):
        import numpy as np

        self.calls["dry_run"] += 1
        before = self.snap(self.inner._run) if self.snap else None
        n_new, realized = self.inner.dry_run(marks)
        if self.snap:
            self.unmoved(f"{self.label} step{self.calls['dry_run']}", before, self.inner._run)
        self.predictions.append((int(n_new), np.array(realized, copy=True)))
        return n_new, realized

    def apply_marks(self, marks):
        import numpy as np

        self.calls["apply_marks"] += 1
        state, report = self.inner.apply_marks(marks)
        self.realizations.append((int(state.n_active), np.array(report.realized, copy=True)))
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
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2
    if not os.path.isfile(args.pins):
        line("refused", "no_pins_file", args.pins)
        return 2
    pins = pinned_sums(args.pins)

    # The deck and the Julia file read these from the environment.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B41_MODE"] = "host"
    os.environ["B41_MESH"] = args.mesh
    os.environ["B41_CASES"] = os.path.abspath(args.cases)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "calls_per_block", K)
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
    from contract.checks import topology_violations
    from contract.solver_contract import COARSEN, HOLD, REFINE
    from tools.scripted_harness import SCRIPTS, fractions, make_mock, run_script, step_marks

    line("record", "numpy", np.__version__)
    by_name = {script.name: script for script in SCRIPTS}
    mine = [script for script in SCRIPTS if tuple(script.periodic) == periodic]
    corner = by_name[CORNERS[args.mesh]]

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

    def spread(values):
        """Least, middle and most of a block, in microseconds."""
        ordered = sorted(float(v) for v in values)
        return round(ordered[0], 2), round(ordered[len(ordered) // 2], 2), round(ordered[-1], 2)

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the control expects one")
        return int(found[0])

    # --- The mock first, with no Julia call ---
    mock_leaves = {}
    for script in mine:
        on_mock = run_script(make_mock(script.grid()), script)
        mock_leaves[script.name] = on_mock.leaves
        line("mock", script.name, "findings", list(on_mock.findings), "skipped", list(on_mock.skipped),
             "pinned", sha(on_mock.leaves) == pins[script.name])
    for name in ("count_off", "flags_off", "adapting"):
        grid = corner.grid()
        raw = MockQuadBackend(nx=grid["nx"], ny=grid["ny"], periodic=tuple(grid["periodic"]),
                              max_level=grid["max_level"], rotate_cells=False)
        found = run_script(Tampered(raw, tampers(raw)[name]), corner)
        line("plant", "mock", corner.name, name, rules(found))

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        snap = jl.seval("Main.b41_snap")
        unmoved = jl.seval("Main.b41_unmoved")
        close = jl.seval("Main.b41_close")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")
        jl.seval(JULIA)
        state_ns = jl.seval("B42Time.state_ns")
        glue_ns = jl.seval("B42Time.glue_ns")
        forest_ns = jl.seval("B42Time.forest_ns")

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        line("record", "the_adapter_lists", sorted(adapter.describe().optional_verbs))

        # --- Part A: the scripts, behind the stand-in that lists the verb ---
        for script in mine:
            at_start = int(epoch_now())
            listed = Listed(adapter, snap, unmoved, script.name)
            begin = time.perf_counter()
            result = run_script(listed, script)
            seconds = round(time.perf_counter() - begin, 2)
            print(flush=True)
            pairs = list(zip(listed.predictions, listed.realizations, strict=False))
            same_count = sum(p[0] == r[0] for p, r in pairs)
            same_flags = sum(np.array_equal(p[1], r[1]) for p, r in pairs)
            line("walk", script.name, "findings", len(result.findings), "skipped", list(result.skipped),
                 "pinned", sha(result.leaves) == pins[script.name],
                 "equals_mock", result.leaves == mock_leaves[script.name],
                 "calls", dict(sorted(listed.calls.items())), "steps", len(script.steps),
                 "epoch_at_start", at_start,
                 "predictions", len(listed.predictions), "realizations", len(listed.realizations),
                 "same_count", same_count, "same_flags", same_flags, "seconds", seconds)
            for finding in result.findings:
                line("finding", script.name, finding)
        line("record", "epoch_after_the_scripts", int(epoch_now()))

        for name in ("count_off", "flags_off", "adapting"):
            found = run_script(Tampered(Listed(adapter), tampers(adapter)[name]), corner)
            print(flush=True)
            line("plant", "adapter", corner.name, name, rules(found))
        line("record", "epoch_after_the_plants", int(epoch_now()))

        # --- Part B: the cost ---
        def predict(tag, state, rounds, expected):
            for name, marks in rounds.items():
                n_new, realized = adapter.dry_run(marks)
                got = np.asarray(realized)
                line("predict", tag, name, n_new, "expected", expected.get(name, "-"),
                     "refine", int((got == REFINE).sum()), "coarsen", int((got == COARSEN).sum()),
                     "hold", int((got == HOLD).sum()))

        def timed(tag, rounds):
            run = adapter._run
            for visit in (1, 2):
                line("time", tag, "-", "mesh_state", visit, *spread(np.asarray(state_ns(run, K)) / 1e3), K)
                for name, marks in rounds.items():
                    seconds = []
                    for _ in range(K):
                        begin = time.perf_counter()
                        adapter.dry_run(marks)
                        seconds.append(time.perf_counter() - begin)
                    line("time", tag, name, "adapter", visit, *spread(np.asarray(seconds) * 1e6), K)
                    line("time", tag, name, "glue", visit, *spread(np.asarray(glue_ns(run, marks, K)) / 1e3), K)
                    line("time", tag, name, "forest", visit, *spread(np.asarray(forest_ns(run, marks, K)) / 1e3), K)

        def one_round(tag, label, visit, marks):
            before = adapter.get_state()
            begin = time.perf_counter()
            new, report = adapter.apply_marks(marks)
            seconds = round(time.perf_counter() - begin, 4)
            print(flush=True)
            line("round", tag, label, visit, before.n_active, new.n_active, seconds)
            return new, report

        def rung(tag, rounds, expected):
            """Everything at one mesh: the predictions, the timed blocks, three rounds of all HOLD."""
            state = adapter.get_state()
            found = topology_violations(state)
            line("rung", tag, state.n_active, np.bincount(state.level, minlength=4).tolist(),
                 "topology_findings", len(found))
            predict(tag, state, rounds, expected)
            timed(tag, rounds)
            for visit in (1, 2, 3):
                one_round(tag, "hold", visit, np.zeros(state.n_active, dtype=np.int8))

        def predicted_round(tag, label, visit, marks):
            """A dry_run, then the round, and whether the round is the prediction."""
            n_new, realized = adapter.dry_run(marks)
            kept = np.array(realized, copy=True)
            new, report = one_round(tag, label, visit, marks)
            line("agree", tag, label, "count", n_new == new.n_active, "flags",
                 bool(np.array_equal(kept, report.realized)), n_new, new.n_active)
            return new

        state = adapter.reset(DEFAULT_IC, 1, 0)
        for level in range(4):
            n = state.n_active
            one = np.zeros(n, dtype=np.int8)
            one[holder(state, POINT)] = REFINE
            rounds = {
                "hold": np.zeros(n, dtype=np.int8),
                "one_refine": one,
                "all_refine": np.full(n, REFINE, dtype=np.int8),
                "all_coarsen": np.full(n, COARSEN, dtype=np.int8),
            }
            expected = {
                "hold": n,
                "one_refine": n + 3 if level < 3 else n,
                "all_refine": 4 * n if level < 3 else n,
                "all_coarsen": n // 4 if level > 0 else n,
            }
            rung(f"uniform{n}", rounds, expected)
            state = adapter.get_state()
            if level < 3:
                state = predicted_round(f"uniform{n}", "all_refine", 1, np.full(n, REFINE, dtype=np.int8))
        line("record", "epoch_after_the_ladder", int(epoch_now()))

        # The ladder again, for a second visit to each round that changes the mesh.
        state = adapter.reset(DEFAULT_IC, 1, 0)
        for _ in range(3):
            n = state.n_active
            state = predicted_round(f"uniform{n}", "all_refine", 2, np.full(n, REFINE, dtype=np.int8))

        # B4.1's episode D: 64, 67 and 79 elements.
        script = by_name["coarsen_to_refine"]
        for visit in (1, 2):
            state = adapter.reset(DEFAULT_IC, 1, 0)
            for number, step in enumerate(script.steps[:2], start=1):
                marks, missing = step_marks(state, step)
                if marks is None:
                    raise RuntimeError(f"coarsen_to_refine step {number}: {missing}")
                state = predicted_round("episode_d", f"step{number}", visit, marks)
            marks, missing = step_marks(state, script.steps[2])
            if marks is None:
                raise RuntimeError(f"coarsen_to_refine step 3: {missing}")
            if visit == 2:
                rung("d67", {"hold": np.zeros(state.n_active, dtype=np.int8), "coarsen_to_refine": marks},
                     {"hold": 67, "coarsen_to_refine": 79})
            state = predicted_round("episode_d", "step3", visit, marks)
        rung("d79", {"hold": np.zeros(state.n_active, dtype=np.int8)}, {"hold": 79})
        line("record", "epoch_at_the_end", int(epoch_now()))
        line("record", "julia_failed_checks", int(close()))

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

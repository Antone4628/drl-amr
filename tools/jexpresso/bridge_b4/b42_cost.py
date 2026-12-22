"""Bridge B4.2: what a dry_run costs on the Jexpresso backend, beside the round it predicts.

Starts Julia through ``backends.jexpresso.session``, builds one
``JexpressoBackend`` on the bridge's own case and times predictions on a
ladder of meshes. No snapshot of the run is taken in this process.

From a reset the mesh is refined everywhere three times: 16, 64, 256 and
1,024 elements. At each rung four rounds of marks are predicted (all HOLD,
one REFINE, all REFINE, all COARSEN) and each is timed in three layers, ``K``
calls a block, in two visits with the other blocks between them:

    adapter   ``backend.dry_run(marks)``, timed from Python
    glue      the glue's ``dry_run(run, marks)``, timed in a Julia loop
    forest    the glue's ``forest_dry_run(model, flags)``, timed in a Julia
              loop with the flags copied in before each call

``mesh_state`` is timed alone. Three rounds of all HOLD are then applied; the
first is not used. The ladder is climbed a second time, so that each round
that changes the mesh has a second visit. Last, B4.1's episode D is walked
twice to 64, 67 and 79 elements, and the meshes of 67 and 79 elements are
timed the same way. A block's first call is made before any is timed.

The model a round is compared with is B0.6's (bridge roadmap B0.6): a forced
collection of 0.2 s, and a rebuild of 6.5 ms and 0.19 ms an element.

  X1   the ladder reaches 64, 256 and 1,024 elements and episode D 64, 67 and
       79, with no topology finding; every prediction is the expected count,
       and all HOLD where the glue clears every mark; every round applied
       gives its prediction in the count and in every flag; mesh_epoch ends
       where the resets and rounds put it
  V3   the middle of each block of the adapter's dry_run is at most 500
       microseconds up to 79 elements and 5,000 above, and at most 2 % of the
       mean of the second and third all-HOLD rounds at the same mesh; the two
       visits' middles are within a factor of 2 in every layer; in every
       block the adapter's middle is above the glue's and the glue's above
       the forest call's
  M1   the mean of the second and third all-HOLD rounds at each mesh, and
       each second-visit round that changes the mesh, is within 15 % of the
       model at the element count after the round

Lines beside the checks, tab-separated:

    rung     tag, n_active, the count at each level
    predict  tag, marks, the predicted count, how many flags of each kind
    time     tag, marks, layer, visit, least, middle and most in microseconds
    round    tag, label, visit, the counts before and after, seconds
    cost     tag, marks, the adapter's middle over both visits, the warm
             round, the share, and the forest call's and one state read's
             part of the adapter's middle

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b42_cost.py --mesh periodic --cases /path/to/cases
"""

import argparse
import os
import sys
import threading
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
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
# Calls in one timed block.
K = 200
# V3: the adapter's middle, in microseconds, up to SMALL elements and above;
# its share of a warm round; and how far apart two visits' middles may be.
SMALL = 79
BOUND_SMALL_US = 500.0
BOUND_LARGE_US = 5000.0
SHARE = 0.02
VISITS_FACTOR = 2.0
# M1: how far a warm round may be from the model.
MODEL_RTOL = 0.15
# mesh_epoch at the end, counted by hand: the ladder (a reset, three rounds
# of all HOLD at each of four rungs, three refines), the second climb (a
# reset, three refines), and episode D twice (a reset and three rounds each)
# with three rounds of all HOLD at 67 and at 79 elements.
LAST_EPOCH = 16 + 4 + 4 + 4 + 3 + 3

# Timing loops, evaluated once in Julia's Main. They call the glue's own
# functions on the run the adapter holds and keep nothing.
JULIA = r'''
module B42Time
using JexpressoGlue
const G = JexpressoGlue
function state_ns(run, k)
    out = Vector{Int64}(undef, k)
    G.mesh_state(run)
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
    G.dry_run(run, mine)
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
    G.forest_dry_run(model, flags)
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


def model_seconds(n_active):
    """B0.6's round at an element count: the forced collection and the rebuild."""
    return 0.2 + 0.0065 + 0.00019 * n_active


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2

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
    from contract.checks import topology_violations
    from contract.solver_contract import COARSEN, HOLD, REFINE
    from tools.scripted_harness import SCRIPTS, fractions, step_marks

    line("record", "numpy", np.__version__)
    by_name = {script.name: script for script in SCRIPTS}

    def middle(values):
        ordered = sorted(float(v) for v in values)
        return ordered[len(ordered) // 2]

    def spread(values):
        """Least, middle and most of a block, rounded."""
        ordered = sorted(float(v) for v in values)
        return round(ordered[0], 2), round(ordered[len(ordered) // 2], 2), round(ordered[-1], 2)

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the probe expects one")
        return int(found[0])

    def drive():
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

        def predict(tag, n, rounds, expected):
            """X1 on each prediction at one mesh."""
            for name, marks in rounds.items():
                n_new, realized = adapter.dry_run(marks)
                got = np.asarray(realized)
                line("predict", tag, name, n_new, "refine", int((got == REFINE).sum()), "coarsen",
                     int((got == COARSEN).sum()), "hold", int((got == HOLD).sum()))
                check("X1", n_new == expected[name] and got.shape == (n,), tag, name, "the_predicted_count", n_new,
                      expected[name])
                if expected[name] == n:
                    check("X1", bool((got == HOLD).all()), tag, name, "every_flag_is_hold_where_nothing_is_realized")

        def timed(tag, rounds):
            """The timed blocks at one mesh: {(marks, layer): [middle at visit 1, middle at visit 2]}."""
            run = adapter._run
            middles = {}
            for visit in (1, 2):
                block = np.asarray(state_ns(run, K)) / 1e3
                line("time", tag, "-", "mesh_state", visit, *spread(block))
                middles.setdefault(("-", "mesh_state"), []).append(middle(block))
                for name, marks in rounds.items():
                    adapter.dry_run(marks)
                    seconds = []
                    for _ in range(K):
                        begin = time.perf_counter()
                        adapter.dry_run(marks)
                        seconds.append(time.perf_counter() - begin)
                    blocks = {
                        "adapter": np.asarray(seconds) * 1e6,
                        "glue": np.asarray(glue_ns(run, marks, K)) / 1e3,
                        "forest": np.asarray(forest_ns(run, marks, K)) / 1e3,
                    }
                    for layer, block in blocks.items():
                        line("time", tag, name, layer, visit, *spread(block))
                        middles.setdefault((name, layer), []).append(middle(block))
            return middles

        def one_round(tag, label, visit, marks):
            before = adapter.get_state()
            begin = time.perf_counter()
            new, report = adapter.apply_marks(marks)
            seconds = time.perf_counter() - begin
            print(flush=True)
            line("round", tag, label, visit, before.n_active, new.n_active, round(seconds, 4))
            return new, report, seconds

        def against_model(tag, label, seconds, n_after):
            wanted = model_seconds(n_after)
            check("M1", abs(seconds - wanted) <= MODEL_RTOL * wanted, tag, label, "a_warm_round_against_the_model",
                  round(seconds, 4), round(wanted, 4), round((seconds - wanted) / wanted, 3))

        def rung(tag, count, rounds, expected):
            """Everything at one mesh: X1, the timed blocks, three rounds of all HOLD, V3 and M1."""
            state = adapter.get_state()
            n = state.n_active
            line("rung", tag, n, np.bincount(state.level, minlength=4).tolist())
            check("X1", n == count, tag, "the_element_count", n, count)
            found = topology_violations(state)
            check("X1", found == [], tag, "no_topology_finding", found[:3])
            predict(tag, n, rounds, expected)
            middles = timed(tag, rounds)
            held = []
            for visit in (1, 2, 3):
                new, report, seconds = one_round(tag, "hold", visit, np.zeros(n, dtype=np.int8))
                check("X1", new.n_active == n and bool((report.realized == HOLD).all()), tag, "hold", visit,
                      "a_round_of_all_hold_keeps_the_mesh")
                held.append(seconds)
            warm = (held[1] + held[2]) / 2
            against_model(tag, "hold", warm, n)

            bound = BOUND_SMALL_US if n <= SMALL else BOUND_LARGE_US
            for (name, layer), (first, second) in middles.items():
                check("V3", max(first, second) <= VISITS_FACTOR * min(first, second), tag, name, layer,
                      "the_two_visits'_middles_are_within_a_factor_of_2", round(first, 2), round(second, 2))
            for name in rounds:
                both = middles[(name, "adapter")]
                check("V3", max(both) <= bound, tag, name, "the_adapter's_middle_in_microseconds", round(max(both), 2),
                      bound)
                share = max(both) * 1e-6 / warm
                check("V3", share <= SHARE, tag, name, "its_share_of_a_warm_round", round(share, 6), SHARE)
                for visit in (0, 1):
                    a, g, f = (middles[(name, layer)][visit] for layer in ("adapter", "glue", "forest"))
                    check("V3", a > g > f, tag, name, visit + 1, "adapter_above_glue_above_forest", round(a, 2),
                          round(g, 2), round(f, 2))
                mean = sum(both) / 2
                line("cost", tag, name, "adapter_us", round(mean, 2), "warm_round_s", round(warm, 4),
                     "share", round(mean * 1e-6 / warm, 6),
                     "forest_part", round(sum(middles[(name, "forest")]) / 2 / mean, 3),
                     "one_state_read_part", round(sum(middles[("-", "mesh_state")]) / 2 / mean, 3))

        def predicted_round(tag, label, visit, marks, count):
            """A dry_run, then the round: X1 on the agreement, and M1 at a second visit."""
            n_new, realized = adapter.dry_run(marks)
            kept = np.array(realized, copy=True)
            new, report, seconds = one_round(tag, label, visit, marks)
            check("X1", n_new == new.n_active == count, tag, label, visit, "the_round_gives_the_predicted_count",
                  n_new, new.n_active, count)
            check("X1", bool(np.array_equal(kept, report.realized)), tag, label, visit,
                  "the_report's_realized_equals_the_predicted")
            if visit == 2:
                against_model(tag, label, seconds, new.n_active)
            return new

        # --- The ladder: 16, 64, 256 and 1,024 elements ---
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
            rung(f"uniform{n}", 16 * 4**level, rounds, expected)
            state = adapter.get_state()
            if level < 3:
                state = predicted_round(f"uniform{n}", "all_refine", 1, np.full(n, REFINE, dtype=np.int8), 4 * n)

        # --- The ladder again: a second visit to each round that changes the mesh ---
        state = adapter.reset(DEFAULT_IC, 1, 0)
        for _ in range(3):
            n = state.n_active
            state = predicted_round(f"uniform{n}", "all_refine", 2, np.full(n, REFINE, dtype=np.int8), 4 * n)

        # --- B4.1's episode D, twice: 64, 67 and 79 elements ---
        script = by_name["coarsen_to_refine"]
        counts = (64, 67, 79)
        for visit in (1, 2):
            state = adapter.reset(DEFAULT_IC, 1, 0)
            for number in (1, 2):
                marks, missing = step_marks(state, script.steps[number - 1])
                if marks is None:
                    raise RuntimeError(f"coarsen_to_refine step {number}: {missing}")
                state = predicted_round("episode_d", f"step{number}", visit, marks, counts[number - 1])
            marks, missing = step_marks(state, script.steps[2])
            if marks is None:
                raise RuntimeError(f"coarsen_to_refine step 3: {missing}")
            if visit == 2:
                rung("d67", 67, {"hold": np.zeros(state.n_active, dtype=np.int8), "coarsen_to_refine": marks},
                     {"hold": 67, "coarsen_to_refine": 79})
            state = predicted_round("episode_d", "step3", visit, marks, counts[2])
        rung("d79", 79, {"hold": np.zeros(state.n_active, dtype=np.int8)}, {"hold": 79})

        check("X1", int(epoch_now()) == LAST_EPOCH, "mesh_epoch_at_the_end_and_no_dry_run_raised_one",
              int(epoch_now()), LAST_EPOCH)
        state = adapter.get_state()
        check("X1", (state.mesh_epoch, state.n_active) == (LAST_EPOCH, 79), "get_state_answers_at_the_last_epoch",
              state.mesh_epoch, state.n_active)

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

    line("result", "cost", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "cost")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

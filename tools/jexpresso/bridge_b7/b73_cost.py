"""Bridge B7.3: what a reset costs on the Jexpresso backend, at each level.

Starts Julia through ``backends.jexpresso.session``, builds one
``JexpressoBackend`` on the bridge's own case and times resets at levels 0
to 3. Nothing else is read in this process: the bits of a reset are
``b73_reentry.jl``'s and ``b73_adapter.py``'s to judge.

A reset at level L is one build of the base mesh and L adapts that refine
every element. Each of them ends in the solver's forced collection. The
process first resets at every level twice, since a process's first visit to
a mesh is slow. It then times blocks of ``K`` resets, in two visits with the
other levels' blocks between them, in two layers:

    glue      the glue's ``reset_run(case; amr_freq, ic, initial_level)``,
              timed in a Julia loop
    adapter   ``backend.reset(ic, amr_freq, level)``, timed from Python. It
              adds the checks of the arguments and one read of the state

A block's first call is made before any is timed. A block is judged by its
middle.

The model a reset is set beside is B0.6's (bridge roadmap B0.6): a forced
collection of 0.2 s for the build and for each adapt, and for each adapt a
rebuild of 6.5 ms and 0.19 ms an element. It leaves out the start of the
run, so a reset is expected somewhat above it. The ``cost`` lines record the
ratio and no check judges it.

  X1   after every block the mesh is the base mesh refined uniformly to the
       block's level, and mesh_epoch ends at the count of resets
  R9   the middle of every block is at most 2.40 s, the whole second run of
       the reset probe of 2026-11-11 (the solver contract v2, section 2,
       item 17), and at most 0.5 s at level 0
  R10  the two visits' middles of each level and layer are within a factor
       of 1.5

Checks declared: 48.

Lines beside the checks, tab-separated:

    time    level, layer, visit, least, middle and most in seconds
    cost    level, layer, the mean of the two visits' middles in seconds,
            the model in seconds, their ratio
    added   level, layer, the seconds each level adds over level 0

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``. Run it on AC power with nothing else at work on the machine.

    PYTHONPATH=/path/to/drl-amr python b73_cost.py --mesh periodic --cases /path/to/cases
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
# The base mesh's element count, the levels timed and the deck's base steps
# per remesh interval.
BASE_N = 16
LEVELS = (0, 1, 2, 3)
FREQ = 20
LAYERS = ("glue", "adapter")
# Timed resets in one block, and resets at each level before any block.
K = 12
WARM = 2
# R9: the middle of a block in seconds, at level 0 and at any level.
BOUND_BASE_S = 0.5
BOUND_ANY_S = 2.40
# R10: how far apart two visits' middles may be.
VISITS_FACTOR = 1.5
# mesh_epoch at the end, one per reset: the warm resets, then two visits of
# a block in each layer at each level, each block with one untimed call.
LAST_EPOCH = WARM * len(LEVELS) + 2 * len(LEVELS) * len(LAYERS) * (K + 1)

# The timing loop, evaluated once in Julia's Main. It calls the glue's own
# reset on the case the adapter loaded and keeps only the last run's mesh.
JULIA = r'''
module B73Time
using JexpressoGlue
const G = JexpressoGlue
function reset_ns(case, numbers, freq, level, k)
    ic = Vector{Float64}(numbers)
    out = Vector{Int64}(undef, k)
    run = G.reset_run(case; amr_freq=Int(freq), ic=ic, initial_level=Int(level))
    for i in 1:k
        t0 = time_ns()
        run = G.reset_run(case; amr_freq=Int(freq), ic=ic, initial_level=Int(level))
        out[i] = Int64(time_ns() - t0)
    end
    state = G.mesh_state(run)
    return (ns=out, n_active=Int(state.n_active), uniform=all(==(Int(level)), state.level))
end
end
'''


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def model_seconds(level):
    """B0.6's price of a reset at a level: the build's collection, then a collection and a rebuild per adapt."""
    return 0.2 + sum(0.2 + 0.0065 + 0.00019 * BASE_N * 4**step for step in range(1, level + 1))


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
    line("record", "resets_per_block", K)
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

    line("record", "numpy", np.__version__)

    def spread(seconds):
        """Least, middle and most of a block, in seconds."""
        ordered = sorted(float(s) for s in seconds)
        return ordered[0], ordered[len(ordered) // 2], ordered[-1]

    def drive():
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")
        jl.seval(JULIA)
        reset_ns = jl.seval("B73Time.reset_ns")

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        numbers = np.array([DEFAULT_IC[name] for name in adapter.describe().ic_params], dtype=np.float64)

        # --- Every level twice before any block: a first visit to a mesh is slow ---
        for visit in range(1, WARM + 1):
            for level in LEVELS:
                begin = time.perf_counter()
                adapter.reset(DEFAULT_IC, FREQ, level)
                print(flush=True)
                line("record", "warm", level, visit, round(time.perf_counter() - begin, 4))

        def block(level, layer):
            """K timed resets at a level in one layer: the seconds, and what the mesh is afterward."""
            if layer == "glue":
                # The glue's reset replaces the run the adapter holds. The
                # adapter's own block follows and resets again.
                found = reset_ns(adapter._case, numbers, FREQ, level, K)
                print(flush=True)
                return np.asarray(found.ns) / 1e9, int(found.n_active), bool(found.uniform)
            adapter.reset(DEFAULT_IC, FREQ, level)
            seconds = []
            for _ in range(K):
                begin = time.perf_counter()
                state = adapter.reset(DEFAULT_IC, FREQ, level)
                seconds.append(time.perf_counter() - begin)
            print(flush=True)
            return seconds, int(state.n_active), bool((np.asarray(state.level) == level).all())

        middles = {}
        for visit in (1, 2):
            for level in LEVELS:
                for layer in LAYERS:
                    seconds, n_active, uniform = block(level, layer)
                    least, middle, most = spread(seconds)
                    line("time", level, layer, visit, round(least, 4), round(middle, 4), round(most, 4))
                    middles.setdefault((level, layer), []).append(middle)
                    check("X1", n_active == BASE_N * 4**level and uniform, level, layer, visit,
                          "the_mesh_is_uniform_at_the_level", n_active)
                    check("R9", middle <= BOUND_ANY_S, level, layer, visit, "the_middle_is_under_the_probe's_whole_run",
                          round(middle, 4), BOUND_ANY_S)
                    if level == 0:
                        check("R9", middle <= BOUND_BASE_S, level, layer, visit, "the_middle_at_level_0",
                              round(middle, 4), BOUND_BASE_S)

        for (level, layer), (first, second) in middles.items():
            check("R10", max(first, second) <= VISITS_FACTOR * min(first, second), level, layer,
                  "the_two_visits'_middles_agree", round(first, 4), round(second, 4))
            mean, model = (first + second) / 2, model_seconds(level)
            line("cost", level, layer, round(mean, 4), round(model, 4), round(mean / model, 3))
        for layer in LAYERS:
            base = sum(middles[(0, layer)]) / 2
            for level in LEVELS[1:]:
                line("added", level, layer, round((sum(middles[(level, layer)]) / 2 - base) / level, 4))

        state = adapter.get_state()
        check("X1", int(epoch_now()) == LAST_EPOCH and state.mesh_epoch == LAST_EPOCH, "mesh_epoch_counts_the_resets",
              int(epoch_now()), LAST_EPOCH)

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

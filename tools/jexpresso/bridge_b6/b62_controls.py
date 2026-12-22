"""Bridge B6.2, the control: an interval's indicators sampled inside the solve, by the control's own lines.

Run before any production change. It builds one ``JexpressoBackend`` on the
bridge's own case and brings the run to a state by the public ``apply_marks``
and, once, by the adapter's existing ``_advance``. At each state its own Julia
lines pose the interval's problem on a copy of the solution and solve it in
the glue's one form, with a callback of the control's own that samples the
two registered indicators. A control solve leaves the run where it was.

The sampling rule (the solver contract v2, section 6.2): the interval's start
state, the state after every ``cadence``-th substep, and always the state
after the last substep. Here the start and the forced last sample are taken
outside the solve and the callback takes the every-``cadence``-th ones, which
is the split the item leans to.

The solves, at a state of n substeps:

    plain     no callback: the final state B6.1 pinned
    every     no callback, every step saved: the n + 1 states a callback
              could be handed, by a route with no callback in it
    callback  the sampling callback at cadences 1, 2, 7, n and n + 1, the
              state marked not modified after each sample
    variant   cadence 1 again with the other ways of marking the state:
              ``function`` (u_modified!), ``field`` (the integrator's own
              field) and ``left`` (marked modified, the default)
    joined    once, on the base mesh: the sampling callback in one set with
              the run's own output callback, on an interval that ends on a
              stop time

``acc`` is read two ways: folded from the callback's samples with the start
and the last (route ``callback``), and folded from the saved states of the
``every`` solve by the rule's index set (route ``saved``). The indicators are
read by the glue's ``solution_values`` and ``reduce_errors``, B5's instruments.

Lines, tab-separated:

    fact    sequence, state, the element count, the levels, the finest level,
            the time, the substeps expected, the epoch
    solve   sequence, state, kind, cadence, mark, then name and value pairs
    sample  sequence, state, start or end, indicator, the count, the least and
            the largest value, where the largest is, the digest
    acc     sequence, state, route, cadence, indicator, the same five
    bounds  sequence, state, cadence, then name and value pairs
    time    sequence, state, what is sampled, cadence, then pairs
    cost    sequence, state, what is sampled, cadence, visit, seconds a
            sample, the share of a substep
    kept    sequence, state: whether the control's solves left the run
    joined  the joined solve's pairs
    round   sequence, label, the counts before and after, the epoch
    expect  the eleven expectations, written before the first run
    record  everything else

Take no timing from a visit of 1. The cost is judged only under
``--judge-cost``, with nothing else running.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b62_controls.py --mesh periodic --cases /path/to/cases
"""

import argparse
import os
import sys
import time
from pathlib import Path

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file, git's blob hash of it, whether each axis
# is periodic and B6.1's control lines, which hold the pins.
TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
B61 = Path.home() / "projects/jx/evidence/2026-12-16_b61_advance"
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e",
                 B61 / "20_ctl_periodic_lines.txt"),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af",
               B61 / "21_ctl_walled_lines.txt"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
INDICATORS = ("modal", "face_jump")
# Base steps per interval: the deck's own, and one that puts an interval's end on no stop time.
FREQ = 20
ODD_FREQ = 3
# The states, by B6.1's names for them, so that its pins are read by the same keys.
STATES = (("base", "L0"), ("level1", "L1"), ("level1", "t1_L2"), ("level2", "L2"), ("level3", "L3"),
          ("odd", "L0"), ("odd1", "L1"))
# Declared before the first run: seconds a sample of both indicators, by the finest level of the mesh.
COST_BOUND = {0: 60.0e-6, 3: 120.0e-6}
JUDGED_CADENCES = (1, 5)

# The control's own Julia lines, evaluated once in Julia's Main. They name the
# solver through the glue's binding of it. A solve here works on the
# parameters the run holds and on a copy of its solution.
JULIA = r'''
module B62Control
using JexpressoGlue
using SHA
const G = JexpressoGlue
const J = JexpressoGlue.Jexpresso
const NAMES = ["modal", "face_jump"]
const MARK = Ref("function")

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
inputs(run) = run.built.case.inputs
finest(run) = Int(maximum(run.prob.p.mesh.ad_lvl; init=0))
step(run) = Float32(inputs(run)[:Δt] / (2.0^finest(run)))
span(run) = [run.time, run.time + inputs(run)[:amr_freq] * inputs(run)[:Δt]]
held_span(run) = string(repr(Float64(run.prob.tspan[1])), " ", repr(Float64(run.prob.tspan[2])))
counters(run) = string(run.adapts, " ", run.segments, " ", G.mesh_epoch())
stat(sol, name) = try string(getproperty(sol.stats, name)) catch; "absent" end
deck(run) = string(typeof(inputs(run)[:ode_solver]), " adaptive=", inputs(run)[:ode_adaptive_solver],
    " dt_base=", repr(inputs(run)[:Δt]), " stops=", length(inputs(run)[:diagnostics_at_times]))

"How the control marks the state not modified: by the solver's function when the name resolves, by the field if not."
function choose_mark()
    MARK[] = try
        J.u_modified!
        "function"
    catch
        "field"
    end
    return MARK[]
end

"A later-style problem over the run's next interval, on the run's parameters and a copy of its solution."
posed(run) = Base.invokelatest(J.ODEProblem, J.rhs!, copy(run.u), span(run), run.prob.p)

"The glue's one form of solve (internals.jl, solver_solve), with every step saved or not."
function solve_one(prob, inp, dt, callback, everystep)
    finite(dt_, u_, p_, t_) = !all(isfinite, u_)
    return Base.invokelatest(J.solve, prob, inp[:ode_solver]; dt=Float32(dt), callback=callback,
        tstops=inp[:diagnostics_at_times], save_everystep=everystep, adaptive=inp[:ode_adaptive_solver],
        unstable_check=finite, saveat=[])
end

"The named indicators on a state, through the glue's B5 instruments: one (nelem, 1) matrix per name."
sample(run, u, names) = G.reduce_errors(names, "scalar",
    G.solution_values(u, run.prob.p.mesh, Int(run.prob.p.neqs)), run; scalar_variable=1)

"The elementwise maximum of what was kept and a new reading, as fresh arrays."
fold(acc, new) = isempty(acc) ? [copy(m) for m in new] : [max.(a, b) for (a, b) in zip(acc, new)]

same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
all_same(xs, ys) = length(xs) == length(ys) && all(same_bits(x, y) for (x, y) in zip(xs, ys))
all_le(xs, ys) = all(all(x .<= y) for (x, y) in zip(xs, ys))
figures(m) = (length(m), repr(Float64(minimum(m))), repr(Float64(maximum(m))), argmax(vec(m)), digest(m))

"What a sampling callback saw: its calls, and under `record` the time, the solver's count and the state at each."
mutable struct Tape
    record::Bool
    calls::Int
    times::Vector{Float64}
    counts::Vector{Int}
    digests::Vector{String}
    taken::Vector{Int}
    acc::Vector{Matrix{Float64}}
end
Tape(record::Bool) = Tape(record, 0, Float64[], Int[], String[], Int[], Matrix{Float64}[])

"""
The sampling callback: true on every `cadence`-th call of its condition, by a
count of its own. Its affect folds the indicators of the integrator's state
into the tape and marks the state as `mark` says. It saves nothing.
"""
function sampler(run, tape, cadence, names, mark)
    function condition(u, t, integrator)
        tape.calls += 1
        if tape.record
            push!(tape.times, Float64(t))
            push!(tape.counts, try Int(integrator.stats.naccept) catch; -1 end)
            push!(tape.digests, digest(u))
        end
        return tape.calls % cadence == 0
    end
    function affect!(integrator)
        tape.acc = fold(tape.acc, sample(run, integrator.u, names))
        push!(tape.taken, tape.calls)
        mark == "function" && J.u_modified!(integrator, false)
        mark == "field" && (integrator.u_modified = false)
        return nothing
    end
    return J.DiscreteCallback(condition, affect!; save_positions=(false, false))
end

cadences(n) = sort(unique([1, 2, 7, n, n + 1]))

"Every solve of one state. Returns tab-separated rows of text, one per line."
function at_state(run)
    rows = String[]
    row(parts...) = push!(rows, join(string.(parts), "\t"))
    inp, dt = inputs(run), step(run)
    exact(sol, prob) = Float64(sol.t[end]) === Float64(prob.tspan[2])

    prob = posed(run)
    sol = solve_one(prob, inp, dt, J.CallbackSet(), false)
    plain_nf = stat(sol, :nf)
    row("solve", "plain", 0, "-", "digest", digest(sol.u[end]), "nf", plain_nf, "naccept", stat(sol, :naccept),
        "saved", length(sol.t), "t_exact", exact(sol, prob), "retcode", sol.retcode)

    prob = posed(run)
    every = solve_one(prob, inp, dt, J.CallbackSet(), true)
    states = [copy(u) for u in every.u]
    n = length(states) - 1
    marks = [digest(u) for u in states]
    row("solve", "every", 0, "-", "digest", marks[end], "nf", stat(every, :nf), "naccept", stat(every, :naccept),
        "saved", length(every.t), "t_exact", exact(every, prob), "retcode", every.retcode)
    readings = [sample(run, u, NAMES) for u in states]
    start, final = sample(run, run.u, NAMES), readings[end]
    for (name, m) in zip(NAMES, start)
        row("sample", "start", name, figures(m)...)
    end
    for (name, m) in zip(NAMES, final)
        row("sample", "end", name, figures(m)...)
    end
    ends = fold(fold(Matrix{Float64}[], start), final)

    first_acc = nothing
    for c in cadences(n)
        index = sort(unique(vcat(0, collect(c:c:n), n)))
        saved = Matrix{Float64}[]
        for i in index
            saved = fold(saved, readings[i + 1])
        end
        for (name, m) in zip(NAMES, saved)
            row("acc", "saved", c, name, figures(m)...)
        end

        tape = Tape(true)
        prob = posed(run)
        sol = solve_one(prob, inp, dt, J.CallbackSet(sampler(run, tape, c, NAMES, MARK[])), false)
        got = fold(Matrix{Float64}[], sample(run, run.u, NAMES))
        isempty(tape.acc) || (got = fold(got, tape.acc))
        extra = n % c != 0
        extra && (got = fold(got, sample(run, sol.u[end], NAMES)))
        for (name, m) in zip(NAMES, got)
            row("acc", "callback", c, name, figures(m)...)
        end
        pattern = tape.counts == collect(1:tape.calls) ? "k" :
                  tape.counts == collect(0:tape.calls - 1) ? "k-1" : "other"
        row("solve", "callback", c, MARK[], "digest", digest(sol.u[end]), "nf", stat(sol, :nf),
            "naccept", stat(sol, :naccept), "saved", length(sol.t), "t_exact", exact(sol, prob),
            "retcode", sol.retcode, "calls", tape.calls, "taken", length(tape.taken),
            "taken_as_ruled", tape.taken == collect(c:c:n), "samples", 1 + length(tape.taken) + (extra ? 1 : 0),
            "ascending", all(diff(tape.times) .> 0),
            "last_exact", !isempty(tape.times) && tape.times[end] === Float64(prob.tspan[2]),
            "count_at_call", pattern, "states_as_saved", tape.digests == marks[2:end])
        c == 1 && (first_acc = got)
        row("bounds", c, "equals_saved", all_same(got, saved), "le_cadence_one", all_le(got, first_acc),
            "ge_ends", all_le(ends, got), "equals_ends", all_same(got, ends))
    end

    for mark in ("function", "field", "left")
        mark == MARK[] && continue
        try
            tape = Tape(false)
            prob = posed(run)
            sol = solve_one(prob, inp, dt, J.CallbackSet(sampler(run, tape, 1, NAMES, mark)), false)
            row("solve", "variant", 1, mark, "digest", digest(sol.u[end]), "nf", stat(sol, :nf),
                "naccept", stat(sol, :naccept), "saved", length(sol.t), "t_exact", exact(sol, prob),
                "retcode", sol.retcode, "calls", tape.calls, "taken", length(tape.taken))
        catch err
            row("solve", "variant", 1, mark, "error", first(split(sprint(showerror, err), "\n")))
        end
    end
    return join(rows, "\n")
end

"Three visits of five solves each, with nothing recorded in the callback. One row of text a solve."
function timing(run)
    rows = String[]
    inp, dt = inputs(run), step(run)
    n = Int(inp[:amr_freq]) * 2^finest(run)
    configs = (("none", 0, String[]), ("both", 1, NAMES), ("both", 5, NAMES), ("both", n, NAMES),
               ("modal", 1, ["modal"]))
    for visit in 1:3, (label, c, names) in configs
        tape = Tape(false)
        prob = posed(run)
        callback = c == 0 ? J.CallbackSet() : J.CallbackSet(sampler(run, tape, c, names, MARK[]))
        began = time_ns()
        solve_one(prob, inp, dt, callback, false)
        seconds = (time_ns() - began) / 1.0e9
        push!(rows, join(string.(("time", label, c, "visit", visit, "seconds", repr(seconds),
                                  "in_solve", length(tape.taken), "substeps", n)), "\t"))
    end
    return join(rows, "\n")
end

"The sampling callback in one set with the run's own output callback. Pairs of text, or the error's first line."
function joined(run, cadence)
    try
        tape = Tape(true)
        before = run.frame[]
        prob = posed(run)
        set = J.CallbackSet(run.callback, sampler(run, tape, cadence, NAMES, MARK[]))
        sol = solve_one(prob, inputs(run), step(run), set, false)
        return join(string.(("digest", digest(sol.u[end]), "nf", stat(sol, :nf), "saved", length(sol.t),
            "calls", tape.calls, "taken", length(tape.taken), "states_ascending", all(diff(tape.times) .> 0),
            "frame_before", before, "frame_after", run.frame[], "error", "-")), "\t")
    catch err
        return join(("error", first(split(sprint(showerror, err), "\n"))), "\t")
    end
end

keep(run) = (u=copy(run.u), time=run.time, span=held_span(run), counters=counters(run))
kept(run, k) = string(same_bits(run.u, k.u), " ", run.time === k.time, " ", held_span(run) == k.span, " ",
    counters(run) == k.counters)
end
'''
HELPERS = ("choose_mark", "at_state", "timing", "joined", "keep", "kept", "finest", "deck")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def pairs(fields):
    return dict(zip(fields[0::2], fields[1::2], strict=False))


def read_pins(path):
    """B6.1's pins: each state's final digest, and the indicators' digests on that final state."""
    states, reads = {}, {}
    for text in Path(path).read_text().splitlines():
        f = text.split("\t")
        if f[0] == "solve" and len(f) >= 7 and f[3] == "held" and f[4] == "one" and "digest" in f:
            states[(f[1], f[2])] = f[f.index("digest") + 1]
        elif f[0] == "read" and len(f) == 10 and f[3] == "control":
            reads[(f[1], f[2], f[4])] = f[9]
    return states, reads


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--pins", help="B6.1's control lines on the same mesh; its evidence file by default")
    parser.add_argument("--judge-cost", action="store_true", help="judge the cost; run with nothing else running")
    args = parser.parse_args()

    mesh_file, blob, default_pins = MESHES[args.mesh]
    pins_path = Path(args.pins) if args.pins else default_pins
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2
    if not pins_path.is_file():
        line("refused", "no_pins", pins_path)
        return 2
    pin_states, pin_reads = read_pins(pins_path)
    absent = [key for key in STATES if key not in pin_states]
    absent += [(*key, name) for key in STATES for name in INDICATORS if (*key, name) not in pin_reads]
    if absent:
        line("refused", "pins_absent", absent)
        return 2

    # The deck reads this from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "pins", pins_path)
    line("record", "judge_cost", args.judge_cost)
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
    from contract.solver_contract import REFINE
    from tools.scripted_harness import fractions

    line("record", "numpy", np.__version__)

    facts = {}  # (sequence, state) -> (substeps expected, finest level)
    solves = {}  # (sequence, state, kind, cadence, mark) -> the solve's pairs
    samples = {}  # (sequence, state, which, indicator) -> digest
    accs = {}  # (sequence, state, route, cadence, indicator) -> digest
    bounds = {}  # (sequence, state, cadence) -> pairs
    times = {}  # (sequence, state, label, cadence, visit) -> (seconds, samples in the solve, substeps)
    kept_all = []
    joined = {}

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the control expects one")
        return int(found[0])

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B62Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        line("record", "deck", str(j["deck"](adapter._run)))
        line("record", "mark", str(j["choose_mark"]()))

        def guarded(sequence, label, work):
            """Run the control's solves with the run checked before and after."""
            before = j["keep"](adapter._run)
            work()
            verdict = str(j["kept"](adapter._run, before))
            kept_all.append(verdict == "true true true true")
            line("kept", sequence, label, verdict)

        def at_state(sequence, label, state, freq):
            level = int(j["finest"](adapter._run))
            facts[(sequence, label)] = (freq * 2**level, level)
            line("fact", sequence, label, "n", state.n_active, "levels", np.bincount(state.level, minlength=4).tolist(),
                 "finest", level, "time", repr(state.time), "substeps", freq * 2**level, "epoch", state.mesh_epoch)

            def work():
                for text in str(j["at_state"](adapter._run)).split("\n"):
                    f = text.split("\t")
                    line(f[0], sequence, label, *f[1:])
                    if f[0] == "solve":
                        solves[(sequence, label, f[1], int(f[2]), f[3])] = pairs(f[4:])
                    elif f[0] == "sample":
                        samples[(sequence, label, f[1], f[2])] = f[7]
                    elif f[0] == "acc":
                        accs[(sequence, label, f[1], int(f[2]), f[3])] = f[8]
                    elif f[0] == "bounds":
                        bounds[(sequence, label, int(f[1]))] = pairs(f[2:])

            guarded(sequence, label, work)

        def timing(sequence, label):
            def work():
                for text in str(j["timing"](adapter._run)).split("\n"):
                    f = text.split("\t")
                    got = pairs(f[3:])
                    line("time", sequence, label, *f[1:])
                    times[(sequence, label, f[1], int(f[2]), int(got["visit"]))] = (
                        float(got["seconds"]), int(got["in_solve"]), int(got["substeps"]))

            guarded(sequence, label + "_timing", work)

        def refine(sequence, state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            new, _report = adapter.apply_marks(marks)
            line("round", sequence, "refine_at_point", "n", state.n_active, new.n_active,
                 "epoch", state.mesh_epoch, new.mesh_epoch)
            return new

        def fresh(sequence, rounds, freq):
            state = adapter.reset(DEFAULT_IC, freq, 0)
            for _ in range(rounds):
                state = refine(sequence, state)
            return state

        at_state("base", "L0", fresh("base", 0, FREQ), FREQ)
        timing("base", "L0")

        # Level 1, then the existing advance and a refine after it: a state that is not at time 0.
        state = fresh("level1", 1, FREQ)
        at_state("level1", "L1", state, FREQ)
        when, steps = adapter._advance()
        line("record", "advance", "level1", repr(when), steps)
        state = refine("level1", adapter.get_state())
        at_state("level1", "t1_L2", state, FREQ)

        at_state("level2", "L2", fresh("level2", 2, FREQ), FREQ)
        at_state("level3", "L3", fresh("level3", 3, FREQ), FREQ)
        timing("level3", "L3")

        # Intervals whose end is on no stop time: 3 and 6 substeps.
        at_state("odd", "L0", fresh("odd", 0, ODD_FREQ), ODD_FREQ)
        at_state("odd1", "L1", fresh("odd1", 1, ODD_FREQ), ODD_FREQ)

        # Last, since it writes a frame: the sampling callback beside the output callback.
        fresh("joined", 0, FREQ)

        def work():
            f = str(j["joined"](adapter._run, 7)).split("\t")
            joined.update(pairs(f))
            line("joined", "base", "L0", *f)

        guarded("joined", "L0", work)

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    sampled = {key: got for key, got in solves.items() if key[2] == "callback"}
    marked = {key: got for key, got in solves.items()
              if "error" not in got
              and (key[2] in ("plain", "every", "callback") or (key[2] == "variant" and key[4] != "left"))}
    failed = sorted((key, got["error"]) for key, got in solves.items() if "error" in got)
    left = {key: got for key, got in solves.items() if key[2] == "variant" and key[4] == "left"}
    seen = sorted({key[:2] for key in solves})

    wrong = [key for key, got in sampled.items()
             if not (int(got["calls"]) == facts[key[:2]][0] and got["ascending"] == "true"
                     and got["last_exact"] == "true")]
    expect("Y1_the_callback_is_called_once_a_substep_in_time_order", bool(sampled) and not wrong,
           "solves", len(sampled), "count_at_call", sorted({got["count_at_call"] for got in sampled.values()}),
           "wrong", wrong)

    def ruled(n, c):
        return 1 + n // c + (1 if n % c else 0)

    wrong = [(key, got["samples"]) for key, got in sampled.items()
             if not (int(got["samples"]) == ruled(facts[key[:2]][0], key[3]) and got["taken_as_ruled"] == "true")]
    expect("Y2_the_sample_count_follows_the_rule", bool(sampled) and not wrong, "wrong", wrong)

    wrong = [(key, got.get("digest", got.get("error"))) for key, got in marked.items()
             if got.get("digest") != pin_states[key[:2]] or got.get("t_exact") != "true"
             or got.get("retcode") != "Success"]
    expect("Y3_the_final_state_is_b61s_whatever_is_sampled", set(seen) == set(STATES) and not wrong,
           "states", len(seen), "solves", len(marked), "wrong", wrong, "variants_that_threw", failed)

    plain = {key[:2]: got["nf"] for key, got in solves.items() if key[2] == "plain"}
    wrong = [(key, got.get("nf")) for key, got in marked.items() if got.get("nf") != plain.get(key[:2])]
    moved = sorted({(got.get("digest") == pin_states[key[:2]], int(got["nf"]) - int(plain[key[:2]]))
                    for key, got in left.items() if "nf" in got})
    expect("Y4_the_right_hand_side_count_is_unmoved_when_marked_not_modified", bool(plain) and not wrong,
           "wrong", wrong, "left_modified_(same_digest,_extra_nf)", moved)

    every = {key[:2]: got for key, got in solves.items() if key[2] == "every"}
    wrong = [key for key, got in sampled.items() if got["states_as_saved"] != "true"]
    short = [key for key, got in every.items() if int(got["saved"]) != facts[key][0] + 1]
    expect("Y5_the_state_at_call_k_is_the_kth_saved_state", bool(sampled) and not wrong and not short,
           "wrong", wrong, "short", short)

    wrong = [key for key, mark in accs.items()
             if key[2] == "callback" and accs.get((key[0], key[1], "saved", key[3], key[4])) != mark]
    wrong += [key for key, got in bounds.items() if got["equals_saved"] != "true"]
    count = sum(1 for key in accs if key[2] == "callback")
    expect("Y6_acc_by_the_callback_is_acc_from_the_saved_states", count > 0 and not wrong,
           "readings", count, "wrong", wrong)

    wide = {key: got for key, got in bounds.items() if key[2] >= facts[key[:2]][0]}
    wrong = [key for key, got in wide.items() if got["equals_ends"] != "true"]
    ends = [(key, mark) for key, mark in samples.items()
            if key[2] == "end" and pin_reads[(key[0], key[1], key[3])] != mark]
    expect("Y7_two_samples_give_the_maximum_of_the_two_end_readings", bool(wide) and not wrong and not ends,
           "cadences", len(wide), "wrong", wrong, "end_readings_not_b61s", ends)

    wrong = [key for key, got in bounds.items() if got["le_cadence_one"] != "true" or got["ge_ends"] != "true"]
    expect("Y8_acc_is_between_the_ends_and_cadence_one", bool(bounds) and not wrong, "wrong", wrong)

    expect("Y9_a_control_solve_leaves_the_run", bool(kept_all) and all(kept_all),
           "guards", len(kept_all), "not_kept", kept_all.count(False))

    ok = (joined.get("error") == "-" and joined.get("digest") == pin_states[("base", "L0")]
          and joined.get("calls") == str(FREQ) and joined.get("taken") == str(FREQ // 7))
    expect("Y10_joined_with_the_output_callback", ok, *(part for item in joined.items() for part in item))

    worst = {}
    for (sequence, label, what, cadence, visit), (seconds, in_solve, substeps) in sorted(times.items()):
        base = times.get((sequence, label, "none", 0, visit))
        if what == "none" or base is None or in_solve == 0:
            continue
        each = (seconds - base[0]) / in_solve
        line("cost", sequence, label, what, cadence, "visit", visit, "seconds_a_sample", repr(each),
             "of_a_substep", round(each / (base[0] / substeps), 3))
        if what == "both" and cadence in JUDGED_CADENCES and visit > 1:
            key = (sequence, label, cadence)
            worst[key] = min(worst.get(key, float("inf")), each)
    over = [(key, value) for key, value in worst.items() if not value <= COST_BOUND[facts[key[:2]][1]]]
    if args.judge_cost:
        expect("C1_a_sample_costs_no_more_than_its_bound", len(worst) == 4 and not over,
               "the_lesser_of_visits_2_and_3", sorted(worst.items()), "over", over)
    else:
        expect("C1_a_sample_costs_no_more_than_its_bound", len(worst) == 4, "recorded, not judged",
               sorted(worst.items()))

    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

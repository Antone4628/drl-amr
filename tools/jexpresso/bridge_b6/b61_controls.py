"""Bridge B6.1, the control: one remesh interval, solved by the control's own lines.

Run before any production change. It builds one ``JexpressoBackend`` on the
bridge's own case and, from resets onto the base mesh, brings the run to a
state by the public ``apply_marks``. At each state its own Julia lines pose
the interval's problem and call the solver's ``solve`` on it, in each of the
forms the glue has or could have, and read what comes back. A control solve
works on a copy of the solution and leaves the run where it was. The run is
moved in time only by the glue's existing ``advance!``, whose result is then
set beside the control's.

The problems, at a state:

    held        the problem the run holds, as an ``advance!`` would take it
    posed       a later-style problem the control poses itself over
                [t, t + amr_freq * dt_base], on the run's own parameters
    posed_full  the same span, posed the first-segment way

The forms of ``solve``:

    first   the glue's first-segment call: the run-long ``saveat`` range, the
            sorted stop times, the check for a state that is not finite
    next    the glue's later-segment call: no ``saveat``, no check
    one     ``next`` with the check of ``first``: the one form B6.1 leans to
    count   ``one`` with every step saved, so the steps can be counted

The two indicators after an interval are read by the glue's ``solution_values``
and ``reduce_errors`` on the control's own final state. Both were held to hand
values at B5.3 and are instruments here.

Lines, tab-separated:

    fact    sequence, state, the element count, the levels, the finest level,
            the time, the span the run's problem holds, the step, the epoch,
            the run's adapts and segments
    solve   sequence, state, problem, form, then name and value pairs: the
            saved points, the solver's own accepted-step count and its
            right-hand-side count, the end time, whether it is the span's end
            by bits, the step handed over, the shortest and longest step and
            the last (form count only), the return code, the final state's
            digest, its largest value, its mass, the seconds, the visit
    read    sequence, state, source, indicator, the element count, the least
            and the largest value, where the largest is, the digest
    kept    sequence, state: whether the control's solves left the run's
            solution, time, span and counters as they were
    loop    what the glue's existing ``advance!`` did: the time, the digest,
            the segments; or the text it refused with
    round   sequence, label, the counts before and after, the epoch
    expect  the ten expectations, written before the first run, each ``met``
            or ``missed`` with what was read
    record  everything else

Take no timing from a solve whose visit is 1.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b61_controls.py --mesh periodic --cases /path/to/cases
"""

import argparse
import hashlib
import os
import sys
import time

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
# B3.1's fixed point, as fractions of the domain. It lies on no element's side
# at any level through 5.
POINT = (0.26, 0.26)
INDICATORS = ("modal", "face_jump")
# Base steps per interval: the deck's own, and one that puts an interval's end
# on no stop time.
FREQ = 20
ODD_FREQ = 3
# Declared before the first run. A face jump on a live solution is above this
# fraction of the solution's largest value; at time 0 it read 2.3e-17 at most.
JUMP_FLOOR = 1.0e-10
# Mass across one interval on the periodic mesh, relative.
MASS_BOUND = 1.0e-12

# The control's own Julia lines, evaluated once in Julia's Main. They name the
# solver through the glue's binding of it and call no function of the glue's
# loop but `advance!`, which is the thing under comparison. A solve here works
# on the parameters the run holds and on a copy of its solution.
JULIA = r'''
module B61Control
using JexpressoGlue
using SHA
const G = JexpressoGlue
const J = JexpressoGlue.Jexpresso
const LAST = Ref{Any}(nothing)

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
inputs(run) = run.built.case.inputs
finest(run) = Int(maximum(run.prob.p.mesh.ad_lvl; init=0))
step(run) = Float32(inputs(run)[:Δt] / (2.0^finest(run)))
span(run) = [run.time, run.time + inputs(run)[:amr_freq] * inputs(run)[:Δt]]
held_span(run) = string(repr(Float64(run.prob.tspan[1])), " ", repr(Float64(run.prob.tspan[2])), " ",
    typeof(run.prob.tspan))
counters(run) = string(run.adapts, " ", run.segments, " ", G.mesh_epoch())
mass(run, u) = length(run.prob.p.M) == length(u) ? repr(sum(Float64.(vec(run.prob.p.M)) .* u)) :
    string("M is ", size(run.prob.p.M))

function problem(run, how)
    if how == "held"
        run.prob.tspan[1] == run.time ||
            error("the held problem starts at $(run.prob.tspan[1]) and the run is at $(run.time)")
        return run.prob
    end
    u = copy(run.u)
    how == "posed" && return Base.invokelatest(J.ODEProblem, J.rhs!, u, span(run), run.prob.p)
    how == "posed_full" &&
        return Base.invokelatest(J.ODEProblem{true, J.FullSpecialize}, J.rhs!, u, span(run), run.prob.p)
    error("no problem called $how")
end

function solve_form(prob, inp, dt, form)
    finite(dt_, u_, p_, t_) = !all(isfinite, u_)
    alg, adaptive = inp[:ode_solver], inp[:ode_adaptive_solver]
    if form == "first"
        stops = sort(unique(vcat(
            collect(Float64, inp[:diagnostics_at_times]), collect(Float64, inp[:statistics_time]))))
        return Base.invokelatest(J.solve, prob, alg; dt=dt, tstops=stops, save_everystep=false, adaptive=adaptive,
            unstable_check=finite, saveat=range(inp[:tinit], inp[:tend], length=inp[:ndiagnostics_outputs]))
    elseif form == "next"
        return Base.invokelatest(J.solve, prob, alg; dt=Float32(dt), tstops=inp[:diagnostics_at_times],
            save_everystep=false, adaptive=adaptive, saveat=[])
    elseif form == "one"
        return Base.invokelatest(J.solve, prob, alg; dt=Float32(dt), tstops=inp[:diagnostics_at_times],
            save_everystep=false, adaptive=adaptive, unstable_check=finite, saveat=[])
    elseif form == "count"
        return Base.invokelatest(J.solve, prob, alg; dt=Float32(dt), tstops=inp[:diagnostics_at_times],
            save_everystep=true, adaptive=adaptive, unstable_check=finite, saveat=[])
    end
    error("no form called $form")
end

stat(sol, name) = try string(getproperty(sol.stats, name)) catch; "absent" end

"One control solve at the run's state. Returns `name=value` rows of text and keeps the final state in LAST."
function control_solve(run, how, form)
    prob = problem(run, how)
    dt = step(run)
    began = time()
    sol = solve_form(prob, inputs(run), dt, form)
    seconds = time() - began
    u = sol.u[end]
    LAST[] = copy(u)
    steps = diff(Float64.(sol.t))
    counted = form == "count"
    rows = (
        "saved" => length(sol.t),
        "naccept" => stat(sol, :naccept),
        "nf" => stat(sol, :nf),
        "t_end" => repr(Float64(sol.t[end])),
        "t_exact" => Float64(sol.t[end]) === Float64(prob.tspan[2]),
        "dt" => repr(Float64(dt)),
        "step_min" => counted ? repr(minimum(steps)) : "-",
        "step_max" => counted ? repr(maximum(steps)) : "-",
        "step_last" => counted ? repr(steps[end]) : "-",
        "retcode" => string(sol.retcode),
        "digest" => digest(u),
        "u_max" => repr(Float64(maximum(abs, u))),
        "mass" => mass(run, u),
        "seconds" => round(seconds; digits=4),
    )
    return join((string(k, "=", v) for (k, v) in rows), "\n")
end

"The two indicators on a state the control holds, through the glue's B5 instruments. One row of text each."
function read_indicators(run, u)
    values = G.solution_values(u, run.prob.p.mesh, Int(run.prob.p.neqs))
    out = G.reduce_errors(["modal", "face_jump"], "scalar", values, run; scalar_variable=1)
    row(name, a) = join(
        (name, length(a), repr(Float64(minimum(a))), repr(Float64(maximum(a))), argmax(vec(a)), digest(a)), "\t")
    return join((row(name, a) for (name, a) in zip(("modal", "face_jump"), out)), "\n")
end
read_last(run) = read_indicators(run, LAST[])
read_run(run) = read_indicators(run, run.u)
start_mass(run) = mass(run, run.u)

keep(run) = (u=copy(run.u), time=run.time, span=held_span(run), counters=counters(run))
same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
kept(run, k) = string(same_bits(run.u, k.u), " ", run.time === k.time, " ", held_span(run) == k.span, " ",
    counters(run) == k.counters)

"The glue's existing advance!, and what the run holds after it."
function loop_advance(run)
    G.advance!(run)
    return string(repr(run.time), "\t", digest(run.u), "\t", run.segments, "\t", repr(Float64(run.steps[end])))
end
loop_refusal(run) = try G.advance!(run); "not refused" catch err; first(split(sprint(showerror, err), "\n")) end
deck(run) = string(typeof(inputs(run)[:ode_solver]), " adaptive=", inputs(run)[:ode_adaptive_solver], " dt_base=",
    repr(inputs(run)[:Δt]), " stops=", length(inputs(run)[:diagnostics_at_times]), " tend=", repr(inputs(run)[:tend]))
end
'''
HELPERS = ("control_solve", "read_last", "read_run", "start_mass", "keep", "kept", "loop_advance", "loop_refusal",
           "held_span", "counters", "finest", "step", "deck")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2

    # The deck reads this from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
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

    solves = {}  # (sequence, state, problem, form) -> the solve's fields
    reads = {}  # (sequence, state, source, indicator) -> (least, largest, digest)
    facts = {}  # (sequence, state) -> (finest level, amr_freq)
    kept_all = []
    loops = {}  # (sequence, label) -> the loop line's fields
    starts = {}  # (sequence, state) -> the mass before the interval, as text
    visits = {}

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]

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
        j = {name: jl.seval("B61Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        line("record", "deck", str(j["deck"](adapter._run)))

        def fact(sequence, label, state, freq):
            finest = int(j["finest"](adapter._run))
            facts[(sequence, label)] = (finest, freq)
            line("fact", sequence, label, "n", state.n_active, "levels", np.bincount(state.level, minlength=4).tolist(),
                 "finest", finest, "time", repr(state.time), "span", str(j["held_span"](adapter._run)),
                 "dt", repr(float(j["step"](adapter._run))), "dt_stable", repr(state.dt_stable),
                 "interval_T", repr(state.interval_T), "epoch", state.mesh_epoch,
                 "adapts_segments_epoch", str(j["counters"](adapter._run)))

        def solve(sequence, label, how, form):
            text = str(j["control_solve"](adapter._run, how, form))
            got = dict(row.split("=", 1) for row in text.split("\n"))
            key = (label, how, form)
            visits[key] = visits.get(key, 0) + 1
            got["visit"] = visits[key]
            solves.setdefault((sequence, label, how, form), got)
            if solves[(sequence, label, how, form)] is not got:
                solves[(sequence, label, how, form, "again")] = got
            line("solve", sequence, label, how, form, *(part for item in got.items() for part in item))
            return got

        def read(sequence, label, source):
            text = str(j["read_last" if source == "control" else "read_run"](adapter._run))
            for row in text.split("\n"):
                name, count, least, largest, where, mark = row.split("\t")
                reads[(sequence, label, source, name)] = (float(least), float(largest), mark)
                line("read", sequence, label, source, name, count, least, largest, where, mark)

        def at_state(sequence, label, state, freq, forms):
            """The control's solves at one state, with the run checked before and after."""
            fact(sequence, label, state, freq)
            starts[(sequence, label)] = str(j["start_mass"](adapter._run))
            line("record", "start_mass", sequence, label, starts[(sequence, label)])
            before = j["keep"](adapter._run)
            for how, form in forms:
                solve(sequence, label, how, form)
            # The last solve of a state is always (held, one): the indicators are read on its final state.
            read(sequence, label, "control")
            verdict = str(j["kept"](adapter._run, before))
            kept_all.append(verdict == "true true true true")
            line("kept", sequence, label, verdict)

        def round_of(sequence, label, state, marks):
            new, _report = adapter.apply_marks(marks)
            line("round", sequence, label, "n", state.n_active, new.n_active, "epoch", state.mesh_epoch, new.mesh_epoch)
            return new

        def hold(sequence, state):
            return round_of(sequence, "hold", state, np.zeros(state.n_active, dtype=np.int8))

        def refine(sequence, state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            return round_of(sequence, "refine_at_point", state, marks)

        def loop(sequence, label):
            """The glue's existing advance!, then the state and the indicators through the adapter."""
            when, mark, segments, dt = str(j["loop_advance"](adapter._run)).split("\t")
            state = adapter.get_state()
            errors = adapter.compute_error(list(INDICATORS), "scalar")
            through = {name: digest(errors[name]) for name in INDICATORS}
            loops[(sequence, label)] = {
                "time": when, "digest": mark, "state_time": repr(state.time), "through": through,
            }
            line("loop", sequence, label, "time", when, "digest", mark, "segments", segments, "dt", dt,
                 "state_time", repr(state.time), "epoch", state.mesh_epoch,
                 *(part for name in INDICATORS for part in (name, through[name])))
            read(sequence, label, "run")
            return state

        every = (("held", "first"), ("held", "next"), ("posed", "next"), ("posed", "one"), ("posed_full", "first"),
                 ("posed_full", "one"), ("posed", "count"), ("posed", "one"), ("held", "one"))
        some = (("held", "first"), ("posed", "one"), ("posed", "count"), ("held", "one"))

        def level_sequence(sequence, rounds, freq, forms):
            """A reset, `rounds` refines at the point, the solves, a round of all HOLD, the solves again."""
            state = adapter.reset(DEFAULT_IC, freq, 0)
            for _ in range(rounds):
                state = refine(sequence, state)
            at_state(sequence, f"L{rounds}", state, freq, forms)
            state = hold(sequence, state)
            at_state(sequence, f"L{rounds}_hold", state, freq, forms)
            return state

        # The base mesh: every form on every problem, then the existing loop over two intervals.
        state = level_sequence("base", 0, FREQ, every)
        state = loop("base", "first_advance")
        line("loop", "base", "second_advance_with_no_round", str(j["loop_refusal"](adapter._run)))
        state = hold("base", state)
        at_state("base", "t1_L0", state, FREQ, some)
        loop("base", "second_interval")

        # One, two and three levels at time 0. After level 1, an advance and then a refine after it.
        state = level_sequence("level1", 1, FREQ, every)
        state = loop("level1", "first_advance")
        state = refine("level1", state)
        at_state("level1", "t1_L2", state, FREQ, some)
        loop("level1", "second_interval")
        level_sequence("level2", 2, FREQ, some)
        level_sequence("level3", 3, FREQ, some)

        # The first sequence of levels again, from another reset.
        level_sequence("level1_again", 1, FREQ, some)

        # An interval whose end is on no stop time.
        level_sequence("odd", 0, ODD_FREQ, some)
        level_sequence("odd1", 1, ODD_FREQ, some)

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The ten expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    states = sorted({key[:2] for key in solves})
    counted = {key: got for key, got in solves.items() if len(key) == 4 and key[3] == "count"}

    wrong = [(key[:2], got["saved"]) for key, got in counted.items()
             if int(got["saved"]) - 1 != facts[key[:2]][1] * 2 ** facts[key[:2]][0]]
    expect("X1_steps_are_freq_times_two_to_the_level", bool(counted) and not wrong,
           "states", len(counted), "wrong", wrong)

    wrong = [(key[:2], got["naccept"], got["saved"]) for key, got in counted.items()
             if got["naccept"] != str(int(got["saved"]) - 1)]
    expect("X2_the_solver_counts_the_same_steps", bool(counted) and not wrong, "wrong", wrong)

    wrong = [key for key, got in solves.items() if got["t_exact"] != "true" or got["retcode"] != "Success"]
    expect("X3_every_solve_ends_on_the_span_end", bool(solves) and not wrong, "solves", len(solves), "wrong", wrong)

    split = {s: sorted({got["digest"] for key, got in solves.items() if key[:2] == s}) for s in states}
    wrong = {s: marks for s, marks in split.items() if len(marks) != 1}
    expect("X4_one_final_state_per_state_whatever_the_form", bool(states) and not wrong,
           "states", len(states), "wrong", wrong)

    pairs = [(s, (s[0], s[1] + "_hold")) for s in states if (s[0], s[1] + "_hold") in split]
    wrong = [(a, split[a], split[b]) for a, b in pairs if split[a] != split[b]]
    expect("X5_a_round_of_all_hold_run_or_not_run", bool(pairs) and not wrong, "pairs", len(pairs), "wrong", wrong)

    first, again = split.get(("level1", "L1")), split.get(("level1_again", "L1"))
    repeats = [(key[:4], got["digest"], solves[key[:4]]["digest"]) for key, got in solves.items() if len(key) == 5]
    wrong = [r for r in repeats if r[1] != r[2]]
    expect("X6_the_same_twice", first is not None and first == again and bool(repeats) and not wrong,
           "level1", first, again, "repeats", len(repeats), "wrong", wrong)

    one, two = loops.get(("base", "first_advance")), loops.get(("base", "second_interval"))
    lone, ltwo = loops.get(("level1", "first_advance")), loops.get(("level1", "second_interval"))
    ok = all(x is not None for x in (one, two, lone, ltwo))
    detail = []
    if ok:
        checks = (
            ("base_first", [one["digest"]] == split.get(("base", "L0_hold")) and one["time"] == "0.5"),
            ("base_second", [two["digest"]] == split.get(("base", "t1_L0")) and two["time"] == "1.0"),
            ("level1_first", [lone["digest"]] == split.get(("level1", "L1_hold")) and lone["time"] == "0.5"),
            ("level1_second", [ltwo["digest"]] == split.get(("level1", "t1_L2")) and ltwo["time"] == "1.0"),
            ("state_time", all(x["state_time"] == x["time"] for x in (one, two, lone, ltwo))),
            ("indicators_through_the_adapter", all(
                x["through"][name] == reads[(seq, label, "run", name)][2]
                for (seq, label), x in loops.items() for name in INDICATORS)),
        )
        detail = [name for name, good in checks if not good]
        ok = not detail
    expect("X7_the_existing_advance_gives_the_control_state", ok, "wrong", detail)

    drift = {}
    for key, got in solves.items():
        try:
            before = float(starts[key[:2]])
            drift[key[:4]] = abs(float(got["mass"]) - before) / abs(before)
        except (KeyError, ValueError):
            drift[key[:4]] = float("inf")
    worst = max(drift.values(), default=float("inf"))
    if periodic == (True, True):
        expect("X8_mass_across_an_interval", worst <= MASS_BOUND, "bound", MASS_BOUND, "worst", repr(worst))
    else:
        expect("X8_mass_across_an_interval", worst < float("inf"), "walled: recorded, not judged", "worst", repr(worst))

    scale = max((float(got["u_max"]) for got in solves.values()), default=float("inf"))
    live = {key: value for key, value in reads.items() if key[3] == "face_jump"}
    low = [(key, value[1]) for key, value in live.items() if not value[1] > JUMP_FLOOR * scale]
    modal = [key for key, value in reads.items() if key[3] == "modal" and not (value[0] >= 0.0 and value[1] > 0.0)]
    expect("X9_a_live_face_jump_is_above_node_noise", bool(live) and not low and not modal,
           "readings", len(live), "floor", repr(JUMP_FLOOR * scale), "low", low, "modal_wrong", modal)

    expect("X10_a_control_solve_leaves_the_run", bool(kept_all) and all(kept_all), "states", len(kept_all),
           "not_kept", kept_all.count(False))

    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

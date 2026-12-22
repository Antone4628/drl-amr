"""Bridge B6.5, the control: what a failed solve returns, read by the control's own lines.

Run before any production change. It builds one ``JexpressoBackend`` on the
bridge's own case and, from resets onto the base mesh, makes each failure
B6.5 names on a copy of the run's solution, with its own Julia lines: the
problem is posed here and the solver's ``solve`` is called here, in the glue's
one form (bridge roadmap B6.1). It calls no function of the glue's loop and no
verb but ``reset``, so what it reads does not change when B6.5 is built. The
run itself is never advanced and never written.

The cases, at a state. A plant is written into the copy before the solve:

    none      the run's solution as it is
    nan       its first entry is NaN
    big       its first entry is 0.9 of the largest Float64, which is finite

A fault is made inside the solve:

    none      nothing
    rhs       the right-hand side throws once the time is past 0.52 of the span
    callback  a callback of the control's own throws after the third step

Read from the solver's source before this file was written
(~/projects/jx/reads/0d48a80d1/b65_unstable_ranges.txt): the integrator runs
its check for a state that is not finite at the top of every step, on the
state the step before left, and not after the last step; when the check stops
a solve the solution's last entry is the integrator's state at that time; and
a solve works on a copy of the start state.

Lines, tab-separated:

    fact      sequence, the element count, the levels, the time, the epoch,
              the base steps per interval
    case      sequence, label, then name and value pairs: the plant, the
              fault, whether the start state is finite, the outcome (returned
              or threw), and for a solve that returned its return code, saved
              points, accepted steps, right-hand-side count, end time, whether
              that is the span's end by bits, whether the end state is finite,
              how many of its entries are not, and its digest; for one that
              threw, the exception's type and the first line of its text; last,
              whether the start state kept its bits
    registry  the plant, then what the glue's ``reduce_errors`` did on that
              state: returned, or threw with the first line of its text
    mass      the plant, then what the glue's ``solution_masses`` did
    python    what reached Python from a Julia throw: the Python type, whether
              it carries the Julia exception, and what the control's Julia
              predicate says of it
    kept      sequence: whether the run's solution, time, span and counters
              are as they were
    expect    the twelve expectations, written before the first run, each
              ``met`` or ``missed`` with what was read
    record    everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b65_controls.py --mesh periodic --cases /path/to/cases
"""

import argparse
import os
import sys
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
# Base steps per interval: the deck's own, and one that makes an interval one
# step long, so that its first step is its last.
FREQ = 20
ONE_STEP = 1
# The digest of the state one interval from the base mesh ends on, from bridge
# B6.1's control (the B6 explanation file, B6.1, beat 1, section 5).
PINS = {"periodic": "b7c104caee87a998", "walled": "1547b6a21487faf0"}
PLANTED = "B65 planted"

# The control's own Julia lines, evaluated once in Julia's Main. They name the
# solver through the glue's binding of it. Of the glue they call three
# functions that take arrays (`solution_values`, `reduce_errors`,
# `solution_masses`) and one read (`solver_mass_matrix`), none of which B6.5
# changes. Every solve here works on the parameters the run holds and on a
# copy of its solution.
JULIA = r'''
module B65Control
using JexpressoGlue
using SHA
const G = JexpressoGlue
const J = JexpressoGlue.Jexpresso

"A named failure of the control's own, to see what a named Julia exception is in Python."
struct ControlFailure <: Exception
    stage::String
    detail::String
end
Base.showerror(io::IO, e::ControlFailure) = print(io, "control failure at ", e.stage, ": ", e.detail)

"The text of a named failure, or nothing for any other exception."
failure_text(e) = e isa ControlFailure ? string(e.stage, ": ", e.detail) : nothing

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
inputs(run) = run.built.case.inputs
finest(run) = Int(maximum(run.prob.p.mesh.ad_lvl; init=0))
step(run) = Float32(inputs(run)[:Δt] / (2.0^finest(run)))
span(run) = [run.time, run.time + inputs(run)[:amr_freq] * inputs(run)[:Δt]]
held_span(run) = string(repr(Float64(run.prob.tspan[1])), " ", repr(Float64(run.prob.tspan[2])))
counters(run) = string(run.adapts, " ", run.segments, " ", G.mesh_epoch())
first_line(err) = String(first(split(sprint(showerror, err), "\n")))
same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))

"A copy of the run's solution with a plant written into its first entry."
function start_state(run, plant)
    plant in ("none", "nan", "big") || error("no plant called $plant")
    u = copy(run.u)
    plant == "nan" && (u[1] = NaN)
    plant == "big" && (u[1] = 0.9 * floatmax(Float64))
    return u
end

"The solver's right-hand side, or one that throws once the time is past `t_fault`."
function right_hand_side(fault, t_fault)
    fault == "rhs" || return J.rhs!
    return function (du, u, p, t)
        t > t_fault && error("B65 planted: the right-hand side throws at t = $t")
        return J.rhs!(du, u, p, t)
    end
end

"A callback that throws after its `at`-th accepted step and saves nothing."
function throwing_callback(at)
    calls = Ref(0)
    condition(u, t, integrator) = (calls[] += 1; calls[] == at)
    affect(integrator) = error("B65 planted: a callback throws after step $at")
    return J.DiscreteCallback(condition, affect; save_positions=(false, false))
end

"The glue's one form of `solve` (bridge roadmap B6.1), written out here."
function run_solve(prob, inp, dt, callback)
    finite(dt_, u_, p_, t_) = !all(isfinite, u_)
    return Base.invokelatest(J.solve, prob, inp[:ode_solver]; dt=Float32(dt), callback=callback,
        tstops=inp[:diagnostics_at_times], save_everystep=false, adaptive=inp[:ode_adaptive_solver],
        unstable_check=finite, saveat=[])
end

function pose(run, u0, fault)
    sp = span(run)
    f = right_hand_side(fault, sp[1] + 0.52 * (sp[2] - sp[1]))
    return Base.invokelatest(J.ODEProblem, f, u0, sp, run.prob.p), sp
end

"One control solve over the run's next interval. Returns `name=value` rows of text."
function control_case(run, plant, fault)
    fault in ("none", "rhs", "callback") || error("no fault called $fault")
    u0 = start_state(run, plant)
    before = copy(u0)
    prob, sp = pose(run, u0, fault)
    callback = fault == "callback" ? throwing_callback(3) : nothing
    rows = Pair{String,Any}["plant" => plant, "fault" => fault, "start_finite" => all(isfinite, u0)]
    try
        sol = run_solve(prob, inputs(run), step(run), callback)
        u = sol.u[end]
        whole = all(isfinite, u)
        push!(rows, "outcome" => "returned", "retcode" => string(sol.retcode), "saved" => length(sol.t),
            "naccept" => string(sol.stats.naccept), "nf" => string(sol.stats.nf),
            "t_end" => repr(Float64(sol.t[end])), "t_exact" => Float64(sol.t[end]) === Float64(sp[2]),
            "end_finite" => whole, "n_bad" => count(!isfinite, u), "digest" => whole ? digest(u) : "-")
    catch err
        push!(rows, "outcome" => "threw", "type" => string(typeof(err)), "text" => first_line(err))
    end
    push!(rows, "start_kept" => same_bits(u0, before))
    return join((string(k, "=", v) for (k, v) in rows), "\n")
end

"What the glue's registry does with both indicators on a planted state."
function read_registry(run, plant)
    values = G.solution_values(start_state(run, plant), run.prob.p.mesh, Int(run.prob.p.neqs))
    return try
        out = G.reduce_errors(["modal", "face_jump"], "scalar", values, run; scalar_variable=1)
        string("returned\t", all(m -> all(isfinite, m), out))
    catch err
        string("threw\t", first_line(err))
    end
end

"What the glue's mass does on a planted state."
function read_mass(run, plant)
    return try
        m = G.solution_masses(start_state(run, plant), G.solver_mass_matrix(run.prob.p), Int(run.prob.p.neqs))
        string("returned\t", all(isfinite, m), "\t", repr(m[1]))
    catch err
        string("threw\t", first_line(err))
    end
end

keep(run) = (u=copy(run.u), time=run.time, span=held_span(run), counters=counters(run))
kept(run, k) = string(same_bits(run.u, k.u), " ", run.time === k.time, " ", held_span(run) == k.span, " ",
    counters(run) == k.counters)

raise_plain() = error("B65 planted: a plain error")
raise_named() = throw(ControlFailure("hand", "B65 planted: a named failure"))

"A named failure thrown around a solve whose callback threw."
function raise_from_solve(run)
    prob, _ = pose(run, start_state(run, "none"), "none")
    try
        run_solve(prob, inputs(run), step(run), throwing_callback(3))
    catch err
        throw(ControlFailure("solve", first_line(err)))
    end
    return "not thrown"
end
end
'''
HELPERS = ("control_case", "read_registry", "read_mass", "keep", "kept", "failure_text", "raise_plain",
           "raise_named", "raise_from_solve")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    pin = PINS[args.mesh]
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

    line("record", "numpy", np.__version__)

    cases = {}  # (sequence, label) -> the case's fields
    facts = {}  # sequence -> (n_active, elements above level 0, the time as text)
    registry = {}  # plant -> (what happened, the rest)
    masses = {}  # plant -> (what happened, the rest)
    crossings = {}  # name -> (the Python type, whether it carries the Julia exception, the predicate's text)
    kept_all = []

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B65Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        def fact(sequence, state, freq):
            facts[sequence] = (int(state.n_active), int((state.level > 0).sum()), repr(state.time))
            line("fact", sequence, "n", state.n_active, "levels", np.bincount(state.level, minlength=4).tolist(),
                 "time", repr(state.time), "epoch", state.mesh_epoch, "amr_freq", freq)

        def case(sequence, label, plant, fault):
            text = str(j["control_case"](adapter._run, plant, fault))
            got = dict(row.split("=", 1) for row in text.split("\n"))
            cases[(sequence, label)] = got
            line("case", sequence, label, *(part for item in got.items() for part in item))
            return got

        def crossing(name, call):
            """Call something in Julia that throws, and read what Python is handed."""
            try:
                returned = call()
            except Exception as error:  # a Julia error arrives as juliacall.JuliaError
                inner = getattr(error, "exception", None)
                text = None if inner is None else j["failure_text"](inner)
                crossings[name] = (type(error).__name__, inner is not None, None if text is None else str(text))
            else:
                crossings[name] = ("returned", False, str(returned))
            line("python", name, *crossings[name])

        def failures(sequence, pairs):
            """Each failure, and after each one a clean solve on the same parameters."""
            before = j["keep"](adapter._run)
            case(sequence, "clean", "none", "none")
            for plant, fault in pairs:
                label = fault if plant == "none" else plant
                case(sequence, label, plant, fault)
                case(sequence, "after_" + label, "none", "none")
            return before

        def close(sequence, before):
            verdict = str(j["kept"](adapter._run, before))
            kept_all.append(verdict == "true true true true")
            line("kept", sequence, verdict)

        # The deck's interval, 20 steps on the base mesh.
        state = adapter.reset(DEFAULT_IC, FREQ, 0)
        fact("base", state, FREQ)
        before = failures("base", (("nan", "none"), ("big", "none"), ("none", "rhs"), ("none", "callback")))
        for plant in ("none", "nan", "big"):
            registry[plant] = tuple(str(j["read_registry"](adapter._run, plant)).split("\t", 1))
            line("registry", plant, *registry[plant])
            masses[plant] = tuple(str(j["read_mass"](adapter._run, plant)).split("\t", 1))
            line("mass", plant, *masses[plant])
        crossing("plain", j["raise_plain"])
        crossing("named", j["raise_named"])
        crossing("from_solve", lambda: j["raise_from_solve"](adapter._run))
        case("base", "after_crossings", "none", "none")
        close("base", before)

        # An interval of one step: the step that makes the state not finite is the last.
        state = adapter.reset(DEFAULT_IC, ONE_STEP, 0)
        fact("one", state, ONE_STEP)
        before = failures("one", (("nan", "none"), ("big", "none")))
        close("one", before)

        # After all of it, a reset and the deck's interval again.
        state = adapter.reset(DEFAULT_IC, FREQ, 0)
        fact("again", state, FREQ)
        before = j["keep"](adapter._run)
        case("again", "clean", "none", "none")
        close("again", before)

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The twelve expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    def got(sequence, label):
        return cases.get((sequence, label), {})

    def returned(fields, retcode, exact, finite):
        return (fields.get("outcome") == "returned" and fields.get("retcode") == retcode
                and fields.get("t_exact") == exact and fields.get("end_finite") == finite)

    clean = got("base", "clean")
    expect("Z1_a_clean_solve_is_b61s", returned(clean, "Success", "true", "true") and clean.get("naccept") == "20"
           and clean.get("digest") == pin, "digest", clean.get("digest"), "pin", pin, "naccept", clean.get("naccept"))

    nan = got("base", "nan")
    expect("Z2_a_start_that_is_not_finite_stops_the_solve_short", returned(nan, "Unstable", "false", "false"),
           "retcode", nan.get("retcode"), "t_end", nan.get("t_end"), "naccept", nan.get("naccept"),
           "saved", nan.get("saved"), "end_finite", nan.get("end_finite"))

    big = got("base", "big")
    ok = (big.get("start_finite") == "true" and returned(big, "Unstable", "false", "false")
          and int(big.get("naccept", "0")) >= 1)
    expect("Z3_a_state_that_overflows_inside_the_solve_stops_it_short", ok, "retcode", big.get("retcode"),
           "t_end", big.get("t_end"), "naccept", big.get("naccept"), "n_bad", big.get("n_bad"))

    last = got("one", "big")
    ok = last.get("start_finite") == "true" and returned(last, "Success", "true", "false")
    expect("Z4_the_solvers_check_does_not_see_the_last_step", ok, "retcode", last.get("retcode"),
           "t_exact", last.get("t_exact"), "end_finite", last.get("end_finite"), "n_bad", last.get("n_bad"),
           "nan_start_recorded", got("one", "nan").get("retcode"), got("one", "nan").get("end_finite"))

    wrong = [key for key, fields in cases.items() if fields.get("start_kept") != "true"]
    expect("Z5_a_solve_never_writes_its_start_state", bool(cases) and not wrong, "cases", len(cases), "wrong", wrong)

    thrown = {label: got("base", label) for label in ("rhs", "callback")}
    wrong = [label for label, fields in thrown.items()
             if not (fields.get("outcome") == "threw" and fields.get("type") == "ErrorException"
                     and fields.get("text", "").startswith(PLANTED))]
    expect("Z6_a_throw_inside_a_solve_arrives_as_it_was_thrown", not wrong, "wrong", wrong,
           *(part for label, fields in thrown.items() for part in (label, fields.get("type"), fields.get("text"))))

    after = {key: fields for key, fields in cases.items() if key[1].startswith("after_")}
    wrong = [key for key, fields in after.items()
             if not (returned(fields, "Success", "true", "true")
                     and fields.get("digest") == got(key[0], "clean").get("digest"))]
    expect("Z7_a_clean_solve_after_each_failure_has_the_clean_digest", len(after) == 7 and not wrong,
           "solves", len(after), "wrong", wrong)

    refused = [plant for plant in ("nan", "big")
               if registry.get(plant, ("",))[0] == "threw" and "a value is finite" in registry[plant][1]]
    ok = registry.get("none") == ("returned", "true") and refused == ["nan", "big"]
    expect("Z8_the_registry_refuses_a_reading_that_is_not_finite", ok, "none", registry.get("none"),
           "nan", registry.get("nan"), "big", registry.get("big"))

    ok = (masses.get("none", ("", ""))[0] == "returned" and masses["none"][1].startswith("true")
          and masses.get("nan", ("", ""))[0] == "returned" and masses["nan"][1].startswith("false"))
    expect("Z9_the_mass_of_a_state_that_is_not_finite_is_returned_as_it_is", ok, "none", masses.get("none"),
           "nan", masses.get("nan"), "big_recorded", masses.get("big"))

    expect("Z10_the_run_is_never_moved", len(kept_all) == 3 and all(kept_all), "sequences", len(kept_all),
           "not_kept", kept_all.count(False))

    plain, named, solved = (crossings.get(name, ("", False, None)) for name in ("plain", "named", "from_solve"))
    ok = (plain[1] and plain[2] is None and named[1] and named[2] == "hand: " + PLANTED + ": a named failure"
          and solved[1] and solved[2] is not None and solved[2].startswith("solve: " + PLANTED)
          and returned(got("base", "after_crossings"), "Success", "true", "true"))
    expect("Z11_a_named_julia_failure_can_be_told_from_any_other_in_python", ok, "plain", plain, "named", named,
           "from_solve", solved)

    again = got("again", "clean")
    ok = (facts.get("again") == (16, 0, "0.0") and returned(again, "Success", "true", "true")
          and again.get("digest") == pin)
    expect("Z12_after_a_reset_the_base_state_and_b61s_digest", ok, "fact", facts.get("again"),
           "digest", again.get("digest"), "pin", pin)

    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

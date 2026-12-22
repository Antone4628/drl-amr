# Bridge B6.5: failure. The glue's `RunFailure`, the broken run after it, and
# the episode a reset then begins, with the checks on values beneath them
# (`segment_fault`, `check_state`, `check_masses`, `failure_message`).
#
# Plain Julia runs this file as its script (B65_MODE=steps, the default), or a
# Python host includes it for its reporters and its plants and makes the calls
# itself (B65_MODE=host; `b65_adapter.py`). Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path.
# The process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# B65_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), and B65_CASES is the bank's
# `cases` directory. B65_B62 and B65_B61 are the lines files of B6.2's and
# B6.1's controls on the same mesh: they pin the interval that follows each
# failure's reset, its final state and its indicators' `acc`.
#
# It includes `b62_accumulate.jl` in that file's host mode, and through it
# B6.1's, B4.1's, B3.2's and B3.1's files, for their helpers. Every check here
# goes through `b31_check`, so one count of failures serves the files.
#
# A failure is made on purpose in one of three ways, and the bridge's case is
# not edited:
#
#   an indicator   this file registers `b65_plant` before a case is loaded. It
#                  returns zeros until it is armed, and then throws, or returns
#                  NaN, from a chosen call on
#   the exact      a file written here is included over the case's
#   solution       `user_exact_solution!`: it returns zeros until it is armed,
#                  and then throws, or returns NaN, from a chosen time on. The
#                  case's own is gone for the life of the process, so these
#                  come last, and no true error is judged in this file
#   the state      one entry of the run's solution is written by hand: NaN, or
#                  0.9 of the largest Float64, which is finite and overflows in
#                  the first step
#
# The twelve failures, each from a reset onto the base mesh, at the deck's 20
# steps an interval unless said:
#
#   label                  asked                  made by                       stage
#   indicator_throws       b65_plant, cadence 1   throws at its call 3          solve
#   indicator_nan          b65_plant, cadence 1   NaN at its call 3             solve
#   last_sample            b65_plant, cadence 7   throws at its call 4          last sample
#   big                    nothing                the large entry               segment
#   big_one_step           nothing, 1 step        the large entry               segment
#   nan                    nothing                a NaN in the state            start
#   nan_sampled            both indicators        a NaN in the state            start
#   big_sampled            both indicators        the large entry               start
#   exact_throws           true_error             throws from t = 0.26          solve
#   exact_nan              true_error             NaN from t = 0.26             solve
#   exact_throws_at_start  true_error             throws from t = 0             start
#   exact_nan_at_start     true_error             NaN from t = 0                start
#
# The signals judged here (the B6 explanation file, B6.5, beat 1, section 7):
#
#   F1   an indicator that throws, or returns NaN, inside a sampled solve; and
#        one that throws at the last sample, which the beat did not declare
#   F2   the exact solution throwing, and returning NaN, inside the interval
#        and from its start
#   F3   the large entry with nothing accumulated: the solver's check stops the
#        solve; on an interval of one step the solver returns `Success`
#   F4   a start state that is not finite, and the large entry when sampled
#   F5   after each failure the five verbs refuse the run, `run_summary` reads
#        the run's time and `mesh_epoch` has not moved
#   F6   the checks on values made by hand (steps mode)
#   F8   a reset after each failure gives the base state one epoch on, and the
#        interval after it has B6.1's digest (by `b61_after`) and B6.2's `acc`
#        digests
#   F9   the refusals are not failures and leave the run whole (steps mode; the
#        adapter's refusals are the host's)
#   F14  the time of an interval with both indicators at cadence 1, recorded
#
# After every failure the reporter prints one `failure` line, alike in both
# hosts: the label and the failure's text. After every reset's interval it
# prints B6.1's `interval` line and one `acc` line per indicator.
#
# Checks declared, steps mode, block by block:
#
#   block                                periodic            walled
#   the values made by hand              10                  10
#   the twelve failures                  12 * 11 = 132       12 * 10 = 120
#     each: the failure 1, the broken run 2, the reset 1,
#     b61_after 5 (4 walled), b62_acc 2
#   the refusals                         12                  11
#     four refusals, the run kept, b61_after 5 (4 walled), b62_acc 2
#   total                                154                 141
#
# In host mode this file judges 11 a failure on the periodic mesh and 10 on the
# walled (the failure, the broken run twice, the reset, b61_after,
# b62_acc_report twice), and the host adds its own.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using JexpressoGlue

const B65_MODE = get(ENV, "B65_MODE", "steps")
const B65_MESH = get(ENV, "B65_MESH", "")
const B65_CASES = get(ENV, "B65_CASES", "")
const B65_B62 = get(ENV, "B65_B62", "")
const B65_B61 = get(ENV, "B65_B61", "")
B65_MODE in ("steps", "host") || error("B65_MODE must be steps or host; it is \"$B65_MODE\"")
B65_MESH in ("periodic", "walled") || error("B65_MESH must be periodic or walled; it is \"$B65_MESH\"")
isfile(B65_B62) || error("B65_B62 names no file: \"$B65_B62\"")
isfile(B65_B61) || error("B65_B61 names no file: \"$B65_B61\"")

# B6.2's file, and through it B6.1's, B4.1's, B3.2's and B3.1's: in host mode
# none of the five runs anything.
ENV["B62_MODE"] = "host"
ENV["B62_MESH"] = B65_MESH
ENV["B62_CASES"] = B65_CASES
ENV["B62_CONTROL"] = B65_B62
ENV["B62_B61"] = B65_B61
include(joinpath(@__DIR__, "b62_accumulate.jl"))

const B65_PLANT = "b65_plant"
const B65_FIELD = "true_error"
const B65_TEXT = "B65 planted"

# --- The planted indicator --------------------------------------------------------------

"What the planted indicator does once armed: `off`, `throw` or `nan`."
const B65_SWITCH = Ref("off")
"The call, counted from 1 at the arming, from which the planted indicator does it."
const B65_AT = Ref(0)
const B65_CALLS = Ref(0)

"The indicator registered as `b65_plant`: zeros, until it is armed."
function b65_planted(values, run)
    B65_CALLS[] += 1
    if B65_SWITCH[] != "off" && B65_CALLS[] >= B65_AT[]
        B65_SWITCH[] == "throw" && error("$B65_TEXT: the indicator throws at its call $(B65_CALLS[])")
        return fill(NaN, size(values, 1))
    end
    return zeros(Float64, size(values, 1))
end
B31_G.register_indicator!(B65_PLANT, b65_planted)

"Arm the planted indicator: `mode` from its call `at` on. `off` disarms it."
function b65_arm(mode, at)
    String(mode) in ("off", "throw", "nan") || error("no mode called $mode")
    B65_SWITCH[] = String(mode)
    B65_AT[] = Int(at)
    B65_CALLS[] = 0
    return nothing
end

# --- The planted exact solution ---------------------------------------------------------

# Included into the solver's module over the case's own function, once. The
# two switches are globals of that module, reached by the glue's `solver_value`.
const B65_EXACT_SOURCE = """
const B65_EXACT_FAULT = Ref("off")
const B65_EXACT_TIME = Ref(Inf)
function user_exact_solution!(out, x, y, t, lo, hi, periodic)
    if B65_EXACT_FAULT[] != "off" && t >= B65_EXACT_TIME[]
        B65_EXACT_FAULT[] == "throw" && error("B65 planted: the exact solution throws at t = \$t")
        fill!(out, NaN)
        return out
    end
    fill!(out, 0.0)
    return out
end
"""
const B65_EXACT_PLANTED = Ref(false)

"Arm the planted exact solution: `mode` from the time `time` on. The first call includes it."
function b65_arm_exact(mode, time)
    String(mode) in ("off", "throw", "nan") || error("no mode called $mode")
    if !B65_EXACT_PLANTED[]
        path = joinpath(pwd(), "b65_exact_plant.jl")
        write(path, B65_EXACT_SOURCE)
        B31_G.solver_include(path)
        B65_EXACT_PLANTED[] = true
    end
    B31_G.solver_value(:B65_EXACT_FAULT)[] = String(mode)
    B31_G.solver_value(:B65_EXACT_TIME)[] = Float64(time)
    return nothing
end

"Disarm both plants."
function b65_disarm()
    b65_arm("off", 0)
    B65_EXACT_PLANTED[] && b65_arm_exact("off", Inf)
    return nothing
end

# --- The state written by hand ----------------------------------------------------------

"Write a plant into the first entry of the run's solution: `nan`, or `big`, 0.9 of the largest Float64."
function b65_plant_state!(run, kind)
    String(kind) in ("nan", "big") || error("no state plant called $kind")
    run.u[1] = String(kind) == "nan" ? NaN : 0.9 * floatmax(Float64)
    return nothing
end

# --- The twelve failures ----------------------------------------------------------------

"One failure: what is asked, how it is made, and the stage and the text it must name."
b65_s(label, signal, stage, fragment; freq=0, names=String[], cadence=1, state="", indicator=("off", 0),
      exact=("off", Inf), time=0.0) =
    (label=label, signal=signal, stage=stage, fragment=fragment, freq=freq, names=names, cadence=cadence,
     state=state, indicator=indicator, exact=exact, time=time)

# `freq` 0 is the deck's own. `time` is the run's time after the failure.
const B65_SCENARIOS = (
    b65_s("indicator_throws", "F1", "solve", B65_TEXT; names=[B65_PLANT], indicator=("throw", 3)),
    b65_s("indicator_nan", "F1", "solve", "returned NaN"; names=[B65_PLANT], indicator=("nan", 3)),
    b65_s("last_sample", "F1", "last sample", B65_TEXT; names=[B65_PLANT], cadence=7, indicator=("throw", 4),
          time=0.5),
    b65_s("big", "F3", "segment",
          "stopped at time 0.02500000037252903 of a span that ends at 0.5 with the return code Unstable";
          state="big"),
    b65_s("big_one_step", "F3", "segment", "reached its span's end, 0.025, with the return code Success";
          freq=1, state="big"),
    b65_s("nan", "F4", "start", "is not finite: 1 of its"; state="nan"),
    b65_s("nan_sampled", "F4", "start", "is not finite: 1 of its"; names=["modal", "face_jump"], state="nan"),
    b65_s("big_sampled", "F4", "start", "returned Inf"; names=["modal", "face_jump"], state="big"),
    b65_s("exact_throws", "F2", "solve", B65_TEXT; names=[B65_FIELD], exact=("throw", 0.26)),
    b65_s("exact_nan", "F2", "solve", "returned NaN"; names=[B65_FIELD], exact=("nan", 0.26)),
    b65_s("exact_throws_at_start", "F2", "start", B65_TEXT; names=[B65_FIELD], exact=("throw", 0.0)),
    b65_s("exact_nan_at_start", "F2", "start", "returned NaN"; names=[B65_FIELD], exact=("nan", 0.0)),
)

# --- The readings, for both hosts -------------------------------------------------------

"""
    b65_report(label, message, stage, fragment, signal)

The reading of one failure, for both hosts. `message` is the failure's text,
`failure_message`'s in plain Julia and the `BackendFailure`'s in Python, or
`nothing` when no failure was raised. Prints the `failure` line and judges
that the text names the stage and holds `fragment`.
"""
function b65_report(label, message, stage, fragment, signal)
    text = message === nothing ? "(no failure)" : b31_oneline(String(message))
    b31_line("failure", String(label), text)
    named = message !== nothing && occursin("at stage \"$(String(stage))\"", text) &&
            occursin(String(fragment), text)
    return b31_check(String(signal), named, String(label), "the_failure_names_its_stage_and_its_cause",
                     String(stage))
end

"""
    b65_broken(label, run, time, epoch)

F5, for both hosts: the five verbs refuse the run a failure left, the run's
summary reads `time`, and `mesh_epoch` is still `epoch`.
"""
function b65_broken(label, run, time, epoch)
    G = B31_G
    hold = zeros(Int8, Int(run.prob.p.mesh.nelem))
    calls = (() -> G.mesh_state(run), () -> G.compute_error(run, B62_NAMES, "scalar"),
             () -> G.apply_marks(run, hold), () -> G.dry_run(run, hold), () -> G.step_interval(run))
    refused = count(f -> occursin("failed inside the solver", b31_thrown(f)), calls)
    b31_check("F5", refused == 5, String(label), "the_five_verbs_refuse_the_broken_run", refused)
    read = Dict(G.run_summary(run))["time"]
    b31_check("F5", read == string(Float64(time)) && G.mesh_epoch() == Int(epoch), String(label),
              "the_run_reads_its_time_and_the_epoch_has_not_moved", read, G.mesh_epoch())
    return nothing
end

"F8's first check, for both hosts: a state read after a reset is the base mesh at time 0, one epoch on."
function b65_base(label, n_active, above, time, found, epoch)
    return b31_check("F8", Int(n_active) == 16 && Int(above) == 0 && Float64(time) == 0.0 &&
                     Int(found) == Int(epoch) + 1, String(label), "a_reset_gives_the_base_state_one_epoch_on",
                     Int(n_active), Int(found))
end

"For a host: the result line."
function b65_close()
    b31_line("result", "failure", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

# --- The sequence, in steps mode --------------------------------------------------------

"What `f` threw and its failure text, or two nothings if it returned."
function b65_caught(f)
    try
        f()
        return nothing, nothing
    catch err
        return err, B31_G.failure_message(err)
    end
end

"An interval with both indicators at cadence 1 from the base mesh, read by B6.1's and B6.2's reporters."
function b65_interval(label, run)
    kept = b61_before(run)
    record = B31_G.step_interval(run, B62_NAMES, "scalar", 1)
    b61_after(label, run, kept, record.time, record.n_substeps, 0, "base", "L0")
    for (name, matrix) in zip(B62_NAMES, record.acc)
        b62_acc(label, "base", "L0", 1, name, matrix, "F8")
    end
    return record
end

"One failure in steps mode: the reset, the plant, the verb, then F5 and F8."
function b65_scenario(case, deck_freq, s)
    G = B31_G
    run = b62_fresh(case, s.freq == 0 ? deck_freq : s.freq, 0)
    epoch = G.mesh_epoch()
    s.state == "" || b65_plant_state!(run, s.state)
    b65_arm(s.indicator...)
    s.exact[1] == "off" || b65_arm_exact(s.exact...)
    _, message = b65_caught(() -> G.step_interval(run, s.names, "scalar", s.cadence))
    b65_disarm()
    b65_report(s.label, message, s.stage, s.fragment, s.signal)
    b65_broken(s.label, run, s.time, epoch)

    run = b62_fresh(case, deck_freq, 0)
    state = G.mesh_state(run)
    b65_base(s.label, state.n_active, count(>(0), state.level), state.time, state.mesh_epoch, epoch)
    b65_interval(s.label, run)
    return nothing
end

"F6: the glue's checks on values made by hand."
function b65_hand()
    G = B31_G
    b31_check("F6", G.segment_fault(0.5, 0.5, [1.0, 2.0], "Success") === nothing, "a_whole_segment_has_no_fault")
    short = G.segment_fault(0.25, 0.5, [1.0], "Unstable")
    b31_check("F6", short == "The segment stopped at time 0.25 of a span that ends at 0.5 with the return code " *
              "Unstable; its last state is finite.", "a_short_segment", string(short))
    bad = G.segment_fault(0.5, 0.5, [1.0, NaN, Inf], "Success")
    b31_check("F6", bad == "The segment reached its span's end, 0.5, with the return code Success; 2 of its " *
              "last state's 3 entries are not finite.", "a_segment_that_is_not_finite", string(bad))
    both = string(G.segment_fault(0.25, 0.5, [NaN], "Unstable"))
    b31_check("F6", occursin("stopped at time 0.25", both) && occursin("1 of its last state's 1 entries", both),
              "a_segment_that_is_short_and_not_finite", both)
    b31_check("F6", G.check_masses([1.0, 2.0]) == [1.0, 2.0], "finite_masses_are_returned")
    b31_refused("F6", "a_mass_that_is_not_finite_is_refused", () -> G.check_masses([1.0, NaN]),
                "The mass of variable 2 is NaN")
    b31_check("F6", G.check_state([1.0, 2.0], 0.0) === nothing, "a_finite_state_passes")
    b31_refused("F6", "a_state_that_is_not_finite_is_refused", () -> G.check_state([1.0, Inf], 0.5),
                "The state at time 0.5 is not finite: 1 of its 2 entries")
    made = G.failure_message(G.RunFailure("solve", 0.5, "x"))
    b31_check("F6", made == "The run failed at stage \"solve\", at time 0.5: x", "the_text_of_a_failure",
              string(made))
    b31_check("F6", G.failure_message(ErrorException("x")) === nothing, "another_exception_has_no_failure_text")
    return nothing
end

"F9: the refusals are not failures, and the run goes on."
function b65_refusals(case, freq)
    G = B31_G
    run = b62_fresh(case, freq, 0)
    held, problem = b62_held(run), run.prob
    for (what, f, fragment) in (
            ("a_name_nothing_has", () -> G.step_interval(run, ["modal", "zz"], "scalar", 1),
             "No indicator is registered"),
            ("a_reduction_nothing_has", () -> G.step_interval(run, ["modal"], "sum", 1), "The reduction is"),
            ("a_cadence_of_0", () -> G.step_interval(run, ["modal"], "scalar", 0), "The cadence is"),
            ("the_names_as_one_text", () -> G.step_interval(run, "modal", "scalar", 1),
             "The names are the one text"))
        err, message = b65_caught(f)
        text = err === nothing ? "(returned)" : b31_oneline(sprint(showerror, err))
        b31_check("F9", err !== nothing && message === nothing && occursin(fragment, text), what,
                  "is_refused_and_is_no_failure", text)
    end
    b31_check("F9", b62_held(run) == held && run.prob === problem && G.BROKEN_RUN[] === nothing,
              "the_refusals_left_the_run_whole", b62_held(run))
    b65_interval("after_the_refusals", run)
    return nothing
end

"F14: seconds an interval with both indicators at cadence 1. Take nothing from visit 1."
function b65_time(case, freq)
    for visit in 1:3
        run = b62_fresh(case, freq, 0)
        seconds = @elapsed B31_G.step_interval(run, B62_NAMES, "scalar", 1)
        b31_record("time", "both_at_cadence_1", "visit", visit, repr(seconds))
    end
    return nothing
end

function b65_main()
    G = B31_G
    spec = B31_MESHES[B65_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B65_CASES, B31_CASE)
    case = G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)
    built = G.build_mesh(case)
    G.start_run(built)

    b65_hand()
    for s in B65_SCENARIOS
        b65_scenario(case, freq, s)
    end
    b65_refusals(case, freq)
    b65_time(case, freq)
    return nothing
end

b31_record("b65_mode", B65_MODE)
b31_record("b65_mesh", B65_MESH)
b31_record("b62_control", B65_B62)
b31_record("b61_control", B65_B61)
if B65_MODE == "steps"
    isdir(joinpath(B65_CASES, B31_CASE)) || error("B65_CASES holds no $B31_CASE: \"$B65_CASES\"")
    b65_main()
    b65_close()
    b31_line("sequence_done")
end

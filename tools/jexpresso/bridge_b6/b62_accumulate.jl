# Bridge B6.2: the glue's `step_interval` with its accumulator, and `fold_errors`
# and the sampler beneath it.
#
# Plain Julia runs this file as its script (B62_MODE=steps, the default), or a
# Python host includes it for its reporter and makes the calls itself
# (B62_MODE=host; `b62_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B62_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), and B62_CASES is the bank's
# `cases` directory. B62_CONTROL is the lines file of this item's control
# (`b62_controls.py`) on the same mesh, from which the pinned digests of `acc`
# are read. B62_B61 is the lines file of B6.1's control on the same mesh, which
# pins each interval's final state.
#
# It includes `b61_step.jl` in that file's host mode, and through it B4.1's,
# B3.2's and B3.1's files, for their helpers. Every check here goes through
# `b31_check`, so one count of failures serves the files. Each interval is read
# by B6.1's own reporter, `b61_after`, which judges its A1, A2, A3 and A9: five
# checks an interval on the periodic mesh and four on the walled.
#
# Both hosts walk the same intervals, with the same labels. `P` is the element
# that holds B3.1's fixed point. Each line is one episode from a reset onto the
# base mesh, and n is the interval's step count:
#
#   the grid     at each of five states (L0; refine P, L1; refine P, an
#                interval, refine P, t1_L2; refine P twice, L2; refine P three
#                times, L3) and at each cadence 1, 7, n and n + 1: one
#                interval with `modal` and `face_jump` accumulated
#   L0_none      an interval with no name
#   L0_one_argument   an interval by the one-argument method
#   L0_per_variable   an interval at cadence 7 under `per_variable`
#   L0_first, L0_again   an interval with nothing accumulated, the refusals,
#                then a second interval with no round between, accumulated at
#                cadence 21
#
# The signals judged here (the B6 explanation file, B6.2, beat 1, section 7):
#
#   S1   `acc` has the control's digest, each indicator, at every interval of
#        the grid
#   S2   the sample count follows the rule (steps mode only: the adapter does
#        not return it)
#   S3   the run's solution after the interval has B6.1's digest, and the step
#        count and the time are B6.1's (B6.1's A1 and A2, by `b61_after`)
#   S4   no name, and the one-argument method: no `acc` and no sample
#   S5   the state after the interval (B6.1's A3, by `b61_after`)
#   S6   at a cadence of n or more `acc` is the elementwise maximum of
#        `compute_error` before and after, bit for bit
#   S7   refused, with the run as it was and its problem not posed again: a
#        cadence of 0, a cadence that is not an integer, a name that is not
#        registered, a reduction that is not registered, the names as one
#        text, a replaced run
#   S8   `per_variable` returns the control's digests, as `scalar` does; and
#        `fold_errors` on arrays made by hand with three variables
#   S9   a second interval with no round between, accumulated, is not refused,
#        and its `acc` at two samples is the maximum of the readings at its
#        own two ends
#   S14  the time of a call with both indicators at cadence 1, recorded
#
# After every interval the reporter prints B6.1's `interval` line and one
# `acc` line per indicator, alike in both hosts: the label, the cadence, the
# indicator, the element count, the least and the largest value and the
# digest.
#
# Checks declared, steps mode: 211 on the periodic mesh and 186 on the walled.
# In host mode this file judges 167 and 142, and the host adds its own.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using JexpressoGlue

const B62_MODE = get(ENV, "B62_MODE", "steps")
const B62_MESH = get(ENV, "B62_MESH", "")
const B62_CASES = get(ENV, "B62_CASES", "")
const B62_CONTROL = get(ENV, "B62_CONTROL", "")
const B62_B61 = get(ENV, "B62_B61", "")
B62_MODE in ("steps", "host") || error("B62_MODE must be steps or host; it is \"$B62_MODE\"")
B62_MESH in ("periodic", "walled") || error("B62_MESH must be periodic or walled; it is \"$B62_MESH\"")
isfile(B62_CONTROL) || error("B62_CONTROL names no file: \"$B62_CONTROL\"")
isfile(B62_B61) || error("B62_B61 names no file: \"$B62_B61\"")

# B6.1's file, and through it B4.1's, B3.2's and B3.1's: in host mode none of
# the four runs anything.
ENV["B61_MODE"] = "host"
ENV["B61_MESH"] = B62_MESH
ENV["B61_CASES"] = B62_CASES
ENV["B61_CONTROL"] = B62_B61
include(joinpath(@__DIR__, "b61_step.jl"))

const B62_NAMES = ["modal", "face_jump"]
# Sequence, state, the finest level of the interval, the refines at time 0,
# and whether an interval and one more refine follow them.
const B62_STATES = (("base", "L0", 0, 0, false), ("level1", "L1", 1, 1, false), ("level1", "t1_L2", 2, 1, true),
                    ("level2", "L2", 2, 2, false), ("level3", "L3", 3, 3, false))

# --- The control's pins ------------------------------------------------------------------

"The control's digests of `acc` by its callback route, by (sequence, state, cadence, indicator)."
function b62_read_pins(path)
    pins = Dict{Tuple{String,String,Int,String},String}()
    for text in eachline(path)
        fields = String.(split(text, '\t'))
        if fields[1] == "acc" && length(fields) == 11 && fields[4] == "callback"
            pins[(fields[2], fields[3], parse(Int, fields[5]), fields[6])] = fields[11]
        end
    end
    isempty(pins) && error("The control's lines file holds no acc line of the callback route.")
    return pins
end
const B62_PINS = b62_read_pins(B62_CONTROL)

# --- The reading of acc, for both hosts ----------------------------------------------------

"The rule's sample count for n steps at cadence c: the start, every c-th step, and the last."
b62_ruled(n, c) = 1 + div(n, c) + (n % c == 0 ? 0 : 1)

"The cadences an interval of n steps is walked at."
b62_cadences(n) = (1, 7, n, n + 1)

"Whether two arrays hold the same bits."
b62_same(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))

"""
One `acc` line from its figures, and, unless `signal` is empty, the check that
the digest is the control's for that state and cadence. A host hands in the
figures it read from its own array. Returns the digest.
"""
function b62_acc_report(label, sequence, state_name, cadence, name, count, least, largest, found, signal="S1")
    found = String(found)
    b31_line("acc", label, Int(cadence), String(name), Int(count), repr(Float64(least)), repr(Float64(largest)),
             found)
    if String(signal) != ""
        pin = get(B62_PINS, (String(sequence), String(state_name), Int(cadence), String(name)), "no pin")
        b31_check(String(signal), found == pin, label, String(name), "acc_has_the_control's_digest", found, pin)
    end
    return found
end

"The `acc` line and its check for a matrix the glue returned."
function b62_acc(label, sequence, state_name, cadence, name, matrix, signal="S1")
    values = Array{Float64}(matrix)
    return b62_acc_report(label, sequence, state_name, cadence, name, size(values, 1), minimum(values),
                          maximum(values), b61_digest(values), signal)
end

"What a refusal must leave: the run's problem, its segments, its time, its solution and the epoch, as text."
b62_held(run) = string(objectid(run.prob), " ", run.segments, " ", repr(run.time), " ", b61_digest(run.u), " ",
                       B31_G.mesh_epoch())

"For a host: the result line."
function b62_close()
    b31_line("result", "accumulate", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

# --- The sequence, in steps mode ---------------------------------------------------------------

"A reset onto the base mesh and `rounds` refines of the element at B3.1's fixed point."
function b62_fresh(case, freq, rounds)
    run = B31_G.reset_run(case; amr_freq=freq)
    for _ in 1:rounds
        b61_refine!(run)
    end
    return run
end

"""
One accumulated interval in steps mode: the reading before, the verb, B6.1's
reading after, then the `acc` lines with S1 (or `signal`), S2, and S6 at a
cadence of n or more. Returns the record.
"""
function b62_interval(label, run, level, sequence, state_name, cadence; reduction="scalar", signal="S1")
    kept = b61_before(run)
    n = kept.state.amr_freq * 2^level
    before = cadence >= n ? B31_G.compute_error(run, B62_NAMES, reduction) : nothing
    seconds = @elapsed record = B31_G.step_interval(run, B62_NAMES, reduction, cadence)
    b31_record("seconds", label, round(seconds; digits=4))
    b61_after(label, run, kept, record.time, record.n_substeps, level, sequence, state_name)
    for (name, matrix) in zip(B62_NAMES, record.acc)
        b62_acc(label, sequence, state_name, cadence, name, matrix, signal)
    end
    b31_check("S2", record.n_samples == b62_ruled(record.n_substeps, cadence) &&
              length(record.acc) == length(B62_NAMES), label, "the_sample_count_follows_the_rule",
              record.n_samples, b62_ruled(record.n_substeps, cadence))
    if before !== nothing
        after = B31_G.compute_error(run, B62_NAMES, reduction)
        b31_check("S6", all(b62_same(a, max.(x, y)) for (a, x, y) in zip(record.acc, before, after)), label,
                  "acc_is_the_maximum_of_the_two_end_readings")
    end
    return record
end

function b62_main()
    spec = B31_MESHES[B62_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B62_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)
    built = B31_G.build_mesh(case)
    B31_G.start_run(built)

    # --- The grid: five states, four cadences each ---
    for (sequence, state_name, level, rounds, later) in B62_STATES, cadence in b62_cadences(freq * 2^level)
        run = b62_fresh(case, freq, rounds)
        if later
            B31_G.step_interval(run)
            b61_refine!(run)
        end
        b62_interval(string(state_name, "_c", cadence), run, level, sequence, state_name, cadence)
    end

    # --- S4: no name, and the one-argument method ---
    run = b62_fresh(case, freq, 0)
    kept = b61_before(run)
    record = B31_G.step_interval(run, String[], "scalar", 1)
    b61_after("L0_none", run, kept, record.time, record.n_substeps, 0, "base", "L0")
    b31_check("S4", isempty(record.acc) && record.n_samples == 0, "L0_none", "no_acc_and_no_sample",
              length(record.acc), record.n_samples)
    run = b62_fresh(case, freq, 0)
    kept = b61_before(run)
    record = B31_G.step_interval(run)
    b61_after("L0_one_argument", run, kept, record.time, record.n_substeps, 0, "base", "L0")
    b31_check("S4", isempty(record.acc) && record.n_samples == 0, "L0_one_argument", "no_acc_and_no_sample",
              length(record.acc), record.n_samples)

    # --- S8: per_variable on this case, and the fold on arrays of three variables ---
    run = b62_fresh(case, freq, 0)
    b62_interval("L0_per_variable", run, 0, "base", "L0", 7; reduction="per_variable", signal="S8")
    replaced = run
    a = [1.0 5.0 2.0; 4.0 1.0 6.0; 0.0 0.0 0.0; 3.0 3.0 3.0]
    b = [2.0 4.0 2.0; 1.0 7.0 5.0; 0.0 1.0 0.0; 3.0 2.0 4.0]
    a0, b0 = copy(a), copy(b)
    folded = B31_G.fold_errors([a], [b])
    first_sample = B31_G.fold_errors(Matrix{Float64}[], [b])
    b31_check("S8", size(folded[1]) == (4, 3) && folded[1] == max.(a0, b0) && a == a0 && b == b0 &&
              folded[1] !== a && folded[1] !== b && first_sample[1] == b0 && first_sample[1] !== b,
              "fold_errors_on_three_variables", size(folded[1]))
    b31_refused("S8", "a_sample_of_another_size_is_refused", () -> B31_G.fold_errors([a], [b[1:2, :]]), "of size")

    # --- S7 and S9: the refusals on a run whose problem is stale, then a second interval ---
    run = b62_fresh(case, freq, 0)
    kept = b61_before(run)
    record = B31_G.step_interval(run)
    b61_after("L0_first", run, kept, record.time, record.n_substeps, 0, "base", "L0")
    held, problem = b62_held(run), run.prob
    b31_refused("S7", "a_cadence_of_zero_is_refused",
                () -> B31_G.step_interval(run, B62_NAMES, "scalar", 0), "The cadence is")
    b31_refused("S7", "a_cadence_that_is_not_an_integer_is_refused",
                () -> B31_G.step_interval(run, B62_NAMES, "scalar", 1.5), "The cadence is")
    b31_refused("S7", "a_name_that_is_not_registered_is_refused",
                () -> B31_G.step_interval(run, ["modal", "zz"], "scalar", 1), "No indicator is registered")
    b31_refused("S7", "a_reduction_that_is_not_registered_is_refused",
                () -> B31_G.step_interval(run, B62_NAMES, "sum", 1), "The reduction is")
    b31_refused("S7", "the_names_as_one_text_are_refused",
                () -> B31_G.step_interval(run, "modal", "scalar", 1), "the one text")
    b31_refused("S7", "a_replaced_run_is_refused",
                () -> B31_G.step_interval(replaced, B62_NAMES, "scalar", 1), "replaced by a later start")
    b31_check("S7", b62_held(run) == held && run.prob === problem, "the_refusals_changed_nothing", b62_held(run))

    before = B31_G.compute_error(run, B62_NAMES, "scalar")
    kept = b61_before(run)
    second = Ref{Any}(nothing)
    text = b31_thrown(() -> (second[] = B31_G.step_interval(run, B62_NAMES, "scalar", freq + 1)))
    b31_check("S9", text == "", "L0_again", "a_second_accumulated_interval_with_no_round_is_not_refused", text)
    if text == ""
        record = second[]
        b61_after("L0_again", run, kept, record.time, record.n_substeps, 0, "base", "t1_L0")
        for (name, matrix) in zip(B62_NAMES, record.acc)
            b62_acc("L0_again", "base", "t1_L0", freq + 1, name, matrix, "")
        end
        after = B31_G.compute_error(run, B62_NAMES, "scalar")
        b31_check("S9", record.n_samples == 2 &&
                  all(b62_same(m, max.(x, y)) for (m, x, y) in zip(record.acc, before, after)), "L0_again",
                  "acc_is_the_maximum_of_the_readings_at_its_own_two_ends", record.n_samples)
    end

    # --- S14: the time of a call, recorded. Take nothing from visit 1. ---
    run = b62_fresh(case, freq, 0)
    for visit in 1:3
        seconds = @elapsed B31_G.step_interval(run, B62_NAMES, "scalar", 1)
        b31_record("time", "both_at_cadence_1", "visit", visit, repr(seconds))
    end
    run = b62_fresh(case, freq, 0)
    for visit in 1:3
        seconds = @elapsed B31_G.step_interval(run)
        b31_record("time", "nothing_accumulated", "visit", visit, repr(seconds))
    end
    return nothing
end

b31_record("b62_mode", B62_MODE)
b31_record("b62_mesh", B62_MESH)
b31_record("control", B62_CONTROL)
b31_record("b61_control", B62_B61)
if B62_MODE == "steps"
    isdir(joinpath(B62_CASES, B31_CASE)) || error("B62_CASES holds no $B31_CASE: \"$B62_CASES\"")
    b62_main()
    b62_close()
    b31_line("sequence_done")
end

# Bridge B6.1: the glue's `step_interval`, with `repose!` and the one form of
# `solve` beneath it.
#
# Plain Julia runs this file as its script (B61_MODE=steps, the default), or a
# Python host includes it for its reporter and makes the calls itself
# (B61_MODE=host; `b61_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B61_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), B61_CASES is the bank's
# `cases` directory, and B61_CONTROL is the lines file of this item's control
# (`b61_controls.py`) on the same mesh, from which the pinned digests are
# read: the final state of each interval, and the two indicators after one.
#
# It includes `bridge_b4/b41_dry_run.jl` in that file's host mode, and through
# it B3.2's and B3.1's files, for their helpers. Every check here goes through
# `b31_check`, so one count of failures serves the files.
#
# Both hosts walk the same intervals. `P` is the element that holds B3.1's
# fixed point. Each line is one episode from a reset onto the base mesh:
#
#   L0, then L0_again      an interval, then a second with no round between
#   hold, L0_hold          a round of all HOLD, then an interval
#   refine P, L1, refine P, t1_L2
#                          an interval at level 1, a refine at time 0.5, an
#                          interval at level 2
#   refine P, hold, L1_hold
#   refine P twice, L2
#   refine P three times, L3
#
# The signals judged here (the B6 explanation file, B6.1, beat 1, section 7):
#
#   A1   `step_interval` reports amr_freq * 2^L steps, 20, 40, 80 and 160 at
#        levels 0 to 3, and the time one interval on, by bits; the step it
#        was handed followed the finest level
#   A2   after it the run's solution has the control's digest
#   A3   the state after it: the time moved by T; `mesh_epoch`, the element
#        count, the state's eight arrays, the step and the run's adapts as
#        they were; the run's segments one more
#   A4   a second interval with no round between is not refused
#   A5   a refine after an advance, then an interval: time 1.0, 80 steps, the
#        control's digest (judged by A1 and A2 at `t1_L2`)
#   A6   an interval after a round of all HOLD ends on the bits of the same
#        interval with no round, at levels 0 and 1
#   A7   `compute_error` after an interval returns the control's digests for
#        `modal` and `face_jump`, and the largest `face_jump` is above 1e-10
#        of the solution's largest absolute value
#   A8   refused, with the run as it was: a replaced run, and a run at the
#        deck's end time, which one interval of 800 base steps reaches
#        (steps mode only)
#   A9   on the periodic mesh the mass moves by at most 1e-12 relative across
#        an interval; on the walled mesh it is a record
#
# After every interval the reporter prints one `interval` line, alike in both
# hosts: the label, the time, the step count, the solution's digest, the
# epoch, the element count and the run's adapts and segments.
#
# Checks declared, steps mode: 53 on the periodic mesh and 45 on the walled.
# In host mode this file judges 40 and 32, and the host adds its own.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using JexpressoGlue
using SHA

const B61_MODE = get(ENV, "B61_MODE", "steps")
const B61_MESH = get(ENV, "B61_MESH", "")
const B61_CASES = get(ENV, "B61_CASES", "")
const B61_CONTROL = get(ENV, "B61_CONTROL", "")
B61_MODE in ("steps", "host") || error("B61_MODE must be steps or host; it is \"$B61_MODE\"")
B61_MESH in ("periodic", "walled") || error("B61_MESH must be periodic or walled; it is \"$B61_MESH\"")
isfile(B61_CONTROL) || error("B61_CONTROL names no file: \"$B61_CONTROL\"")

# B4.1's file, and through it B3.2's and B3.1's: in host mode none of the
# three runs anything.
ENV["B41_MODE"] = "host"
ENV["B41_MESH"] = B61_MESH
ENV["B41_CASES"] = B61_CASES
include(joinpath(@__DIR__, "..", "bridge_b4", "b41_dry_run.jl"))

const B61_NAMES = ["modal", "face_jump"]
# Declared before the first run: the mass across an interval on the periodic
# mesh, relative, and the largest face jump of a live solution against the
# solution's largest absolute value.
const B61_MASS = 1.0e-12
const B61_FLOOR = 1.0e-10

# --- The control's pins ------------------------------------------------------------------

"""
The control's digests: each state's final solution, by (sequence, state), from
its `solve` lines on the held problem in the one form, and the indicators the
adapter returned after an advance, by (sequence, label, indicator), from its
`read` lines on the run.
"""
function b61_read_pins(path)
    states = Dict{Tuple{String,String},String}()
    reads = Dict{Tuple{String,String,String},String}()
    for text in eachline(path)
        fields = String.(split(text, '\t'))
        if fields[1] == "solve" && length(fields) >= 7 && fields[4] == "held" && fields[5] == "one"
            at = findfirst(==("digest"), fields)
            at === nothing || (states[(fields[2], fields[3])] = fields[at + 1])
        elseif fields[1] == "read" && length(fields) == 10 && fields[4] == "run"
            reads[(fields[2], fields[3], fields[5])] = fields[10]
        end
    end
    for key in (("base", "L0"), ("base", "t1_L0"), ("level1", "L1"), ("level1", "t1_L2"), ("level2", "L2"),
                ("level3", "L3"))
        haskey(states, key) || error("The control's lines file holds no final state for $key.")
    end
    for key in (("base", "first_advance"), ("level1", "second_interval")), name in B61_NAMES
        haskey(reads, (key..., name)) || error("The control's lines file holds no reading of $name for $key.")
    end
    return states, reads
end
const B61_STATES, B61_READS = b61_read_pins(B61_CONTROL)

"The first sixteen hex digits of SHA-256 over an array's bytes: the control's digest."
b61_digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]

"The solution's largest absolute value, for a host."
b61_largest(run) = Float64(maximum(abs, run.u))

# --- The reading around an interval, for both hosts ----------------------------------------

"What an interval must leave or move, read before it."
b61_before(run) = (state=B31_G.mesh_state(run), adapts=run.adapts, segments=run.segments,
                   mass=Dict(B31_G.run_summary(run))["mass"], epoch=B31_G.mesh_epoch())

"""
    b61_after(label, run, kept, time, n_substeps, level, sequence, state_name)

The reading after one interval, for both hosts. `kept` is `b61_before`'s
reading, `time` and `n_substeps` what the verb or the adapter returned, `level`
the finest level the interval ran at, and `(sequence, state_name)` names the
control's final state it must equal. Prints the `interval` line, judges A1,
A2, A3 and A9, and returns the solution's digest.
"""
function b61_after(label, run, kept, time, n_substeps, level, sequence, state_name)
    after = B31_G.mesh_state(run)
    found = b61_digest(run.u)
    pin = get(B61_STATES, (String(sequence), String(state_name)), "no pin")
    time, n_substeps, level = Float64(time), Int(n_substeps), Int(level)
    b31_line("interval", label, "time", repr(time), "n_substeps", n_substeps, "digest", found,
             "epoch", after.mesh_epoch, "n_active", after.n_active, "adapts", run.adapts, "segments", run.segments)

    wanted = kept.state.amr_freq * 2^level
    b31_check("A1", n_substeps == wanted && time === kept.state.time + kept.state.interval_T && after.time === time,
              label, "the_step_count_and_the_time", n_substeps, "expected", wanted, repr(time), repr(after.time))
    b31_check("A1", Int(maximum(kept.state.level)) == level &&
              run.steps[end] === Float32(kept.state.dt_base / 2.0^level), label,
              "the_step_followed_the_finest_level", repr(Float64(run.steps[end])))
    b31_check("A2", found == pin, label, "the_solution_has_the_control's_digest", found, pin)

    same = count(name -> b31_hash(getfield(after, name)) == b31_hash(getfield(kept.state, name)), B31_ARRAYS)
    b31_check("A3", after.mesh_epoch == kept.epoch && B31_G.mesh_epoch() == kept.epoch &&
              after.n_active == kept.state.n_active && same == length(B31_ARRAYS) &&
              after.dt_stable === kept.state.dt_stable && run.adapts == kept.adapts &&
              run.segments == kept.segments + 1, label, "the_epoch_the_mesh_and_the_counters",
              after.mesh_epoch, kept.epoch, "arrays", same, "adapts", run.adapts, "segments", run.segments)

    mass = Dict(B31_G.run_summary(run))["mass"]
    drift = abs(parse(Float64, mass) - parse(Float64, kept.mass)) / abs(parse(Float64, kept.mass))
    if B61_MESH == "periodic"
        b31_check("A9", drift <= B61_MASS, label, "mass_across_the_interval", repr(drift), mass)
    else
        b31_record("mass_across_the_interval", label, repr(drift), mass)
    end
    return found
end

"For a host: the result line."
function b61_close()
    b31_line("result", "step", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

# --- The sequence, in steps mode ---------------------------------------------------------------

"One interval in steps mode: the reading before, `step_interval`, the reading after. Returns the digest."
function b61_step(label, run, level, sequence, state_name)
    kept = b61_before(run)
    seconds = @elapsed record = B31_G.step_interval(run)
    b31_record("seconds", label, round(seconds; digits=4), "dt", repr(record.dt))
    return b61_after(label, run, kept, record.time, record.n_substeps, level, sequence, state_name)
end

"A7 in steps mode: the two indicators through `compute_error`, against the control's readings."
function b61_indicators(label, run, sequence, control_label)
    got = B31_G.compute_error(run, B61_NAMES, "scalar")
    for (name, matrix) in zip(B61_NAMES, got)
        found = b61_digest(matrix)
        pin = get(B61_READS, (sequence, control_label, name), "no pin")
        b31_line("reading", label, name, size(matrix, 1), repr(minimum(matrix)), repr(maximum(matrix)), found)
        b31_check("A7", found == pin, label, name, "the_digest_is_the_control's", found, pin)
    end
    largest = b61_largest(run)
    b31_check("A7", maximum(got[2]) > B61_FLOOR * largest, label, "the_largest_face_jump_is_above_node_noise",
              repr(maximum(got[2])), repr(B61_FLOOR * largest))
    return nothing
end

"A round that refines the element at B3.1's fixed point."
function b61_refine!(run)
    B31_G.apply_marks(run, b32_marks(B31_G.mesh_state(run), 0, B31_POINT => 1))
    return run
end

"A round of all HOLD."
function b61_hold!(run)
    B31_G.apply_marks(run, zeros(Int8, B31_G.mesh_state(run).n_active))
    return run
end

function b61_main()
    spec = B31_MESHES[B61_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B61_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)
    built = B31_G.build_mesh(case)
    B31_G.start_run(built)

    # --- The base mesh: an interval, then a second with no round between ---
    run = B31_G.reset_run(case; amr_freq=freq)
    base = b61_step("L0", run, 0, "base", "L0")
    b61_indicators("L0", run, "base", "first_advance")
    text = b31_thrown(() -> b61_step("L0_again", run, 0, "base", "t1_L0"))
    b31_check("A4", text == "", "L0_again", "a_second_interval_with_no_round_is_not_refused", text)

    # --- A round of all HOLD before the interval ---
    run = b61_hold!(B31_G.reset_run(case; amr_freq=freq))
    held = b61_step("L0_hold", run, 0, "base", "L0")
    b31_check("A6", held == base, "L0_hold", "the_bits_of_the_interval_with_no_round", held, base)

    # --- Level 1, then a refine after the advance ---
    run = b61_refine!(B31_G.reset_run(case; amr_freq=freq))
    one = b61_step("L1", run, 1, "level1", "L1")
    b61_refine!(run)
    b61_step("t1_L2", run, 2, "level1", "t1_L2")
    b61_indicators("t1_L2", run, "level1", "second_interval")

    run = b61_hold!(b61_refine!(B31_G.reset_run(case; amr_freq=freq)))
    held = b61_step("L1_hold", run, 1, "level1", "L1")
    b31_check("A6", held == one, "L1_hold", "the_bits_of_the_interval_with_no_round", held, one)

    # --- Levels 2 and 3 ---
    run = b61_refine!(b61_refine!(B31_G.reset_run(case; amr_freq=freq)))
    b61_step("L2", run, 2, "level2", "L2")
    replaced = run
    run = b61_refine!(b61_refine!(b61_refine!(B31_G.reset_run(case; amr_freq=freq))))
    b61_step("L3", run, 3, "level3", "L3")

    # --- A8: the refusals ---
    b31_refused("A8", "a_replaced_run_is_refused", () -> B31_G.step_interval(replaced), "replaced by a later start")
    tend = Float64(case.inputs[:tend])
    long = round(Int, tend / case.inputs[:Δt])
    run = B31_G.reset_run(case; amr_freq=long)
    record = B31_G.step_interval(run)
    b31_check("A8", record.time == tend && record.n_substeps == long && B31_G.finished(run),
              "one_interval_reaches_the_end_time", repr(record.time), record.n_substeps)
    held_problem, segments = run.prob, run.segments
    b31_refused("A8", "a_run_at_its_end_time_is_refused", () -> B31_G.step_interval(run),
                "reached the deck's end time")
    b31_check("A8", run.prob === held_problem && run.segments == segments && run.time == tend,
              "the_refusal_changed_nothing", run.segments)
    return nothing
end

b31_record("b61_mode", B61_MODE)
b31_record("b61_mesh", B61_MESH)
b31_record("control", B61_CONTROL)
if B61_MODE == "steps"
    isdir(joinpath(B61_CASES, B31_CASE)) || error("B61_CASES holds no $B31_CASE: \"$B61_CASES\"")
    b61_main()
    b61_close()
    b31_line("sequence_done")
end

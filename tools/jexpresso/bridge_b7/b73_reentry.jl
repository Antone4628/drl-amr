# Bridge B7.3: a second episode with the same parameters and level, compared
# with the first by bits, in one process.
#
# Plain Julia runs this file as its script (B73_MODE=steps, the default), or a
# Python host includes it for its reporters and makes the calls itself
# (B73_MODE=host; `b73_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B73_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (periodic, walled), and B73_CASES is the bank's
# `cases` directory. B73_B71 and B73_B72 are the lines files of
# `b71_controls.py` and `b72_controls.py` on the same mesh. The sets of six
# numbers are read from the first. The digest a reset should give and the
# digest its first interval should end on are read from both, the first for
# level 0 and the second for levels 1 to 3. This file holds no copy of the
# pulse.
#
# An episode is a reset, one interval, one round of marks and a second
# interval. Both intervals sample `modal`, `face_jump` and `true_error` at
# every step. The marks come from a fixed rule on the state (`b73_marks`), so
# two episodes that start alike are handed the same marks.
#
# The process runs 25 episodes:
#
#   a        each of the ten walks once. What each stage reads is kept.
#   other    one episode at 10 base steps an interval, with no round
#   b        the ten walks in reverse order, so each follows another walk
#   again1   two of the walks, each run twice in a row
#   again2
#
# Every stage of an episode after pass `a` is compared with the same stage of
# that walk in pass `a`, entry by entry, by bits.
#
# The `mixed` set is within three widths of the periodic x edge, where the
# case's initial condition is cut at the wrap (bridge roadmap B7.4). Its true
# error is compared with itself here and is not a reading of accuracy.
#
# The signals judged here (the B7 explanation file, B7.3, beat 1):
#
#   R1   the solution after the reset equals pass a's by bits, and pass a's
#        digest is the control's where a control holds the walk
#   R2   the state after the reset equals pass a's in every array and scalar
#        but `mesh_epoch`, which ends at the count of resets and rounds
#   R3   the first interval equals pass a's: its end time, step count, step,
#        mass, the three sampled fields and the state it ends on. Pass a's
#        end digest is the control's where a control holds the walk
#   R4   the round's report and the solution after it equal pass a's, and so
#        does the second interval
#   R6   the inputs and the run's counters after the reset equal pass a's,
#        and an episode ends with one adapt more than its level and two
#        segments
#   R7   the episode at 10 base steps an interval ends at time 0.25 in 20
#        steps
#
# R5 is that R1 to R4 hold in pass `b` and in both repeats. R8 is that this
# file's lines are equal in the two hosts, which the runner compares.
#
# Checks: 153 in steps mode. A host's own count is in `b73_adapter.py`.
#
# Lines, tab-separated: `check`, `record`, `episode` (pass, set, level,
# stage, the element count, the solution's digest, the state's digest, then
# what the stage adds), `other` (the element count, the end time, the steps,
# the end's digest), then `result reentry` and `sequence_done`.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B73_G = JexpressoGlue
const B73_CASE = "advection2d_dg_bridge"
# Git's tree hash of the case directory and git's blob hash of each mesh
# file. Written here and not read from the glue.
const B73_TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
const B73_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
)
# The deck's base step in time units, and base steps per remesh interval: the
# deck's own count and the count of the one episode that uses another.
const B73_DT = 0.025
const B73_FREQ = 20
const B73_OTHER_FREQ = 10
# The fields sampled at every step of an interval, in the order asked.
const B73_NAMES = ["modal", "face_jump", "true_error"]
# The walks, each a set of the six numbers and a level.
const B73_WALKS = [("default", 0), ("hat", 0), ("default", 1), ("hat", 1), ("mixed", 1),
                   ("default", 2), ("hat", 2), ("mixed", 2), ("default", 3), ("hat", 3)]
# The walks run twice in a row after pass b.
const B73_REPEATS = [("default", 1), ("hat", 3)]
# Resets in the process, and rounds: every episode but the one at another
# interval has one round.
const B73_EPISODES = 2 * length(B73_WALKS) + 1 + 2 * length(B73_REPEATS)
const B73_ROUNDS = B73_EPISODES - 1
const B73_MODE = get(ENV, "B73_MODE", "steps")
const B73_MESH = get(ENV, "B73_MESH", "")
const B73_CASES = get(ENV, "B73_CASES", "")
const B73_B71 = get(ENV, "B73_B71", "")
const B73_B72 = get(ENV, "B73_B72", "")
const B73_FAILED = Ref(0)

b73_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b73_record(key, values...) = b73_line("record", key, values...)
b73_digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]

function b73_check(signal, ok, detail...)
    ok || (B73_FAILED[] += 1)
    b73_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end

"""
What the two controls printed on this mesh: each set's six numbers, and for
each walk a control holds, the digest of the solution after its reset and the
digest of the state its first interval ends on. Level 0 is read from
`b71_controls.py`'s `pulse` and `solve` lines and levels 1 to 3 from
`b72_controls.py`'s `field` and `solve` lines.
"""
function b73_read_controls(b71, b72)
    numbers = Dict{String,Vector{Float64}}()
    resets = Dict{Tuple{String,Int},String}()
    ends = Dict{Tuple{String,Int},String}()
    for text in eachline(b71)
        fields = split(text, '\t')
        if fields[1] == "pulse" && length(fields) == 12
            numbers[String(fields[2])] = [parse(Float64, f) for f in fields[3:8]]
            resets[(String(fields[2]), 0)] = String(fields[9])
        elseif fields[1] == "solve" && length(fields) == 6
            ends[(String(fields[2]), 0)] = String(fields[6])
        end
    end
    for text in eachline(b72)
        fields = split(text, '\t')
        if fields[1] == "field" && length(fields) == 9
            resets[(String(fields[2]), parse(Int, fields[3]))] = String(fields[4])
        elseif fields[1] == "solve" && length(fields) == 7
            ends[(String(fields[2]), parse(Int, fields[3]))] = String(fields[7])
        end
    end
    return (numbers=numbers, resets=resets, ends=ends)
end

const B73_PINS = Ref{Any}(nothing)

"The controls' lines, read once."
function b73_pins()
    B73_PINS[] === nothing && (B73_PINS[] = b73_read_controls(B73_B71, B73_B72))
    return B73_PINS[]
end

"For a host: the walks in order, each as a set's name, a tab and a level."
b73_walks() = [string(set, '\t', level) for (set, level) in B73_WALKS]
"For a host: the walks run twice in a row, in the same form."
b73_repeats() = [string(set, '\t', level) for (set, level) in B73_REPEATS]
"For a host: one set's six numbers."
b73_numbers(set) = copy(b73_pins().numbers[String(set)])

"Whether two values are the same by bits: arrays entry by entry, texts by content, anything else by `===`."
b73_same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
b73_same(a::AbstractString, b::AbstractString) = a == b
b73_same(a, b) = a === b

"The names of the entries that differ between two readings of one stage."
function b73_differing(kept, now)
    length(kept) == length(now) || return ["(the two readings hold different entries)"]
    return String[a.first for (a, b) in zip(kept, now) if !(a.first == b.first && b73_same(a.second, b.second))]
end

"A state's arrays and scalars by name, without `mesh_epoch`, which counts the process's resets and rounds."
function b73_state_entries(state)
    return Pair{String,Any}[
        "level" => state.level, "neighbors" => state.neighbors, "neighbor_wrap" => state.neighbor_wrap,
        "family" => state.family, "can_refine" => state.can_refine, "can_coarsen" => state.can_coarsen,
        "centroid" => state.centroid, "h" => state.h, "n_active" => state.n_active,
        "max_level" => state.max_level, "time" => state.time, "interval_T" => state.interval_T,
        "dt_base" => state.dt_base, "amr_freq" => state.amr_freq, "dt_stable" => state.dt_stable,
        "domain_lo" => state.domain_lo, "domain_hi" => state.domain_hi, "periodic" => state.periodic,
    ]
end

"One digest of a state's entries, every value read as Float64, in the order of `b73_state_entries`."
function b73_state_digest(entries)
    flat = Float64[]
    for entry in entries
        value = entry.second
        value isa AbstractArray ? append!(flat, Float64.(vec(value))) : push!(flat, Float64(value))
    end
    return b73_digest(flat)
end

# What pass a read at each stage of each walk, by (set, level, stage).
const B73_KEPT = Dict{Tuple{String,Int,String},Vector{Pair{String,Any}}}()
# `mesh_epoch` before the first reset, and the inputs' key count after it.
const B73_EPOCH0 = Ref(-1)
const B73_INPUTS0 = Ref(-1)
# The state read before a round, and the report made from it after the round.
const B73_BEFORE = Ref{Any}(nothing)
const B73_REPORT = Ref{Any}(nothing)

"""
    b73_against(signal, tag, set, level, stage, entries)

Compare one stage's entries with pass a's for the same walk (one check), or
keep them when the pass is `a` (no check).
"""
function b73_against(signal, tag, set, level, stage, entries)
    key = (set, level, stage)
    if tag == "a"
        B73_KEPT[key] = entries
        return true
    end
    differing = haskey(B73_KEPT, key) ? b73_differing(B73_KEPT[key], entries) : ["(pass a kept no such stage)"]
    return b73_check(signal, isempty(differing), tag, set, level, stage, "equal_to_pass_a_by_bits",
                     isempty(differing) ? "-" : join(differing, ","))
end

"""
    b73_reset(tag, set, level, run)

A run just reset to `level` with `set`. In every pass, one check of the
run's counters and the mesh. In pass `a`, one check against the control's
digest where a control holds the walk. In a later pass, three checks against
pass a: the solution (R1), the state (R2), and the inputs with the run's
counters (R6).
"""
function b73_reset(tag, set, level, run)
    tag, set, level = String(tag), String(set), Int(level)
    inputs = run.built.case.inputs
    if B73_EPOCH0[] < 0
        B73_EPOCH0[] = B73_G.mesh_epoch() - 1
        B73_INPUTS0[] = length(inputs)
    end
    state = B73_G.mesh_state(run)
    solution = copy(run.u)
    found = b73_digest(solution)
    entries = b73_state_entries(state)
    held = Pair{String,Any}[
        "inputs" => length(inputs), "amr_freq" => inputs[:amr_freq], "ic" => inputs[B73_G.IC_KEY],
        "adapts" => run.adapts, "segments" => run.segments, "steps" => length(run.steps),
        "frame" => run.frame[],
    ]
    b73_line("episode", tag, set, level, "reset", state.n_active, found, b73_state_digest(entries))
    b73_check("R6", run.adapts == level && run.segments == 0 && state.time == 0.0 && all(==(level), state.level),
              tag, set, level, "reset", "as_many_adapts_as_levels_and_no_segment", run.adapts, run.segments)
    pins = b73_pins()
    if tag == "a" && haskey(pins.resets, (set, level))
        b73_check("R1", found == pins.resets[(set, level)], tag, set, level, "reset",
                  "the_solution_is_the_control's", found, pins.resets[(set, level)])
    end
    b73_against("R1", tag, set, level, "reset_solution", Pair{String,Any}["solution" => solution])
    b73_against("R2", tag, set, level, "reset_state", entries)
    b73_against("R6", tag, set, level, "reset_inputs_and_counters", held)
    return found
end

"""
    b73_interval(tag, set, level, k, run, time, steps, mass, modal, face_jump, true_error)

A run after interval `k` of an episode, 1 or 2. `time`, `steps` and `mass`
are the interval's own report, and the last three are digests of the three
sampled fields. In pass `a`, one check of the first interval against the
control's digest where a control holds the walk. In a later pass, one check
against pass a (R3 for the first interval, R4 for the second).
"""
function b73_interval(tag, set, level, k, run, time, steps, mass, modal, face_jump, true_error)
    tag, set, level, k = String(tag), String(set), Int(level), Int(k)
    stage = string("interval", k)
    state = B73_G.mesh_state(run)
    solution = copy(run.u)
    found = b73_digest(solution)
    entries = vcat(Pair{String,Any}[
        "solution" => solution, "end_time" => Float64(time), "run_time" => run.time, "steps" => Int(steps),
        "step" => Float64(run.steps[end]), "mass" => Float64(mass), "modal" => String(modal),
        "face_jump" => String(face_jump), "true_error" => String(true_error),
    ], b73_state_entries(state))
    b73_line("episode", tag, set, level, stage, state.n_active, found, b73_state_digest(b73_state_entries(state)),
             repr(Float64(time)), Int(steps), repr(Float64(mass)), String(modal), String(face_jump),
             String(true_error))
    pins = b73_pins()
    if tag == "a" && k == 1 && haskey(pins.ends, (set, level))
        b73_check("R3", found == pins.ends[(set, level)] && Int(steps) == B73_FREQ * 2^level &&
                  Float64(time) === B73_FREQ * B73_DT, tag, set, level, stage,
                  "the_interval_ends_on_the_control's_digest", found, pins.ends[(set, level)], Int(steps))
    end
    b73_against(k == 1 ? "R3" : "R4", tag, set, level, stage, entries)
    return found
end

"""
    b73_marks(run)

One round of marks from a fixed rule on the run's state, as a fresh
`Vector{Int8}`: REFINE at every position p with p % 5 == 2 that can refine,
then COARSEN on the four members of the last element's family where it can
coarsen. Equal states give equal marks.
"""
function b73_marks(run)
    state = B73_G.mesh_state(run)
    n = state.n_active
    marks = zeros(Int8, n)
    for p in 0:(n - 1)
        (p % 5 == 2 && state.can_refine[p + 1]) && (marks[p + 1] = Int8(1))
    end
    if state.can_coarsen[n]
        for c in 1:4
            marks[Int(state.family[n, c]) + 1] = Int8(-1)
        end
    end
    return marks
end

"Keep the state of a run that is about to take a round, for the round's report."
function b73_before(run)
    B73_BEFORE[] = B73_G.mesh_state(run)
    return nothing
end

"The report of the last round `b73_round` read."
b73_last_report() = B73_REPORT[]

"""
    b73_round(tag, set, level, run)

A run just after a round, with `b73_before` called just before it. The
report is made here from the two states. In a later pass than `a`, one check
against pass a (R4): the solution, the report's three arrays and the state.
"""
function b73_round(tag, set, level, run)
    tag, set, level = String(tag), String(set), Int(level)
    state = B73_G.mesh_state(run)
    report = B73_G.adapt_report(B73_BEFORE[], state)
    B73_REPORT[] = report
    solution = copy(run.u)
    found = b73_digest(solution)
    entries = vcat(Pair{String,Any}[
        "solution" => solution, "realized" => report.realized, "new_to_old" => report.new_to_old,
        "new_kind" => report.new_kind,
    ], b73_state_entries(state))
    b73_line("episode", tag, set, level, "round", state.n_active, found,
             b73_state_digest(b73_state_entries(state)), "refined", count(==(Int8(1)), report.realized),
             "coarsened", count(==(Int8(-1)), report.realized))
    b73_against("R4", tag, set, level, "round", entries)
    return found
end

"""
    b73_end(tag, set, level, run)

A run at the end of an episode (one check): one adapt more than its level,
two segments and two steps handed to the solver.
"""
function b73_end(tag, set, level, run)
    tag, set, level = String(tag), String(set), Int(level)
    return b73_check("R6", run.adapts == level + 1 && run.segments == 2 && length(run.steps) == 2,
                     tag, set, level, "end", "one_round_and_two_segments", run.adapts, run.segments)
end

"""
    b73_other(run, time, steps)

A run reset to level 1 at `B73_OTHER_FREQ` base steps an interval and
advanced one interval (one check, R7): it ends at 10 base steps of time, in
twice that many solver steps.
"""
function b73_other(run, time, steps)
    state = B73_G.mesh_state(run)
    inputs = run.built.case.inputs
    b73_line("other", state.n_active, repr(Float64(time)), Int(steps), b73_digest(run.u))
    return b73_check("R7", Float64(time) === B73_OTHER_FREQ * B73_DT && state.time === Float64(time) &&
                     Int(steps) == 2 * B73_OTHER_FREQ && state.amr_freq == B73_OTHER_FREQ &&
                     inputs[:amr_freq] == B73_OTHER_FREQ, "other", "a_shorter_interval_ends_where_it_should",
                     repr(Float64(time)), Int(steps), state.amr_freq)
end

"""
    b73_finish(run)

The process after its last episode (two checks): the inputs hold as many
keys as after the first reset (R6), and `mesh_epoch` has risen by one per
reset and one per round (R2).
"""
function b73_finish(run)
    inputs = run.built.case.inputs
    b73_check("R6", length(inputs) == B73_INPUTS0[], "finish", "the_inputs_hold_as_many_keys_as_after_the_first_reset",
              length(inputs), B73_INPUTS0[])
    wanted = B73_EPOCH0[] + B73_EPISODES + B73_ROUNDS
    b73_check("R2", B73_G.mesh_epoch() == wanted, "finish", "mesh_epoch_counts_the_resets_and_the_rounds",
              B73_G.mesh_epoch(), wanted)
    return nothing
end

"For a host: the result line."
function b73_close()
    b73_line("result", "reentry", B73_FAILED[] == 0 ? "OK" : "FAIL", B73_FAILED[])
    return B73_FAILED[]
end

"One whole episode through the glue, every stage reported."
function b73_episode(case, tag, set, level)
    run = B73_G.reset_run(case; amr_freq=B73_FREQ, ic=b73_numbers(set), initial_level=level)
    b73_reset(tag, set, level, run)
    for k in 1:2
        record = B73_G.step_interval(run, B73_NAMES, "scalar", 1)
        b73_interval(tag, set, level, k, run, record.time, record.n_substeps, record.mass[1],
                     b73_digest(record.acc[1]), b73_digest(record.acc[2]), b73_digest(record.acc[3]))
        if k == 1
            b73_before(run)
            B73_G.apply_marks(run, b73_marks(run))
            b73_round(tag, set, level, run)
        end
    end
    b73_end(tag, set, level, run)
    return run
end

function b73_main()
    spec = B73_MESHES[B73_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B73_CASES, B73_CASE)
    case = B73_G.load_case(directory; equations="AdvDiff", expected_tree=B73_TREE, expected_mesh_blob=spec.blob)
    b73_record("mesh_file", case.mesh_file)
    B73_G.start_run(B73_G.build_mesh(case))
    pins = b73_pins()
    b73_record("walks", length(B73_WALKS), "held_by_a_control", count(w -> haskey(pins.resets, w), B73_WALKS))

    # --- Pass a: every walk once ---
    for (set, level) in B73_WALKS
        b73_episode(case, "a", set, level)
    end

    # --- One episode at another interval, with no round ---
    run = B73_G.reset_run(case; amr_freq=B73_OTHER_FREQ, ic=b73_numbers("default"), initial_level=1)
    record = B73_G.step_interval(run)
    b73_other(run, record.time, record.n_substeps)

    # --- Pass b: the walks in reverse order ---
    for (set, level) in reverse(B73_WALKS)
        b73_episode(case, "b", set, level)
    end

    # --- Two walks, each twice in a row ---
    for (set, level) in B73_REPEATS, tag in ("again1", "again2")
        run = b73_episode(case, tag, set, level)
    end
    b73_finish(run)
    return nothing
end

b73_record("julia", VERSION)
b73_record("cwd", pwd())
b73_record("active_project", Base.active_project())
b73_record("mode", B73_MODE)
b73_record("mesh", B73_MESH)
b73_record("cases", B73_CASES)
b73_record("b71", B73_B71)
b73_record("b72", B73_B72)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b73_record("env", variable, get(ENV, variable, "(unset)"))
end
B73_MODE in ("steps", "host") || error("B73_MODE must be steps or host; it is \"$B73_MODE\"")
haskey(B73_MESHES, B73_MESH) || error("B73_MESH must be periodic or walled; it is \"$B73_MESH\"")
isfile(B73_B71) || error("B73_B71 is not a file: \"$B73_B71\"")
isfile(B73_B72) || error("B73_B72 is not a file: \"$B73_B72\"")
if B73_MODE == "steps"
    isdir(joinpath(B73_CASES, B73_CASE)) || error("B73_CASES holds no $B73_CASE: \"$B73_CASES\"")
    b73_main()
    b73_close()
    b73_line("sequence_done")
end

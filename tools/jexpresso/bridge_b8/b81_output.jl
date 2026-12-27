# Bridge B8.1: a run with output off writes nothing, and its states are the
# states of the same run with output on, by bits.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path.
# The process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# B81_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (periodic, walled), and B81_CASES is the bank's
# `cases` directory. B81_CONTROL is the lines file of `b81_controls.py` on the
# same mesh: its `interval` lines hold the digest each pinned interval ends on
# with output on.
#
# The process, in order. Every run before the "on" pass has output off.
#
#   start    the load, then a first start with output off
#   pins     five intervals with nothing sampled, each set beside the
#            control's digest: amr_freq 20, 10 (two intervals) and 30 at
#            level 0, and 30 at level 1
#   refuse   an `output` that is not a Boolean, to `start_run` and `reset_run`
#   failure  a state made not finite by hand, the failure it gives, and the
#            reset after it
#   off      each of six walks once. What each stage reads is kept.
#   on       the same walks with output on, each stage compared with the
#            "off" pass entry by entry, by bits
#   last     one more episode with output off, which must leave every file
#            the "on" pass wrote as it was
#
# A walk is a set of the case's six numbers and a level. An episode is a
# reset, one interval, one round of marks and a second interval. Both
# intervals sample `modal`, `face_jump` and `true_error` at every step. The
# marks come from a fixed rule on the state (`b81_marks`, bridge B7.3's rule),
# so two episodes that start alike are handed the same marks.
#
# The signals judged here (the B8 explanation file, B8.1, beat 1):
#
#   O2   with output off the output directory holds the deck's copy alone,
#        after the first start and after every episode
#   O3   every stage of an episode with output on equals the same stage with
#        output off: the reset's solution and state, each interval's record
#        and the state it ends on, the round's report
#   O5   a pinned interval with output off ends on the control's digest, in
#        the control's steps, at amr_freq 30 too, where an output time falls
#        inside the interval
#   O6   is part of O3: the intervals sample all three fields at every step
#   O8   `start_run` and `reset_run` refuse an `output` that is not a
#        Boolean, with nothing changed
#   O9   a failure with output off is a `RunFailure`, the reset after it ends
#        its interval on the control's digest, and nothing is written
#   O11  an episode with output on leaves `simulation.pvd` and frames 1 to 3,
#        and an episode with output off after it touches none of them
#
# Checks: 54.
#
# Lines, tab-separated: `check`, `record`, `pin` (label, the end time, the
# steps, the end's digest), `episode` (pass, set, level, stage, the element
# count, the solution's digest, then what the stage adds), then `result
# output` and `sequence_done`. A `record interval_s` line holds an interval's
# seconds, which are recorded and not judged.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B81_G = JexpressoGlue
const B81_CASE = "advection2d_dg_bridge"
# Git's tree hash of the case directory and git's blob hash of each mesh
# file. Written here and not read from the glue.
const B81_TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
const B81_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
)
# Base steps per remesh interval: the deck's own count.
const B81_FREQ = 20
# The case's six numbers, in the order of its table: xc, yc, sx, sy, A, hat.
const B81_SETS = Dict("default" => [0.0, 8.0, 1.0, 1.0, 1.0, 0.0], "hat" => [0.0, 8.0, 1.0, 1.0, 1.0, 1.0])
const B81_WALKS = [("default", 0), ("hat", 0), ("default", 1), ("hat", 1), ("default", 2), ("default", 3)]
# The fields sampled at every step of an interval, in the order asked.
const B81_NAMES = ["modal", "face_jump", "true_error"]
# The pinned intervals: the control's label, base steps per interval, the
# level, and whether the interval follows a reset or the interval before it.
const B81_PINNED = [("freq20", 20, 0, true), ("freq10_a", 10, 0, true), ("freq10_b", 10, 0, false),
                    ("freq30_L0", 30, 0, true), ("freq30_L1", 30, 1, true)]
const B81_DECK = "user_inputs.jl"
# What an episode with output on leaves: the deck's copy, the .pvd file, frame
# 1, and frames 2 and 3 with their checkpoints.
const B81_ON_FILES = sort([B81_DECK, "simulation.pvd", "iter_1.pvtu", "iter_1/iter_1_1.vtu",
                           "iter_2.pvtu", "iter_2/iter_2_1.vtu", "iter_2/iter_2.p4est",
                           "iter_3.pvtu", "iter_3/iter_3_1.vtu", "iter_3/iter_3.p4est"])
const B81_MESH = get(ENV, "B81_MESH", "")
const B81_CASES = get(ENV, "B81_CASES", "")
const B81_CONTROL = get(ENV, "B81_CONTROL", "")
const B81_FAILED = Ref(0)

b81_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b81_record(key, values...) = b81_line("record", key, values...)
b81_digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]

function b81_check(signal, ok, detail...)
    ok || (B81_FAILED[] += 1)
    b81_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end

"The control's pinned intervals by label: the end time, the steps and the end's digest."
function b81_read_control(path)
    pins = Dict{String,Tuple{Float64,Int,String}}()
    for text in eachline(path)
        fields = split(text, '\t')
        if fields[1] == "interval" && length(fields) == 5
            pins[String(fields[2])] = (parse(Float64, fields[3]), parse(Int, fields[4]), String(fields[5]))
        end
    end
    return pins
end

"Every file under `root` by its path relative to it: its size, its modification time and the SHA-256 of its bytes."
function b81_listing(root)
    found = Dict{String,Tuple{Int,Float64,String}}()
    for (folder, _, names) in walkdir(root), name in names
        path = joinpath(folder, name)
        found[relpath(path, root)] = (filesize(path), mtime(path), bytes2hex(sha256(read(path))))
    end
    return found
end

b81_names(listing) = sort(collect(keys(listing)))

"Whether two values are the same by bits: arrays entry by entry, texts by content, anything else by `===`."
b81_same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
b81_same(a::AbstractString, b::AbstractString) = a == b
b81_same(a, b) = a === b

"A state's arrays and scalars by name, without `mesh_epoch`, which counts the process's resets and rounds."
function b81_state_entries(state)
    return Pair{String,Any}[
        "level" => state.level, "neighbors" => state.neighbors, "neighbor_wrap" => state.neighbor_wrap,
        "family" => state.family, "can_refine" => state.can_refine, "can_coarsen" => state.can_coarsen,
        "centroid" => state.centroid, "h" => state.h, "n_active" => state.n_active,
        "max_level" => state.max_level, "time" => state.time, "interval_T" => state.interval_T,
        "dt_base" => state.dt_base, "amr_freq" => state.amr_freq, "dt_stable" => state.dt_stable,
        "domain_lo" => state.domain_lo, "domain_hi" => state.domain_hi, "periodic" => state.periodic,
    ]
end

# What the "off" pass read at each stage of each walk, by (set, level, stage).
const B81_KEPT = Dict{Tuple{String,Int,String},Vector{Pair{String,Any}}}()

"""
    b81_against(tag, set, level, stage, entries)

Keep one stage's entries when the pass is `off` (no check), or compare them
with the "off" pass's for the same walk (one check, O3).
"""
function b81_against(tag, set, level, stage, entries)
    key = (set, level, stage)
    if tag == "off"
        B81_KEPT[key] = entries
        return true
    end
    kept = get(B81_KEPT, key, Pair{String,Any}[])
    differing = length(kept) == length(entries) ?
        String[a.first for (a, b) in zip(kept, entries) if !(a.first == b.first && b81_same(a.second, b.second))] :
        ["(the two passes hold different entries)"]
    return b81_check("O3", isempty(differing), tag, set, level, stage, "equal_to_the_off_pass_by_bits",
                     isempty(differing) ? "-" : join(differing, ","))
end

"""
    b81_marks(run)

One round of marks from a fixed rule on the run's state, as a fresh
`Vector{Int8}`: REFINE at every position p with p % 5 == 2 that can refine,
then COARSEN on the four members of the last element's family where it can
coarsen. Equal states give equal marks.
"""
function b81_marks(run)
    state = B81_G.mesh_state(run)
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

"One interval with all three fields sampled at every step: its entries, and a line."
function b81_interval(tag, set, level, k, run)
    seconds = @elapsed record = B81_G.step_interval(run, B81_NAMES, "scalar", 1)
    state = B81_G.mesh_state(run)
    solution = copy(run.u)
    b81_line("episode", tag, set, level, string("interval", k), state.n_active, b81_digest(solution),
             repr(record.time), record.n_substeps, record.n_samples, repr(record.mass[1]),
             b81_digest(record.acc[1]), b81_digest(record.acc[2]), b81_digest(record.acc[3]))
    b81_record("interval_s", tag, set, level, k, round(seconds; digits=4))
    return vcat(Pair{String,Any}[
        "solution" => solution, "time" => record.time, "n_substeps" => record.n_substeps, "dt" => record.dt,
        "n_samples" => record.n_samples, "mass" => record.mass, "modal" => record.acc[1],
        "face_jump" => record.acc[2], "true_error" => record.acc[3],
    ], b81_state_entries(state))
end

"""
    b81_episode(case, directory, tag, set, level)

One whole episode through the glue, with output on when `tag` is `on`. In
the "off" pass, one check (O2): the output directory holds the deck's copy
alone. In the "on" pass, six checks: five stages against the "off" pass (O3)
and the files the episode leaves (O11).
"""
function b81_episode(case, directory, tag, set, level)
    on = tag == "on"
    run = B81_G.reset_run(case; amr_freq=B81_FREQ, ic=B81_SETS[set], initial_level=level, output=on)
    state = B81_G.mesh_state(run)
    solution = copy(run.u)
    b81_line("episode", tag, set, level, "reset", state.n_active, b81_digest(solution))
    b81_against(tag, set, level, "reset_solution", Pair{String,Any}["solution" => solution])
    b81_against(tag, set, level, "reset_state", b81_state_entries(state))
    b81_against(tag, set, level, "interval1", b81_interval(tag, set, level, 1, run))

    before = B81_G.mesh_state(run)
    B81_G.apply_marks(run, b81_marks(run))
    state = B81_G.mesh_state(run)
    report = B81_G.adapt_report(before, state)
    solution = copy(run.u)
    b81_line("episode", tag, set, level, "round", state.n_active, b81_digest(solution),
             "refined", count(==(Int8(1)), report.realized), "coarsened", count(==(Int8(-1)), report.realized))
    b81_against(tag, set, level, "round", vcat(Pair{String,Any}[
        "solution" => solution, "realized" => report.realized, "new_to_old" => report.new_to_old,
        "new_kind" => report.new_kind,
    ], b81_state_entries(state)))
    b81_against(tag, set, level, "interval2", b81_interval(tag, set, level, 2, run))

    names = b81_names(b81_listing(directory))
    if on
        b81_check("O11", run.output && names == B81_ON_FILES, tag, set, level, "files",
                  "the_pvd_and_frames_1_to_3", join(names, ","))
    else
        b81_check("O2", !run.output && names == [B81_DECK], tag, set, level, "files",
                  "the_decks_copy_alone", join(names, ","))
    end
    return run
end

function b81_main()
    spec = B81_MESHES[B81_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    pins = b81_read_control(B81_CONTROL)
    case = B81_G.load_case(joinpath(B81_CASES, B81_CASE); equations="AdvDiff", expected_tree=B81_TREE,
                           expected_mesh_blob=spec.blob)
    b81_record("mesh_file", case.mesh_file)
    directory = abspath(case.output_dir)
    b81_record("output_dir", directory)

    # --- The first start, with output off (one check) ---
    after_load = b81_names(b81_listing(directory))
    run = B81_G.start_run(B81_G.build_mesh(case); output=false)
    names = b81_names(b81_listing(directory))
    b81_check("O2", after_load == [B81_DECK] && names == [B81_DECK] && !run.output, "start",
              "a_start_with_output_off_writes_nothing", join(names, ","))

    # --- The pinned intervals, with output off (five checks) ---
    for (label, freq, level, fresh) in B81_PINNED
        fresh && (run = B81_G.reset_run(case; amr_freq=freq, ic=B81_SETS["default"], initial_level=level,
                                        output=false))
        record = B81_G.step_interval(run)
        found = b81_digest(run.u)
        wanted = get(pins, label, (NaN, -1, "(the control holds no such interval)"))
        b81_line("pin", label, repr(record.time), record.n_substeps, found)
        b81_check("O5", record.time === wanted[1] && record.n_substeps == wanted[2] && found == wanted[3],
                  label, "ends_on_the_controls_digest_in_its_steps", found, wanted[3], record.n_substeps, wanted[2])
    end

    # --- An output that is not a Boolean (two checks) ---
    epoch, freq = B81_G.mesh_epoch(), case.inputs[:amr_freq]
    thrown = try
        B81_G.start_run(run.built; again=true, output=1)
        nothing
    catch err
        err
    end
    b81_check("O8", thrown isa Union{TypeError,MethodError} && B81_G.CURRENT_RUN[] === run, "start_run",
              "an_output_of_1_is_refused_and_the_run_stays", typeof(thrown))
    thrown = try
        B81_G.reset_run(case; amr_freq=7, ic=B81_SETS["default"], output=1)
        nothing
    catch err
        err
    end
    b81_check("O8", thrown isa ErrorException && occursin("true or false", thrown.msg) &&
              B81_G.CURRENT_RUN[] === run && B81_G.mesh_epoch() == epoch && case.inputs[:amr_freq] == freq,
              "reset_run", "an_output_of_1_is_refused_with_nothing_changed", typeof(thrown))

    # --- A failure with output off, and the reset after it (three checks) ---
    run = B81_G.reset_run(case; amr_freq=B81_FREQ, ic=B81_SETS["default"], output=false)
    run.u[1] = NaN
    thrown = try
        B81_G.step_interval(run)
        nothing
    catch err
        err
    end
    b81_check("O9", thrown isa B81_G.RunFailure && B81_G.failure_message(thrown) !== nothing, "failure",
              "a_state_that_is_not_finite_is_a_run_failure", typeof(thrown))
    run = B81_G.reset_run(case; amr_freq=B81_FREQ, ic=B81_SETS["default"], output=false)
    record = B81_G.step_interval(run)
    found = b81_digest(run.u)
    wanted = get(pins, "freq20", (NaN, -1, "(the control holds no such interval)"))
    b81_check("O9", record.n_substeps == wanted[2] && found == wanted[3], "failure",
              "the_reset_after_it_ends_on_the_controls_digest", found, wanted[3])
    names = b81_names(b81_listing(directory))
    b81_check("O9", names == [B81_DECK], "failure", "nothing_was_written", join(names, ","))

    # --- The "off" pass, then the "on" pass ---
    for tag in ("off", "on"), (set, level) in B81_WALKS
        b81_episode(case, directory, tag, set, level)
    end

    # --- One more episode with output off (one check) ---
    left = b81_listing(directory)
    run = B81_G.reset_run(case; amr_freq=B81_FREQ, ic=B81_SETS["default"], initial_level=1, output=false)
    B81_G.step_interval(run)
    now = b81_listing(directory)
    b81_check("O11", now == left && !run.output, "last",
              "an_episode_with_output_off_touches_no_file_the_on_pass_left", length(now))
    return nothing
end

b81_record("julia", VERSION)
b81_record("cwd", pwd())
b81_record("active_project", Base.active_project())
b81_record("mesh", B81_MESH)
b81_record("cases", B81_CASES)
b81_record("control", B81_CONTROL)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b81_record("env", variable, get(ENV, variable, "(unset)"))
end
haskey(B81_MESHES, B81_MESH) || error("B81_MESH must be periodic or walled; it is \"$B81_MESH\"")
isfile(B81_CONTROL) || error("B81_CONTROL is not a file: \"$B81_CONTROL\"")
isdir(joinpath(B81_CASES, B81_CASE)) || error("B81_CASES holds no $B81_CASE: \"$B81_CASES\"")
b81_main()
b81_line("result", "output", B81_FAILED[] == 0 ? "OK" : "FAIL", B81_FAILED[])
b81_line("sequence_done")

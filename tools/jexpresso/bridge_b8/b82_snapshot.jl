# Bridge B8.2: a frame on demand through the glue, and the frames the solver's
# own output wrote, as `get_snapshot` returns them.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path.
# The process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# B82_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (periodic, walled), and B82_CASES is the bank's
# `cases` directory. B82_CONTROL is the banked lines file of bridge B8.1's
# control (`b81_controls.py`) on the same mesh: its `interval` lines hold the
# digest each pinned interval ends on.
#
# The process, in order:
#
#   off      a start and an episode with output off: no frame until one is
#            asked for, then three frames on demand, at time 0 on the base
#            mesh, at time 0 after a round, and at time 0.25
#   pins     B8.1's five pinned intervals with output off, a frame asked for
#            before each, each interval set beside the control's digest
#   refuse   a `write` that is not a Boolean, a replaced run and a broken run
#   on       episodes with output on: the frame a reset leaves, at level 0 and
#            at level 1, the frame an interval's output writes, a frame on
#            demand beside them, an output time inside an interval, and an
#            interval with no output time in it
#   timing   two frames on demand at each level from 0 to 3, timed
#   last     the count of frames on demand and what `snapshots/` holds
#
# The signals judged here (the B8 explanation file, B8.2, beat 1):
#
#   N1   frames on demand number 1 to k in call order, across resets, each
#        alone in `snapshots/snap_NNNN`, and one adds its two files and
#        touches no other file, `simulation.pvd` included
#   N4   a frame on demand moves no state, and an interval after one ends on
#        the control's digest
#   N5   with output off there is no frame until one is asked for, and asking
#        for the last frame writes nothing
#   N6   with output on the last frame after a reset is frame 1 in the run's
#        output directory, and after an interval that wrote a frame it is
#        that frame, with its checkpoint
#   N7   an interval with no output time in it has no frame, and a frame at
#        an output time inside an interval is not `pre_adapt`
#   N8   a frame holds the epoch and the element count of the mesh it was
#        written on, and keeps them after a round
#   N9   a `write` that is not a Boolean, a replaced run and a broken run are
#        refused with nothing written
#   N14  the writer writes outside a solve, at a time that is no output time,
#        on an adapted mesh, into a directory that did not exist
#
# What a frame's file holds is judged by `b82_adapter.py`, which reads it with
# the Python tools.
#
# Checks: 31.
#
# Lines, tab-separated: `check`, `record`, `frame` (label, the frame's number,
# its time, its element count, its `mesh_epoch`, `pre_adapt`, the directory it
# is in, its file's name and its checkpoint), `pin` (label, the end time, the
# steps, the end's digest), then `result snapshot` and `sequence_done`. A
# `record frame_s` line holds the seconds one frame on demand took, which are
# recorded and not judged.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B82_G = JexpressoGlue
const B82_CASE = "advection2d_dg_bridge"
# Git's tree hash of the case directory and git's blob hash of each mesh
# file. Written here and not read from the glue.
const B82_TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
const B82_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
)
# The case's six numbers at their defaults, in the order of its table: xc, yc, sx, sy, A, hat.
const B82_IC = [0.0, 8.0, 1.0, 1.0, 1.0, 0.0]
# The base mesh's element count.
const B82_BASE = 16
# B8.1's pinned intervals: the control's label, base steps per interval, the
# level, and whether the interval follows a reset or the interval before it.
const B82_PINNED = [("freq20", 20, 0, true), ("freq10_a", 10, 0, true), ("freq10_b", 10, 0, false),
                    ("freq30_L0", 30, 0, true), ("freq30_L1", 30, 1, true)]
const B82_DECK = "user_inputs.jl"
# Frames on demand this process writes: 3 in `off`, 5 in `pins`, 1 in `refuse`, 1 in `on`, 8 in `timing`.
const B82_WRITTEN = 18
const B82_MESH = get(ENV, "B82_MESH", "")
const B82_CASES = get(ENV, "B82_CASES", "")
const B82_CONTROL = get(ENV, "B82_CONTROL", "")
const B82_FAILED = Ref(0)

b82_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b82_record(key, values...) = b82_line("record", key, values...)
b82_digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]

function b82_check(signal, ok, detail...)
    ok || (B82_FAILED[] += 1)
    b82_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end

"The control's pinned intervals by label: the end time, the steps and the end's digest."
function b82_read_control(path)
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
function b82_listing(root)
    found = Dict{String,Tuple{Int,Float64,String}}()
    for (folder, _, names) in walkdir(root), name in names
        path = joinpath(folder, name)
        found[relpath(path, root)] = (filesize(path), mtime(path), bytes2hex(sha256(read(path))))
    end
    return found
end

b82_names(listing) = sort(collect(keys(listing)))

"The names added and the names touched between two listings. Touched is a new size, time or content."
function b82_moved(before, after)
    added = sort([name for name in keys(after) if !haskey(before, name)])
    touched = sort([name for name in keys(after) if haskey(before, name) && before[name] != after[name]])
    return added, touched
end

"The two files of frame `k` on demand, relative to the run's output directory."
function b82_frame_files(k)
    name = "snap_" * lpad(k, 4, '0')
    return sort([joinpath("snapshots", name, "iter_$(k).pvtu"), joinpath("snapshots", name, "iter_$(k)", "iter_$(k)_1.vtu")])
end

"One `frame` line: where the frame is, relative to the run's output directory `root`."
function b82_frame_line(label, frame, root)
    place = frame.directory == root ? "run" : relpath(frame.directory, root)
    b82_line("frame", label, frame.frame_index, repr(frame.time), frame.n_active, frame.mesh_epoch,
             frame.pre_adapt, place, basename(frame.path),
             isempty(frame.checkpoint) ? "-" : relpath(frame.checkpoint, root))
    return nothing
end

"""
    b82_write(signal, label, run, root, n)

Ask for a frame on demand and judge it: one check. The frame has the next
number and a directory of its own, its two files are the only files added and
no file is touched, it holds the run's time, `n` elements and the epoch, and
the run's solution, time and epoch are what they were. Returns the frame.
"""
function b82_write(signal, label, run, root, n)
    before = b82_listing(root)
    digest, vector, time, epoch = b82_digest(run.u), run.u, run.time, B82_G.mesh_epoch()
    k = B82_G.SNAPSHOT_COUNT[] + 1
    seconds = @elapsed frame = B82_G.get_snapshot(run; write=true)
    added, touched = b82_moved(before, b82_listing(root))
    directory = joinpath(root, "snapshots", "snap_" * lpad(k, 4, '0'))
    numbered = frame.frame_index == k && B82_G.SNAPSHOT_COUNT[] == k && frame.directory == directory &&
        frame.path == joinpath(directory, "iter_$(k).pvtu") && isfile(frame.path)
    alone = added == b82_frame_files(k) && isempty(touched)
    holds = frame.time === time && frame.n_active == n && frame.mesh_epoch == epoch && !frame.pre_adapt &&
        frame.checkpoint == ""
    unmoved = run.u === vector && b82_digest(run.u) == digest && run.time === time &&
        B82_G.mesh_epoch() == epoch && B82_G.get_snapshot(run) === frame
    b82_frame_line(label, frame, root)
    b82_record("frame_s", label, n, round(seconds; digits=4))
    b82_check(signal, numbered && alone && holds && unmoved, label, "a_frame_on_demand",
              "numbered", numbered, "alone", alone, "holds", holds, "unmoved", unmoved,
              join(added, ","), join(touched, ","))
    return frame
end

"What `call` throws, or `nothing` when it returns."
function b82_thrown(call)
    try
        call()
        return nothing
    catch err
        return err
    end
end

function b82_main()
    spec = B82_MESHES[B82_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    pins = b82_read_control(B82_CONTROL)
    case = B82_G.load_case(joinpath(B82_CASES, B82_CASE); equations="AdvDiff", expected_tree=B82_TREE,
                           expected_mesh_blob=spec.blob)
    b82_record("mesh_file", case.mesh_file)
    root = abspath(case.output_dir)
    b82_record("output_dir", root)
    reset(freq, level, output) =
        B82_G.reset_run(case; amr_freq=freq, ic=B82_IC, initial_level=level, output=output)

    # --- off: a start, then an episode, with output off (nine checks) ---
    run = B82_G.start_run(B82_G.build_mesh(case); output=false)
    names = b82_names(b82_listing(root))
    b82_check("N5", B82_G.get_snapshot(run) === nothing && names == [B82_DECK], "off",
              "a_start_with_output_off_has_no_frame", join(names, ","))
    run = reset(10, 0, false)
    before = b82_listing(root)
    none = B82_G.get_snapshot(run)
    b82_check("N5", none === nothing && b82_listing(root) == before && B82_G.SNAPSHOT_COUNT[] == 0, "off",
              "an_episode_with_output_off_has_no_frame_and_asking_writes_nothing")
    first = b82_write("N1", "off_t0_base", run, root, B82_BASE)
    before = b82_listing(root)
    b82_check("N5", B82_G.get_snapshot(run) === first && b82_listing(root) == before, "off",
              "the_last_frame_is_the_one_asked_for_and_asking_writes_nothing")
    marks = zeros(Int8, B82_BASE)
    marks[1] = Int8(1)
    B82_G.apply_marks(run, marks)
    n = B82_G.mesh_state(run).n_active
    kept = B82_G.get_snapshot(run)
    b82_check("N8", n == B82_BASE + 3 && kept === first && kept.n_active == B82_BASE &&
              kept.mesh_epoch == B82_G.mesh_epoch() - 1, "off", "a_frame_keeps_its_mesh_after_a_round", n)
    b82_write("N8", "off_t0_round", run, root, n)
    record = B82_G.step_interval(run)
    b82_check("N7", record.frame === nothing && record.time === 0.25, "off",
              "an_interval_with_output_off_has_no_frame", repr(record.time))
    b82_write("N14", "off_t025", run, root, n)
    names = b82_names(b82_listing(root))
    b82_check("N5", names == sort(vcat([B82_DECK], b82_frame_files(1), b82_frame_files(2), b82_frame_files(3))),
              "off", "the_decks_copy_and_three_frames_on_demand", join(names, ","))

    # --- pins: B8.1's pinned intervals, a frame asked for before each (ten checks) ---
    for (label, freq, level, fresh) in B82_PINNED
        fresh && (run = reset(freq, level, false))
        b82_write("N4", string("pin_", label), run, root, B82_BASE * 4^level)
        record = B82_G.step_interval(run)
        found = b82_digest(run.u)
        wanted = get(pins, label, (NaN, -1, "(the control holds no such interval)"))
        b82_line("pin", label, repr(record.time), record.n_substeps, found)
        b82_check("N4", record.time === wanted[1] && record.n_substeps == wanted[2] && found == wanted[3] &&
                  record.frame === nothing, label, "after_a_frame_the_interval_ends_on_the_controls_digest",
                  found, wanted[3], record.n_substeps, wanted[2])
    end

    # --- refuse: a write that is not a Boolean, a replaced run, a broken run (four checks) ---
    run = reset(20, 0, false)
    before, count = b82_listing(root), B82_G.SNAPSHOT_COUNT[]
    thrown = b82_thrown(() -> B82_G.get_snapshot(run; write=1))
    b82_check("N9", thrown isa ErrorException && occursin("true or false", thrown.msg) &&
              b82_listing(root) == before && B82_G.SNAPSHOT_COUNT[] == count, "refuse",
              "a_write_of_1_is_refused_with_nothing_written", typeof(thrown))
    old = run
    run = reset(20, 0, false)
    thrown = b82_thrown(() -> B82_G.get_snapshot(old; write=true))
    b82_check("N9", thrown isa ErrorException && occursin("replaced", thrown.msg) &&
              b82_listing(root) == before && B82_G.SNAPSHOT_COUNT[] == count, "refuse",
              "a_replaced_run_is_refused_with_nothing_written", typeof(thrown))
    run.u[1] = NaN
    failure = b82_thrown(() -> B82_G.step_interval(run))
    thrown = b82_thrown(() -> B82_G.get_snapshot(run; write=true))
    b82_check("N9", failure isa B82_G.RunFailure && thrown isa ErrorException &&
              b82_listing(root) == before && B82_G.SNAPSHOT_COUNT[] == count, "refuse",
              "a_broken_run_is_refused_with_nothing_written", typeof(failure), typeof(thrown))
    run = reset(20, 0, false)
    b82_write("N9", "after_failure", run, root, B82_BASE)

    # --- on: episodes with output on (seven checks) ---
    for (level, label) in ((0, "on_reset_L0"), (1, "on_reset_L1"))
        run = reset(20, level, true)
        frame = B82_G.get_snapshot(run)
        ok = frame !== nothing && frame.directory == root && frame.path == joinpath(root, "iter_1.pvtu") &&
            isfile(frame.path) && frame.frame_index == 1 && frame.time === 0.0 &&
            frame.n_active == B82_BASE * 4^level && frame.mesh_epoch == B82_G.mesh_epoch() && frame.pre_adapt &&
            frame.checkpoint == ""
        frame === nothing || b82_frame_line(label, frame, root)
        b82_check("N6", ok, label, "the_last_frame_after_a_reset_is_frame_1_in_the_runs_directory")
    end
    record = B82_G.step_interval(run)
    frame = record.frame
    ok = frame !== nothing && frame.directory == root && frame.path == joinpath(root, "iter_2.pvtu") &&
        isfile(frame.path) && frame.frame_index == 2 && frame.time === 0.5 && record.time === 0.5 &&
        frame.n_active == 4 * B82_BASE && frame.mesh_epoch == B82_G.mesh_epoch() && frame.pre_adapt &&
        frame.checkpoint == joinpath(root, "iter_2", "iter_2.p4est") && isfile(frame.checkpoint) &&
        B82_G.get_snapshot(run) === frame
    frame === nothing || b82_frame_line("on_interval_L1", frame, root)
    b82_check("N6", ok, "on_interval_L1", "an_intervals_frame_is_the_last_frame_with_its_checkpoint")
    b82_write("N1", "on_demand_L1", run, root, 4 * B82_BASE)

    run = reset(30, 0, true)
    record = B82_G.step_interval(run)
    frame = record.frame
    found = b82_digest(run.u)
    wanted = get(pins, "freq30_L0", (NaN, -1, "(the control holds no such interval)"))
    ok = frame !== nothing && frame.frame_index == 2 && frame.time === 0.5 && record.time === 0.75 &&
        !frame.pre_adapt && found == wanted[3] && B82_G.get_snapshot(run) === frame
    frame === nothing || b82_frame_line("on_inside", frame, root)
    b82_line("pin", "on_freq30_L0", repr(record.time), record.n_substeps, found)
    b82_check("N7", ok, "on_inside", "a_frame_inside_an_interval_is_not_pre_adapt", found, wanted[3])

    run = reset(10, 0, true)
    start = B82_G.get_snapshot(run)
    record = B82_G.step_interval(run)
    b82_check("N7", record.frame === nothing && record.time === 0.25 && start !== nothing &&
              B82_G.get_snapshot(run) === start && start.frame_index == 1, "on_no_output_time",
              "an_interval_with_no_output_time_has_no_frame_and_the_last_frame_stays")
    record = B82_G.step_interval(run)
    frame = record.frame
    ok = frame !== nothing && frame.frame_index == 2 && frame.time === 0.5 && record.time === 0.5 &&
        frame.pre_adapt && B82_G.get_snapshot(run) === frame
    frame === nothing || b82_frame_line("on_second_interval", frame, root)
    b82_check("N7", ok, "on_second_interval", "the_interval_that_ends_on_an_output_time_has_the_frame")

    # --- timing: two frames on demand at each level, recorded and not judged ---
    for level in 0:3
        run = reset(20, level, false)
        for pass in 1:2
            seconds = @elapsed B82_G.get_snapshot(run; write=true)
            b82_record("frame_s", string("timing_L", level, "_", pass), B82_BASE * 4^level, round(seconds; digits=4))
        end
    end

    # --- last: the count, and what snapshots/ holds (one check) ---
    folders = sort(readdir(joinpath(root, "snapshots")))
    wanted = ["snap_" * lpad(k, 4, '0') for k in 1:B82_WRITTEN]
    held = [name for name in b82_names(b82_listing(root)) if startswith(name, "snapshots")]
    b82_check("N1", B82_G.SNAPSHOT_COUNT[] == B82_WRITTEN && folders == wanted &&
              held == sort(reduce(vcat, [b82_frame_files(k) for k in 1:B82_WRITTEN])), "last",
              "the_frames_on_demand_are_numbered_in_call_order_each_alone", B82_G.SNAPSHOT_COUNT[], length(held))
    return nothing
end

b82_record("julia", VERSION)
b82_record("cwd", pwd())
b82_record("active_project", Base.active_project())
b82_record("mesh", B82_MESH)
b82_record("cases", B82_CASES)
b82_record("control", B82_CONTROL)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b82_record("env", variable, get(ENV, variable, "(unset)"))
end
haskey(B82_MESHES, B82_MESH) || error("B82_MESH must be periodic or walled; it is \"$B82_MESH\"")
isfile(B82_CONTROL) || error("B82_CONTROL is not a file: \"$B82_CONTROL\"")
isdir(joinpath(B82_CASES, B82_CASE)) || error("B82_CASES holds no $B82_CASE: \"$B82_CASES\"")
b82_main()
b82_line("result", "snapshot", B82_FAILED[] == 0 ? "OK" : "FAIL", B82_FAILED[])
b82_line("sequence_done")

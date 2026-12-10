# Bridge B2.4, controls: what a second start of a case in one process does,
# read before the glue is given a way to make one.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path. The
# process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# It uses the glue as B2.3 left it. The glue's `start_run` refuses a second run
# in a process, by a flag of its own (`RUN_STARTED`). This probe clears that
# flag itself before every start. Nothing else of the glue is bypassed, and the
# glue is not changed.
#
# B24_MESH names one of three meshes of the bridge's own case,
# `advection2d_dg_bridge` (no preadapt, so every start is at level 0), and
# B24_CASES is the bank's `cases` directory:
#
#   periodic  the natively periodic 4x4
#   walled    the walled 4x4
#   channel   the natively periodic channel 4x4
#
# The probe sets the deck's selector, BRIDGE_MESH, from that name. It loads the
# case once and then starts it four times. A start is `build_mesh`, `start_run`
# and one `advance!`:
#
#   start 1   the deck's amr_freq
#   start 2   the same, to compare with start 1
#   start 3   amr_freq written to 1 before the build
#   start 4   amr_freq written back, to compare with start 1
#
# At each start it records what the build, the start and the advance changed in
# the inputs, what each cost in seconds and in full collections, the contract's
# state after the start, the run's summary after the start and after the
# advance, and every file under the output directory with its size and a hash
# of its bytes. At the end it says whether the first state's arrays are what
# they were, whether the first run still answers `mesh_state`, and whether the
# case directory's content changed.
#
# Every line is a `record`: a control observes and declares nothing.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B24_G = JexpressoGlue
# Each mesh file's name and git's blob hash of it, written here and not read
# from the glue.
const B24_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
    "channel" => (file="gate2d_4x4_channel_native.msh", blob="dc462d1d17d2d52794c500a407bdec8823d45c0f"),
)
const B24_CASE = "advection2d_dg_bridge"
const B24_MESH = get(ENV, "B24_MESH", "")
const B24_CASES = get(ENV, "B24_CASES", "")
const B24_STATE_ARRAYS = (:level, :neighbors, :neighbor_wrap, :family, :can_refine, :can_coarsen, :centroid, :h)

b24_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b24_record(label, key, values...) = b24_line("record", label, key, values...)
b24_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b24_hash(value) = string(hash(value); base=16)

"What `f` returned, as text, or what it threw."
function b24_try(f)
    try
        return string("returned ", b24_oneline(repr(f())))
    catch err
        return string("threw ", b24_oneline(sprint(showerror, err)))
    end
end

"A value as one line of text: its `repr`, cut at 200 characters, and a hash of the whole of it."
function b24_text(value)
    whole = b24_oneline(repr(value))
    shown = length(whole) > 200 ? string(first(whole, 200), " (cut)") : whole
    return string(shown, " #", b24_hash(whole))
end

"The inputs as text, key by key."
b24_snapshot(inputs) = Dict{String,String}(repr(key) => b24_text(value) for (key, value) in inputs)

"Every file under `directory`, by its relative path, with its size and a hash of its bytes."
function b24_files(directory)
    found = Dict{String,String}()
    for (root, _, names) in walkdir(directory)
        for name in names
            path = joinpath(root, name)
            found[relpath(path, directory)] = string(filesize(path), " bytes #", b24_hash(read(path)))
        end
    end
    return found
end

"The entries of two tables of text that differ, as `record` lines of `kind`, and their count."
function b24_diff(label, kind, before, after)
    changed = 0
    for key in sort!(collect(union(keys(before), keys(after))))
        was = get(before, key, "(absent)")
        is = get(after, key, "(absent)")
        was == is && continue
        changed += 1
        b24_record(label, kind, key, was, is)
    end
    b24_record(label, string(kind, "_count"), changed, "of", length(after))
    return changed
end

"The contract's state of a run, as `record` lines under `label`. Returns the state and its arrays' hashes."
function b24_reading(label, run)
    state = B24_G.mesh_state(run)
    b24_record(label, "state", "n_active", state.n_active, "ndim", state.ndim, "nvar", state.nvar,
               "max_level", state.max_level)
    for level in sort!(unique(state.level))
        b24_record(label, "elements_at_level", level, count(==(level), state.level))
    end
    b24_record(label, "times", "time", repr(state.time), "interval_T", repr(state.interval_T),
               "dt_base", repr(state.dt_base), "amr_freq", state.amr_freq, "dt_stable", repr(state.dt_stable))
    b24_record(label, "domain", repr(state.domain_lo), repr(state.domain_hi), "periodic", repr(state.periodic))
    b24_record(label, "neighbors", "entries", count(>=(0), state.neighbors),
               "sides_with_none", count(==(-1), view(state.neighbors, :, :, 1)),
               "sides_with_two", count(>=(0), view(state.neighbors, :, :, 2)),
               "wrap_flags", count(state.neighbor_wrap))
    b24_record(label, "family", "entries", count(>=(0), state.family), "can_coarsen", count(state.can_coarsen),
               "can_refine", count(state.can_refine))
    hashes = Dict{String,String}(string(name) => b24_hash(getfield(state, name)) for name in B24_STATE_ARRAYS)
    for name in B24_STATE_ARRAYS
        b24_record(label, "state_hash", name, hashes[string(name)])
    end
    return state, hashes
end

"A run's summary as a table of text, and as `record` lines under `label`."
function b24_summary(label, run)
    table = Dict{String,String}()
    for (key, value) in B24_G.run_summary(run)
        table[String(key)] = String(value)
        b24_record(label, "summary", key, value)
    end
    return table
end

"""
One start of the loaded case: `amr_freq` written to the inputs, the glue's flag
cleared, then `build_mesh`, `start_run` and one `advance!`, each timed and each
followed by what it changed in the inputs.
"""
function b24_start(label, case, amr_freq)
    inputs = case.inputs
    b24_record(label, "begins", "amr_freq", amr_freq, "run_started_flag_was", B24_G.RUN_STARTED[])
    inputs[:amr_freq] = amr_freq
    B24_G.RUN_STARTED[] = false
    before = b24_snapshot(inputs)

    sweeps = Base.gc_num().full_sweep
    started = time()
    built = B24_G.build_mesh(case)
    build_seconds = time() - started
    build_sweeps = Base.gc_num().full_sweep - sweeps
    after_build = b24_snapshot(inputs)
    b24_diff(label, "input_changed_by_build", before, after_build)
    for (key, value) in B24_G.build_summary(built)
        b24_record(label, "build_summary", key, value)
    end

    sweeps = Base.gc_num().full_sweep
    started = time()
    run = B24_G.start_run(built)
    start_seconds = time() - started
    start_sweeps = Base.gc_num().full_sweep - sweeps
    after_start = b24_snapshot(inputs)
    b24_diff(label, "input_changed_by_start", after_build, after_start)
    b24_record(label, "seconds", "build_mesh", repr(build_seconds), "start_run", repr(start_seconds))
    b24_record(label, "full_collections", "build_mesh", build_sweeps, "start_run", start_sweeps)
    b24_record(label, "problem", "tspan", repr(run.prob.tspan), "run_time", repr(run.time),
               "same_model_as_built", run.partitioned_model === built.partitioned_model)

    state, hashes = b24_reading(label, run)
    summary_start = b24_summary(string(label, " started"), run)
    files_start = b24_files(case.output_dir)
    b24_record(label, "files_after_start", length(files_start))

    sweeps = Base.gc_num().full_sweep
    started = time()
    B24_G.advance!(run)
    advance_seconds = time() - started
    advance_sweeps = Base.gc_num().full_sweep - sweeps
    after_advance = b24_snapshot(inputs)
    b24_diff(label, "input_changed_by_advance", after_start, after_advance)
    b24_record(label, "advanced", "seconds", repr(advance_seconds), "full_collections", advance_sweeps,
               "run_time", repr(run.time), "segments", run.segments, "steps", repr(run.steps),
               "finished", B24_G.finished(run))
    summary_advanced = b24_summary(string(label, " advanced"), run)
    files_advanced = b24_files(case.output_dir)
    b24_record(label, "files_after_advance", length(files_advanced))

    return (run=run, state=state, hashes=hashes, summary_start=summary_start, summary_advanced=summary_advanced,
            files_start=files_start, files_advanced=files_advanced)
end

"One start against another: the state's arrays, the two summaries and the files."
function b24_compare(label, a, b)
    equal_arrays = count(name -> getfield(a.state, name) == getfield(b.state, name), B24_STATE_ARRAYS)
    b24_record(label, "state_arrays_equal", equal_arrays, "of", length(B24_STATE_ARRAYS))
    b24_diff(label, "state_hash_differs", a.hashes, b.hashes)
    b24_diff(label, "summary_after_start_differs", a.summary_start, b.summary_start)
    b24_diff(label, "summary_after_advance_differs", a.summary_advanced, b.summary_advanced)
    b24_diff(label, "file_after_start_differs", a.files_start, b.files_start)
    b24_diff(label, "file_after_advance_differs", a.files_advanced, b.files_advanced)
    return nothing
end

function b24_main()
    spec = B24_MESHES[B24_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B24_CASES, B24_CASE)
    b24_record("process", "case_tree_before", B24_G.case_tree(directory))
    case = B24_G.load_case(directory; equations="AdvDiff", expected_mesh_blob=spec.blob)
    inputs = case.inputs
    b24_record("process", "output_dir", abspath(case.output_dir))
    b24_record("process", "mesh_file", case.mesh_file)
    b24_record("process", "inputs", length(inputs))
    for key in (:tinit, :tend, :Δt, :amr_freq, :amr_max_level, :amr_start_time, :lamr, :ladapt, :lpreadapt,
                :preadapt_max_level, :lwrite_initial, :loverwrite_output, :lrestart, :lrestart_amr)
        b24_record("process", "input", repr(key), haskey(inputs, key) ? repr(inputs[key]) : "(absent)")
    end
    b24_record("process", "warmup_enabled",
               b24_try(() -> Base.invokelatest(Jexpresso.precompile_warmup_enabled, inputs)))
    deck_freq = inputs[:amr_freq]

    one = b24_start("start 1", case, deck_freq)
    two = b24_start("start 2", case, deck_freq)
    b24_compare("start 2 against start 1", one, two)
    three = b24_start("start 3", case, 1)
    b24_compare("start 3 against start 1", one, three)
    four = b24_start("start 4", case, deck_freq)
    b24_compare("start 4 against start 1", one, four)

    # What was read at the first start, after three more starts.
    kept = count(name -> b24_hash(getfield(one.state, name)) == one.hashes[string(name)], B24_STATE_ARRAYS)
    b24_record("end", "first_state_arrays_unchanged", kept, "of", length(B24_STATE_ARRAYS))
    # The first run is held here, so its model and its forest are alive.
    b24_record("end", "first_run_mesh_state", b24_try(() -> B24_G.mesh_state(one.run).n_active))
    b24_record("end", "first_run_is_finished", b24_try(() -> B24_G.finished(one.run)))
    b24_record("end", "models_distinct", one.run.partitioned_model !== four.run.partitioned_model)
    b24_record("end", "run_started_flag", B24_G.RUN_STARTED[])
    b24_record("end", "full_collections_total", Base.gc_num().full_sweep)
    b24_record("end", "case_tree_after", B24_G.case_tree(directory))
    return nothing
end

b24_record("process", "julia", VERSION)
b24_record("process", "cwd", pwd())
b24_record("process", "active_project", Base.active_project())
b24_record("process", "mesh", B24_MESH)
b24_record("process", "cases", B24_CASES)
for variable in ("BRIDGE_MESH", "INSOLVE_TEND", "INSOLVE_DT_OUT", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED",
                 "JEXPRESSO_PRECOMPILE_WARMUP")
    b24_record("process", "env", variable, get(ENV, variable, "(unset)"))
end
haskey(B24_MESHES, B24_MESH) || error("B24_MESH must be one of periodic, walled, channel; it is \"$B24_MESH\"")
isdir(joinpath(B24_CASES, B24_CASE)) || error("B24_CASES holds no $B24_CASE: \"$B24_CASES\"")
b24_main()
b24_line("sequence_done")

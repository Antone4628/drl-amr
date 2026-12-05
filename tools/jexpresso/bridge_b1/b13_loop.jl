# Bridge B1.3: the sequence both hosts run against the glue's own loop.
#
# Plain Julia runs this file as its script; `b13_loop.py` includes it into Main
# through juliacall. Jexpresso's project is the active project and
# `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in,
# and with INSOLVE_TEND=2.0 for the declared signals.
#
# It loads the case in B13_CASE_DIR, builds its mesh, starts a run with
# `JexpressoGlue.start_run` and takes it to the deck's end time. It judges the
# signals of beat 1 that live on the Julia side (F1, R1, S1, T1, L1, N1's
# count, I1's count, O1's working directory), one `check` line each. What is
# compared outside the process is printed in the native control's formats
# (`b13_control.jl`): `gained` lines (N1), `input` lines (I1), `file` lines
# (O1); and the state as `summary` lines (H1 across processes). A1 is read
# from this process's log by search.
#
# B13_MODE says who composes the run:
#   replay   one function body: load, build, start, `replay!`
#   steps    the load, the build and the start as top-level statements, then
#            `advance!`, `case_flags` and `adapt!` one at a time
#   host     nobody here: the file defines its reporters and judges the pure
#            checks, and the host (`b13_loop.py --mode calls`) makes every
#            call itself and hands each result to a reporter
#
# With INSOLVE_TEND other than 2.0 the signals that depend on the run's length
# (S1, T1, L1's counts, O1's frame count) are printed as `undeclared` lines and
# not judged.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`. The solver's names are read through `names`.
using Jexpresso
using JexpressoGlue

const B13_G = JexpressoGlue
const B13_TREE = "4d878ee8d4880433418f6ca7766aec9f7b77d04a"
const B13_BLOB = "79072abf9e7a58d37833bc038737ba9ddb9bf53e"
const B13_EQUATIONS = "AdvDiff"
const B13_INPUT_COUNT = 251
const B13_TIMES = (0.5, 1.0, 1.5, 2.0)
const B13_STEP = 0.0125f0
const B13_START = ("22", "14", "8")
const B13_ADAPTED = ("28", "12", "16")
const B13_FRAMES = 5
const B13_GAINED = 29
# The names a native run adds to Jexpresso's module that the glue's loader
# does not bind (the native control of 2026-12-04, 53 gained less these 24).
const B13_NOT_BOUND = (
    "JEXPRESSO_COUPLING_ENABLED", "_JEXPRESSO_COUPLED_ENV", "_case_load_files",
    "_is_coupled", "_local_comm", "_need_case_reload", "_t_defaults", "_t_withmpi",
    "_world", "driver", "driver_file", "outstring", "parse_commandline",
    "parsed_CI_mode", "parsed_args", "user_analytic_file", "user_bc_file",
    "user_flux_file", "user_initialize_file", "user_plot_file",
    "user_primitives_file", "user_source_file", "user_defined_output_dir",
    "val_lsaturation",
)

const B13_MODE = get(ENV, "B13_MODE", "")
const B13_DIR = get(ENV, "B13_CASE_DIR", "")
const B13_MESH_LOG = get(ENV, "B13_CONTROL_MESH_LOG", "")
const B13_DECLARED = get(ENV, "INSOLVE_TEND", "") == "2.0"
const B13_FAILED = Ref(0)

b13_line(parts...) = (println(join(parts, '\t')); flush(stdout))
function b13_check(signal, ok::Bool, detail...)
    ok || (B13_FAILED[] += 1)
    b13_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end
"A check that is judged only on the declared run length."
b13_judge(signal, ok::Bool, detail...) =
    B13_DECLARED ? b13_check(signal, ok, detail...) : (b13_line("undeclared", signal, ok, detail...); ok)
b13_record(k, v...) = b13_line("record", k, v...)
b13_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")

function b13_finish()
    b13_line("result", "loop", B13_FAILED[] == 0 ? "OK" : "FAIL", B13_FAILED[])
    b13_line("sequence_done")
end

"What `f` threw, as text, or the empty string if it returned."
function b13_thrown(f)
    try
        f()
        return ""
    catch err
        return sprint(showerror, err)
    end
end

"The names Jexpresso's module holds, less the compiler's generated ones: the control's rule."
b13_names() = Set(string(n) for n in names(Jexpresso; all=true) if !startswith(string(n), "#"))

"Print pairs as `summary` lines under a label and return them as a Dict."
function b13_summary(label, pairs)
    for (name, value) in pairs
        b13_line("summary", label, name, value)
    end
    return Dict(pairs)
end

"L1 on one summary: the levels against the sizes always, the counts on the declared run."
function b13_levels(label, got, expected)
    b13_check("L1", got["levels match sizes"] == "true", label, "levels_match_sizes", got["levels match sizes"])
    counts = (got["nelem"], got["elements at level 0"], got["elements at level 1"])
    b13_judge("L1", counts == expected, label, "nelem_level0_level1", join(counts, ","))
    return nothing
end

# F1's refusals: pure, on vectors made here.
function b13_flags_pure()
    text = b13_thrown(() -> B13_G.check_flags(Cint[0, 1, 2], 3))
    b13_check("F1", isempty(text), "valid_flags_pass", b13_oneline(text))
    text = b13_thrown(() -> B13_G.check_flags([0, 1, 2], 3))
    b13_check("F1", occursin("Vector{Int64}", text), "int64_vector_throws_naming_its_type")
    b13_record("F1_message", "type", b13_oneline(text))
    text = b13_thrown(() -> B13_G.check_flags(Cint[0, 1], 3))
    b13_check("F1", occursin("2 adapt flags for 3 elements", text), "wrong_length_throws_naming_both")
    b13_record("F1_message", "length", b13_oneline(text))
    text = b13_thrown(() -> B13_G.check_flags(Cint[0, 3, 1], 3))
    b13_check("F1", occursin("Adapt flag 2 is 3", text), "value_3_throws_naming_it")
    b13_record("F1_message", "value", b13_oneline(text))
    return nothing
end

# R1: the loaded inputs pass, and four altered copies are refused by name.
function b13_deck(inputs)
    text = b13_thrown(() -> B13_G.check_run_deck(inputs))
    b13_check("R1", isempty(text), "loaded_inputs_pass", b13_oneline(text))
    for (key, value) in ((:restart_time, 1.0), (:statistics_time, [1.0]), (:lpod, true), (:lamr, false))
        altered = copy(inputs)
        altered[key] = value
        text = b13_thrown(() -> B13_G.check_run_deck(altered))
        b13_check("R1", occursin(string(key), text), string(key, "_throws_naming_the_key"))
        b13_record("R1_message", key, b13_oneline(text))
    end
    b13_check("R1", !haskey(inputs, :lpod), "the_loaded_inputs_were_not_altered")
    return nothing
end

# --- The reporters: one per call, used by this file and by the Python host ----

function b13_report_build(case, built, load_s, build_s)
    b13_check("K1", case.tree == B13_TREE && case.mesh_blob == B13_BLOB, "loaded_tree_and_mesh_blob")
    b13_record("load_case_s", round(load_s; digits=2))
    b13_record("first_build_s", round(build_s; digits=2))
    b13_deck(case.inputs)
    return nothing
end

function b13_report_start(run, seconds)
    b13_record("start_run_s", round(seconds; digits=2))
    b13_levels("start", b13_summary("start", B13_G.run_summary(run)), B13_START)
    b13_record("output_dir_after_start", join(sort!(readdir(run.built.case.output_dir)), ","))
    b13_check("S1", run.segments == 0 && run.adapts == 0 && !B13_G.finished(run), "started_at_zero_segments")
    return nothing
end

function b13_report_segment(run, solution, seconds)
    k = run.segments
    b13_record("segment_s", k, round(seconds; digits=3))
    b13_record("retcode", k, solution === nothing ? "(not kept)" : string(solution.retcode))
    b13_judge("S1", k <= length(B13_TIMES) && run.time == B13_TIMES[k], "time_after_segment", k, run.time)
    b13_judge("S1", B13_G.finished(run) == (k == length(B13_TIMES)), "finished", k, B13_G.finished(run))
    b13_judge("T1", run.steps[k] === B13_STEP, "step", k, run.steps[k])
    b13_summary("segment $k", B13_G.run_summary(run))
    return nothing
end

function b13_report_flags(run, flags, seconds)
    k = run.adapts + 1
    b13_record("case_flags_s", k, round(seconds; digits=3))
    nelem = B13_G.run_mesh(run).nelem
    ok = flags isa Vector{Cint} && length(flags) == nelem && all(f -> 0 <= f <= 2, flags)
    b13_check("F1", ok, "flags", k, typeof(flags), length(flags))
    b13_record("flags_count", k, "nothing", count(==(0), flags), "refine", count(==(1), flags), "coarsen", count(==(2), flags))
    return nothing
end

function b13_report_adapt(run, seconds)
    k = run.adapts
    b13_record("adapt_s", k, round(seconds; digits=3))
    b13_levels("adapt $k", b13_summary("adapt $k", B13_G.run_summary(run)), B13_ADAPTED)
    b13_check("S1", run.prob.tspan[1] == run.time, "an_adapt_does_not_advance_time", k, run.time)
    return nothing
end

"After the last segment: the totals, the names, the inputs, the files."
function b13_close(run)
    b13_judge("S1", run.segments == 4 && run.adapts == 3, "segments_and_adapts", run.segments, run.adapts)
    b13_judge("S1", run.time == 2.0 && B13_G.finished(run), "final_time", run.time)
    b13_judge("T1", all(==(B13_STEP), run.steps), "every_step", join(run.steps, ","))
    b13_levels("final", b13_summary("final", B13_G.run_summary(run)), B13_ADAPTED)

    after = b13_names()
    gained = sort!(collect(setdiff(after, B13_BEFORE)))
    lost = sort!(collect(setdiff(B13_BEFORE, after)))
    for name in gained
        b13_line("gained", name)
    end
    for name in lost
        b13_line("lost", name)
    end
    b13_check("N1", length(gained) == B13_GAINED, "gained_count", length(gained))
    b13_check("N1", isempty(intersect(gained, B13_NOT_BOUND)), "none_the_loader_does_not_bind", join(intersect(gained, B13_NOT_BOUND), ","))
    b13_check("N1", isempty(lost), "none_lost", join(lost, ","))

    inputs = run.built.case.inputs
    b13_check("I1", inputs isa Dict{Symbol,Any} && length(inputs) == B13_INPUT_COUNT, "inputs_count", length(inputs))
    for key in sort!(collect(keys(inputs)); by=string)
        b13_line("input", repr(key), string(typeof(inputs[key])), repr(inputs[key]))
    end

    output_dir = run.built.case.output_dir
    b13_record("output_dir", output_dir)
    for name in sort!(readdir(output_dir))
        path = joinpath(output_dir, name)
        b13_line("file", name, isdir(path) ? "directory" : string(filesize(path)))
    end
    frames = count(n -> startswith(n, "iter_") && isdir(joinpath(output_dir, n)), readdir(output_dir))
    b13_judge("O1", frames == B13_FRAMES, "frames", frames)
    b13_check("O1", sort!(readdir(pwd())) == ["mesh.log", "meshes", "output"], "cwd_holds", join(sort!(readdir(pwd())), ","))
    if isfile(B13_MESH_LOG)
        b13_record("mesh_log_identical_to_the_control's", isfile("mesh.log") && read("mesh.log") == read(B13_MESH_LOG))
    end
    state = Dict(B13_G.mpi_state())
    b13_record("mpi_at_end", state["initialized"], state["finalized"], state["size"])
    b13_finish()
    return nothing
end

# --- The compositions ------------------------------------------------------------

b13_load() = B13_G.load_case(B13_DIR; equations=B13_EQUATIONS, expected_tree=B13_TREE, expected_mesh_blob=B13_BLOB)

"Mode `replay`: the whole run inside one function body."
function b13_replay_all()
    t = time()
    case = b13_load()
    load_s = time() - t
    t = time()
    built = B13_G.build_mesh(case)
    b13_report_build(case, built, load_s, time() - t)
    t = time()
    run = B13_G.start_run(built)
    b13_report_start(run, time() - t)
    t = time()
    B13_G.replay!(run)
    b13_record("replay_s", round(time() - t; digits=2))
    b13_close(run)
    return run
end

"Mode `steps`, after the start: the three calls one at a time, each reported."
function b13_step_through(run)
    while true
        t = time()
        solution = B13_G.advance!(run)
        b13_report_segment(run, solution, time() - t)
        B13_G.finished(run) && break
        t = time()
        flags = B13_G.case_flags(run)
        b13_report_flags(run, flags, time() - t)
        before = Base.gc_num()
        t = time()
        B13_G.adapt!(run, flags)
        seconds = time() - t
        after = Base.gc_num()
        b13_record("adapt_gc", run.adapts, "pauses", after.pause - before.pause,
                   "full_sweeps", after.full_sweep - before.full_sweep,
                   "seconds", round((after.total_time - before.total_time) / 1e9; digits=3))
        b13_report_adapt(run, seconds)
    end
    b13_close(run)
    return run
end

b13_record("julia", VERSION)
b13_record("cwd", pwd())
b13_record("active_project", Base.active_project())
b13_record("mode", B13_MODE)
b13_record("case_dir", B13_DIR)
b13_record("INSOLVE_TEND", get(ENV, "INSOLVE_TEND", "(unset)"))
b13_record("declared_run_length", B13_DECLARED)
b13_record("openblas_env", get(ENV, "OPENBLAS_NUM_THREADS", "unset"))
b13_record("glue_dir", pkgdir(JexpressoGlue))
B13_MODE in ("replay", "steps", "host") || error("B13_MODE must be replay, steps or host; it is \"$B13_MODE\"")
isdir(B13_DIR) || error("B13_CASE_DIR is not a directory: \"$B13_DIR\"")

# Before any load: the solver's names and MPI's state.
const B13_BEFORE = b13_names()
b13_record("names_before", length(B13_BEFORE))
b13_record("mpi_initialized_before_load", Dict(B13_G.mpi_state())["initialized"])
b13_flags_pure()

if B13_MODE == "replay"
    b13_replay_all()
end

# Mode `steps`: the load, the build and the start are top-level statements.
# In the other modes these lines do nothing.
b13_t = time()
b13_case = B13_MODE == "steps" ? b13_load() : nothing
b13_load_s = time() - b13_t
b13_t = time()
b13_built = B13_MODE == "steps" ? B13_G.build_mesh(b13_case) : nothing
b13_build_s = time() - b13_t
B13_MODE == "steps" && b13_report_build(b13_case, b13_built, b13_load_s, b13_build_s)
b13_t = time()
b13_run = B13_MODE == "steps" ? B13_G.start_run(b13_built) : nothing
B13_MODE == "steps" && b13_report_start(b13_run, time() - b13_t)
B13_MODE == "steps" && b13_step_through(b13_run)

B13_MODE == "host" && b13_record("host", "the reporters are defined; the host makes the calls")

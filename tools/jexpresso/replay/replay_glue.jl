# The replay regression, the glue legs: the case run to its end time by
# JexpressoGlue's own loop, with the case's own adapt hook.
#
# `replay_regression.py` runs this file as a plain Julia script, and
# `replay_glue.py` includes it into Main through juliacall. Jexpresso's project
# is the active project and `backends/jexpresso` is a package directory on the
# load path. The process runs in a directory of its own, outside the clone,
# with `meshes` linked in. The driver sets five variables:
#
#   REPLAY_MODE        who composes the run (below)
#   REPLAY_CASE_DIR    the case directory to load (the bank's)
#   REPLAY_EQUATIONS   the equations name, e.g. AdvDiff
#   REPLAY_TREE        git's tree hash of the case directory
#   REPLAY_BLOB        git's blob hash of the mesh file
#
# REPLAY_MODE:
#   replay     one function body: load, build, start, `replay!` (signal G1)
#   host       nobody here: the file defines its reporters, and the host
#              (`replay_glue.py`) makes every call of the glue itself and hands
#              each result to a reporter (signal G2)
#   one_flag   the run to t = 2 with one flag changed at the first adapt: an
#              element the hook left alone, at the coarsest level, is marked
#              for refinement. The driver then shows that its comparison sees
#              the change (signal X1). Needs INSOLVE_TEND=2.0.
#
# Lines are tab-separated: `check <signal> OK|FAIL ...`, `record ...`,
# `summary <label> <name> <value>`, then `result glue OK|FAIL <n>` and
# `glue_done`.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const RG = JexpressoGlue
const RG_MODE = get(ENV, "REPLAY_MODE", "")
const RG_DIR = get(ENV, "REPLAY_CASE_DIR", "")
const RG_EQUATIONS = get(ENV, "REPLAY_EQUATIONS", "")
const RG_TREE = get(ENV, "REPLAY_TREE", "")
const RG_BLOB = get(ENV, "REPLAY_BLOB", "")
const RG_TEND = get(ENV, "INSOLVE_TEND", "")
const RG_SIGNAL = RG_MODE == "host" ? "G2" : (RG_MODE == "one_flag" ? "X1" : "G1")
# Segments, adapts and the final time: the deck's default end time, or t = 2.
const RG_EXPECTED = RG_MODE == "one_flag" ? (4, 3, 2.0) : (40, 39, 20.0)
const RG_FAILED = Ref(0)
const RG_READINGS = Ref(0)

rg_line(parts...) = (println(join(parts, '\t')); flush(stdout))
function rg_check(signal, ok::Bool, detail...)
    ok || (RG_FAILED[] += 1)
    rg_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end
rg_record(k, v...) = rg_line("record", k, v...)

function rg_finish()
    rg_line("result", "glue", RG_FAILED[] == 0 ? "OK" : "FAIL", RG_FAILED[])
    rg_line("glue_done")
    return nothing
end

"One reading of the run: its summary printed, and the levels judged against the sizes."
function rg_reading(label, run)
    pairs = RG.run_summary(run)
    for (name, value) in pairs
        rg_line("summary", label, name, value)
    end
    RG_READINGS[] += 1
    rg_check(RG_SIGNAL, Dict(pairs)["levels match sizes"] == "true", label, "levels_match_sizes")
    return nothing
end

# V1: was the glue loaded against the source it was verified on?
function rg_verified()
    found = RG.mismatches(RG.fingerprint(RG.jexpresso_root()), RG.VERIFIED)
    override = get(ENV, RG.UNVERIFIED_VARIABLE, "") == "1"
    rg_record("verified", isempty(found))
    rg_record("override", override)
    for text in found
        rg_record("mismatch", text)
    end
    if override
        rg_line("undeclared", "V1", isempty(found), "the override is set")
    else
        rg_check("V1", isempty(found), "source_is_the_verified_source")
    end
    return nothing
end

rg_load() = RG.load_case(RG_DIR; equations=RG_EQUATIONS, expected_tree=RG_TREE, expected_mesh_blob=RG_BLOB)

# --- The reporters: used here and by the Python host ---------------------------

function rg_report_start(run)
    rg_reading("start", run)
    return nothing
end

function rg_report_segment(run, solution)
    k = run.segments
    code = string(solution.retcode)
    rg_check(RG_SIGNAL, code == "Success", "retcode", k, code)
    return nothing
end

function rg_report_adapt(run)
    rg_reading("adapt $(run.adapts)", run)
    return nothing
end

"After the last segment: the counts, the final reading, where the run wrote."
function rg_close(run)
    segments, adapts, tend = RG_EXPECTED
    rg_check(RG_SIGNAL, run.segments == segments && run.adapts == adapts, "segments_and_adapts", run.segments, run.adapts)
    rg_check(RG_SIGNAL, run.time == tend && RG.finished(run), "final_time", run.time)
    rg_reading("final", run)
    if RG_MODE == "host"
        rg_check("G2", RG_READINGS[] == segments + 1, "readings", RG_READINGS[])
    end
    rg_record("output_dir", run.built.case.output_dir)
    rg_record("cwd_holds", join(sort!(readdir(pwd())), ","))
    rg_finish()
    return nothing
end

# --- The compositions ------------------------------------------------------------

"Mode `replay`: the whole run inside one function body."
function rg_replay_all()
    t = time()
    built = RG.build_mesh(rg_load())
    run = RG.start_run(built)
    rg_report_start(run)
    RG.replay!(run)
    rg_record("run_seconds", round(time() - t; digits=2))
    rg_close(run)
    return run
end

"Mode `one_flag`: the run to t = 2, one flag changed at the first adapt."
function rg_one_flag()
    built = RG.build_mesh(rg_load())
    run = RG.start_run(built)
    rg_report_start(run)
    while true
        solution = RG.advance!(run)
        rg_report_segment(run, solution)
        RG.finished(run) && break
        flags = RG.case_flags(run)
        if run.adapts == 0
            levels = RG.run_mesh(run).ad_lvl
            coarsest = minimum(levels)
            index = findfirst(i -> flags[i] == 0 && levels[i] == coarsest, eachindex(flags))
            rg_check("X1", index !== nothing, "an_unmarked_coarsest_element_exists")
            index === nothing && error("no unmarked element at the coarsest level to mark")
            rg_record("flags_from_the_hook", "nothing", count(==(0), flags), "refine", count(==(1), flags),
                      "coarsen", count(==(2), flags))
            flags[index] = Cint(1)
            rg_record("altered_element", index)
            rg_record("nelem_before_the_altered_adapt", RG.run_mesh(run).nelem)
        end
        RG.adapt!(run, flags)
        run.adapts == 1 && rg_record("nelem_after_the_altered_adapt", RG.run_mesh(run).nelem)
        rg_report_adapt(run)
    end
    rg_close(run)
    return run
end

rg_record("leg_mode", RG_MODE)
rg_record("julia", VERSION)
rg_record("cwd", pwd())
rg_record("active_project", Base.active_project())
rg_record("glue_dir", pkgdir(JexpressoGlue))
rg_record("case_dir", RG_DIR)
rg_record("env", "INSOLVE_TEND", isempty(RG_TEND) ? "(unset)" : RG_TEND)
rg_record("env", "OPENBLAS_NUM_THREADS", get(ENV, "OPENBLAS_NUM_THREADS", "(unset)"))
RG_MODE in ("replay", "host", "one_flag") || error("REPLAY_MODE must be replay, host or one_flag; it is \"$RG_MODE\"")
isdir(RG_DIR) || error("REPLAY_CASE_DIR is not a directory: \"$RG_DIR\"")
rg_check(RG_SIGNAL, RG_TEND == (RG_MODE == "one_flag" ? "2.0" : ""), "run_length_is_the_declared_one")
rg_verified()

RG_MODE == "replay" && rg_replay_all()
RG_MODE == "one_flag" && rg_one_flag()
RG_MODE == "host" && rg_record("host", "the reporters are defined; the host makes the calls")

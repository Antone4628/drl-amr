# Bridge B2.4: the glue's door for a second run, `reset_run` and `mesh_epoch`.
#
# Plain Julia runs this file as its script (B24_MODE=steps, the default), or a
# Python host includes it for its reporters and makes the calls itself
# (B24_MODE=host; `b24_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B24_MESH names one of three meshes of the bridge's own case,
# `advection2d_dg_bridge`, and B24_CASES is the bank's `cases` directory:
#
#   periodic  the natively periodic 4x4
#   walled    the walled 4x4
#   channel   the natively periodic channel 4x4
#
# In steps mode the file sets the deck's selector, BRIDGE_MESH, from that name;
# a host sets it before it builds its adapter.
#
# The signals judged here (the second B2 explanation file, B2.4, beat 1):
#
#   D1   a second `start_run(built)` is refused as B1.3 recorded, and the
#        door opens with `again=true` (through `reset_run`)
#   D2   a replaced run is refused by `advance!`, `adapt!`, `case_flags` and
#        `mesh_state`; the current run is not
#   E1   `mesh_epoch` is 0 after the first start and k after k resets, is not
#        moved by `advance!` or `adapt!`, and is a field of the state
#   R4   after a reset the state is the base mesh, with the counts and the
#        eight array hashes the control recorded
#   R5   `reset_run` refuses an `amr_freq` below 1, and `check_base_mesh` a
#        vector with a level above 0; a refusal moves nothing
#   Q3   two resets at one `amr_freq` give equal arrays and equal summaries;
#        a reset at `amr_freq` 1 reads `interval_T` 0.025
#   F4   the first reset's arrays are unchanged after two more resets
#
# Four readings are printed as `state` lines, alike in both hosts: `zero` (the
# first start), `reset 1`, `reset 2` (the deck's `amr_freq`) and `reset 3`
# (`amr_freq` 1).
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B24_G = JexpressoGlue
const B24_CASE = "advection2d_dg_bridge"
# Git's tree hash of the case directory, as the glue's `case_tree` printed it
# in the control, and git's blob hash of each mesh file. Written here and not
# read from the glue.
const B24_TREE = "21975615b8eb336ce32e3a6f055ebdf9e22c6b7f"
# Per mesh: the file, its blob, the counts of the base mesh's state and the
# hashes of the four arrays that differ between meshes, all as the control
# recorded them (`21_` to `23_ctl_*_lines.txt`, 2026-12-10).
const B24_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e",
                   entries=64, bare=0, wrap=16, periodic=[true, true],
                   hashes=Dict(:neighbors => "43a0684b65f90fa4", :neighbor_wrap => "15af410c25cd9da",
                               :centroid => "307121d543ae12b1", :h => "3b59cc52e36cfe2a")),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af",
                 entries=48, bare=16, wrap=0, periodic=[false, false],
                 hashes=Dict(:neighbors => "a0bd709c2ea1bee1", :neighbor_wrap => "36ccb16fe75a95ba",
                             :centroid => "9976dd1ed15dad09", :h => "ac4fe51ae5fcdfd7")),
    "channel" => (file="gate2d_4x4_channel_native.msh", blob="dc462d1d17d2d52794c500a407bdec8823d45c0f",
                  entries=56, bare=8, wrap=8, periodic=[true, false],
                  hashes=Dict(:neighbors => "89cf94f1927987d3", :neighbor_wrap => "7a1ef4cb4dda840a",
                              :centroid => "ca4fc64979fb1630", :h => "ea6de3c7722833ef")),
)
# The four arrays that are the same on every 16-element base mesh.
const B24_COMMON = Dict(:level => "b863a445d6e15f67", :family => "cd8966e132998ba",
                        :can_refine => "96aeeb960e20f707", :can_coarsen => "b863a445d6e15f67")
const B24_ARRAYS = (:level, :neighbors, :neighbor_wrap, :family, :can_refine, :can_coarsen, :centroid, :h)
const B24_MODE = get(ENV, "B24_MODE", "steps")
const B24_MESH = get(ENV, "B24_MESH", "")
const B24_CASES = get(ENV, "B24_CASES", "")
const B24_FAILED = Ref(0)

b24_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b24_record(key, values...) = b24_line("record", key, values...)
b24_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b24_hash(value) = string(hash(value); base=16)

function b24_check(signal, ok, detail...)
    ok || (B24_FAILED[] += 1)
    b24_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end

"What `f` threw, as one line of text, or the empty string if it returned."
function b24_thrown(f)
    try
        f()
        return ""
    catch err
        return b24_oneline(sprint(showerror, err))
    end
end

"Check that `f` throws a message that holds `fragment`."
function b24_refused(signal, what, f, fragment)
    message = b24_thrown(f)
    return b24_check(signal, occursin(fragment, message), what, message == "" ? "(returned)" : message)
end

"One reading as `state` lines: the globals, then a hash of each array."
function b24_report_state(label, state)
    for (key, value) in (("n_active", state.n_active), ("ndim", state.ndim), ("nvar", state.nvar),
                         ("max_level", state.max_level), ("mesh_epoch", state.mesh_epoch),
                         ("time", repr(state.time)), ("interval_T", repr(state.interval_T)),
                         ("dt_base", repr(state.dt_base)), ("amr_freq", state.amr_freq),
                         ("dt_stable", repr(state.dt_stable)), ("domain_lo", repr(state.domain_lo)),
                         ("domain_hi", repr(state.domain_hi)), ("periodic", repr(state.periodic)))
        b24_line("state", label, key, value)
    end
    for name in B24_ARRAYS
        b24_line("state", label, "hash", name, b24_hash(getfield(state, name)))
    end
    return nothing
end

"R4: the state is the base mesh the control recorded on this mesh."
function b24_check_base(label, state, spec)
    b24_check("R4", state.n_active == 16 && all(==(0), state.level), label, "16_elements_at_level_0", state.n_active)
    b24_check("R4", all(==(-1), state.family) && count(state.can_coarsen) == 0, label, "no_family_row")
    b24_check("R4", count(state.can_refine) == 16 && state.max_level == 3, label, "all_refinable_below_level_3",
              count(state.can_refine), state.max_level)
    entries = count(>=(0), state.neighbors)
    bare = count(==(-1), view(state.neighbors, :, :, 1))
    two = count(>=(0), view(state.neighbors, :, :, 2))
    wrap = count(state.neighbor_wrap)
    b24_check("R4", (entries, bare, two, wrap) == (spec.entries, spec.bare, 0, spec.wrap), label,
              "neighbor_entries_bare_sides_doubled_sides_wrap_flags", entries, bare, two, wrap)
    b24_check("R4", state.periodic == spec.periodic, label, "periodic", repr(state.periodic))
    expected = merge(B24_COMMON, spec.hashes)
    differing = [name for name in B24_ARRAYS if b24_hash(getfield(state, name)) != expected[name]]
    b24_check("R4", isempty(differing), label, "eight_array_hashes_equal_the_control's", join(differing, ","))
    return nothing
end

"The state of a run, reported and judged as a base mesh. Returns the state."
function b24_reading(label, run, spec)
    state = B24_G.mesh_state(run)
    b24_report_state(label, state)
    b24_check_base(label, state, spec)
    return state
end

"For a host: one reading of the run it holds. Returns the state's `mesh_epoch`."
b24_host_reading(label, run) = b24_reading(label, run, B24_MESHES[B24_MESH]).mesh_epoch

"For a host: the result line."
function b24_close()
    b24_line("result", "reset", B24_FAILED[] == 0 ? "OK" : "FAIL", B24_FAILED[])
    return B24_FAILED[]
end

function b24_main()
    spec = B24_MESHES[B24_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B24_CASES, B24_CASE)
    case = B24_G.load_case(directory; equations="AdvDiff", expected_tree=B24_TREE, expected_mesh_blob=spec.blob)
    inputs = case.inputs
    deck_freq = inputs[:amr_freq]
    b24_record("mesh_file", case.mesh_file)
    b24_record("deck_amr_freq", deck_freq)

    # --- The first start: not a reset ---
    built = B24_G.build_mesh(case)
    run0 = B24_G.start_run(built)
    state0 = b24_reading("zero", run0, spec)
    b24_check("E1", B24_G.mesh_epoch() == 0 && state0.mesh_epoch == 0, "zero", "epoch_is_0_after_the_first_start",
              B24_G.mesh_epoch(), state0.mesh_epoch)
    b24_refused("D1", "a_second_start_run_by_the_default_door", () -> B24_G.start_run(built), "already started a run")
    b24_check("D2", b24_thrown(() -> B24_G.mesh_state(run0)) == "", "zero", "the_current_run_still_answers")

    # --- Refusals, which move nothing ---
    b24_refused("R5", "amr_freq_0", () -> B24_G.reset_run(case; amr_freq=0), "at least one base step")
    b24_refused("R5", "a_vector_with_levels_above_0", () -> B24_G.check_base_mesh([0, 1, 0, 2]),
                "2 of the mesh's 4 elements are above level 0")
    b24_check("R5", b24_thrown(() -> B24_G.check_base_mesh(zeros(Int, 4))) == "", "a_vector_at_level_0_passes")
    b24_check("R5", B24_G.mesh_epoch() == 0 && inputs[:amr_freq] == deck_freq, "the_refusals_moved_nothing",
              B24_G.mesh_epoch(), inputs[:amr_freq])
    b24_check("D2", b24_thrown(() -> B24_G.mesh_state(run0)) == "", "zero", "the_current_run_answers_after_a_refused_reset")

    # --- The first reset ---
    run1 = B24_G.reset_run(case; amr_freq=deck_freq)
    b24_check("D1", run1 !== run0, "reset 1", "the_door_opened_and_returned_a_new_run")
    state1 = b24_reading("reset 1", run1, spec)
    summary1 = B24_G.run_summary(run1)
    kept = Dict(name => b24_hash(getfield(state1, name)) for name in B24_ARRAYS)
    b24_check("E1", B24_G.mesh_epoch() == 1 && state1.mesh_epoch == 1, "reset 1", "epoch_is_1",
              B24_G.mesh_epoch(), state1.mesh_epoch)
    for (what, f) in (("advance", () -> B24_G.advance!(run0)),
                      ("adapt", () -> B24_G.adapt!(run0, zeros(Cint, state0.n_active))),
                      ("case_flags", () -> B24_G.case_flags(run0)),
                      ("mesh_state", () -> B24_G.mesh_state(run0)))
        b24_refused("D2", string("the_replaced_run_is_refused_by_", what), f, "replaced by a later start")
    end

    # The loop's own functions do not move the epoch: one segment, then an
    # adapt whose flags all say nothing.
    moved = b24_thrown() do
        B24_G.advance!(run1)
        B24_G.adapt!(run1, zeros(Cint, state1.n_active))
    end
    b24_check("E1", moved == "", "reset 1", "one_advance_and_one_all_nothing_adapt_ran", moved)
    if moved == ""
        later = B24_G.mesh_state(run1)
        b24_check("E1", B24_G.mesh_epoch() == 1 && later.mesh_epoch == 1, "reset 1",
                  "epoch_not_moved_by_advance_or_adapt", later.mesh_epoch, repr(later.time), later.n_active, run1.adapts)
    end

    # --- A second reset at the same amr_freq ---
    run2 = B24_G.reset_run(case; amr_freq=deck_freq)
    state2 = b24_reading("reset 2", run2, spec)
    b24_check("E1", B24_G.mesh_epoch() == 2 && state2.mesh_epoch == 2, "reset 2", "epoch_is_2",
              B24_G.mesh_epoch(), state2.mesh_epoch)
    equal = count(name -> getfield(state1, name) == getfield(state2, name), B24_ARRAYS)
    b24_check("Q3", equal == length(B24_ARRAYS), "reset 2", "state_arrays_equal_reset_1's", equal)
    b24_check("Q3", B24_G.run_summary(run2) == summary1, "reset 2", "run_summary_equals_reset_1's")
    b24_check("Q3", state2.time == 0.0 && state2.interval_T == state1.interval_T, "reset 2", "time_0_and_the_same_interval",
              repr(state2.time), repr(state2.interval_T))

    # --- A third reset at amr_freq 1 ---
    run3 = B24_G.reset_run(case; amr_freq=1)
    state3 = b24_reading("reset 3", run3, spec)
    b24_check("E1", B24_G.mesh_epoch() == 3 && state3.mesh_epoch == 3, "reset 3", "epoch_is_3",
              B24_G.mesh_epoch(), state3.mesh_epoch)
    b24_check("Q3", state3.amr_freq == 1 && state3.interval_T == 0.025 && inputs[:amr_freq] == 1, "reset 3",
              "amr_freq_1_reads_interval_T_0.025", state3.amr_freq, repr(state3.interval_T))
    b24_check("Q3", isapprox(Float64(run3.prob.tspan[2]), 0.025; atol=1.0e-12), "reset 3", "the_first_segment_ends_at_0.025",
              repr(run3.prob.tspan))

    # --- What was read at the first reset, and the replaced runs ---
    unchanged = count(name -> b24_hash(getfield(state1, name)) == kept[name], B24_ARRAYS)
    b24_check("F4", unchanged == length(B24_ARRAYS), "reset 1", "its_state_arrays_are_unchanged_after_two_more_resets", unchanged)
    b24_refused("D2", "reset_1's_run_is_refused_by_mesh_state", () -> B24_G.mesh_state(run1), "replaced by a later start")
    b24_refused("D2", "reset_2's_run_is_refused_by_mesh_state", () -> B24_G.mesh_state(run2), "replaced by a later start")
    b24_check("D2", b24_thrown(() -> B24_G.mesh_state(run3)) == "", "reset 3", "the_current_run_answers")
    for (key, value) in B24_G.run_summary(run3)
        b24_record("summary_reset_3", key, value)
    end
    return nothing
end

b24_record("julia", VERSION)
b24_record("cwd", pwd())
b24_record("active_project", Base.active_project())
b24_record("mode", B24_MODE)
b24_record("mesh", B24_MESH)
b24_record("cases", B24_CASES)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b24_record("env", variable, get(ENV, variable, "(unset)"))
end
B24_MODE in ("steps", "host") || error("B24_MODE must be steps or host; it is \"$B24_MODE\"")
haskey(B24_MESHES, B24_MESH) || error("B24_MESH must be one of periodic, walled, channel; it is \"$B24_MESH\"")
if B24_MODE == "steps"
    isdir(joinpath(B24_CASES, B24_CASE)) || error("B24_CASES holds no $B24_CASE: \"$B24_CASES\"")
    b24_main()
    b24_close()
    b24_line("sequence_done")
end

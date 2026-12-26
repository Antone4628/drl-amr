# Bridge B3.1: the glue's `apply_marks`, with `solver_flags`, `eligible_flags`
# and the broken run.
#
# Plain Julia runs this file as its script (B31_MODE=steps, the default), or a
# Python host includes it for its reporter and makes the calls itself
# (B31_MODE=host; `b31_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B31_MESH names one of three meshes of the bridge's own case,
# `advection2d_dg_bridge`, and B31_CASES is the bank's `cases` directory:
#
#   periodic  the natively periodic 4x4
#   walled    the walled 4x4
#   channel   the natively periodic channel 4x4
#
# In steps mode the file sets the deck's selector, BRIDGE_MESH, from that name;
# a host sets it before it builds its adapter.
#
# Both hosts walk the same rounds, every one at the episode's initial time, and
# each is one `apply_marks`. `P` is the element that holds the control's fixed
# point and `Q` a level-0 element away from it:
#
#   reset 1   an episode on the base mesh                        16 elements
#   hold      all HOLD                                           16
#   refine    REFINE on P                                        19
#   coarsen0  COARSEN on Q, at level 0: ineligible               19
#   three     COARSEN on three of the four level-1 elements      19
#   four      COARSEN on all four                                16
#   reset 2   a second episode
#   chain1    REFINE on P                                        19
#   chain2    REFINE on P                                        31
#   chain3    REFINE on P                                        43
#   max       REFINE on P, at level 3, the maximum: ineligible   43
#
# The second reset is there because the control ran its chain from a fresh
# base mesh, and the solution hashes below are the control's.
#
# The signals judged here (the B3 explanation file, B3.1, beat 1):
#
#   M1   `solver_flags` maps -1, 0, 1 to 2, 0, 1 in a fresh `Vector{Cint}` and
#        refuses a wrong length, a `Bool` vector, a float vector and a value
#        outside the vocabulary, each by its message
#   M2   `eligible_flags` clears a refine where `can_refine` is false and a
#        coarsen where `can_coarsen` is false, leaves every other entry and
#        writes neither argument
#   M3   a refused `apply_marks` moves nothing
#   E2   `mesh_epoch` rises by one at every `apply_marks` that returns, the
#        state carries it, and time stays 0.0
#   R6   every round gives the count and the finest level above, and on the
#        periodic and the walled mesh the mass and the solution hash the
#        control's `adapt!` gave with the flags that reach the solver
#   G1   the COARSEN at level 0 and the REFINE at level 3 leave the count and
#        the solution's hash as they were, and no element is above level 3
#   G2   three COARSEN marks in one family reach `adapt!` as three 2s and
#        realize nothing
#   W1   the caller's marks are not written
#   K1   a run marked broken is refused by `advance!`, `adapt!`, `case_flags`,
#        `mesh_state` and `apply_marks`, and `reset_run` then returns a run
#        that answers
#
# After every reset and every round the reporter prints `state` lines, alike in
# both hosts: the globals, a hash of each of eight arrays, and five lines of
# the run's summary.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B31_G = JexpressoGlue
const B31_CASE = "advection2d_dg_bridge"
# Git's tree hash of the case directory and git's blob hash of each mesh file.
# Written here and not read from the glue.
const B31_TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
# Per mesh: the file, its blob, and per round the solution's hash and the mass
# as the control recorded them (`21_ctl_periodic_lines.txt` and
# `22_ctl_walled_lines.txt`, 2026-12-10). The control did not run the channel,
# so nothing is declared there and its values print as `record` lines.
const B31_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e",
                   base=(hash="fdb1360e50f68aab", mass="3.1589211927670444"),
                   one=(hash="72e67fe62d94429b", mass="3.1589211927670453"),
                   merged=(hash="e3ae1f0f5c9ffc04", mass="3.1589211927670453"),
                   two=(hash="2470b61847653b3d", mass="3.1589211927670453"),
                   three=(hash="308aca41206acc62", mass="3.1589211927670453")),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af",
                 base=(hash="52ca43e34c1e8797", mass="3.1589211927542484"),
                 one=(hash="338ec60a09e1a60a", mass="3.15892119275425"),
                 merged=(hash="715a3f1d16982a2f", mass="3.1589211927542498"),
                 two=(hash="35b6fb2971e29354", mass="3.1589211927542498"),
                 three=(hash="73dadba6dd813e9b", mass="3.15892119275425")),
    "channel" => (file="gate2d_4x4_channel_native.msh", blob="dc462d1d17d2d52794c500a407bdec8823d45c0f",
                  base=nothing, one=nothing, merged=nothing, two=nothing, three=nothing),
)
# Per round: the element count, the finest level, which of the mesh's recorded
# solutions it must equal, and whether the solution must be what it was before
# the round.
const B31_ROUNDS = Dict(
    "reset" => (count=16, finest=0, solution=:base, unchanged=false),
    "hold" => (count=16, finest=0, solution=:base, unchanged=true),
    "refine" => (count=19, finest=1, solution=:one, unchanged=false),
    "coarsen0" => (count=19, finest=1, solution=:one, unchanged=true),
    "three" => (count=19, finest=1, solution=:one, unchanged=true),
    "four" => (count=16, finest=0, solution=:merged, unchanged=false),
    "chain1" => (count=19, finest=1, solution=:one, unchanged=false),
    "chain2" => (count=31, finest=2, solution=:two, unchanged=false),
    "chain3" => (count=43, finest=3, solution=:three, unchanged=false),
    "max" => (count=43, finest=3, solution=:three, unchanged=true),
)
# The control's fixed point and its level-0 element, as fractions of the domain.
const B31_POINT = (0.26, 0.26)
const B31_OTHER = (0.76, 0.76)
const B31_ARRAYS = (:level, :neighbors, :neighbor_wrap, :family, :can_refine, :can_coarsen, :centroid, :h)
const B31_SUMMARY = ("nelem", "finest level", "levels match sizes", "mass", "hash of solution")
const B31_MODE = get(ENV, "B31_MODE", "steps")
const B31_MESH = get(ENV, "B31_MESH", "")
const B31_CASES = get(ENV, "B31_CASES", "")
const B31_FAILED = Ref(0)
# The solution's hash at the last reading, for the rounds that must not move it.
const B31_LAST = Ref("")

b31_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b31_record(key, values...) = b31_line("record", key, values...)
b31_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b31_hash(value) = string(hash(value); base=16)

function b31_check(signal, ok, detail...)
    ok || (B31_FAILED[] += 1)
    b31_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end

"What `f` threw, as one line of text, or the empty string if it returned."
function b31_thrown(f)
    try
        f()
        return ""
    catch err
        return b31_oneline(sprint(showerror, err))
    end
end

"Check that `f` throws a message that holds `fragment`."
function b31_refused(signal, what, f, fragment)
    message = b31_thrown(f)
    return b31_check(signal, occursin(fragment, message), what, message == "" ? "(returned)" : message)
end

"The one element of a state that holds the point at fractions `at` of the domain: a 1-based index."
function b31_containing(state, at)
    x = state.domain_lo[1] + at[1] * (state.domain_hi[1] - state.domain_lo[1])
    y = state.domain_lo[2] + at[2] * (state.domain_hi[2] - state.domain_lo[2])
    found = [e for e in 1:state.n_active
             if abs(state.centroid[e, 1] - x) < state.h[e, 1] / 2 && abs(state.centroid[e, 2] - y) < state.h[e, 2] / 2]
    length(found) == 1 || error("$(length(found)) elements hold the point ($x, $y); the probe expects one.")
    return found[1]
end

"One reading as `state` lines: the globals, a hash of each array, then the run's summary."
function b31_report(label, state, summary)
    for (key, value) in (("n_active", state.n_active), ("ndim", state.ndim), ("nvar", state.nvar),
                         ("max_level", state.max_level), ("mesh_epoch", state.mesh_epoch),
                         ("time", repr(state.time)), ("interval_T", repr(state.interval_T)),
                         ("dt_base", repr(state.dt_base)), ("amr_freq", state.amr_freq),
                         ("dt_stable", repr(state.dt_stable)), ("domain_lo", repr(state.domain_lo)),
                         ("domain_hi", repr(state.domain_hi)), ("periodic", repr(state.periodic)))
        b31_line("state", label, key, value)
    end
    for name in B31_ARRAYS
        b31_line("state", label, "hash", name, b31_hash(getfield(state, name)))
    end
    for name in B31_SUMMARY
        b31_line("state", label, "summary", name, summary[name])
    end
    return nothing
end

"""
The reading after a reset or a round, for both hosts: the `state` lines, then
E2, R6 and, where the round must realize nothing, G1 or G2. `key` names the
round in `B31_ROUNDS` and `epoch` is the `mesh_epoch` the reading must carry.
Returns the state's `mesh_epoch`.
"""
function b31_after(label, run, key, epoch)
    state = B31_G.mesh_state(run)
    summary = Dict(B31_G.run_summary(run))
    b31_report(label, state, summary)
    expect = B31_ROUNDS[key]
    found_hash = summary["hash of solution"]
    found_mass = summary["mass"]

    b31_check("E2", B31_G.mesh_epoch() == epoch && state.mesh_epoch == epoch, label, "mesh_epoch",
              B31_G.mesh_epoch(), state.mesh_epoch, "expected", epoch)
    b31_check("E2", state.time == 0.0 && summary["time"] == "0.0", label, "time_is_0", repr(state.time))
    b31_check("R6", state.n_active == expect.count && maximum(state.level) == expect.finest, label,
              "count_and_finest_level", state.n_active, maximum(state.level))
    b31_check("R6", summary["levels match sizes"] == "true", label, "levels_match_sizes")
    declared = getfield(B31_MESHES[B31_MESH], expect.solution)
    if declared === nothing
        b31_record("undeclared_on_this_mesh", label, "hash of solution", found_hash, "mass", found_mass)
    else
        b31_check("R6", found_hash == declared.hash && found_mass == declared.mass, label,
                  "solution_hash_and_mass_equal_the_control's", found_hash, found_mass)
    end
    if expect.unchanged
        signal = key == "three" ? "G2" : key == "hold" ? "R6" : "G1"
        b31_check(signal, found_hash == B31_LAST[], label, "the_solution_is_what_it_was_before_the_round",
                  found_hash, B31_LAST[])
    end
    if key in ("coarsen0", "max")
        b31_check("G1", count(>(state.max_level), state.level) == 0, label, "no_element_above_max_level",
                  maximum(state.level), state.max_level)
    end
    B31_LAST[] = found_hash
    return state.mesh_epoch
end

"For a host: the result line."
function b31_close()
    b31_line("result", "marks", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

"M1: `solver_flags` on vectors made by hand."
function b31_check_solver_flags()
    for marks in (Int8[-1, 0, 1, 1, 0, -1], Int32[-1, 0, 1, 1, 0, -1], Int64[-1, 0, 1, 1, 0, -1])
        kept = copy(marks)
        flags = B31_G.solver_flags(marks, 6)
        b31_check("M1", flags isa Vector{Cint} && flags == Cint[2, 0, 1, 1, 0, 2], "the_mapping",
                  string(eltype(marks)), repr(flags))
        b31_check("M1", marks == kept, "the_marks_are_not_written", string(eltype(marks)))
    end
    b31_check("M1", B31_G.solver_flags(Int8[], 0) == Cint[], "an_empty_round_on_no_elements")
    same = Cint[0, 1, 0]
    b31_check("M1", B31_G.solver_flags(same, 3) !== same, "a_fresh_vector_from_a_Vector{Cint}")
    b31_refused("M1", "a_wrong_length", () -> B31_G.solver_flags(Int8[0, 0], 3), "2 marks for 3 elements")
    b31_refused("M1", "a_Bool_vector", () -> B31_G.solver_flags([true, false, true], 3), "vector of Bool")
    b31_refused("M1", "a_float_vector", () -> B31_G.solver_flags([0.0, 1.0, -1.0], 3), "vector of integers")
    b31_refused("M1", "a_tuple", () -> B31_G.solver_flags((0, 1, -1), 3), "vector of integers")
    b31_refused("M1", "a_matrix", () -> B31_G.solver_flags(zeros(Int8, 3, 1), 3), "vector of integers")
    b31_refused("M1", "a_value_of_2", () -> B31_G.solver_flags(Int8[0, 2, 0], 3),
                "The mark at position 1 is 2; the contract's marks are")
    b31_refused("M1", "a_value_of_-2", () -> B31_G.solver_flags(Int64[-2, 0, 0], 3),
                "The mark at position 0 is -2; the contract's marks are")
    return nothing
end

"M2: `eligible_flags` on vectors made by hand."
function b31_check_eligible_flags()
    flags = Cint[1, 1, 2, 2, 0, 1, 2]
    can_refine = [true, false, true, true, false, true, false]
    can_coarsen = [true, true, true, false, false, false, true]
    kept = (copy(flags), copy(can_refine), copy(can_coarsen))
    cleared = B31_G.eligible_flags(flags, can_refine, can_coarsen)
    b31_check("M2", cleared isa Vector{Cint} && cleared == Cint[1, 0, 2, 0, 0, 1, 2], "the_clearing", repr(cleared))
    b31_check("M2", cleared !== flags && (flags, can_refine, can_coarsen) == kept,
              "a_fresh_vector_and_no_argument_written")
    nothing_to_clear = B31_G.eligible_flags(Cint[1, 2, 0], [true, true, true], [true, true, true])
    b31_check("M2", nothing_to_clear == Cint[1, 2, 0], "eligible_flags_pass_through", repr(nothing_to_clear))
    b31_refused("M2", "masks_of_another_length", () -> B31_G.eligible_flags(Cint[1, 2], [true], [true, true]),
                "masks of lengths")
    return nothing
end

"One round in steps mode: `apply_marks`, W1, and the reading. Returns the state after it."
function b31_round(label, run, marks, key, epoch)
    kept = copy(marks)
    returned = B31_G.apply_marks(run, marks)
    b31_check("W1", marks == kept, label, "the_marks_are_not_written", string(eltype(marks)))
    b31_check("E2", returned === run, label, "apply_marks_returns_the_run_it_was_given")
    b31_after(label, run, key, epoch)
    return B31_G.mesh_state(run)
end

"The flags `apply_marks` would hand to `adapt!` for these marks on this state."
b31_flags(state, marks) = B31_G.eligible_flags(B31_G.solver_flags(marks, state.n_active),
                                               state.can_refine, state.can_coarsen)

function b31_main()
    spec = B31_MESHES[B31_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B31_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    deck_freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)
    b31_record("deck_amr_freq", deck_freq)

    # --- The two pure functions, before any run ---
    b31_check_solver_flags()
    b31_check_eligible_flags()

    # --- The first start, then the first episode ---
    built = B31_G.build_mesh(case)
    B31_G.start_run(built)
    run = B31_G.reset_run(case; amr_freq=deck_freq)
    b31_after("reset 1", run, "reset", 1)
    state = B31_G.mesh_state(run)
    n = state.n_active

    # --- M3: refusals, which move nothing ---
    kept = Dict(name => b31_hash(getfield(state, name)) for name in B31_ARRAYS)
    b31_refused("M3", "one_mark_too_many", () -> B31_G.apply_marks(run, zeros(Int8, n + 1)), "marks for $n elements")
    b31_refused("M3", "a_Bool_vector", () -> B31_G.apply_marks(run, fill(true, n)), "vector of Bool")
    b31_refused("M3", "a_float_vector", () -> B31_G.apply_marks(run, zeros(Float64, n)), "vector of integers")
    b31_refused("M3", "a_value_of_2", () -> B31_G.apply_marks(run, fill(Int8(2), n)), "the contract's marks are")
    again = B31_G.mesh_state(run)
    unchanged = count(name -> b31_hash(getfield(again, name)) == kept[name], B31_ARRAYS)
    b31_check("M3", B31_G.mesh_epoch() == 1 && again.mesh_epoch == 1, "the_refusals_did_not_move_the_epoch",
              B31_G.mesh_epoch())
    b31_check("M3", unchanged == length(B31_ARRAYS), "the_state's_arrays_are_what_they_were", unchanged)
    b31_check("M3", Dict(B31_G.run_summary(run))["hash of solution"] == B31_LAST[], "the_solution_is_what_it_was")
    b31_check("M3", run.adapts == 0 && B31_G.BROKEN_RUN[] === nothing, "no_adapt_was_made_and_the_run_is_whole",
              run.adapts)

    # --- hold ---
    state = b31_round("hold", run, zeros(Int64, n), "hold", 2)

    # --- refine: REFINE on the element at the fixed point ---
    marks = zeros(Int8, state.n_active)
    marks[b31_containing(state, B31_POINT)] = 1
    state = b31_round("refine", run, marks, "refine", 3)

    # --- coarsen0: COARSEN on a level-0 element, which the glue clears ---
    marks = zeros(Int32, state.n_active)
    q = b31_containing(state, B31_OTHER)
    marks[q] = -1
    b31_check("G1", state.level[q] == 0 && !state.can_coarsen[q], "coarsen0",
              "the_marked_element_is_at_level_0_and_cannot_coarsen")
    b31_check("G1", all(==(0), b31_flags(state, marks)), "coarsen0", "the_flags_that_reach_adapt_are_all_nothing")
    state = b31_round("coarsen0", run, marks, "coarsen0", 4)

    # --- three: COARSEN on three members of the family, which pass through ---
    members = findall(==(1), state.level)
    b31_check("G2", length(members) == 4 && all(state.can_coarsen[members]), "three", "one_family_of_four_at_level_1",
              length(members))
    marks = zeros(Int8, state.n_active)
    marks[members[1:3]] .= -1
    flags = b31_flags(state, marks)
    b31_check("G2", count(==(2), flags) == 3 && count(==(1), flags) == 0, "three", "three_2s_reach_adapt", repr(flags))
    state = b31_round("three", run, marks, "three", 5)

    # --- four: COARSEN on all four ---
    marks = zeros(Int8, state.n_active)
    marks[findall(==(1), state.level)] .= -1
    state = b31_round("four", run, marks, "four", 6)

    # --- The second episode: the chain to level 3 ---
    run = B31_G.reset_run(case; amr_freq=deck_freq)
    b31_after("reset 2", run, "reset", 7)
    state = B31_G.mesh_state(run)
    for (step, epoch) in ((1, 8), (2, 9), (3, 10))
        marks = zeros(Int8, state.n_active)
        marks[b31_containing(state, B31_POINT)] = 1
        state = b31_round("chain$step", run, marks, "chain$step", epoch)
    end

    # --- max: REFINE on the level-3 element, which the glue clears ---
    marks = zeros(Int8, state.n_active)
    p = b31_containing(state, B31_POINT)
    marks[p] = 1
    b31_check("G1", state.level[p] == 3 && state.max_level == 3 && !state.can_refine[p], "max",
              "the_marked_element_is_at_max_level_and_cannot_refine", state.level[p])
    b31_check("G1", all(==(0), b31_flags(state, marks)), "max", "the_flags_that_reach_adapt_are_all_nothing")
    state = b31_round("max", run, marks, "max", 11)

    # --- K1: the broken run ---
    n = state.n_active
    B31_G.break_run!(run)
    for (what, f) in (("advance", () -> B31_G.advance!(run)),
                      ("adapt", () -> B31_G.adapt!(run, zeros(Cint, n))),
                      ("case_flags", () -> B31_G.case_flags(run)),
                      ("mesh_state", () -> B31_G.mesh_state(run)),
                      ("apply_marks", () -> B31_G.apply_marks(run, zeros(Int8, n))))
        b31_refused("K1", string("the_broken_run_is_refused_by_", what), f, "threw inside the solver")
    end
    b31_check("K1", B31_G.mesh_epoch() == 11 && run.adapts == 4 && run.segments == 0,
              "the_refusals_moved_nothing", B31_G.mesh_epoch(), run.adapts, run.segments)
    fresh = B31_G.reset_run(case; amr_freq=deck_freq)
    b31_check("K1", B31_G.BROKEN_RUN[] === nothing && B31_G.mesh_epoch() == 12, "a_reset_clears_the_mark",
              B31_G.mesh_epoch())
    b31_check("K1", b31_thrown(() -> B31_G.mesh_state(fresh)) == "", "the_new_run_answers")
    b31_refused("K1", "the_broken_run_now_reads_as_replaced", () -> B31_G.mesh_state(run), "replaced by a later start")
    return nothing
end

b31_record("julia", VERSION)
b31_record("cwd", pwd())
b31_record("active_project", Base.active_project())
b31_record("mode", B31_MODE)
b31_record("mesh", B31_MESH)
b31_record("cases", B31_CASES)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b31_record("env", variable, get(ENV, variable, "(unset)"))
end
B31_MODE in ("steps", "host") || error("B31_MODE must be steps or host; it is \"$B31_MODE\"")
haskey(B31_MESHES, B31_MESH) || error("B31_MESH must be one of periodic, walled, channel; it is \"$B31_MESH\"")
if B31_MODE == "steps"
    isdir(joinpath(B31_CASES, B31_CASE)) || error("B31_CASES holds no $B31_CASE: \"$B31_CASES\"")
    b31_main()
    b31_close()
    b31_line("sequence_done")
end

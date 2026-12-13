# Bridge B4.1: the glue's `dry_run`, with `forest_dry_run`, `realized_marks`
# and `check_dry_count`.
#
# Plain Julia runs this file as its script (B41_MODE=steps, the default), or a
# Python host includes it for its reporter and makes the calls itself
# (B41_MODE=host; `b41_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B41_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), and B41_CASES is the bank's
# `cases` directory.
#
# It includes `bridge_b3/b32_report.jl` in that file's host mode, which
# includes `b31_marks.jl` in its own. The `state` and `report` lines of every
# reading are printed by those two files' reporters, so they can be compared
# with B3.2's evidence line for line. Every check here goes through
# `b31_check`, so one count of failures serves the three files.
#
# Both hosts walk B3.2's rounds, every one at the episode's initial time, with
# one `dry_run` before each round's `apply_marks`:
#
#   reset 1, hold, refine, coarsen0, three, four          16 16 19 19 19 16
#   reset 2, chain1, chain2, chain3, max                  16 19 31 43 43
#   reset C, C all_refine, C undone                       16 64 67
#   reset D, D all_refine, D one_refine,
#            D coarsen_to_refine                          16 64 67 79
#   reset E, E all_refine, E partial, E mixed             16 64 67 67
#
# The signals judged here (the B4 explanation file, B4.1, beat 1):
#
#   C4   `realized_marks` maps 0, 1, 2 to 0, 1, -1 in a fresh `Vector{Int8}`
#        and refuses a 3; `check_dry_count` passes true triples and refuses
#        three COARSEN and a count that is one off, each by its message
#   N3   after every `dry_run` nothing the run holds has moved: the run's
#        problem, model and solution vector are the same objects; its time,
#        segments, adapts and the epoch are the same; the state's twelve
#        arrays and ten globals, the solution, the node coordinates and the
#        mass matrix are bit for bit what they were; `run_summary` prints the
#        same text; the held forest's pointer, leaves, checksum and revision
#        are the same
#   D4   at every round `dry_run` returns the control's count, and its
#        `realized` differs from the marks at the control's number of elements
#   A6   the `apply_marks` that follows gives the predicted count, and its
#        report's `realized` equals the predicted
#   G5   at coarsen0 and at max, where the glue clears the one mark, the
#        prediction is the mesh as it is and every flag HOLD
#   R9   fifty `dry_run` calls in a row with the marks of coarsen_to_refine
#        return 79 and equal flags each time, and N3 holds after the last and
#        after a forced collection
#   W4   the caller's marks are not written
#   K2   a wrong length, a `Bool` vector, a float vector and a value outside
#        the vocabulary are refused by `solver_flags`'s messages, and flags
#        that do not number the forest's leaves by `forest_dry_run`'s; a run
#        marked broken and a run a reset replaced are refused by
#        `check_current`'s; nothing moves at any of them (steps mode)
#
# After every `dry_run` the reporter prints `dry` lines, alike in both hosts:
# the predicted count, how many of each mark, and a hash of the marks.
#
# The snapshot reads the forest the run holds through its pointer, for p4est's
# checksum and the revision counter, while the model is held and under
# `GC.@preserve`. Nothing here reads through a forest's `user_pointer`, and
# nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B41_MODE = get(ENV, "B41_MODE", "steps")
const B41_MESH = get(ENV, "B41_MESH", "")
const B41_CASES = get(ENV, "B41_CASES", "")
B41_MODE in ("steps", "host") || error("B41_MODE must be steps or host; it is \"$B41_MODE\"")
B41_MESH in ("periodic", "walled") || error("B41_MESH must be periodic or walled; it is \"$B41_MESH\"")

# B3.2's file, for its reporter and its tables, and through it B3.1's: in host
# mode neither runs anything.
ENV["B32_MODE"] = "host"
ENV["B32_MESH"] = B41_MESH
ENV["B32_CASES"] = B41_CASES
include(joinpath(@__DIR__, "..", "bridge_b3", "b32_report.jl"))

const B41_P = Jexpresso.P4est_wrapper
# Per round: the count `dry_run` must return, how many of its realized flags
# differ from the marks, and whether the glue clears the round's one mark.
# The counts and the departures are the control's (`b41_controls.jl`), which
# are B3.2's.
const B41_ROUNDS = Dict(
    "hold" => (count=16, departures=0, cleared=false),
    "refine" => (count=19, departures=0, cleared=false),
    "coarsen0" => (count=19, departures=1, cleared=true),
    "three" => (count=19, departures=3, cleared=false),
    "four" => (count=16, departures=0, cleared=false),
    "chain1" => (count=19, departures=0, cleared=false),
    "chain2" => (count=31, departures=3, cleared=false),
    "chain3" => (count=43, departures=3, cleared=false),
    "max" => (count=43, departures=1, cleared=true),
    "C all_refine" => (count=64, departures=0, cleared=false),
    "C undone" => (count=67, departures=4, cleared=false),
    "D all_refine" => (count=64, departures=0, cleared=false),
    "D one_refine" => (count=67, departures=0, cleared=false),
    "D coarsen_to_refine" => (count=79, departures=6, cleared=false),
    "E all_refine" => (count=64, departures=0, cleared=false),
    "E partial" => (count=67, departures=3, cleared=false),
    "E mixed" => (count=67, departures=0, cleared=false),
)
const B41_STATE_ARRAYS = (:level, :neighbors, :neighbor_wrap, :family, :can_refine, :can_coarsen, :centroid, :h,
                          :attributes, :domain_lo, :domain_hi, :periodic)
const B41_STATE_GLOBALS = (:n_active, :ndim, :nvar, :max_level, :mesh_epoch, :time, :interval_T, :dt_base,
                           :amr_freq, :dt_stable)
const B41_REPEATS = 50
# The last prediction, kept for the reading after the round that follows it.
const B41_PREDICTED = Ref{Any}(nothing)

"Whether two arrays have one size and pairwise the same bits."
b41_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))

# --- Everything a dry run must leave alone ---------------------------------------------

"What the run holds now, with copies of what could be written in place. For both hosts."
function b41_snap(run)
    model = run.partitioned_model
    params = run.prob.p
    ptr = model.ptr_pXest
    forest, checksum = GC.@preserve model (unsafe_load(ptr), B41_P.p4est_checksum(ptr))
    return (
        ids=(objectid(run.prob), objectid(model), objectid(run.u)),
        counters=(run.time, run.segments, run.adapts, B31_G.mesh_epoch()),
        tspan=(run.prob.tspan[1], run.prob.tspan[2]),
        state=B31_G.mesh_state(run),
        summary=join((string(key, "=", value) for (key, value) in B31_G.run_summary(run)), ";"),
        u=copy(run.u),
        coords=copy(params.mesh.coords),
        M=copy(params.M),
        ptr=ptr,
        checksum=checksum,
        leaves=B31_G.forest_leaves(model),
        revision=Int(forest.revision),
    )
end

"N3, for both hosts: the run against a snapshot taken earlier. Returns whether nothing moved."
function b41_unmoved(label, snap0, run)
    now = b41_snap(run)
    arrays = count(name -> b41_bits(getfield(snap0.state, name), getfield(now.state, name)), B41_STATE_ARRAYS)
    globals = count(name -> getfield(snap0.state, name) === getfield(now.state, name), B41_STATE_GLOBALS)
    checks = (
        "run_objects" => snap0.ids == now.ids,
        "counters" => snap0.counters == now.counters,
        "tspan" => snap0.tspan == now.tspan,
        "state_arrays" => arrays == length(B41_STATE_ARRAYS),
        "state_globals" => globals == length(B41_STATE_GLOBALS),
        "summary" => snap0.summary == now.summary,
        "u_bits" => b41_bits(snap0.u, now.u),
        "coords_bits" => b41_bits(snap0.coords, now.coords),
        "M_bits" => b41_bits(snap0.M, now.M),
        "forest_pointer" => snap0.ptr == now.ptr,
        "checksum" => snap0.checksum == now.checksum,
        "leaves" => snap0.leaves == now.leaves,
        "revision" => snap0.revision == now.revision,
    )
    moved = join((name for (name, ok) in checks if !ok), " ")
    return b31_check("N3", moved == "", label, "nothing_the_run_holds_has_moved", moved == "" ? "(none)" : moved)
end

# --- The reading after a dry run, and after the round that follows it -------------------

"""
    b41_predicted(label, run, snap0, marks, n_new, realized)

The reading after one `dry_run`, for both hosts. `snap0` is the snapshot
taken before it, `marks` the marks it was handed and `n_new` and `realized`
what it returned. It prints the `dry` lines, judges N3, D4 and G5, and keeps
the prediction for `b41_agreed`.
"""
function b41_predicted(label, run, snap0, marks, n_new, realized)
    asked = Int8[Int8(mark) for mark in marks]
    got = Int8[Int8(flag) for flag in realized]
    n_old, predicted = length(asked), Int(n_new)
    b31_line("dry", label, "count", predicted)
    b31_line("dry", label, "realized", "coarsen", count(==(-1), got), "hold", count(==(0), got), "refine",
             count(==(1), got))
    b31_line("dry", label, "hash", b31_hash(got))
    b41_unmoved(label, snap0, run)
    expect = B41_ROUNDS[label]
    b31_check("D4", predicted == expect.count, label, "the_predicted_count_is_the_control's", predicted, expect.count)
    b31_check("D4", length(got) == n_old, label, "one_realized_flag_per_element", length(got), n_old)
    differing = length(got) == n_old ? count(p -> got[p] != asked[p], 1:n_old) : -1
    b31_check("D4", differing == expect.departures, label, "predicted_flags_that_differ_from_the_marks", differing,
              "expected", expect.departures)
    expect.cleared &&
        b31_check("G5", predicted == n_old && all(==(0), got), label, "a_cleared_mark_predicts_the_mesh_as_it_is")
    B41_PREDICTED[] = (label=label, n_new=predicted, realized=got)
    return nothing
end

"A6, for both hosts: the report of the round against the prediction kept for it."
function b41_agreed(label, record)
    kept = B41_PREDICTED[]
    if kept === nothing || kept.label != label
        b31_check("A6", false, label, "no_prediction_was_kept_for_this_round")
        return nothing
    end
    b31_check("A6", length(record.new_kind) == kept.n_new, label, "apply_marks_gives_the_predicted_count",
              length(record.new_kind), kept.n_new)
    b31_check("A6", record.realized == kept.realized, label, "the_report's_realized_equals_the_predicted")
    return nothing
end

"For a host: the result line."
function b41_close()
    b31_line("result", "dry", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

# --- The pure functions, on values made by hand -----------------------------------------

"C4: `realized_marks` and `check_dry_count` on values made by hand. For both hosts."
function b41_check_pure()
    flags = Cint[0, 1, 2, 2, 1, 0]
    kept = copy(flags)
    marks = B31_G.realized_marks(flags)
    b31_check("C4", marks isa Vector{Int8} && marks == Int8[0, 1, -1, -1, 1, 0], "the_mapping", repr(marks))
    b31_check("C4", flags == kept, "the_flags_are_not_written")
    b31_check("C4", B31_G.realized_marks(Cint[]) == Int8[], "no_flag_gives_no_mark")
    b31_check("C4", B31_G.realized_marks(B31_G.solver_flags(Int8[-1, 0, 1], 3)) == Int8[-1, 0, 1],
              "it_reads_solver_flags_backward")
    b31_refused("C4", "a_flag_of_3", () -> B31_G.realized_marks(Cint[0, 3, 0]),
                "The realized flag at position 1 is 3")
    passes(n_old, realized, n_new) = b31_thrown(() -> B31_G.check_dry_count(n_old, realized, n_new)) == ""
    b31_check("C4", passes(5, Int8[0, 0, 0, 0, 0], 5), "a_count_that_holds")
    b31_check("C4", passes(5, Int8[1, 0, 0, 0, 0], 8), "one_refine_adds_three")
    b31_check("C4", passes(8, Int8[-1, -1, -1, -1, 0, 0, 0, 0], 5), "one_merge_takes_three")
    b31_check("C4", passes(8, Int8[-1, -1, -1, -1, 1, 0, 0, 0], 8), "a_merge_beside_a_refine")
    b31_refused("C4", "three_coarsen", () -> B31_G.check_dry_count(5, Int8[-1, -1, -1, 0, 0], 5),
                "siblings merge in fours")
    b31_refused("C4", "a_count_one_off", () -> B31_G.check_dry_count(5, Int8[1, 0, 0, 0, 0], 7),
                "the predicted marks give 8 from 5 elements")
    return nothing
end

# --- The sequence, in steps mode ----------------------------------------------------------

"One round in steps mode: `dry_run`, its reading, `apply_marks` and its reading. Returns the state after it."
function b41_round(label, run, marks, key, epoch)
    kept = copy(marks)
    snap0 = b41_snap(run)
    record = B31_G.dry_run(run, marks)
    b31_check("W4", marks == kept, label, "the_marks_are_not_written", string(eltype(marks)))
    b31_check("D4", record isa B31_G.DryRecord && record.n_active isa Int && record.realized isa Vector{Int8}, label,
              "a_dry_record_with_an_int_and_a_vector_of_int8")
    b41_predicted(label, run, snap0, marks, record.n_active, record.realized)
    before = B31_G.mesh_state(run)
    B31_G.apply_marks(run, marks)
    report = b32_after(label, run, before, marks, key, epoch)
    b41_agreed(label, report)
    return B31_G.mesh_state(run)
end

"R9 in steps mode: the same `dry_run` fifty times, then a forced collection."
function b41_repeat(label, run, marks)
    snap0 = b41_snap(run)
    wanted = B31_G.dry_run(run, marks)
    same = 0
    for _ in 1:B41_REPEATS
        again = B31_G.dry_run(run, marks)
        same += again.n_active == wanted.n_active && again.realized == wanted.realized &&
                again.realized !== wanted.realized
    end
    b31_check("R9", same == B41_REPEATS && wanted.n_active == 79, label, "every_call_returns_79_and_equal_fresh_flags",
              same, wanted.n_active)
    b41_unmoved(label * " after_the_last", snap0, run)
    GC.gc()
    b41_unmoved(label * " after_a_collection", snap0, run)
    return nothing
end

"K2 in steps mode, after the last round: the refusals, the broken run and the replaced run."
function b41_refusals(case, run, freq)
    n = B31_G.mesh_state(run).n_active
    snap0 = b41_snap(run)
    b31_refused("K2", "one_mark_too_many", () -> B31_G.dry_run(run, zeros(Int8, n + 1)), "marks for $n elements")
    b31_refused("K2", "a_Bool_vector", () -> B31_G.dry_run(run, fill(true, n)), "vector of Bool")
    b31_refused("K2", "a_float_vector", () -> B31_G.dry_run(run, zeros(Float64, n)), "vector of integers")
    b31_refused("K2", "a_value_of_2", () -> B31_G.dry_run(run, fill(Int8(2), n)), "the contract's marks are")
    b31_refused("K2", "flags_that_do_not_number_the_leaves",
                () -> B31_G.forest_dry_run(run.partitioned_model, Cint[0]), "1 flags for a forest of $n leaves")
    b41_unmoved("K2 refusals", snap0, run)

    epoch, adapts = B31_G.mesh_epoch(), run.adapts
    B31_G.break_run!(run)
    b31_refused("K2", "the_broken_run_is_refused", () -> B31_G.dry_run(run, zeros(Int8, n)), "threw inside the solver")
    b31_check("K2", B31_G.mesh_epoch() == epoch && run.adapts == adapts, "the_refusal_moved_nothing",
              B31_G.mesh_epoch(), run.adapts)
    fresh = B31_G.reset_run(case; amr_freq=freq)
    b31_refused("K2", "the_replaced_run_is_refused", () -> B31_G.dry_run(run, zeros(Int8, n)),
                "replaced by a later start")
    answer = B31_G.dry_run(fresh, zeros(Int8, 16))
    b31_check("K2", answer.n_active == 16 && all(==(0), answer.realized) && B31_G.mesh_epoch() == epoch + 1,
              "the_new_run_answers_and_only_the_reset_raised_the_epoch", answer.n_active, B31_G.mesh_epoch())
    return nothing
end

function b41_main()
    spec = B31_MESHES[B41_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B41_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)

    # --- The two pure functions, before any run ---
    b41_check_pure()

    # --- The first start, then B3.1's first episode ---
    built = B31_G.build_mesh(case)
    B31_G.start_run(built)
    run = B31_G.reset_run(case; amr_freq=freq)
    b31_after("reset 1", run, "reset", 1)
    state = B31_G.mesh_state(run)
    state = b41_round("hold", run, zeros(Int64, state.n_active), "hold", 2)
    state = b41_round("refine", run, b32_marks(state, 0, B31_POINT => 1), "refine", 3)
    state = b41_round("coarsen0", run, b32_marks(state, 0, B31_OTHER => -1), "coarsen0", 4)
    marks = zeros(Int32, state.n_active)
    marks[findall(==(1), state.level)[1:3]] .= -1
    state = b41_round("three", run, marks, "three", 5)
    marks = zeros(Int8, state.n_active)
    marks[findall(==(1), state.level)] .= -1
    state = b41_round("four", run, marks, "four", 6)

    # --- B3.1's second episode: the chain to level 3, then a cleared refine ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b31_after("reset 2", run, "reset", 7)
    state = B31_G.mesh_state(run)
    for (link, epoch) in ((1, 8), (2, 9), (3, 10))
        state = b41_round("chain$link", run, b32_marks(state, 0, B31_POINT => 1), "chain$link", epoch)
    end
    state = b41_round("max", run, b32_marks(state, 0, B31_POINT => 1), "max", 11)

    inner = (a => -1 for a in B32_INNER)
    # --- Episode C: a complete family's coarsen undone by balance ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b32_after_reset("reset C", run, 12)
    state = b41_round("C all_refine", run, b32_marks(B31_G.mesh_state(run), 1), "", 13)
    state = b41_round("C undone", run, b32_marks(state, 0, inner..., (0.5625, 0.5625) => 1), "", 14)

    # --- Episode D: the repeated calls, then a COARSEN mark that comes back REFINE ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b32_after_reset("reset D", run, 15)
    state = b41_round("D all_refine", run, b32_marks(B31_G.mesh_state(run), 1), "", 16)
    state = b41_round("D one_refine", run, b32_marks(state, 0, (0.5625, 0.3125) => 1), "", 17)
    marks = b32_marks(state, 0, inner..., (0.53125, 0.28125) => 1)
    b41_repeat("D repeat", run, marks)
    state = b41_round("D coarsen_to_refine", run, marks, "", 18)

    # --- Episode E: a partly marked family beside a refine, then a merge and a refine together ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b32_after_reset("reset E", run, 19)
    state = b41_round("E all_refine", run, b32_marks(B31_G.mesh_state(run), 1), "", 20)
    three = (a => -1 for a in B32_INNER[1:3])
    state = b41_round("E partial", run, b32_marks(state, 0, three..., B32_INNER[4] => 1), "", 21)
    corner = (a => -1 for a in B32_CORNER)
    state = b41_round("E mixed", run, b32_marks(state, 0, corner..., (0.5625, 0.5625) => 1), "", 22)
    b31_check("D4", B31_G.mesh_epoch() == 22, "end", "twenty-two_epochs_and_no_dry_run_raised_one", B31_G.mesh_epoch())

    # --- K2, last: it breaks the run and resets ---
    b41_refusals(case, run, freq)
    return nothing
end

b31_record("b41_mode", B41_MODE)
if B41_MODE == "steps"
    isdir(joinpath(B41_CASES, B31_CASE)) || error("B41_CASES holds no $B31_CASE: \"$B41_CASES\"")
    b41_main()
    b41_close()
    b31_line("sequence_done")
end

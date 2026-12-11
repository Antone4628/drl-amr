# Bridge B3.2: the glue's `adapt_report`, with `walk_levels` and `check_rows`.
#
# Plain Julia runs this file as its script (B32_MODE=steps, the default), or a
# Python host includes it for its reporter and makes the calls itself
# (B32_MODE=host; `b32_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B32_MESH names one of three meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic`, `walled` or `channel`), and B32_CASES is
# the bank's `cases` directory.
#
# It includes `b31_marks.jl`, which sits beside it, in that file's host mode,
# and uses its reporter: the `state` lines of B3.1's eleven readings are
# printed and judged by `b31_after`, so they can be compared with B3.1's
# evidence line for line. Every check here goes through `b31_check`, so one
# count of failures serves both files.
#
# Both hosts walk the same rounds, every one at the episode's initial time.
# The first eleven readings are B3.1's. The rest are the control's
# (`b32_controls.jl`), from the scripted harness's scripts:
#
#   reset 1, hold, refine, coarsen0, three, four          16 16 19 19 19 16
#   reset 2, chain1, chain2, chain3, max                  16 19 31 43 43
#   reset C, C all_refine, C undone                       16 64 67
#   reset D, D all_refine, D one_refine,
#            D coarsen_to_refine                          16 64 67 79
#   reset E, E all_refine, E partial, E mixed             16 64 67 67
#
# The signals judged here (the B3 explanation file, B3.2, beat 1):
#
#   W2   `walk_levels` on vectors made by hand: all HOLD, one refine, one
#        merge with its family row in child order, a merge beside a refine;
#        fresh arrays, no argument written; each refusal by its message
#   X1   `check_rows` passes true rows made by hand and refuses a merged row
#        with two children exchanged, a child under another parent, and an
#        unchanged row whose center moved
#   A4   `adapt_report` refuses two states of one epoch, two states two epochs
#        apart and two states in the wrong order
#   R7   at every round the count is the control's, and the report's three
#        arrays equal the order-free reading from the integer cells
#   L3   every new element's level is the level of each old element its row
#        names plus that element's realized flag
#   G3   at coarsen0 and max every realized flag is HOLD; at three, undone and
#        partial every COARSEN mark reads HOLD; at coarsen_to_refine the six
#        departures are the harness's
#   Q4   the adaptivity glue of the model the run holds names the same old
#        elements in every row and gives the same realized flags
#   F5   a second `adapt_report` on the same two states returns equal arrays
#        that are not the same arrays, and the old state's arrays are what
#        they were
#   E3   `mesh_epoch` rises by one at every round, the report's two epochs are
#        the two states', and time stays 0.0
#
# On the channel the counts and the departures of episodes C, D and E are not
# declared, since the control did not run that mesh: they print as `record`
# lines.
#
# After every round the reporter prints `report` lines, alike in both hosts:
# the two epochs, the two counts, how many of each mark and of each kind, and
# a hash of each of the three arrays.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`, and nothing reads a forest pointer.
using Jexpresso
using JexpressoGlue

const B32_MODE = get(ENV, "B32_MODE", "steps")
const B32_MESH = get(ENV, "B32_MESH", "")
const B32_CASES = get(ENV, "B32_CASES", "")
B32_MODE in ("steps", "host") || error("B32_MODE must be steps or host; it is \"$B32_MODE\"")

# B3.1's file, for its reporter and its tables: in host mode it runs nothing.
ENV["B31_MODE"] = "host"
ENV["B31_MESH"] = B32_MESH
ENV["B31_CASES"] = B32_CASES
include(joinpath(@__DIR__, "b31_marks.jl"))

# Base cells along x and y.
const B32_BASE = (4, 4)
# The scripted harness's two families, as fractions of the domain.
const B32_INNER = ((0.3125, 0.3125), (0.4375, 0.3125), (0.3125, 0.4375), (0.4375, 0.4375))
const B32_CORNER = ((0.0625, 0.0625), (0.1875, 0.0625), (0.0625, 0.1875), (0.1875, 0.1875))
const B32_RTOL = 1.0e-9
# Per round: the count for a round that is not B3.1's (B3.1's are judged by
# `b31_after`), how many realized flags differ from the marks, whether every
# realized flag is HOLD, and whether every COARSEN mark reads HOLD.
const B32_ROUNDS = Dict(
    "hold" => (count=nothing, departures=0, all_hold=true, coarsen_holds=false),
    "refine" => (count=nothing, departures=0, all_hold=false, coarsen_holds=false),
    "coarsen0" => (count=nothing, departures=1, all_hold=true, coarsen_holds=true),
    "three" => (count=nothing, departures=3, all_hold=true, coarsen_holds=true),
    "four" => (count=nothing, departures=0, all_hold=false, coarsen_holds=false),
    "chain1" => (count=nothing, departures=0, all_hold=false, coarsen_holds=false),
    "chain2" => (count=nothing, departures=3, all_hold=false, coarsen_holds=false),
    "chain3" => (count=nothing, departures=3, all_hold=false, coarsen_holds=false),
    "max" => (count=nothing, departures=1, all_hold=true, coarsen_holds=false),
    "C all_refine" => (count=64, departures=0, all_hold=false, coarsen_holds=false),
    "C undone" => (count=67, departures=4, all_hold=false, coarsen_holds=true),
    "D all_refine" => (count=64, departures=0, all_hold=false, coarsen_holds=false),
    "D one_refine" => (count=67, departures=0, all_hold=false, coarsen_holds=false),
    "D coarsen_to_refine" => (count=79, departures=6, all_hold=false, coarsen_holds=false),
    "E all_refine" => (count=64, departures=0, all_hold=false, coarsen_holds=false),
    "E partial" => (count=67, departures=3, all_hold=false, coarsen_holds=true),
    "E mixed" => (count=67, departures=0, all_hold=false, coarsen_holds=false),
)
# The six departures of `coarsen_to_refine`, as the harness's script pins
# them: address, mark, realized flag.
const B32_SIX = Set([
    ("(0.3125, 0.3125)", -1, 0), ("(0.4375, 0.3125)", -1, 1), ("(0.3125, 0.4375)", -1, 0),
    ("(0.4375, 0.4375)", -1, 0), ("(0.4375, 0.1875)", 0, 1), ("(0.5625, 0.1875)", 0, 1),
])

"An element's centroid as fractions of the domain, as text."
function b32_address(state, e)
    u = (state.centroid[e, 1] - state.domain_lo[1]) / (state.domain_hi[1] - state.domain_lo[1])
    v = (state.centroid[e, 2] - state.domain_lo[2]) / (state.domain_hi[2] - state.domain_lo[2])
    return string("(", round(u; digits=6), ", ", round(v; digits=6), ")")
end

# --- The order-free reading ----------------------------------------------------------

"Each element's `(level, ix, iy)` on the uniform grid of its own level, by position."
function b32_cells(state)
    keys = Vector{NTuple{3,Int}}(undef, state.n_active)
    for e in 1:state.n_active
        level = Int(state.level[e])
        index = (0, 0)
        for axis in 1:2
            across = B32_BASE[axis] << level
            u = (state.centroid[e, axis] - state.domain_lo[axis]) / (state.domain_hi[axis] - state.domain_lo[axis])
            i = round(Int, u * across - 0.5)
            (abs((i + 0.5) / across - u) <= B32_RTOL && 0 <= i < across) ||
                error("Element $e at level $level is not at a cell center of its level's grid on axis $axis: u = $u.")
            index = axis == 1 ? (i, index[2]) : (index[1], i)
        end
        keys[e] = (level, index[1], index[2])
    end
    return keys
end

b32_parent(key) = (key[1] - 1, key[2] >> 1, key[3] >> 1)
"A cell's children in the contract's child order: c = ix + 2 iy."
b32_children(key) = [(key[1] + 1, 2 * key[2] + (c & 1), 2 * key[3] + (c >> 1)) for c in 0:3]

"""
`realized`, `new_to_old` and `new_kind` from the two sets of cells alone, by
the mock's rules (`backends/mock_quad/realize.py`). It assumes nothing about
either order. A cell that fits no rule gives -128 or kind -1.
"""
function b32_by_cells(old_keys, new_keys)
    old_at = Dict(key => p for (p, key) in enumerate(old_keys))
    new_set = Set(new_keys)
    realized = fill(Int8(-128), length(old_keys))
    for (p, key) in enumerate(old_keys)
        if key in new_set
            realized[p] = 0
        elseif key[1] > 0 && b32_parent(key) in new_set
            realized[p] = -1
        elseif all(child -> child in new_set, b32_children(key))
            realized[p] = 1
        end
    end
    new_to_old = fill(Int32(-1), length(new_keys), 4)
    new_kind = fill(Int8(-1), length(new_keys))
    for (q, key) in enumerate(new_keys)
        if haskey(old_at, key)
            new_kind[q] = 0
            new_to_old[q, 1] = old_at[key] - 1
        elseif key[1] > 0 && haskey(old_at, b32_parent(key))
            new_kind[q] = 1
            new_to_old[q, 1] = old_at[b32_parent(key)] - 1
        elseif all(child -> haskey(old_at, child), b32_children(key))
            new_kind[q] = 2
            for (c, child) in enumerate(b32_children(key))
                new_to_old[q, c] = old_at[child] - 1
            end
        end
    end
    return realized, new_to_old, new_kind
end

# --- The adaptivity glue -----------------------------------------------------------

"""
Whether the adaptivity glue of the model the run holds names the same old
elements as `record` in every row and gives the same realized flags, as
`(rows, flags, map)`: two answers and `vector` or `table`.
"""
function b32_glue_agrees(run, record)
    glue = run.partitioned_model.dmodel.models.item_ref[].glue
    cells = glue.n2o_faces_map[end]
    is_vector = eltype(cells) <: Integer
    n_new = length(record.new_kind)
    rows = [is_vector ? [Int(cells[q])] : collect(Int, cells[q]) for q in 1:n_new]
    same = 0
    for q in 1:n_new
        mine = sort([Int(o) + 1 for o in record.new_to_old[q, :] if o >= 0])
        same += mine == sort(rows[q])
    end
    back = glue.o2n_faces_map
    realized = fill(Int8(-128), length(record.realized))
    for p in eachindex(realized)
        images = collect(Int, back[p])
        if length(images) == 4
            realized[p] = 1
        elseif length(images) == 1
            realized[p] = length(rows[images[1]]) == 4 ? -1 : 0
        end
    end
    return same == n_new, realized == record.realized, is_vector ? "vector" : "table"
end

# --- The reading after a round -----------------------------------------------------

"One report as `report` lines: the epochs, the counts, the marks, the kinds and three hashes."
function b32_report_lines(label, record)
    b31_line("report", label, "epochs", record.epoch_old, record.epoch_new)
    b31_line("report", label, "counts", length(record.realized), length(record.new_kind))
    b31_line("report", label, "realized", "coarsen", count(==(-1), record.realized), "hold",
             count(==(0), record.realized), "refine", count(==(1), record.realized))
    b31_line("report", label, "new_kind", "unchanged", count(==(0), record.new_kind), "child",
             count(==(1), record.new_kind), "merged", count(==(2), record.new_kind))
    for name in (:realized, :new_to_old, :new_kind)
        b31_line("report", label, "hash", name, b31_hash(getfield(record, name)))
    end
    return nothing
end

"""
    b32_after(label, run, before, marks, key, epoch)

The reading after one round, for both hosts. `before` is the glue's state
read before the round and `marks` the round's marks, one per element of
`before`. `key` names the round in B3.1's table when it is one of B3.1's and
is the empty string otherwise. `epoch` is the `mesh_epoch` the new state must
carry. It makes the report by `adapt_report`, prints its `report` lines,
judges E3, F5, R7, L3, G3 and Q4, then prints the `state` lines: through
`b31_after` for a round of B3.1's. Returns the report.
"""
function b32_after(label, run, before, marks, key, epoch)
    watched = (:level, :family, :centroid, :h)
    kept = Dict(name => b31_hash(getfield(before, name)) for name in watched)
    after = B31_G.mesh_state(run)
    record = B31_G.adapt_report(before, after)
    again = B31_G.adapt_report(before, after)
    b32_report_lines(label, record)
    n_old, n_new = before.n_active, after.n_active
    expect = B32_ROUNDS[label]
    declared = B32_MESH != "channel" || expect.count === nothing

    b31_check("E3", (before.mesh_epoch, after.mesh_epoch) == (epoch - 1, epoch) &&
              (record.epoch_old, record.epoch_new) == (epoch - 1, epoch), label,
              "the_epochs_of_the_states_and_of_the_report", before.mesh_epoch, after.mesh_epoch,
              record.epoch_old, record.epoch_new)
    b31_check("E3", before.time == 0.0 && after.time == 0.0, label, "time_is_0")

    arrays = (:realized, :new_to_old, :new_kind)
    b31_check("F5", all(name -> getfield(again, name) == getfield(record, name), arrays) &&
              all(name -> getfield(again, name) !== getfield(record, name), arrays), label,
              "a_second_report_has_equal_arrays_that_are_not_the_same_arrays")
    b31_check("F5", all(name -> b31_hash(getfield(before, name)) == kept[name], watched), label,
              "the_old_state's_arrays_are_what_they_were")

    b31_check("R7", record.realized isa Vector{Int8} && record.new_to_old isa Matrix{Int32} &&
              record.new_kind isa Vector{Int8} && length(record.realized) == n_old &&
              size(record.new_to_old) == (n_new, 4) && length(record.new_kind) == n_new, label,
              "the_arrays'_types_and_shapes", n_old, n_new)
    by_cells = b32_by_cells(b32_cells(before), b32_cells(after))
    b31_check("R7", record.realized == by_cells[1], label, "realized_equals_the_reading_from_cells")
    b31_check("R7", record.new_to_old == by_cells[2], label, "new_to_old_equals_the_reading_from_cells")
    b31_check("R7", record.new_kind == by_cells[3], label, "new_kind_equals_the_reading_from_cells")

    stale = 0
    for q in 1:n_new, slot in 1:4
        o = record.new_to_old[q, slot] + 1
        o >= 1 && after.level[q] != before.level[o] + record.realized[o] && (stale += 1)
    end
    b31_check("L3", stale == 0, label, "every_new_level_is_the_old_level_plus_the_realized_flag", stale)

    departed = findall(p -> record.realized[p] != marks[p], 1:n_old)
    if declared
        b31_check("G3", length(departed) == expect.departures, label, "realized_flags_that_differ_from_the_marks",
                  length(departed), "expected", expect.departures)
    else
        b31_record("undeclared_on_this_mesh", label, "departures", length(departed))
    end
    expect.all_hold &&
        b31_check("G3", all(==(0), record.realized), label, "every_realized_flag_is_HOLD")
    if expect.coarsen_holds
        asked = findall(p -> marks[p] == -1, 1:n_old)
        b31_check("G3", !isempty(asked) && all(p -> record.realized[p] == 0, asked), label,
                  "every_COARSEN_mark_reads_HOLD", length(asked))
    end
    if label == "D coarsen_to_refine" && declared
        found = Set((b32_address(before, p), Int(marks[p]), Int(record.realized[p])) for p in departed)
        b31_check("G3", found == B32_SIX, label, "the_six_departures_are_the_harness's",
                  join(sort!(collect(string(item) for item in found)), " "))
    end

    answer = try
        b32_glue_agrees(run, record)
    catch err
        b31_oneline(sprint(showerror, err))
    end
    if answer isa String
        b31_check("Q4", false, label, "the_adaptivity_glue_could_not_be_read", answer)
    else
        b31_check("Q4", answer[1] && answer[2], label, "the_adaptivity_glue_agrees_in_rows_and_in_realized",
                  answer[1], answer[2], answer[3])
    end

    if haskey(B31_ROUNDS, key)
        b31_after(label, run, key, epoch)
    else
        summary = Dict(B31_G.run_summary(run))
        b31_report(label, after, summary)
        if declared
            b31_check("R7", n_new == expect.count, label, "the_count_is_the_control's", n_new, expect.count)
        else
            b31_record("undeclared_on_this_mesh", label, "count", n_new)
        end
        b31_check("R7", summary["levels match sizes"] == "true", label, "levels_match_sizes")
    end
    return record
end

"The reading after a reset that begins one of the episodes C, D and E: the `state` lines and the base mesh."
function b32_after_reset(label, run, epoch)
    state = B31_G.mesh_state(run)
    b31_report(label, state, Dict(B31_G.run_summary(run)))
    b31_check("E3", state.mesh_epoch == epoch && state.time == 0.0, label, "a_reset_at_the_epoch", state.mesh_epoch)
    b31_check("R7", state.n_active == 16 && maximum(state.level) == 0, label, "the_base_mesh", state.n_active)
    return state.mesh_epoch
end

"For a host: the result line."
function b32_close()
    b31_line("result", "report", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

# --- The pure functions, on arrays made by hand -------------------------------------

"W2: `walk_levels` on vectors made by hand."
function b32_check_walk()
    none(n) = fill(Int32(-1), n, 4)
    walk = B31_G.walk_levels
    # Five elements: a family of four whose members in element order are the
    # children 2, 0, 3, 1, then one element at level 0.
    five = vcat(repeat(Int32[1 3 0 2], 4), Int32[-1 -1 -1 -1])
    cases = (
        ("all_hold", Int32[0, 0], none(2), Int32[0, 0],
         Int8[0, 0], Int32[0 -1 -1 -1; 1 -1 -1 -1], Int8[0, 0]),
        ("one_refine", Int32[0, 0], none(2), Int32[1, 1, 1, 1, 0],
         Int8[1, 0], Int32[0 -1 -1 -1; 0 -1 -1 -1; 0 -1 -1 -1; 0 -1 -1 -1; 1 -1 -1 -1], Int8[1, 1, 1, 1, 0]),
        ("one_merge", Int32[1, 1, 1, 1, 0], five, Int32[0, 0],
         Int8[-1, -1, -1, -1, 0], Int32[1 3 0 2; 4 -1 -1 -1], Int8[2, 0]),
        ("a_merge_beside_a_refine", Int32[1, 1, 1, 1, 0], five, Int32[0, 1, 1, 1, 1],
         Int8[-1, -1, -1, -1, 1], Int32[1 3 0 2; 4 -1 -1 -1; 4 -1 -1 -1; 4 -1 -1 -1; 4 -1 -1 -1],
         Int8[2, 1, 1, 1, 1]),
        ("no_element", Int32[], none(0), Int32[], Int8[], none(0), Int8[]),
    )
    for (name, old_level, family, new_level, realized, new_to_old, new_kind) in cases
        kept = (copy(old_level), copy(family), copy(new_level))
        found = walk(old_level, family, new_level)
        b31_check("W2", found[1] == realized && found[2] == new_to_old && found[3] == new_kind, name,
                  "the_three_arrays", repr(found[1]), repr(found[3]))
        b31_check("W2", found[1] isa Vector{Int8} && found[2] isa Matrix{Int32} && found[3] isa Vector{Int8} &&
                  size(found[2]) == (length(new_level), 4), name, "their_types_and_shapes")
        b31_check("W2", (old_level, family, new_level) == kept && found[2] !== family, name,
                  "no_argument_is_written")
    end
    twice = (walk(Int32[0, 0], none(2), Int32[0, 0]), walk(Int32[0, 0], none(2), Int32[0, 0]))
    b31_check("W2", twice[1][1] !== twice[2][1] && twice[1][2] !== twice[2][2], "fresh_arrays_at_every_call")
    wide = walk(Int64[0, 0], Int64[-1 -1 -1 -1; -1 -1 -1 -1], Int64[1, 1, 1, 1, 0])
    b31_check("W2", wide[1] == Int8[1, 0] && wide[3] == Int8[1, 1, 1, 1, 0], "levels_of_another_integer_type")

    b31_refused("W2", "a_level_two_apart", () -> walk(Int32[0], none(1), Int32[2, 2, 2, 2]),
                "one adapt moves an element one level at most")
    b31_refused("W2", "a_refine_into_two_levels", () -> walk(Int32[0], none(1), Int32[1, 1, 1, 2]),
                "are not four elements of one level")
    b31_refused("W2", "a_refine_with_three_new_elements", () -> walk(Int32[0], none(1), Int32[1, 1, 1]),
                "are not four elements of one level")
    b31_refused("W2", "a_merge_from_two_levels", () -> walk(Int32[1, 1, 1, 0], none(4), Int32[0, 0]),
                "was coarsened, and old elements")
    b31_refused("W2", "a_merge_with_no_family_row", () -> walk(Int32[1, 1, 1, 1], none(4), Int32[0]),
                "not those four")
    b31_refused("W2", "the_new_side_used_up_first", () -> walk(Int32[0, 0], none(2), Int32[0]),
                "The new mesh's 1 elements are used up at old element 2")
    b31_refused("W2", "the_old_side_used_up_first", () -> walk(Int32[0], none(1), Int32[0, 0]),
                "The old mesh's 1 elements are used up at new element 2")
    b31_refused("W2", "a_family_array_three_wide", () -> walk(Int32[0, 0], fill(Int32(-1), 2, 3), Int32[0, 0]),
                "it must be (2, 4)")
    return nothing
end

"X1: `check_rows` on two unit cells and the four quarters of the first, made by hand."
function b32_check_rows()
    check = B31_G.check_rows
    lo, hi = [0.0, 0.0], [2.0, 1.0]
    # Two elements: A and B.
    two_c = [0.5 0.5; 1.5 0.5]
    two_h = [1.0 1.0; 1.0 1.0]
    # Five elements: A's children in child order, then B.
    five_c = [0.25 0.25; 0.75 0.25; 0.25 0.75; 0.75 0.75; 1.5 0.5]
    five_h = [0.5 0.5; 0.5 0.5; 0.5 0.5; 0.5 0.5; 1.0 1.0]
    refine = Int32[0 -1 -1 -1; 0 -1 -1 -1; 0 -1 -1 -1; 0 -1 -1 -1; 1 -1 -1 -1]
    merge = Int32[0 1 2 3; 4 -1 -1 -1]
    same = Int32[0 -1 -1 -1; 1 -1 -1 -1]
    passes(f) = b31_thrown(f) == ""
    b31_check("X1", passes(() -> check(same, Int8[0, 0], two_c, two_h, two_c, two_h, lo, hi)), "unchanged_rows_pass")
    b31_check("X1", passes(() -> check(refine, Int8[1, 1, 1, 1, 0], two_c, two_h, five_c, five_h, lo, hi)),
              "child_rows_pass")
    b31_check("X1", passes(() -> check(merge, Int8[2, 0], five_c, five_h, two_c, two_h, lo, hi)),
              "a_merged_row_in_child_order_passes")
    b31_refused("X1", "a_merged_row_with_two_children_exchanged",
                () -> check(Int32[1 0 2 3; 4 -1 -1 -1], Int8[2, 0], five_c, five_h, two_c, two_h, lo, hi),
                "do not fit")
    wrong_parent = copy(refine)
    wrong_parent[2, 1] = 1
    b31_refused("X1", "a_child_under_another_parent",
                () -> check(wrong_parent, Int8[1, 1, 1, 1, 0], two_c, two_h, five_c, five_h, lo, hi), "do not fit")
    b31_refused("X1", "an_unchanged_row_whose_center_moved",
                () -> check(Int32[1 -1 -1 -1; 0 -1 -1 -1], Int8[0, 0], two_c, two_h, two_c, two_h, lo, hi),
                "do not fit")
    b31_refused("X1", "a_child_called_unchanged",
                () -> check(refine, Int8[0, 1, 1, 1, 0], two_c, two_h, five_c, five_h, lo, hi), "do not fit")
    b31_refused("X1", "a_row_that_names_no_old_element",
                () -> check(Int32[5 -1 -1 -1; 1 -1 -1 -1], Int8[0, 0], two_c, two_h, two_c, two_h, lo, hi),
                "names old position 5")
    return nothing
end

# --- The sequence, in steps mode -----------------------------------------------------

"One round in steps mode: the state before, `apply_marks`, and the reading. Returns the state after it."
function b32_round(label, run, marks, key, epoch)
    before = B31_G.mesh_state(run)
    B31_G.apply_marks(run, marks)
    b32_after(label, run, before, marks, key, epoch)
    return B31_G.mesh_state(run)
end

"A round of marks: `everywhere` on every element, then each `address => mark`."
function b32_marks(state, everywhere, where_marks...)
    marks = fill(Int8(everywhere), state.n_active)
    for (address, mark) in where_marks
        marks[b31_containing(state, address)] = mark
    end
    return marks
end

function b32_main()
    spec = B31_MESHES[B32_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B32_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)

    # --- The two pure functions, before any run ---
    b32_check_walk()
    b32_check_rows()

    # --- The first start, then B3.1's first episode ---
    built = B31_G.build_mesh(case)
    B31_G.start_run(built)
    run = B31_G.reset_run(case; amr_freq=freq)
    b31_after("reset 1", run, "reset", 1)
    base = B31_G.mesh_state(run)
    held = b32_round("hold", run, zeros(Int64, base.n_active), "hold", 2)
    state = b32_round("refine", run, b32_marks(held, 0, B31_POINT => 1), "refine", 3)

    # --- A4: states that are not the two sides of one adapt ---
    b31_refused("A4", "two_states_of_one_epoch", () -> B31_G.adapt_report(base, base),
                "from one epoch to the next")
    b31_refused("A4", "two_states_two_epochs_apart", () -> B31_G.adapt_report(base, state),
                "from one epoch to the next")
    b31_refused("A4", "two_states_in_the_wrong_order", () -> B31_G.adapt_report(held, base),
                "from one epoch to the next")
    b31_check("A4", B31_G.mesh_epoch() == 3 && run.adapts == 2, "the_refusals_moved_nothing", B31_G.mesh_epoch())
    late = B31_G.adapt_report(base, held)
    b31_check("A4", late.epoch_old == 1 && all(==(0), late.realized), "a_report_made_later_from_two_kept_states")

    state = b32_round("coarsen0", run, b32_marks(state, 0, B31_OTHER => -1), "coarsen0", 4)
    marks = zeros(Int8, state.n_active)
    marks[findall(==(1), state.level)[1:3]] .= -1
    state = b32_round("three", run, marks, "three", 5)
    marks = zeros(Int8, state.n_active)
    marks[findall(==(1), state.level)] .= -1
    state = b32_round("four", run, marks, "four", 6)

    # --- B3.1's second episode: the chain to level 3, then a cleared refine ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b31_after("reset 2", run, "reset", 7)
    state = B31_G.mesh_state(run)
    for (step, epoch) in ((1, 8), (2, 9), (3, 10))
        state = b32_round("chain$step", run, b32_marks(state, 0, B31_POINT => 1), "chain$step", epoch)
    end
    state = b32_round("max", run, b32_marks(state, 0, B31_POINT => 1), "max", 11)

    inner = (a => -1 for a in B32_INNER)
    # --- Episode C: a complete family's coarsen undone by balance ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b32_after_reset("reset C", run, 12)
    state = b32_round("C all_refine", run, b32_marks(B31_G.mesh_state(run), 1), "", 13)
    state = b32_round("C undone", run, b32_marks(state, 0, inner..., (0.5625, 0.5625) => 1), "", 14)

    # --- Episode D: a COARSEN mark that comes back REFINE ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b32_after_reset("reset D", run, 15)
    state = b32_round("D all_refine", run, b32_marks(B31_G.mesh_state(run), 1), "", 16)
    state = b32_round("D one_refine", run, b32_marks(state, 0, (0.5625, 0.3125) => 1), "", 17)
    state = b32_round("D coarsen_to_refine", run, b32_marks(state, 0, inner..., (0.53125, 0.28125) => 1), "", 18)

    # --- Episode E: a partly marked family beside a refine, then a merge and a refine together ---
    run = B31_G.reset_run(case; amr_freq=freq)
    b32_after_reset("reset E", run, 19)
    state = b32_round("E all_refine", run, b32_marks(B31_G.mesh_state(run), 1), "", 20)
    three = (a => -1 for a in B32_INNER[1:3])
    state = b32_round("E partial", run, b32_marks(state, 0, three..., B32_INNER[4] => 1), "", 21)
    corner = (a => -1 for a in B32_CORNER)
    state = b32_round("E mixed", run, b32_marks(state, 0, corner..., (0.5625, 0.5625) => 1), "", 22)
    b31_check("E3", B31_G.mesh_epoch() == 22, "end", "twenty-two_epochs", B31_G.mesh_epoch())
    return nothing
end

b31_record("b32_mode", B32_MODE)
if B32_MODE == "steps"
    isdir(joinpath(B32_CASES, B31_CASE)) || error("B32_CASES holds no $B31_CASE: \"$B32_CASES\"")
    b32_main()
    b32_close()
    b31_line("sequence_done")
end

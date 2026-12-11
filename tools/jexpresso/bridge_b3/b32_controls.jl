# Bridge B3.2, controls: what one round of marks leaves behind for a report,
# read before the `AdaptReport` is designed.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path. The
# process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# It uses the glue as B3.1 left it and changes nothing in it: every episode is
# a `reset_run`, every round is the glue's `apply_marks`, and the state on
# either side of a round is `mesh_state`. No round follows an `advance!`.
#
# B32_MESH names the mesh of the bridge's own case, `advection2d_dg_bridge`
# (`periodic` or `walled`, both 4 by 4 at a maximum level of 3), and B32_CASES
# is the bank's `cases` directory.
#
# Around every round it reads three things and compares them:
#
#   the walk    a throwaway two-pointer walk over the old and the new state in
#               element order, which reads the two `level` arrays and the old
#               `family` array and nothing else. Equal levels: one unchanged
#               row. A new level one higher: four child rows. A new level one
#               lower: one merged row that holds the old element's family row.
#   the cells   an order-free reading: every element's integer cell on its
#               level's grid, from `centroid` and the domain, and the mock's
#               `correspondence` and `realized` rules over the two sets of
#               cells. It assumes nothing about either order.
#   the glue    the adaptivity glue of the model the run holds after the
#               adapt, if it can be fetched: its new-to-old cell map and its
#               old-to-new map. This is the runtime probe of the solver
#               contract v2, section 5.6, M2.
#
# Expected, written before any run (the counts are the scripted harness's):
#
#   episode A   hold 16; refine 19; coarsen0 19 (the mark cleared, every
#               realized flag HOLD); three 19 (every realized flag HOLD);
#               four 16 (one merged row)
#   episode B   chain 19, 31, 43, each with three balance-added refines after
#               the first; max 43 (the mark cleared, every realized flag HOLD)
#   episode C   all-refine 64; undone 67 (the four COARSEN marks come back
#               HOLD)
#   episode D   all-refine 64; one refine 67; coarsen_to_refine 79 (one of the
#               four COARSEN marks comes back REFINE, three HOLD, and two
#               unmarked elements REFINE)
#   episode E   all-refine 64; partial 67 (three COARSEN marks come back
#               HOLD); mixed 67 (one family merged and one element refined in
#               the same adapt)
#
#   at every round: the walk ends with both states used up; it equals the
#   cells in `realized`, `new_to_old` and `new_kind`; every row passes the
#   geometric check; every new level is the old level plus the realized flag;
#   the glue, if fetched, names the same old elements in every row and gives
#   the same realized flags; its cell map is a vector when nothing was
#   coarsened and a table when something was; a merged row's glue order is
#   the walk order of the four, not the contract's child order.
#
# Every line is a `record`: a control observes and declares nothing.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`, and nothing reads a forest pointer.
using Jexpresso
using JexpressoGlue

const B32_G = JexpressoGlue
# Each mesh file's name and git's blob hash of it, and git's tree hash of the
# bridge's case, written here and not read from the glue.
const B32_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
)
const B32_CASE = "advection2d_dg_bridge"
const B32_TREE = "21975615b8eb336ce32e3a6f055ebdf9e22c6b7f"
const B32_MESH = get(ENV, "B32_MESH", "")
const B32_CASES = get(ENV, "B32_CASES", "")
# Base cells along x and y.
const B32_BASE = (4, 4)
# Addresses, as fractions of the domain. The first two lie on no element's
# side at any level through 5. The rest are the scripted harness's.
const B32_POINT = (0.26, 0.26)
const B32_OTHER = (0.76, 0.76)
const B32_INNER = ((0.3125, 0.3125), (0.4375, 0.3125), (0.3125, 0.4375), (0.4375, 0.4375))
const B32_CORNER = ((0.0625, 0.0625), (0.1875, 0.0625), (0.0625, 0.1875), (0.1875, 0.1875))
const B32_RTOL = 1.0e-9

b32_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b32_record(label, key, values...) = b32_line("record", label, key, values...)
b32_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")

"What `f` returned and the empty string, or `nothing` and what it threw as one line."
function b32_try(f)
    try
        return f(), ""
    catch err
        return nothing, b32_oneline(sprint(showerror, err))
    end
end

"The one element of a state that holds the point at fractions `at` of the domain: a 1-based index."
function b32_containing(state, at)
    x = state.domain_lo[1] + at[1] * (state.domain_hi[1] - state.domain_lo[1])
    y = state.domain_lo[2] + at[2] * (state.domain_hi[2] - state.domain_lo[2])
    found = [e for e in 1:state.n_active
             if abs(state.centroid[e, 1] - x) < state.h[e, 1] / 2 && abs(state.centroid[e, 2] - y) < state.h[e, 2] / 2]
    length(found) == 1 || error("$(length(found)) elements hold the point ($x, $y); the control expects one.")
    return found[1]
end

"An element's centroid as fractions of the domain, as text."
function b32_address(state, e)
    u = (state.centroid[e, 1] - state.domain_lo[1]) / (state.domain_hi[1] - state.domain_lo[1])
    v = (state.centroid[e, 2] - state.domain_lo[2]) / (state.domain_hi[2] - state.domain_lo[2])
    return string("(", round(u; digits=6), ", ", round(v; digits=6), ")")
end

# --- The cells: an order-free reading ---------------------------------------------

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
the mock's rules (`backends/mock_quad/realize.py`). Positions are 0-based and
-1 is an unused slot. A cell that fits no rule gives -128 or kind -1.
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

# --- The walk ------------------------------------------------------------------------

"""
`realized`, `new_to_old` and `new_kind` by one walk over the two states in
element order. It reads `before.level`, `before.family` and `after.level`.
It throws when a level differs by more than one, when four elements that
should move together do not, or when one state is used up before the other.
"""
function b32_walk(before, after)
    n_old, n_new = before.n_active, after.n_active
    realized = fill(Int8(-128), n_old)
    new_to_old = fill(Int32(-1), n_new, 4)
    new_kind = fill(Int8(-1), n_new)
    i, j = 1, 1
    while i <= n_old
        j <= n_new || error("The new state is used up at old element $i of $n_old.")
        step = Int(after.level[j]) - Int(before.level[i])
        if step == 0
            realized[i] = 0
            new_kind[j] = 0
            new_to_old[j, 1] = i - 1
            i += 1
            j += 1
        elseif step == 1
            (j + 3 <= n_new && all(q -> after.level[q] == after.level[j], j:j+3)) ||
                error("Old element $i is refined at new element $j, and the next four are not at one level.")
            realized[i] = 1
            for q in j:j+3
                new_kind[q] = 1
                new_to_old[q, 1] = i - 1
            end
            i += 1
            j += 4
        elseif step == -1
            (i + 3 <= n_old && all(p -> before.level[p] == before.level[i], i:i+3)) ||
                error("Old element $i is coarsened at new element $j, and the next four are not at one level.")
            row = before.family[i, :]
            sort(row) == collect(Int32, (i - 1):(i + 2)) ||
                error("Old elements $i to $(i + 3) merge at new element $j, and the family row of $i is $row.")
            realized[i:i+3] .= -1
            new_kind[j] = 2
            new_to_old[j, :] = row
            i += 4
            j += 1
        else
            error("Old element $i is at level $(before.level[i]) and new element $j at level $(after.level[j]).")
        end
    end
    j == n_new + 1 || error("The old state is used up at new element $j of $n_new.")
    return realized, new_to_old, new_kind
end

"How many rows of a map fail the geometric check, and the first that does (0 for none)."
function b32_bad_rows(before, after, new_to_old, new_kind)
    tol = (B32_RTOL * (before.domain_hi[1] - before.domain_lo[1]),
           B32_RTOL * (before.domain_hi[2] - before.domain_lo[2]))
    near(a, b, axis) = abs(a - b) <= tol[axis]
    bad, first_bad = 0, 0
    for q in 1:after.n_active
        kind = new_kind[q]
        ok = true
        if kind == 0 || kind == 1
            o = new_to_old[q, 1] + 1
            ok = 1 <= o <= before.n_active && all(==(-1), new_to_old[q, 2:4])
            for axis in 1:2
                ok || break
                offset = after.centroid[q, axis] - before.centroid[o, axis]
                if kind == 0
                    ok = near(offset, 0.0, axis) && near(after.h[q, axis], before.h[o, axis], axis)
                else
                    # A child's center is half its own size from its parent's center.
                    ok = near(abs(offset), after.h[q, axis] / 2, axis) &&
                         near(2 * after.h[q, axis], before.h[o, axis], axis)
                end
            end
        elseif kind == 2
            for c in 0:3
                o = new_to_old[q, c + 1] + 1
                ok = ok && 1 <= o <= before.n_active
                ok || break
                for axis in 1:2
                    # Child c is on the upper half of axis 1 when its low bit is set, of axis 2 when its high bit is.
                    upper = axis == 1 ? (c & 1) == 1 : (c >> 1) == 1
                    wanted = (upper ? 1 : -1) * before.h[o, axis] / 2
                    ok = ok && near(before.centroid[o, axis] - after.centroid[q, axis], wanted, axis) &&
                         near(2 * before.h[o, axis], after.h[q, axis], axis)
                end
            end
        else
            ok = false
        end
        if !ok
            bad += 1
            first_bad == 0 && (first_bad = q)
        end
    end
    return bad, first_bad
end

# --- The glue: the runtime probe ----------------------------------------------------

"""
The adaptivity glue of the model the run holds, or `nothing`, with a record of
every step on the way: the model's type, its `gc_ref`'s type, each way tried
to reach the one local model, and whether that model holds a glue.
"""
function b32_fetch_glue(label, run)
    model = run.partitioned_model
    b32_record(label, "model_type", string(nameof(typeof(model))))
    b32_record(label, "gc_ref_type", string(nameof(typeof(model.gc_ref))))
    ways = (
        "dmodel.models.item_ref" => () -> model.dmodel.models.item_ref[],
        "local_views.item_ref" => () -> Jexpresso.local_views(model).item_ref[],
        "getany" => () -> Jexpresso.PartitionedArrays.getany(model.dmodel.models),
    )
    part = nothing
    for (name, way) in ways
        found, thrown = b32_try(way)
        b32_record(label, "local_model_by", name,
                   thrown == "" ? string(nameof(typeof(found))) : string("threw ", thrown))
        part === nothing && thrown == "" && (part = found)
    end
    part === nothing && return nothing
    holds = hasproperty(part, :glue)
    b32_record(label, "local_model_holds_glue", holds, "fields", join(fieldnames(typeof(part)), " "))
    holds || return nothing
    glue = part.glue
    b32_record(label, "glue_type", string(nameof(typeof(glue))), "glue_kind", string(typeof(glue).parameters[1]),
               "fields", join(fieldnames(typeof(glue)), " "))
    return glue
end

"The glue's row for each new cell, as 1-based old cells in the glue's own order, and `realized` as it implies it."
function b32_glue_rows(label, glue, n_old, n_new)
    cells = glue.n2o_faces_map[end]
    is_vector = eltype(cells) <: Integer
    b32_record(label, "glue_cell_map", is_vector ? "vector" : "table", string(nameof(typeof(cells))),
               "length", length(cells))
    rows = [is_vector ? [Int(cells[q])] : collect(Int, cells[q]) for q in 1:n_new]
    back = glue.o2n_faces_map
    b32_record(label, "glue_o2n", string(nameof(typeof(back))), "length", length(back))
    realized = fill(Int8(-128), n_old)
    for p in 1:n_old
        images = collect(Int, back[p])
        if length(images) == 4
            realized[p] = 1
        elseif length(images) == 1
            realized[p] = length(rows[images[1]]) == 4 ? -1 : 0
        end
    end
    return rows, realized
end

# --- One round -------------------------------------------------------------------------

"""
One round: `apply_marks` with `marks`, then every reading and comparison as
`record` lines. Returns the state after it, or `nothing` when a call threw.
"""
function b32_round(label, run, marks::Vector{Int8}, expected_count::Int)
    before, thrown = b32_try(() -> B32_G.mesh_state(run))
    before === nothing && (b32_record(label, "mesh_state_before", "threw", thrown); return nothing)
    b32_record(label, "marks", "refine", count(==(1), marks), "coarsen", count(==(-1), marks), "of", length(marks))
    flags = B32_G.eligible_flags(B32_G.solver_flags(marks, before.n_active), before.can_refine, before.can_coarsen)
    b32_record(label, "flags_that_reach_adapt", "refine", count(==(1), flags), "coarsen", count(==(2), flags))
    _, thrown = b32_try(() -> B32_G.apply_marks(run, marks))
    thrown == "" || (b32_record(label, "apply_marks", "threw", thrown); return nothing)
    after, thrown = b32_try(() -> B32_G.mesh_state(run))
    after === nothing && (b32_record(label, "mesh_state_after", "threw", thrown); return nothing)
    seconds = minimum(@elapsed(B32_G.mesh_state(run)) for _ in 1:5)
    b32_record(label, "count", before.n_active, after.n_active, "expected", expected_count,
               "as_expected", after.n_active == expected_count)
    b32_record(label, "epoch", before.mesh_epoch, after.mesh_epoch, "time", repr(before.time), repr(after.time))
    b32_record(label, "mesh_state_seconds_warm", repr(seconds), "at_n_active", after.n_active)

    # The cells.
    by_cells, thrown = b32_try(() -> b32_by_cells(b32_cells(before), b32_cells(after)))
    by_cells === nothing && b32_record(label, "cells", "threw", thrown)

    # The walk.
    walked, thrown = b32_try(() -> b32_walk(before, after))
    if walked === nothing
        b32_record(label, "walk", "threw", thrown)
    else
        realized, new_to_old, new_kind = walked
        b32_record(label, "walk", "returned", "unchanged", count(==(0), new_kind), "child", count(==(1), new_kind),
                   "merged", count(==(2), new_kind))
        b32_record(label, "walk_realized", "hold", count(==(0), realized), "refine", count(==(1), realized),
                   "coarsen", count(==(-1), realized))
        bad, first_bad = b32_bad_rows(before, after, new_to_old, new_kind)
        b32_record(label, "walk_rows_failing_geometry", bad, "first", first_bad)
        stale = 0
        for q in 1:after.n_active, slot in 1:4
            o = new_to_old[q, slot] + 1
            o >= 1 && after.level[q] != before.level[o] + realized[o] && (stale += 1)
        end
        b32_record(label, "walk_levels_not_old_plus_realized", stale)
        if by_cells !== nothing
            b32_record(label, "walk_equals_cells", "realized", realized == by_cells[1], "new_to_old",
                       new_to_old == by_cells[2], "new_kind", new_kind == by_cells[3])
        end
        departed = findall(p -> realized[p] != marks[p], 1:before.n_active)
        b32_record(label, "realized_differs_from_marks", length(departed))
        for p in departed[1:min(end, 12)]
            b32_record(label, "departure", b32_address(before, p), "level", before.level[p], "mark", marks[p],
                       "realized", realized[p])
        end
    end

    # The glue.
    glue = b32_fetch_glue(label, run)
    if glue !== nothing
        fetched, thrown = b32_try(() -> b32_glue_rows(label, glue, before.n_active, after.n_active))
        if fetched === nothing
            b32_record(label, "glue_rows", "threw", thrown)
        elseif walked !== nothing
            rows, glue_realized = fetched
            realized, new_to_old, new_kind = walked
            same = 0
            for q in 1:after.n_active
                mine = sort([Int(o) + 1 for o in new_to_old[q, :] if o >= 0])
                same += mine == sort(rows[q])
                if new_kind[q] == 2 && length(rows[q]) == 4
                    # Where each old cell of the glue's row sits in the contract's child order.
                    order = [findfirst(==(Int32(o - 1)), new_to_old[q, :]) for o in rows[q]]
                    b32_record(label, "glue_merged_row", q, "glue_order_as_children",
                               join((o === nothing ? "?" : string(o - 1) for o in order), " "))
                end
            end
            b32_record(label, "glue_rows_equal_walk_as_sets", same, "of", after.n_active)
            b32_record(label, "glue_realized_equals_walk", glue_realized == realized)
        end
    end
    return after
end

"A round of marks: `everywhere` on every element, then each `address => mark`."
function b32_marks(state, everywhere, where_marks...)
    marks = fill(Int8(everywhere), state.n_active)
    for (address, mark) in where_marks
        marks[b32_containing(state, address)] = mark
    end
    return marks
end

"A new episode on the base mesh, with the probe of the model before any adapt."
function b32_episode(label, case, amr_freq)
    run = B32_G.reset_run(case; amr_freq=amr_freq)
    state = B32_G.mesh_state(run)
    b32_record(label, "start", "n_active", state.n_active, "finest", maximum(state.level), "epoch", state.mesh_epoch)
    b32_fetch_glue(label, run)
    return run, state
end

function b32_main()
    spec = B32_MESHES[B32_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B32_CASES, B32_CASE)
    case = B32_G.load_case(directory; equations="AdvDiff", expected_tree=B32_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b32_record("process", "mesh_file", case.mesh_file)
    built = B32_G.build_mesh(case)
    B32_G.start_run(built)
    inner = (a => -1 for a in B32_INNER)

    # --- Episode A: hold, refine, a cleared coarsen, a partly marked family, a merge ---
    run, state = b32_episode("A start", case, freq)
    state = b32_round("A hold", run, b32_marks(state, 0), 16)
    state === nothing || (state = b32_round("A refine", run, b32_marks(state, 0, B32_POINT => 1), 19))
    state === nothing || (state = b32_round("A coarsen0", run, b32_marks(state, 0, B32_OTHER => -1), 19))
    if state !== nothing
        marks = fill(Int8(0), state.n_active)
        marks[findall(==(1), state.level)[1:3]] .= -1
        state = b32_round("A three", run, marks, 19)
    end
    if state !== nothing
        marks = fill(Int8(0), state.n_active)
        marks[findall(==(1), state.level)] .= -1
        state = b32_round("A four", run, marks, 16)
    end

    # --- Episode B: the chain to level 3, then a cleared refine at the maximum ---
    run, state = b32_episode("B start", case, freq)
    for (step, expected) in ((1, 19), (2, 31), (3, 43))
        state === nothing && break
        state = b32_round("B chain$step", run, b32_marks(state, 0, B32_POINT => 1), expected)
    end
    state === nothing || (state = b32_round("B max", run, b32_marks(state, 0, B32_POINT => 1), 43))

    # --- Episode C: a complete family's coarsen undone by balance ---
    run, state = b32_episode("C start", case, freq)
    state = b32_round("C all_refine", run, b32_marks(state, 1), 64)
    state === nothing ||
        (state = b32_round("C undone", run, b32_marks(state, 0, inner..., (0.5625, 0.5625) => 1), 67))

    # --- Episode D: a COARSEN mark that comes back REFINE ---
    run, state = b32_episode("D start", case, freq)
    state = b32_round("D all_refine", run, b32_marks(state, 1), 64)
    state === nothing || (state = b32_round("D one_refine", run, b32_marks(state, 0, (0.5625, 0.3125) => 1), 67))
    state === nothing ||
        (state = b32_round("D coarsen_to_refine", run, b32_marks(state, 0, inner..., (0.53125, 0.28125) => 1), 79))

    # --- Episode E: a partly marked family beside a refine, then a merge and a refine in one adapt ---
    run, state = b32_episode("E start", case, freq)
    state = b32_round("E all_refine", run, b32_marks(state, 1), 64)
    if state !== nothing
        three = (a => -1 for a in B32_INNER[1:3])
        state = b32_round("E partial", run, b32_marks(state, 0, three..., B32_INNER[4] => 1), 67)
    end
    if state !== nothing
        corner = (a => -1 for a in B32_CORNER)
        state = b32_round("E mixed", run, b32_marks(state, 0, corner..., (0.5625, 0.5625) => 1), 67)
    end
    b32_record("end", "glue_epoch", B32_G.mesh_epoch())
    return nothing
end

b32_record("process", "julia", VERSION)
b32_record("process", "cwd", pwd())
b32_record("process", "active_project", Base.active_project())
b32_record("process", "mesh", B32_MESH)
b32_record("process", "cases", B32_CASES)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b32_record("process", "env", variable, get(ENV, variable, "(unset)"))
end
haskey(B32_MESHES, B32_MESH) || error("B32_MESH must be periodic or walled; it is \"$B32_MESH\"")
isdir(joinpath(B32_CASES, B32_CASE)) || error("B32_CASES holds no $B32_CASE: \"$B32_CASES\"")
b32_main()
b32_line("sequence_done")

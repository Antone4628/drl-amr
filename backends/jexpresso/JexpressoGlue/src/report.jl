# The contract's `AdaptReport`, made from the state read before one round of
# marks and the state read after it (bridge roadmap B3.2; the solver contract
# v2, section 5.4): what happened to each old element, and which old elements
# each new element came from.
#
# Both states are in the forest's leaf order, and one adapt moves an element
# one level at most. So one walk over the two `level` arrays, with one index
# into each, is the whole map: equal levels are one element unchanged, a new
# level one higher is four children of one old element, and a new level one
# lower is one parent of four old elements. GridapP4est's `pXest_update_flags!`
# makes the solver's realized flags by the same walk over the two forests.
#
# Every array returned from here is made for that call and never written
# again, as in state.jl.
#
# This file names no solver internal and reads no run: its inputs are arrays
# and `MeshState`s.

"What a new element is, relative to the old mesh: the contract's `new_kind`."
const KIND_UNCHANGED = Int8(0)
const KIND_CHILD = Int8(1)
const KIND_MERGED = Int8(2)

"The contract's marks, in which `realized` is written."
const MARK_COARSEN = Int8(-1)
const MARK_HOLD = Int8(0)
const MARK_REFINE = Int8(1)

"""
    walk_levels(old_level, old_family, new_level)

The contract's `realized`, `new_to_old` and `new_kind` for one adapt, as three
fresh arrays, from the levels on both sides and the old state's `family`.
`realized` has one mark per old element. `new_to_old` is `(n_new, 4)` of
`Int32`: 0-based old positions, -1 in an unused slot. An unchanged element and
a child hold one old position in the first slot. A merged parent holds its
four children in child order, which is the old `family` row of any of them.
It reads no state and no run, so it can be handed arrays made by hand.

Refused: a family array that is not `(n_old, 4)`; two levels more than one
apart; a refine whose four new elements are not at one level; a merge whose
four old elements are not at one level, or whose family row does not hold
those four positions; and either side used up before the other.
"""
function walk_levels(old_level::AbstractVector{<:Integer}, old_family::AbstractMatrix{<:Integer},
                     new_level::AbstractVector{<:Integer})
    n_old, n_new = length(old_level), length(new_level)
    size(old_family) == (n_old, 4) ||
        error("The family array has size $(size(old_family)) for $n_old elements; it must be ($n_old, 4).")
    realized = Vector{Int8}(undef, n_old)
    new_to_old = fill(Int32(-1), n_new, 4)
    new_kind = Vector{Int8}(undef, n_new)
    i, j = 1, 1
    while i <= n_old
        j <= n_new ||
            error("The new mesh's $n_new elements are used up at old element $i of $n_old.")
        step = Int(new_level[j]) - Int(old_level[i])
        if step == 0
            realized[i] = MARK_HOLD
            new_kind[j] = KIND_UNCHANGED
            new_to_old[j, 1] = i - 1
            i += 1
            j += 1
        elseif step == 1
            (j + 3 <= n_new && all(q -> new_level[q] == new_level[j], j:j+3)) ||
                error("Old element $i was refined, and new elements $j to $(j + 3) are not four elements of one level.")
            realized[i] = MARK_REFINE
            for q in j:j+3
                new_kind[q] = KIND_CHILD
                new_to_old[q, 1] = i - 1
            end
            i += 1
            j += 4
        elseif step == -1
            (i + 3 <= n_old && all(p -> old_level[p] == old_level[i], i:i+3)) ||
                error("Old element $i was coarsened, and old elements $i to $(i + 3) are not four elements of one level.")
            members = sort!([Int(old_family[i, c]) for c in 1:4])
            members == collect((i - 1):(i + 2)) ||
                error("Old elements $i to $(i + 3) merged, and the family row of element $i holds positions $(old_family[i, :]), not those four.")
            for p in i:i+3
                realized[p] = MARK_COARSEN
            end
            new_kind[j] = KIND_MERGED
            for c in 1:4
                new_to_old[j, c] = old_family[i, c]
            end
            i += 4
            j += 1
        else
            error("Old element $i is at level $(old_level[i]) and new element $j at level $(new_level[j]); one adapt moves an element one level at most.")
        end
    end
    j == n_new + 1 ||
        error("The old mesh's $n_old elements are used up at new element $j of $n_new.")
    return realized, new_to_old, new_kind
end

"""
    check_rows(new_to_old, new_kind, old_centroid, old_h, new_centroid, new_h, lo, hi; rtol=STATE_RTOL)

Throw unless every row of `new_to_old` is right by the elements' centers and
sizes. An unchanged element has its old center and size. A child is half its
parent's size, and its center is half its own size from its parent's center
on each axis. A merged parent is twice its children's size, and child
c = ix + 2 iy is on the upper half of x when ix is 1 and of y when iy is 1.
A row that fails means element order is not leaf order on one of the two
sides. `lo` and `hi` are the domain's corners.
"""
function check_rows(new_to_old::AbstractMatrix, new_kind::AbstractVector, old_centroid::AbstractMatrix,
                    old_h::AbstractMatrix, new_centroid::AbstractMatrix, new_h::AbstractMatrix, lo, hi;
                    rtol::Real=STATE_RTOL)
    n_old = size(old_centroid, 1)
    tol = (rtol * (hi[1] - lo[1]), rtol * (hi[2] - lo[2]))
    for q in axes(new_to_old, 1)
        kind = new_kind[q]
        slots = kind == KIND_MERGED ? (1:4) : (1:1)
        for slot in slots
            o = Int(new_to_old[q, slot]) + 1
            1 <= o <= n_old ||
                error("New element $q names old position $(o - 1) in slot $(slot - 1), and the old mesh has $n_old elements.")
            for axis in 1:2
                offset = new_centroid[q, axis] - old_centroid[o, axis]
                ok = if kind == KIND_UNCHANGED
                    abs(offset) <= tol[axis] && abs(new_h[q, axis] - old_h[o, axis]) <= tol[axis]
                elseif kind == KIND_CHILD
                    abs(abs(offset) - new_h[q, axis] / 2) <= tol[axis] &&
                        abs(2 * new_h[q, axis] - old_h[o, axis]) <= tol[axis]
                else
                    c = slot - 1
                    upper = axis == 1 ? isodd(c) : c >= 2
                    wanted = (upper ? -1 : 1) * old_h[o, axis] / 2
                    abs(offset - wanted) <= tol[axis] && abs(2 * old_h[o, axis] - new_h[q, axis]) <= tol[axis]
                end
                ok ||
                    error("New element $q (kind $kind) and old element $o in slot $(slot - 1) do not fit on axis $axis: centers $(new_centroid[q, axis]) and $(old_centroid[o, axis]), sizes $(new_h[q, axis]) and $(old_h[o, axis]).")
            end
        end
    end
    return nothing
end

"""
The contract's `AdaptReport` on the Julia side (the solver contract v2,
section 5.4). The field names are the contract's. `realized` has one mark per
old element, `new_to_old` one row per new element, and `new_kind` one entry
per new element. It is built by keyword.
"""
Base.@kwdef struct AdaptRecord
    realized::Vector{Int8}
    new_to_old::Matrix{Int32}
    new_kind::Vector{Int8}
    epoch_old::Int
    epoch_new::Int
end

"""
    adapt_report(before, after)

The report of one adapt, from the `MeshState` read before it and the one read
after it. Neither state is changed, and no run is read. `realized` is defined
by levels: REFINE where an old element's children are elements afterward,
COARSEN where its parent is, HOLD where it is itself. It says what happened
and not why, so a mark the glue cleared reads as any other mark that was not
realized.

Refused: two states whose epochs are not one apart in this order, whose times
differ or whose domains differ; what `walk_levels` refuses; and a row
`check_rows` refuses.
"""
function adapt_report(before::MeshState, after::MeshState)
    after.mesh_epoch == before.mesh_epoch + 1 ||
        error("The two states are at epochs $(before.mesh_epoch) and $(after.mesh_epoch); a report spans one adapt, from one epoch to the next.")
    after.time == before.time ||
        error("The two states are at times $(before.time) and $(after.time); an adapt does not advance time.")
    (after.domain_lo == before.domain_lo && after.domain_hi == before.domain_hi) ||
        error("The two states are on different domains.")
    realized, new_to_old, new_kind = walk_levels(before.level, before.family, after.level)
    check_rows(new_to_old, new_kind, before.centroid, before.h, after.centroid, after.h,
               before.domain_lo, before.domain_hi)
    return AdaptRecord(
        realized=realized,
        new_to_old=new_to_old,
        new_kind=new_kind,
        epoch_old=before.mesh_epoch,
        epoch_new=after.mesh_epoch,
    )
end
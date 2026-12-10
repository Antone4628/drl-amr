# The contract's state, read from the mesh a run is on: the levels, the
# geometry and the globals (bridge roadmap B2.1), the face neighbors (B2.2)
# and the sibling families with the two masks (B2.3; the solver contract v2,
# sections 5.2 and 5.3). Position p of every array is the solver's element
# p + 1, an index held in an array is a position, and the order changes at
# every adapt.
#
# Every array returned from here is made for that call and never written
# again. Python holds a returned array as a view of Julia's memory and
# freezes its own end of it, which does not stop a write from this side, so
# a state that Python keeps stays what it was only because nothing here
# rewrites it.
#
# This file names no solver internal and no field of the solver's mesh:
# every read is a function of internals.jl.

"The tolerance of the geometric checks, as a fraction of the domain's extent: the one `contract/checks.py` uses."
const STATE_RTOL = 1.0e-9

"""
    check_rectangles(xs, ys, extent; rtol=STATE_RTOL)

Throw unless every element is an axis-aligned rectangle whose lattice has i
ascending in x and j in y. `xs` and `ys` are the corner coordinates as
`mesh_corners` returns them: one row per element, the columns the corners
(1,1), (ngl,1), (1,ngl) and (ngl,ngl). `extent` is the domain's extent in x
and in y. It reads nothing else, so it can be handed corners made by hand.
"""
function check_rectangles(xs::AbstractMatrix, ys::AbstractMatrix, extent; rtol::Real=STATE_RTOL)
    size(xs) == size(ys) && size(xs, 2) == 4 ||
        error("The corner coordinates have sizes $(size(xs)) and $(size(ys)); both must be (nelem, 4).")
    tolx, toly = rtol * extent[1], rtol * extent[2]
    for e in axes(xs, 1)
        # Columns 1 and 3 are the corners at i = 1 and columns 2 and 4 those at
        # i = ngl; columns 1 and 2 are at j = 1 and columns 3 and 4 at j = ngl.
        aligned = abs(xs[e, 3] - xs[e, 1]) <= tolx && abs(xs[e, 4] - xs[e, 2]) <= tolx &&
                  abs(ys[e, 2] - ys[e, 1]) <= toly && abs(ys[e, 4] - ys[e, 3]) <= toly
        ordered = xs[e, 2] - xs[e, 1] > tolx && ys[e, 3] - ys[e, 1] > toly
        aligned && ordered ||
            error("Element $e is not an axis-aligned rectangle with i ascending in x and j in y; its corners are x = $(xs[e, :]) and y = $(ys[e, :]).")
    end
    return nothing
end

"""
    element_geometry(xs, ys)

Each element's centroid and its extent along x and y, as two fresh
`(nelem, 2)` matrices, from the corner coordinates `mesh_corners` returns.
The extent is the span of the corners and the centroid its midpoint; neither
is taken from the element's level.
"""
function element_geometry(xs::AbstractMatrix, ys::AbstractMatrix)
    n = size(xs, 1)
    centroid = Matrix{Float64}(undef, n, 2)
    h = Matrix{Float64}(undef, n, 2)
    for e in 1:n
        xlo, xhi = extrema(view(xs, e, :))
        ylo, yhi = extrema(view(ys, e, :))
        centroid[e, 1] = (xlo + xhi) / 2
        centroid[e, 2] = (ylo + yhi) / 2
        h[e, 1] = xhi - xlo
        h[e, 2] = yhi - ylo
    end
    return centroid, h
end

"""
    walled_axes(tags, xs, ys, lo, hi; rtol=STATE_RTOL)

Which axes of the domain carry a wall, as a fresh two-entry `Vector{Bool}`
for x and y, from the boundary-edge list as `mesh_boundary_edges` returns it
and the domain's corners `lo` and `hi`. An edge whose nodes share one x at
the domain's lower or upper x is a wall of the x axis, and likewise in y. An
axis with no such edge is periodic.

Refused: an edge with a periodic tag, which means the mesh's periodicity is
carried by boundary tags and not by the mesh; and an edge that is a side of
neither axis, which a rectangular domain does not have.
"""
function walled_axes(tags, xs::AbstractMatrix, ys::AbstractMatrix, lo, hi; rtol::Real=STATE_RTOL)
    length(tags) == size(xs, 1) == size(ys, 1) ||
        error("There are $(length(tags)) boundary-edge tags for coordinates of sizes $(size(xs)) and $(size(ys)).")
    tolx, toly = rtol * (hi[1] - lo[1]), rtol * (hi[2] - lo[2])
    walled = [false, false]
    for edge in eachindex(tags)
        startswith(tags[edge], "periodic") &&
            error("Boundary edge $edge is tagged \"$(tags[edge])\": the mesh's periodicity is carried by boundary tags, which JexpressoGlue does not read.")
        xlo, xhi = extrema(view(xs, edge, :))
        ylo, yhi = extrema(view(ys, edge, :))
        on_x = xhi - xlo <= tolx && (abs(xlo - lo[1]) <= tolx || abs(xhi - hi[1]) <= tolx)
        on_y = yhi - ylo <= toly && (abs(ylo - lo[2]) <= toly || abs(yhi - hi[2]) <= toly)
        on_x != on_y ||
            error("Boundary edge $edge is not a side of the domain's rectangle; its nodes span x from $xlo to $xhi and y from $ylo to $yhi.")
        walled[1] |= on_x
        walled[2] |= on_y
    end
    return walled
end

"""
    face_between(centroid, h, lo, hi, periodic, p, q; rtol=STATE_RTOL)

The face of element `p` that element `q` is on, and whether the two touch
through the periodic wrap, as `(face, wrap)`. The face is the contract's,
`2 * axis + side` with x as axis 0 and the minimum as side 0: 0 is x-min, 1
x-max, 2 y-min and 3 y-max. The face of `q` that `p` is on is `xor(face, 1)`.
`p` and `q` are rows of `centroid` and `h`.

Along an axis, with s = -1 on p's minimum side and +1 on its maximum,
`delta = c_q - c_p - s * (h_p + h_q) / 2` is 0 when q is adjacent and
`-s * L` when it is adjacent through the wrap, L being the domain's extent
(the solver contract v2, section 5.6, M5). Along the face the two must
overlap: their centers differ by at most half the difference of their sizes.

Refused: two elements that touch in no way, and two that touch in more than
one, which a periodic axis two elements wide gives.
"""
function face_between(centroid::AbstractMatrix, h::AbstractMatrix, lo, hi, periodic,
                      p::Integer, q::Integer; rtol::Real=STATE_RTOL)
    found = 0
    face = -1
    wrap = false
    for axis in 1:2
        t = 3 - axis
        extent = hi[axis] - lo[axis]
        tol = rtol * extent
        abs(centroid[q, t] - centroid[p, t]) <= abs(h[p, t] - h[q, t]) / 2 + rtol * (hi[t] - lo[t]) || continue
        for side in 0:1
            s = 2 * side - 1
            delta = centroid[q, axis] - centroid[p, axis] - s * (h[p, axis] + h[q, axis]) / 2
            adjacent = abs(delta) <= tol
            across = periodic[axis] && abs(delta + s * extent) <= tol
            (adjacent || across) || continue
            found += adjacent + across
            face = 2 * (axis - 1) + side
            wrap = across
        end
    end
    found == 1 ||
        error("Elements $p and $q touch in $found ways, and a face joins two elements in exactly one. Their centers are $(centroid[p, :]) and $(centroid[q, :]) and their sizes $(h[p, :]) and $(h[q, :]).")
    return face, wrap
end

"""
    face_neighbors(conforming, mortar, centroid, h, lo, hi, periodic; rtol=STATE_RTOL)

The contract's `neighbors`, `(n, 4, 2)` of `Int32`, and `neighbor_wrap`,
`(n, 4)` of `Bool`, as two fresh arrays (the solver contract v2, sections 5.2
and 5.3). `conforming` and `mortar` are the face lists as
`mesh_conforming_faces` and `mesh_mortar_faces` return them, with the
solver's 1-based element ids. An entry is a position, the element's id less
one, and -1 where there is no neighbor. A neighbor of the same size or
larger is in slot 0. Two smaller ones fill both slots, the one on the lower
half of the face in slot 0. A side in neither list keeps -1 in both slots.

Which face and which slot are worked out from `centroid` and `h` by
`face_between`, never from the solver's slice ids or its `half`. Those are
compared with the result, and a difference stops the call: it means the
solver's conventions are no longer the ones this file was read against.

Refused: what `face_between` refuses; a slot that two list entries claim; a
slice id or a `half` that disagrees with the coordinates.
"""
function face_neighbors(conforming, mortar, centroid::AbstractMatrix, h::AbstractMatrix, lo, hi, periodic;
                        rtol::Real=STATE_RTOL)
    n = size(centroid, 1)
    eL, eR, lfL, lfR = conforming
    child, parent, half, lfc, lfp = mortar
    length(eL) == length(eR) == length(lfL) == length(lfR) ||
        error("The conforming face list's four vectors have different lengths.")
    length(child) == length(parent) == length(half) == length(lfc) == length(lfp) ||
        error("The 2:1 face list's five vectors have different lengths.")
    neighbors = fill(Int32(-1), n, 4, 2)
    neighbor_wrap = fill(false, n, 4)

    # The one place a solver id becomes a contract position: element `other`
    # is position `other - 1`. `e` indexes the arrays, which are 1-based here.
    function place!(e, face, slot, other, wrap)
        neighbors[e, face + 1, slot + 1] == -1 ||
            error("Element $e has a neighbor in slot $slot of face $face already, and element $other is listed for it too.")
        neighbors[e, face + 1, slot + 1] = Int32(other - 1)
        neighbor_wrap[e, face + 1] = wrap
        return nothing
    end

    for f in eachindex(eL)
        a, b = Int(eL[f]), Int(eR[f])
        face, wrap = face_between(centroid, h, lo, hi, periodic, a, b; rtol)
        back = xor(face, 1)
        (lfL[f] == face + 1 && lfR[f] == back + 1) ||
            error("Conforming face $f joins elements $a and $b on faces $face and $back by their coordinates, and the solver's slices $(lfL[f]) and $(lfR[f]) say faces $(lfL[f] - 1) and $(lfR[f] - 1).")
        place!(a, face, 0, b, wrap)
        place!(b, back, 0, a, wrap)
    end

    for idx in eachindex(child)
        c, p = Int(child[idx]), Int(parent[idx])
        face, wrap = face_between(centroid, h, lo, hi, periodic, c, p; rtol)
        back = xor(face, 1)
        # The axis along the face: y for an x face (0, 1), x for a y face (2, 3).
        t = 2 - div(face, 2)
        slot = centroid[c, t] > centroid[p, t] ? 1 : 0
        (lfc[idx] == face + 1 && lfp[idx] == back + 1) ||
            error("2:1 entry $idx joins child $c and parent $p on faces $face and $back by their coordinates, and the solver's slices $(lfc[idx]) and $(lfp[idx]) say faces $(lfc[idx] - 1) and $(lfp[idx] - 1).")
        half[idx] == 2 - slot ||
            error("2:1 entry $idx puts child $c on the $(slot == 1 ? "upper" : "lower") half of parent $p's face $back by their coordinates, and the solver's half is $(half[idx]).")
        place!(c, face, 0, p, wrap)
        place!(p, back, slot, c, wrap)
    end
    return neighbors, neighbor_wrap
end

"""
    family_rows(starts, tree, level, centroid, h, lo, hi; rtol=STATE_RTOL)

The contract's `family`, `(n, 4)` of `Int32`, and `can_coarsen`, `n` of
`Bool`, as two fresh arrays (the solver contract v2, sections 5.2 and 5.3).
`starts`, `tree` and `level` are the forest's leaves as `forest_leaves`
returns them: leaf k is element k, and each entry of `starts` is the first of
four consecutive leaves that p4est calls a family. A member's row holds the
positions of all four, its own included, in child order: c = ix + 2 iy, each
bit 0 on the lower half. An element in no family keeps -1 in all four, and
`can_coarsen` is true exactly where the row is filled.

Which leaves are a family is the forest's word. Which member is which child
is worked out here from `centroid`, never from p4est's child id: a tree's own
frame can be turned against x and y. The four must also be the four quadrants
of one cell by `centroid` and `h`, and a family that is not stops the call:
it means leaf k is no longer element k.

Refused: a family that runs past the last element, or whose members are in
two trees or at two levels, or at level 0; a member that another family has
claimed; and four members that are not the four quadrants of one cell.
"""
function family_rows(starts, tree, level, centroid::AbstractMatrix, h::AbstractMatrix, lo, hi;
                     rtol::Real=STATE_RTOL)
    n = size(centroid, 1)
    length(tree) == length(level) == n ||
        error("The forest has $(length(tree)) leaves with $(length(level)) levels, and the mesh has $n elements.")
    tolx, toly = rtol * (hi[1] - lo[1]), rtol * (hi[2] - lo[2])
    family = fill(Int32(-1), n, 4)
    can_coarsen = fill(false, n)

    # The one writer of both arrays: every member of a family gets the same row.
    function place!(members, row)
        for e in members
            for c in 1:4
                family[e, c] = row[c]
            end
            can_coarsen[e] = true
        end
        return nothing
    end

    for s in starts
        (1 <= s && s + 3 <= n) ||
            error("A family is said to start at leaf $s, and the mesh has $n elements.")
        members = s:s+3
        (level[s] >= 1 && all(e -> tree[e] == tree[s] && level[e] == level[s], members)) ||
            error("Leaves $s to $(s + 3) are called a family, and they are in trees $(tree[members]) at levels $(level[members]).")
        any(e -> can_coarsen[e], members) &&
            error("Leaves $s to $(s + 3) are called a family, and one of them is in another family already.")
        mx = sum(centroid[e, 1] for e in members) / 4
        my = sum(centroid[e, 2] for e in members) / 4
        row = fill(Int32(-1), 4)
        for e in members
            dx = centroid[e, 1] - mx
            dy = centroid[e, 2] - my
            # A child's center is half its own size from its parent's center, on each axis.
            quadrant = abs(abs(dx) - h[e, 1] / 2) <= tolx && abs(abs(dy) - h[e, 2] / 2) <= toly
            c = (dx > 0 ? 1 : 0) + 2 * (dy > 0 ? 1 : 0)
            (quadrant && row[c + 1] == -1) ||
                error("Elements $s to $(s + 3) are called a family by the forest and are not the four quadrants of one cell: their centers are x = $(centroid[members, 1]) and y = $(centroid[members, 2]), and their sizes $(h[members, 1]) by $(h[members, 2]).")
            row[c + 1] = Int32(e - 1)
        end
        place!(members, row)
    end
    return family, can_coarsen
end

"""
The contract's state on the mesh a run is on, as far as B2.3 builds it
(the solver contract v2, section 5.3). The field names are the contract's.
Every per-element array has the element count as its first axis, and
position p is the solver's element p + 1.

`level` is the solver's `ad_lvl`. `neighbors` is `(n_active, 4, 2)` and
`neighbor_wrap` `(n_active, 4)`, as `face_neighbors` makes them: the faces
are x-min, x-max, y-min and y-max, an entry is a position, and -1 is no
neighbor. `centroid` and `h` are `(n_active, 2)`, from each element's corner
nodes. `attributes` has no column: advection has no per-element attribute.
`dt_stable` is the step the next solve is handed, which follows the finest
level present. `periodic` says, for x and for y, that the axis carries no
wall.

`family` is `(n_active, 4)`, as `family_rows` makes it: the positions of an
element's four siblings in child order, its own included, or -1 in all four
when they are not all leaves. `can_coarsen` is true where that row is
filled, with no check of what balance would then do. `can_refine` is true
where the level is below the deck's maximum.

It is built by keyword, so no value can land in another field's place.

`mesh_epoch` is the glue's count of the verbs that have given the process a
new mesh (`verbs.jl`): 0 on a run that no verb started.
"""
Base.@kwdef struct MeshState
    level::Vector{Int32}
    neighbors::Array{Int32,3}
    neighbor_wrap::Matrix{Bool}
    family::Matrix{Int32}
    can_refine::Vector{Bool}
    can_coarsen::Vector{Bool}
    centroid::Matrix{Float64}
    h::Matrix{Float64}
    attributes::Matrix{Float64}
    n_active::Int
    ndim::Int
    nvar::Int
    max_level::Int
    mesh_epoch::Int
    time::Float64
    interval_T::Float64
    dt_base::Float64
    amr_freq::Int
    dt_stable::Float64
    domain_lo::Vector{Float64}
    domain_hi::Vector{Float64}
    periodic::Vector{Bool}
end

"""
    mesh_state(run)

Read the contract's state from the mesh the run is on now and return a
`MeshState`. The mesh is the current problem's, so after an adapt it is the
adapted one. The run is not changed. Every array in the result is made here
and is never written again, so a result that is kept stays as it was read.

Refused: a run that a later start has replaced; a mesh that is not
two-dimensional; elements that are not
axis-aligned rectangles; a boundary-edge list `walled_axes` refuses; face
lists `face_neighbors` refuses; a count of sides with two neighbors that is
not the mesh's count of 2:1 parent faces; a count of sides with no neighbor
that is not the mesh's count of boundary edges; a forest `forest_leaves`
refuses, or whose leaves do not number the elements, or one of whose leaves
is not at its element's level; and families `family_rows` refuses.
"""
function mesh_state(run::RunningCase)
    check_current(run)
    mesh = run_mesh(run)
    inputs = run_inputs(run)
    counts = mesh_counts(mesh)
    counts.nsd == 2 ||
        error("The mesh has $(counts.nsd) dimensions; JexpressoGlue reads the state of a 2D mesh only.")
    levels = mesh_levels(mesh)
    length(levels) == counts.nelem ||
        error("The mesh holds $(length(levels)) levels for $(counts.nelem) elements.")

    lo, hi = mesh_extrema(mesh)
    xs, ys = mesh_corners(mesh)
    check_rectangles(xs, ys, hi .- lo)
    centroid, h = element_geometry(xs, ys)
    tags, edge_xs, edge_ys = mesh_boundary_edges(mesh)
    walled = walled_axes(tags, edge_xs, edge_ys, lo, hi)
    periodic = map(!, walled)

    neighbors, neighbor_wrap = face_neighbors(mesh_conforming_faces(mesh), mesh_mortar_faces(mesh),
                                              centroid, h, lo, hi, periodic)
    # A side holds two neighbors exactly where it is a 2:1 parent face, and
    # none exactly where it is a boundary edge: a side in no face list is a wall.
    doubled = count(>=(0), view(neighbors, :, :, 2))
    doubled == mesh_mortar_parent_count(mesh) ||
        error("$doubled element sides hold two neighbors and the mesh has $(mesh_mortar_parent_count(mesh)) 2:1 parent faces.")
    bare = count(==(-1), view(neighbors, :, :, 1))
    bare == length(tags) ||
        error("$bare element sides have no neighbor and the mesh has $(length(tags)) boundary edges.")

    # Leaf k of the forest is element k of the mesh. Two things that would
    # show it is not are checked at every call: the count, and each level.
    leaves = forest_leaves(run.partitioned_model)
    length(leaves.level) == counts.nelem ||
        error("The forest has $(length(leaves.level)) leaves and the mesh has $(counts.nelem) elements.")
    stale = findfirst(e -> leaves.level[e] != levels[e], 1:counts.nelem)
    stale === nothing ||
        error("Leaf $stale of the forest is at level $(leaves.level[stale]) and element $stale of the mesh is at level $(levels[stale]): the forest's order is not the mesh's.")
    family, can_coarsen = family_rows(leaves.starts, leaves.tree, leaves.level, centroid, h, lo, hi)
    max_level = Int(inputs[:amr_max_level])
    can_refine = map(l -> l < max_level, levels)

    return MeshState(
        level=Int32.(levels),
        neighbors=neighbors,
        neighbor_wrap=neighbor_wrap,
        family=family,
        can_refine=can_refine,
        can_coarsen=can_coarsen,
        centroid=centroid,
        h=h,
        attributes=Matrix{Float64}(undef, counts.nelem, 0),
        n_active=counts.nelem,
        ndim=counts.nsd,
        nvar=solver_nvar(run.prob.p),
        max_level=max_level,
        mesh_epoch=mesh_epoch(),
        time=run.time,
        interval_T=Float64(inputs[:amr_freq] * inputs[:Δt]),
        dt_base=Float64(inputs[:Δt]),
        amr_freq=Int(inputs[:amr_freq]),
        dt_stable=Float64(solver_step(inputs, mesh)),
        domain_lo=lo,
        domain_hi=hi,
        periodic=periodic,
    )
end
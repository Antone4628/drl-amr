# The contract's state, read from the mesh a run is on: the levels, the
# geometry and the globals (bridge roadmap B2.1; the solver contract v2,
# section 5.3). Position p of every array is the solver's element p + 1, and
# the order changes at every adapt.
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
The contract's state on the mesh a run is on, as far as B2.1 builds it
(the solver contract v2, section 5.3). The field names are the contract's.
Every per-element array has the element count as its first axis, and
position p is the solver's element p + 1.

`level` is the solver's `ad_lvl`. `centroid` and `h` are `(n_active, 2)`,
from each element's corner nodes. `attributes` has no column: advection has
no per-element attribute. `dt_stable` is the step the next solve is handed,
which follows the finest level present. `periodic` says, for x and for y,
that the axis carries no wall.

Not here yet: `mesh_epoch`, `neighbors`, `neighbor_wrap`, `family`,
`can_refine` and `can_coarsen`.
"""
struct MeshState
    level::Vector{Int32}
    centroid::Matrix{Float64}
    h::Matrix{Float64}
    attributes::Matrix{Float64}
    n_active::Int
    ndim::Int
    nvar::Int
    max_level::Int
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

Refused: a mesh that is not two-dimensional; elements that are not
axis-aligned rectangles; and a boundary-edge list `walled_axes` refuses.
"""
function mesh_state(run::RunningCase)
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

    return MeshState(
        Int32.(levels),
        centroid,
        h,
        Matrix{Float64}(undef, counts.nelem, 0),
        counts.nelem,
        counts.nsd,
        solver_nvar(run.prob.p),
        Int(inputs[:amr_max_level]),
        run.time,
        Float64(inputs[:amr_freq] * inputs[:Δt]),
        Float64(inputs[:Δt]),
        Int(inputs[:amr_freq]),
        Float64(solver_step(inputs, mesh)),
        lo,
        hi,
        map(!, walled),
    )
end
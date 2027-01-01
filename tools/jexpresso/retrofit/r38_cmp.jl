# r38_cmp.jl: compare the frames of two 2D DG runs whose elements may be
# numbered in different orders.
#
# Usage, from the directory the output paths are relative to:
#   julia --project=<drl-amr>/tools/jexpresso r38_cmp.jl <dirA> <dirB> [nop]
#
# It compares frame k of A with frame k of B, for every k that both runs
# wrote. Frame k is <dir>/iter_<k>/iter_<k>_1.vtu, as r37_cmp.jl reads it.
#
# r37_cmp.jl compares points in the file's order, so it needs the same element
# order on both sides. This tool does not. Under DG two elements each keep
# their own points on a shared side, so a coordinate can occur more than once
# in a frame and coordinates alone do not pair the points. The pairing is made
# in two steps: each block of ngl^2 points (one element) in A is paired with
# the block in B whose centroid is nearest, and then each point of the block
# is paired with the nearest point of its partner block, where every
# coordinate occurs once.
#
# For each frame it prints
#
#   R38CMP frame <k> npts <nA> <nB> elems <N> moved <M> coord_max <c> values_differ <v> max_abs <d> max_abs_q <q>
#
# where moved counts the elements whose index differs between A and B,
# coord_max is the largest distance between paired points (length units of
# the mesh), values_differ counts the paired field values that differ in any
# bit, max_abs is the largest absolute difference of the field and max_abs_q
# is the largest absolute field value in A's frame. When the point counts
# differ the line ends with mesh_differs. When a block or a point has no
# partner within TOL, or its nearest partner is already taken, the line ends
# with unmatched and says which. One R38CMP SUMMARY line follows.

using ReadVTK
using Printf

# Largest distance, in the mesh's length units, at which two centroids or two
# points are taken to be the same. The gate meshes have sides of 1.25 or more
# and node coordinates that agree between mesh files to about 1e-11.
const TOL = 1e-8

function read_frame(dir::String, k::Int)
    piece = joinpath(dir, "iter_$k", "iter_$(k)_1.vtu")
    isfile(piece) || error("missing piece file $piece")
    vtk = VTKFile(piece)
    pts = get_points(vtk)
    pd = get_point_data(vtk)
    name = "q" in keys(pd) ? "q" : first(keys(pd))
    qraw = get_data(pd[name])
    eltype(qraw) == Float64 || error("$piece stores the field as $(eltype(qraw)), so a comparison by bits of Float64 would not see the solver's values")
    return Float64.(pts[1, :]), Float64.(pts[2, :]), Float64.(vec(qraw))
end

bits(v::Float64) = reinterpret(UInt64, v)

# Index of the entry of (xs, ys) nearest to (x, y), and its distance.
function nearest(x, y, xs, ys)
    best = 0
    bd = Inf
    for i in eachindex(xs)
        d = hypot(xs[i] - x, ys[i] - y)
        if d < bd
            bd = d
            best = i
        end
    end
    return best, bd
end

# Returns (status, identical, max_abs, coord_max), with status one of
# :matched, :mesh_differs and :unmatched.
function compare(dirA, dirB, k, n2)
    xa, ya, qa = read_frame(dirA, k)
    xb, yb, qb = read_frame(dirB, k)
    na, nb = length(qa), length(qb)
    if na != nb
        @printf("R38CMP frame %d npts %d %d mesh_differs\n", k, na, nb)
        return :mesh_differs, false, NaN, NaN
    end
    na % n2 == 0 || error("frame $k: $na points is not a multiple of ngl^2 = $n2")
    ne = na ÷ n2
    rng(e) = (e - 1) * n2 + 1 : e * n2
    cxa = [sum(@view xa[rng(e)]) / n2 for e in 1:ne]
    cya = [sum(@view ya[rng(e)]) / n2 for e in 1:ne]
    cxb = [sum(@view xb[rng(e)]) / n2 for e in 1:ne]
    cyb = [sum(@view yb[rng(e)]) / n2 for e in 1:ne]

    used = falses(ne)
    moved = 0
    nv = 0
    d = 0.0
    cmax = 0.0
    for e in 1:ne
        f, fd = nearest(cxa[e], cya[e], cxb, cyb)
        if fd > TOL || used[f]
            @printf("R38CMP frame %d npts %d %d elems %d unmatched element %d of A at (%.12g, %.12g), nearest in B is %d at distance %.3e\n",
                    k, na, nb, ne, e, cxa[e], cya[e], f, fd)
            return :unmatched, false, NaN, NaN
        end
        used[f] = true
        f != e && (moved += 1)
        rb = rng(f)
        xbf = @view xb[rb]
        ybf = @view yb[rb]
        taken = falses(n2)
        for p in rng(e)
            b, pd = nearest(xa[p], ya[p], xbf, ybf)
            if pd > TOL || taken[b]
                @printf("R38CMP frame %d npts %d %d elems %d unmatched point %d of A at (%.12g, %.12g) in element %d, nearest in B's element %d is at distance %.3e\n",
                        k, na, nb, ne, p, xa[p], ya[p], e, f, pd)
                return :unmatched, false, NaN, NaN
            end
            taken[b] = true
            r = first(rb) + b - 1
            cmax = max(cmax, pd)
            if bits(qa[p]) != bits(qb[r])
                nv += 1
                d = max(d, abs(qa[p] - qb[r]))
            end
        end
    end
    @printf("R38CMP frame %d npts %d %d elems %d moved %d coord_max %.3e values_differ %d max_abs %.3e max_abs_q %.6e\n",
            k, na, nb, ne, moved, cmax, nv, d, maximum(abs, qa))
    return :matched, nv == 0, d, cmax
end

function main()
    length(ARGS) in (2, 3) || error("usage: r38_cmp.jl <dirA> <dirB> [nop]")
    dirA, dirB = ARGS[1], ARGS[2]
    nop = length(ARGS) == 3 ? parse(Int, ARGS[3]) : 4
    n2 = (nop + 1)^2
    isdir(dirA) || error("not a directory: $dirA")
    isdir(dirB) || error("not a directory: $dirB")
    npairs = 0
    nmatched = 0
    nident = 0
    nmesh = 0
    nunmatched = 0
    first_diff = 0
    dmax = 0.0
    cmax = 0.0
    k = 1
    while isfile(joinpath(dirA, "iter_$k.pvtu")) && isfile(joinpath(dirB, "iter_$k.pvtu"))
        npairs += 1
        status, identical, d, c = compare(dirA, dirB, k, n2)
        if status == :mesh_differs
            nmesh += 1
            first_diff == 0 && (first_diff = k)
        elseif status == :unmatched
            nunmatched += 1
            first_diff == 0 && (first_diff = k)
        else
            nmatched += 1
            cmax = max(cmax, c)
            if identical
                nident += 1
            else
                first_diff == 0 && (first_diff = k)
                dmax = max(dmax, d)
            end
        end
        k += 1
    end
    npairs > 0 || error("no frame that both $dirA and $dirB hold")
    @printf("R38CMP SUMMARY A %s B %s pairs %d matched %d identical %d mesh_differs %d unmatched %d first_differing %d max_abs %.3e coord_max %.3e\n",
            dirA, dirB, npairs, nmatched, nident, nmesh, nunmatched, first_diff, dmax, cmax)
end

main()

# r37_cmp.jl: compare the frames of two 2D DG runs point by point, bit for bit.
#
# Usage, from the directory the output paths are relative to:
#   julia --project=<drl-amr>/tools/jexpresso r37_cmp.jl <dirA> <dirB>
#   julia --project=<drl-amr>/tools/jexpresso r37_cmp.jl <dirA> <dirB> <i> <j>
#
# With two arguments it compares frame k of A with frame k of B, for every k
# that both runs wrote. With four it compares frame i of A with frame j of B,
# and A and B may be the same directory.
#
# Frame k is <dir>/iter_<k>/iter_<k>_1.vtu, as r34_vtu.jl reads it. The points
# are compared in the file's order, so two frames are comparable when they
# hold the same mesh in the same element order. For each pair it prints
#
#   R37CMP A <i> B <j> npts <nA> <nB> coords_differ <c> values_differ <v> max_abs <d> max_abs_q <q>
#
# where coords_differ counts the points whose x or y differs in any bit,
# values_differ counts the field values that differ in any bit, max_abs is
# the largest absolute difference of the field (length units of the field,
# not relative) and max_abs_q is the largest absolute field value in A's
# frame. When the point counts differ the line ends with mesh_differs and
# the values are not compared. One R37CMP SUMMARY line follows.

using ReadVTK
using Printf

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

# Returns (comparable, identical, max_abs).
function compare(dirA, i, dirB, j)
    xa, ya, qa = read_frame(dirA, i)
    xb, yb, qb = read_frame(dirB, j)
    na, nb = length(qa), length(qb)
    if na != nb
        @printf("R37CMP A %d B %d npts %d %d mesh_differs\n", i, j, na, nb)
        return false, false, NaN
    end
    nc = 0
    nv = 0
    d = 0.0
    for p in 1:na
        (bits(xa[p]) != bits(xb[p]) || bits(ya[p]) != bits(yb[p])) && (nc += 1)
        if bits(qa[p]) != bits(qb[p])
            nv += 1
            d = max(d, abs(qa[p] - qb[p]))
        end
    end
    @printf("R37CMP A %d B %d npts %d %d coords_differ %d values_differ %d max_abs %.3e max_abs_q %.6e\n",
            i, j, na, nb, nc, nv, d, maximum(abs, qa))
    return true, nc == 0 && nv == 0, d
end

function main()
    length(ARGS) in (2, 4) || error("usage: r37_cmp.jl <dirA> <dirB> [i j]")
    dirA, dirB = ARGS[1], ARGS[2]
    isdir(dirA) || error("not a directory: $dirA")
    isdir(dirB) || error("not a directory: $dirB")
    pairs = Tuple{Int,Int}[]
    if length(ARGS) == 4
        push!(pairs, (parse(Int, ARGS[3]), parse(Int, ARGS[4])))
    else
        k = 1
        while isfile(joinpath(dirA, "iter_$k.pvtu")) && isfile(joinpath(dirB, "iter_$k.pvtu"))
            push!(pairs, (k, k))
            k += 1
        end
        isempty(pairs) && error("no frame that both $dirA and $dirB hold")
    end
    nident = 0
    nmesh = 0
    first_diff = 0
    dmax = 0.0
    for (i, j) in pairs
        comparable, identical, d = compare(dirA, i, dirB, j)
        if !comparable
            nmesh += 1
            first_diff == 0 && (first_diff = i)
        elseif identical
            nident += 1
        else
            first_diff == 0 && (first_diff = i)
            dmax = max(dmax, d)
        end
    end
    @printf("R37CMP SUMMARY A %s B %s pairs %d identical %d mesh_differs %d first_differing %d max_abs %.3e\n",
            dirA, dirB, length(pairs), nident, nmesh, first_diff, dmax)
end

main()

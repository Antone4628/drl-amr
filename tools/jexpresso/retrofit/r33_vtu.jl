# r33_vtu.jl: mass and L2 error of every frame of a 2D DG advection run.
#
# Usage, from the directory the output path is relative to:
#   julia --project=<drl-amr>/tools/jexpresso r33_vtu.jl <output_dir> [nop]
#
# For frame k it reads the time from <output_dir>/iter_<k>.pvtu and the points
# and the field from <output_dir>/iter_<k>/iter_<k>_1.vtu, and prints one line:
#
#   R33VTU frame <k> t <time> nelem <N> mass <m> l2err <e> exact_norm <n> maxq <q>
#
# and one R33VTU SUMMARY line at the end.
#
# What it assumes, and checks on every frame:
#   - the file holds every DG point, element after element, ngl^2 points each;
#   - each element is an axis-aligned rectangle whose points are its LGL grid.
# The quadrature weights come from each element's own points, so the mesh may
# hold elements of different sizes (a 2:1 mesh).
#
# The exact solution is the gate family's: a Gaussian of unit amplitude and
# unit width that starts at (x center of the domain, 8) and moves with
# velocity (0.5, 1), summed over its periodic images. It is meaningful for the
# periodic cases only. The mass needs no exact solution.

using ReadVTK
using Printf

const CX, CY = 0.5, 1.0      # advection velocity, length units per time unit
const Y_START = 8.0          # y of the pulse center at t = 0

# LGL nodes and weights on [-1, 1], ascending, by Newton iteration on the
# Legendre recurrence (the routine of vtu_error.jl).
function lgl_nodes_weights(nop::Int)
    N = nop
    ngl = N + 1
    x = [-cos(pi * i / N) for i in 0:N]
    P = zeros(ngl)
    xold = fill(2.0, ngl)
    while maximum(abs.(x .- xold)) > 1e-15
        xold .= x
        for j in 1:ngl
            p0 = 1.0
            p1 = x[j]
            for k in 2:N
                p2 = ((2k - 1) * x[j] * p1 - (k - 1) * p0) / k
                p0 = p1
                p1 = p2
            end
            x[j] = xold[j] - (x[j] * p1 - p0) / (ngl * p1)
            P[j] = p1
        end
    end
    w = 2.0 ./ (N * ngl .* P .^ 2)
    return x, w
end

function nearest_node(xi, XI)
    best = 1
    bd = abs(xi - XI[1])
    for k in 2:length(XI)
        d = abs(xi - XI[k])
        if d < bd
            bd = d
            best = k
        end
    end
    return best, bd
end

# The exact solution at (x, y, t) on the periodic box.
function q_exact(x, y, t, xmin, xmax, ymin, ymax)
    lx = xmax - xmin
    ly = ymax - ymin
    xc = (xmin + xmax) / 2 + CX * t
    yc = Y_START + CY * t
    gx = 0.0
    gy = 0.0
    for m in -3:3
        gx += exp(-(x - xc - m * lx)^2)
        gy += exp(-(y - yc - m * ly)^2)
    end
    return gx * gy
end

# The time written in a .pvtu file's TimeValue field.
function frame_time(pvtu::String)
    txt = read(pvtu, String)
    m = match(r"Name=\"TimeValue\"[^>]*>\s*([-+0-9.eE]+)", txt)
    m === nothing && error("no TimeValue in $pvtu")
    return parse(Float64, m.captures[1])
end

function main()
    length(ARGS) in (1, 2) || error("usage: r33_vtu.jl <output_dir> [nop]")
    dir = ARGS[1]
    nop = length(ARGS) == 2 ? parse(Int, ARGS[2]) : 4
    ngl = nop + 1
    n2 = ngl * ngl
    XI, W = lgl_nodes_weights(nop)
    isdir(dir) || error("not a directory: $dir")

    masses = Float64[]
    errs = Float64[]
    times = Float64[]
    eltypes = String[]
    k = 1
    while isfile(joinpath(dir, "iter_$k.pvtu"))
        t = frame_time(joinpath(dir, "iter_$k.pvtu"))
        piece = joinpath(dir, "iter_$k", "iter_$(k)_1.vtu")
        isfile(piece) || error("missing piece file $piece")
        vtk = VTKFile(piece)
        pts = get_points(vtk)
        pd = get_point_data(vtk)
        name = "q" in keys(pd) ? "q" : first(keys(pd))
        qraw = get_data(pd[name])
        q = Float64.(vec(qraw))
        x = Float64.(pts[1, :])
        y = Float64.(pts[2, :])
        n = length(q)
        n % n2 == 0 || error("frame $k: $n points is not a multiple of ngl^2 = $n2")
        nel = n ÷ n2
        xmin, xmax = extrema(x)
        ymin, ymax = extrema(y)

        mass = 0.0
        l2sq = 0.0
        exsq = 0.0
        for e in 1:nel
            idx = (e - 1) * n2 + 1 : e * n2
            x0, x1 = extrema(@view x[idx])
            y0, y1 = extrema(@view y[idx])
            hx = x1 - x0
            hy = y1 - y0
            (hx > 0 && hy > 0) || error("frame $k: points $(first(idx)) to $(last(idx)) do not span an element")
            seen = falses(ngl, ngl)
            for p in idx
                ki, di = nearest_node(2 * (x[p] - x0) / hx - 1, XI)
                kj, dj = nearest_node(2 * (y[p] - y0) / hy - 1, XI)
                (di < 1e-8 && dj < 1e-8) ||
                    error("frame $k: point $p at ($(x[p]), $(y[p])) is $(max(di, dj)) off an LGL node of its block: the file is not element after element, or nop is not $nop")
                seen[ki, kj] &&
                    error("frame $k: block $e holds two points at one LGL node: the file is not element after element")
                seen[ki, kj] = true
                w = W[ki] * W[kj] * hx * hy / 4
                ex = q_exact(x[p], y[p], t, xmin, xmax, ymin, ymax)
                mass += w * q[p]
                l2sq += w * (q[p] - ex)^2
                exsq += w * ex^2
            end
        end
        push!(masses, mass)
        push!(errs, sqrt(l2sq))
        push!(times, t)
        push!(eltypes, string(eltype(qraw)))
        @printf("R33VTU frame %2d t %.4f nelem %d mass %.15e l2err %.6e exact_norm %.6e maxq %.6e\n",
                k, t, nel, mass, sqrt(l2sq), sqrt(exsq), maximum(abs, q))
        k += 1
    end
    isempty(masses) && error("no iter_<k>.pvtu in $dir")

    drift = maximum(abs.(masses .- masses[1])) / abs(masses[1])
    @printf("R33VTU SUMMARY %s frames %d t_last %.4f mass_first %.15e mass_last %.15e mass_last_over_first %.6f max_rel_drift %.3e l2err_first %.3e l2err_last %.6e stored_as %s\n",
            dir, length(masses), times[end], masses[1], masses[end], masses[end] / masses[1],
            drift, errs[1], errs[end], join(unique(eltypes), ","))
end

main()

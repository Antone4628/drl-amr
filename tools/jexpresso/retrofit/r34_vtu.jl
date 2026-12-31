# r34_vtu.jl: mass and L2 error of every frame of a 2D DG advection run, for
# a pulse that starts anywhere in the box.
#
# Usage, from the directory the output path is relative to:
#   julia --project=<drl-amr>/tools/jexpresso r34_vtu.jl <output_dir> [x0 y0 [nop]]
#
# x0 and y0 are the pulse center at t = 0. Without them the start is the gate
# family's, (x center of the domain, 8), as in r33_vtu.jl.
#
# For frame k it reads the time from <output_dir>/iter_<k>.pvtu and the points
# and the field from <output_dir>/iter_<k>/iter_<k>_1.vtu, and prints one line:
#
#   R34VTU frame <k> t <time> nelem <N> mass <m> l2err <e> exact_norm <n> maxq <q>
#
# and one R34VTU SUMMARY line at the end.
#
# What it assumes, and checks on every frame:
#   - the file holds every DG point, element after element, ngl^2 points each;
#   - each element is an axis-aligned rectangle whose points are its LGL grid.
# The quadrature weights come from each element's own points, so the mesh may
# hold elements of different sizes (a 2:1 mesh) and may change between frames.
#
# The exact solution is a Gaussian of unit amplitude and unit width that
# starts at (x0, y0) and moves with velocity (0.5, 1), summed over its
# periodic images. It is meaningful for the periodic cases only. The mass
# needs no exact solution.

using ReadVTK
using Printf

const CX, CY = 0.5, 1.0      # advection velocity, length units per time unit
const Y_START = 8.0          # default y of the pulse center at t = 0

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

# The exact solution at (x, y, t) on the periodic box, for a pulse that
# starts at (x0, y0). The center is brought back into one period first, so
# seven images on each axis are enough at any time.
function q_exact(x, y, t, x0, y0, xmin, xmax, ymin, ymax)
    lx = xmax - xmin
    ly = ymax - ymin
    xc = xmin + mod(x0 + CX * t - xmin, lx)
    yc = ymin + mod(y0 + CY * t - ymin, ly)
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
    length(ARGS) in (1, 3, 4) || error("usage: r34_vtu.jl <output_dir> [x0 y0 [nop]]")
    dir = ARGS[1]
    have_start = length(ARGS) >= 3
    x0_arg = have_start ? parse(Float64, ARGS[2]) : NaN
    y0_arg = have_start ? parse(Float64, ARGS[3]) : Y_START
    nop = length(ARGS) == 4 ? parse(Int, ARGS[4]) : 4
    ngl = nop + 1
    n2 = ngl * ngl
    XI, W = lgl_nodes_weights(nop)
    isdir(dir) || error("not a directory: $dir")

    masses = Float64[]
    errs = Float64[]
    times = Float64[]
    eltypes = String[]
    x0_used = NaN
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
        x0 = have_start ? x0_arg : (xmin + xmax) / 2
        x0_used = x0

        mass = 0.0
        l2sq = 0.0
        exsq = 0.0
        for e in 1:nel
            idx = (e - 1) * n2 + 1 : e * n2
            xa, xb = extrema(@view x[idx])
            ya, yb = extrema(@view y[idx])
            hx = xb - xa
            hy = yb - ya
            (hx > 0 && hy > 0) || error("frame $k: points $(first(idx)) to $(last(idx)) do not span an element")
            seen = falses(ngl, ngl)
            for p in idx
                ki, di = nearest_node(2 * (x[p] - xa) / hx - 1, XI)
                kj, dj = nearest_node(2 * (y[p] - ya) / hy - 1, XI)
                (di < 1e-8 && dj < 1e-8) ||
                    error("frame $k: point $p at ($(x[p]), $(y[p])) is $(max(di, dj)) off an LGL node of its block: the file is not element after element, or nop is not $nop")
                seen[ki, kj] &&
                    error("frame $k: block $e holds two points at one LGL node: the file is not element after element")
                seen[ki, kj] = true
                w = W[ki] * W[kj] * hx * hy / 4
                ex = q_exact(x[p], y[p], t, x0, y0_arg, xmin, xmax, ymin, ymax)
                mass += w * q[p]
                l2sq += w * (q[p] - ex)^2
                exsq += w * ex^2
            end
        end
        push!(masses, mass)
        push!(errs, sqrt(l2sq))
        push!(times, t)
        push!(eltypes, string(eltype(qraw)))
        @printf("R34VTU frame %2d t %.4f nelem %d mass %.15e l2err %.6e exact_norm %.6e maxq %.6e\n",
                k, t, nel, mass, sqrt(l2sq), sqrt(exsq), maximum(abs, q))
        k += 1
    end
    isempty(masses) && error("no iter_<k>.pvtu in $dir")

    drift = maximum(abs.(masses .- masses[1])) / abs(masses[1])
    @printf("R34VTU SUMMARY %s start (%.4f, %.4f) frames %d t_last %.4f mass_first %.15e mass_last %.15e mass_last_over_first %.6f max_rel_drift %.3e l2err_first %.3e l2err_last %.6e stored_as %s\n",
            dir, x0_used, y0_arg, length(masses), times[end], masses[1], masses[end], masses[end] / masses[1],
            drift, errs[1], errs[end], join(unique(eltypes), ","))
end

main()

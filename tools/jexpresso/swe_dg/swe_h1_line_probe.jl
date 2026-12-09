# Interpolating line probe for SWE_Hierarchy_1 and its DG sibling (lane L1,
# rung 2). It locates the maximum of the depth on a horizontal line by
# evaluating each element's own polynomial on the line, so it does not need
# mesh nodes on the line.
#
# Each element's reference coordinates are recovered from its own node
# coordinates: the affine map through nodes (1,1), (ngl,1) and (1,ngl), checked
# at every node. The depth at a point is the tensor-product Lagrange polynomial
# through the element's nodal values. Elements whose y-range holds the line are
# classed as :above (the line is their bottom edge), :below (their top edge) or
# :cross. Under DG a line on a row of element edges has two traces: side A
# reads :above and :cross elements, side B reads :below and :cross.
# The probe reads the state vector: h is its first npoin entries.
# Single process only.
module SWE_H1LineProbe

export prepare_line, line_probe

struct LineElem
    e::Int
    side::Symbol
    xa::Float64                 # the element's x-range on the line, within the window
    xb::Float64
    p11::NTuple{2,Float64}      # physical coordinates of node (1,1)
    minv::NTuple{4,Float64}     # inverse of the affine map's matrix, column major
    xi::Vector{Float64}         # reference coordinates of the nodes along i
    eta::Vector{Float64}        # reference coordinates of the nodes along j
    ips::Matrix{Int}            # node indices, ips[i, j]
end

struct Line
    y::Float64
    xmin::Float64
    xmax::Float64
    elems::Vector{LineElem}
end

const SIDE_A = (:above, :cross)
const SIDE_B = (:below, :cross)

"""
    prepare_line(mesh; y, xmin, xmax, tol = 1e-6)

The elements whose y-range holds the line `y` within `tol` and whose part of
the line meets [xmin, xmax] in more than `tol`, sorted by x.
"""
function prepare_line(mesh; y, xmin, xmax, tol = 1e-6)
    ngl = mesh.ngl
    X(ip) = (mesh.coords[1, ip], mesh.coords[2, ip])
    elems = LineElem[]
    for e in 1:mesh.nelem
        ips = [mesh.connijk[e, i, j] for i in 1:ngl, j in 1:ngl]
        ymin, ymax = extrema(mesh.coords[2, ip] for ip in ips)
        (ymin - tol <= y <= ymax + tol) || continue

        p11 = X(ips[1, 1]); pn1 = X(ips[ngl, 1]); p1n = X(ips[1, ngl])
        a = ((pn1[1] - p11[1]) / 2, (pn1[2] - p11[2]) / 2)
        b = ((p1n[1] - p11[1]) / 2, (p1n[2] - p11[2]) / 2)
        det = a[1] * b[2] - b[1] * a[2]
        minv = (b[2] / det, -a[2] / det, -b[1] / det, a[1] / det)
        toref(p) = (minv[1] * (p[1] - p11[1]) + minv[3] * (p[2] - p11[2]) - 1.0,
                    minv[2] * (p[1] - p11[1]) + minv[4] * (p[2] - p11[2]) - 1.0)
        xi  = [toref(X(ips[i, 1]))[1] for i in 1:ngl]
        eta = [toref(X(ips[1, j]))[2] for j in 1:ngl]
        for j in 1:ngl, i in 1:ngl
            px = p11[1] + a[1] * (xi[i] + 1) + b[1] * (eta[j] + 1)
            py = p11[2] + a[2] * (xi[i] + 1) + b[2] * (eta[j] + 1)
            q = X(ips[i, j])
            (abs(px - q[1]) <= tol && abs(py - q[2]) <= tol) ||
                error("element $e: node ($i, $j) is not at the affine image of its reference coordinates")
        end

        # The x-range of the line inside the element: both reference
        # coordinates of (x, y) within [-1, 1], to 1e-9.
        lo = float(xmin); hi = float(xmax)
        r0 = toref((0.0, y))
        r1 = (minv[1], minv[2])
        inside = true
        for k in 1:2
            if abs(r1[k]) < 1e-15
                (-1 - 1e-9 <= r0[k] <= 1 + 1e-9) || (inside = false)
            else
                x1 = (-1 - 1e-9 - r0[k]) / r1[k]
                x2 = ( 1 + 1e-9 - r0[k]) / r1[k]
                lo = max(lo, min(x1, x2)); hi = min(hi, max(x1, x2))
            end
        end
        (inside && hi - lo > tol) || continue

        side = abs(ymin - y) <= tol ? :above : (abs(ymax - y) <= tol ? :below : :cross)
        push!(elems, LineElem(e, side, lo, hi, p11, minv, xi, eta, ips))
    end
    sort!(elems; by = le -> le.xa)
    return Line(float(y), float(xmin), float(xmax), elems)
end

function lagrange(nodes, s)
    n = length(nodes)
    l = ones(n)
    for i in 1:n, m in 1:n
        m == i && continue
        l[i] *= (s - nodes[m]) / (nodes[i] - nodes[m])
    end
    return l
end

function evalelem(h, le::LineElem, x, y)
    dx = x - le.p11[1]; dy = y - le.p11[2]
    s = le.minv[1] * dx + le.minv[3] * dy - 1.0
    r = le.minv[2] * dx + le.minv[4] * dy - 1.0
    lx = lagrange(le.xi, s)
    ly = lagrange(le.eta, r)
    v = 0.0
    for j in eachindex(ly), i in eachindex(lx)
        v += h[le.ips[i, j]] * lx[i] * ly[j]
    end
    return v
end

# The depth on one side at x: the first element of that side, in x order,
# whose range holds x.
function evalside(h, line::Line, sides, x; tol = 1e-6)
    for le in line.elems
        le.side in sides || continue
        if le.xa - tol <= x <= le.xb + tol
            return evalelem(h, le, x, line.y)
        end
    end
    error("no element on side $sides holds x = $x")
end

function golden_max(f, a, b, tol)
    g = (sqrt(5.0) - 1.0) / 2.0
    c = b - g * (b - a); d = a + g * (b - a)
    fc = f(c); fd = f(d)
    while (b - a) > tol
        if fc >= fd
            b = d; d = c; fd = fc
            c = b - g * (b - a); fc = f(c)
        else
            a = c; c = d; fc = fd
            d = a + g * (b - a); fd = f(d)
        end
    end
    return 0.5 * (a + b)
end

# The maximum on one side: the best of m + 1 points per element, then a
# golden-section search on that point +/- one grid step, to tol in x.
function crest_side(h, line::Line, sides; m = 50, tol = 1e-6)
    best = -Inf; bx = NaN; bdx = 0.0
    for le in line.elems
        le.side in sides || continue
        dx = (le.xb - le.xa) / m
        for k in 0:m
            x = le.xa + k * dx
            v = evalelem(h, le, x, line.y)
            if v > best
                best = v; bx = x; bdx = dx
            end
        end
    end
    isfinite(best) || error("no element on side $sides")
    f(x) = evalside(h, line, sides, x)
    a = max(line.xmin, bx - bdx)
    b = min(line.xmax, bx + bdx)
    x = golden_max(f, a, b, tol)
    v = f(x)
    return v >= best ? (x = x, value = v) : (x = bx, value = best)
end

"""
    line_probe(h, line; h_reference = 0.0, m = 50)

The crest on side A (the gated trace) and on side B, each as (x, height above
h_reference), and the largest |A - B| over the grid points of the :above
elements.
"""
function line_probe(h, line::Line; h_reference = 0.0, m = 50)
    ca = crest_side(h, line, SIDE_A; m = m)
    cb = crest_side(h, line, SIDE_B; m = m)
    td = 0.0
    for le in line.elems
        le.side == :above || continue
        dx = (le.xb - le.xa) / m
        for k in 0:m
            x = le.xa + k * dx
            td = max(td, abs(evalside(h, line, SIDE_A, x) - evalside(h, line, SIDE_B, x)))
        end
    end
    return (above = (x = ca.x, height = ca.value - h_reference),
            below = (x = cb.x, height = cb.value - h_reference),
            trace_diff = td)
end

end # module SWE_H1LineProbe

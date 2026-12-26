# The pulse of the bridge's case, written once. The initial condition below
# and the exact solution in user_analytic.jl both call these functions, so the
# two cannot drift apart.
#
# With X = (x - xc)/sx and Y = (y - yc)/sy the pulse is
#
#     A * (1 - hat * (X^2 + Y^2)) * exp(-X^2) * exp(-Y^2)
#
# At hat = 0 it is a Gaussian. At hat = 1 it is the 2D Mexican hat: above zero
# inside the ellipse X^2 + Y^2 = 1, below zero outside it, no lower than
# -exp(-2) of A, and with no mass on the plane. A below zero turns the whole
# field over. It is computed as three terms, each a function of x times a
# function of y, so the exact solution on a periodic domain is made of sums
# over images along one axis at a time.
#
# The field a run starts from is the exact solution at time 0 (bridge roadmap
# B7.4): on an axis that wraps, the pulse summed over its images, and on a
# walled axis the pulse alone. `initialize` reads which axes wrap from the
# mesh it is handed.
#
# The six numbers are the case's initial-condition parameters (bridge roadmap
# B7.1). A run reads them from the inputs, under the key below, where
# JexpressoGlue's reset writes them. A run whose inputs have no such key, a
# native run_case among them, gets the defaults of the table.

# The key of the inputs that holds the six numbers, as a BridgePulse.
const BRIDGE_IC_KEY = :ic_params

# The six numbers, by name, in the table's order.
const BridgePulse = NamedTuple{(:xc, :yc, :sx, :sy, :A, :hat), NTuple{6, Float64}}

"""
    user_ic_parameters()

The case's initial-condition parameters: for each its name, the least and the
greatest value a reset may give it, both allowed, and the value a run has when
none is given. JexpressoGlue finds this function by its name and publishes
the names and the bounds.

The bounds are starting values. The center may be anywhere in the gate
meshes' domain, x from -5 to 5 and y from 0 to 20. On a walled mesh a center
near a wall the flow enters through starts with part of the pulse cut off.
On a periodic axis the part past an edge comes back in at the other one.
The defaults are the pulse this case had before it took parameters.
"""
function user_ic_parameters()
    return (
        (name = "xc", low = -5.0, high = 5.0, default = 0.0),
        (name = "yc", low = 0.0, high = 20.0, default = 8.0),
        (name = "sx", low = 0.5, high = 2.0, default = 1.0),
        (name = "sy", low = 0.5, high = 2.0, default = 1.0),
        (name = "A", low = -2.0, high = 2.0, default = 1.0),
        (name = "hat", low = 0.0, high = 1.0, default = 0.0),
    )
end

"The table's defaults, as a BridgePulse."
bridge_pulse_defaults() = BridgePulse(map(row -> Float64(row.default), user_ic_parameters()))

"""
    bridge_pulse_parameters(inputs)

The six numbers of the run that holds `inputs`: what its reset wrote under
`BRIDGE_IC_KEY`, or the table's defaults when nothing was written.
"""
function bridge_pulse_parameters(inputs)
    haskey(inputs, BRIDGE_IC_KEY) || return bridge_pulse_defaults()
    return inputs[BRIDGE_IC_KEY]::BridgePulse
end

"One coordinate's Gaussian factor: exp(-X^2), X the distance from `center` in widths."
bridge_bell(s, center, width) = exp(-((s - center)/width)^2)

"One coordinate's factor of the hat's term: X^2 * exp(-X^2)."
bridge_ring(s, center, width) = ((s - center)/width)^2*bridge_bell(s, center, width)

"""
    bridge_pulse(p, x, y)

The pulse of the six numbers `p` at the point `(x, y)`, with no image. The
first term is the Gaussian. With `hat` at 0 the second is a zero taken from
it, which leaves its bits. `bridge_field` is this pulse summed over its
images on the axes that wrap.
"""
function bridge_pulse(p, x, y)
    ex = bridge_bell(x, p.xc, p.sx)
    ey = bridge_bell(y, p.yc, p.sy)
    return p.A*ex*ey - p.A*p.hat*(bridge_ring(x, p.xc, p.sx)*ey + ex*bridge_ring(y, p.yc, p.sy))
end

# How many widths from its center a term of the pulse is summed to on a
# periodic axis. Past 8.6 widths both exp(-X^2) and X^2 * exp(-X^2) are below
# 1e-30 of a pulse of height 1.
const BRIDGE_IMAGE_REACH = 8.6

"""
    bridge_image_count(width, extent)

How many images of the pulse are summed on each side of the nearest one, on a
periodic axis of length `extent`: the least count, and at least 1, that
reaches `BRIDGE_IMAGE_REACH` widths. With the pulse's center wrapped into the
domain, the nearest image left out is at least `count * extent` away from
every point of the domain.
"""
bridge_image_count(width, extent) = max(1, ceil(Int, width*BRIDGE_IMAGE_REACH/extent))

"""
    bridge_axis_sums(s, center, width, shift, lo, hi, wraps)

One coordinate's two factors of the exact solution at the point `s`: the
Gaussian factor (`bridge_bell`) and the hat's (`bridge_ring`), of a pulse of
width `width` that started about `center` and that the velocity has carried
by `shift`. On an axis that wraps, the carried center is wrapped into
[lo, hi) and each factor is summed over the pulse's images. On a walled axis
each is the carried pulse's alone: nothing enters through a wall.
"""
function bridge_axis_sums(s, center, width, shift, lo, hi, wraps)
    if !wraps
        return bridge_bell(s - shift, center, width), bridge_ring(s - shift, center, width)
    end
    extent = hi - lo
    moved = lo + mod(center + shift - lo, extent) - center
    count = bridge_image_count(width, extent)
    bell = 0.0
    ring = 0.0
    for k in -count:count
        bell += bridge_bell(s - moved - k*extent, center, width)
        ring += bridge_ring(s - moved - k*extent, center, width)
    end
    return bell, ring
end

"""
    bridge_field(p, x, y, shift_x, shift_y, lo, hi, wraps)

The exact solution of the pulse `p` at the point `(x, y)`, once the velocity
has carried it by `(shift_x, shift_y)`: `bridge_pulse` with each factor
replaced by its sum along its axis. `lo` and `hi` are the domain's corners
and `wraps` says which axes are periodic. With both shifts 0.0 it is the
initial condition, and on a domain with no periodic axis it then has the bits
of `bridge_pulse`.
"""
function bridge_field(p, x, y, shift_x, shift_y, lo, hi, wraps)
    gx, rx = bridge_axis_sums(x, p.xc, p.sx, shift_x, lo[1], hi[1], wraps[1])
    gy, ry = bridge_axis_sums(y, p.yc, p.sy, shift_y, lo[2], hi[2], wraps[2])
    return p.A*gx*gy - p.A*p.hat*(rx*gy + gx*ry)
end

# The tolerance for placing a boundary edge on an axis, as a fraction of the
# domain's extent along that axis.
const BRIDGE_EDGE_RTOL = 1.0e-9

"""
    bridge_domain(mesh)

The domain's lower corner, its upper corner and which axes wrap, read from
the mesh: `(lo, hi, wraps)`, each with one entry for x and one for y. The
corners are the extrema of the node coordinates. An axis is walled when the
mesh's boundary-edge list holds an edge whose nodes share one coordinate on
that axis, and it wraps when the list holds none. JexpressoGlue reads the
same two things from the same lists and hands them to `user_exact_solution!`.

Refused: an edge with a periodic tag, which is a mesh whose periodicity is
carried by boundary tags, and an edge that runs along neither axis.
"""
function bridge_domain(mesh)
    npoin = Int(mesh.npoin)
    xs = view(mesh.x, 1:npoin)
    ys = view(mesh.y, 1:npoin)
    lo = (Float64(minimum(xs)), Float64(minimum(ys)))
    hi = (Float64(maximum(xs)), Float64(maximum(ys)))
    tolx = BRIDGE_EDGE_RTOL*(hi[1] - lo[1])
    toly = BRIDGE_EDGE_RTOL*(hi[2] - lo[2])
    walled_x = false
    walled_y = false
    points = mesh.poin_in_bdy_edge
    for edge in axes(points, 1)
        tag = mesh.bdy_edge_type[edge]
        if tag !== nothing && startswith(String(tag), "periodic")
            error("Boundary edge $edge is tagged \"$tag\": the bridge's case reads a mesh whose periodicity is in the mesh itself, not in boundary tags.")
        end
        xlo, xhi = extrema(mesh.x[points[edge, k]] for k in axes(points, 2))
        ylo, yhi = extrema(mesh.y[points[edge, k]] for k in axes(points, 2))
        on_x = xhi - xlo <= tolx
        on_y = yhi - ylo <= toly
        on_x != on_y ||
            error("Boundary edge $edge runs along neither axis: its nodes span x from $xlo to $xhi and y from $ylo to $yhi.")
        walled_x |= on_x
        walled_y |= on_y
    end
    return lo, hi, (!walled_x, !walled_y)
end

function initialize(SD::NSD_2D, PT, mesh::St_mesh, inputs, OUTPUT_DIR::String, TFloat)
    """

        """
    println(" Initialize fields for 2D AD ........................ ")

    #---------------------------------------------------------------------------------
    # Solution variables:
    #
    # NOTICE: while these names can be arbitrary, the length of this tuple
    # defines neqs, which is the second dimension of q = define_q()
    #
    #---------------------------------------------------------------------------------
    qvars = ("q")
    q = define_q(SD, mesh.nelem, mesh.npoin, mesh.ngl, qvars, TFloat, inputs[:backend]; neqs=length(qvars))
    #---------------------------------------------------------------------------------
    p = bridge_pulse_parameters(inputs)
    lo, hi, wraps = bridge_domain(mesh)
    if (inputs[:backend] == CPU())
        for iel_g = 1:mesh.nelem
            for j=1:mesh.ngl, i=1:mesh.ngl

                ip = mesh.connijk[iel_g,i,j]
                x, y = mesh.x[ip], mesh.y[ip]

                q.qn[ip,1] = bridge_field(p, x, y, 0.0, 0.0, lo, hi, wraps)

             #Store initial background state for plotting and analysis of pertuebations
                q.qe[ip,1] = 0.0
            end
        end
    else
        xc = TFloat(p.xc)
        yc = TFloat(p.yc)
        sx = TFloat(p.sx)
        sy = TFloat(p.sy)
        A = TFloat(p.A)
        hat = TFloat(p.hat)
        # Per axis: how far the nearest image's center is from the pulse's,
        # the images summed on each side of it, and the domain's length. A
        # walled axis has no shift and no image.
        ext_x = hi[1] - lo[1]
        ext_y = hi[2] - lo[2]
        mx = wraps[1] ? TFloat(lo[1] + mod(p.xc - lo[1], ext_x) - p.xc) : TFloat(0)
        my = wraps[2] ? TFloat(lo[2] + mod(p.yc - lo[2], ext_y) - p.yc) : TFloat(0)
        nx = wraps[1] ? bridge_image_count(p.sx, ext_x) : 0
        ny = wraps[2] ? bridge_image_count(p.sy, ext_y) : 0
        k = initialize_gpu!(inputs[:backend])
        k(q.qn, q.qe, mesh.x, mesh.y, xc, yc, sx, sy, A, hat, mx, my, TFloat(ext_x), TFloat(ext_y), nx, ny;
          ndrange = (mesh.npoin))
    end
    println(" Initialize fields for 2D AD ........................ DONE ")

    return q
end

# The kernel has not been run. It sums the same images as `bridge_field`:
# `mx` and `my` are the shifts of the nearest image, `nx` and `ny` the images
# on each side of it, and `ext_x` and `ext_y` the domain's lengths.
@kernel function initialize_gpu!(qn, qe, x, y, xc, yc, sx, sy, A, hat, mx, my, ext_x, ext_y, nx, ny)
    ip = @index(Global, Linear)

    T = eltype(x)
    gx = zero(T)
    rx = zero(T)
    for kx in -nx:nx
        a1 = ((x[ip] - mx - kx*ext_x - xc)/sx)^2
        gx += exp(-a1)
        rx += a1*exp(-a1)
    end
    gy = zero(T)
    ry = zero(T)
    for ky in -ny:ny
        a2 = ((y[ip] - my - ky*ext_y - yc)/sy)^2
        gy += exp(-a2)
        ry += a2*exp(-a2)
    end
    qn[ip,1] = A*gx*gy - A*hat*(rx*gy + gx*ry)

             #Store initial background state for plotting and analysis of pertuebations
    qe[ip,1] = 0.0

end

# The bridge's case has no preadapt (:lpreadapt is false in user_inputs.jl), so
# the solver does not call this hook. It is defined, and flags nothing, so that
# a deck edited to turn the preadapt on still starts from the base mesh.
function user_get_preadapt_flags!(adapt_flags, inputs, mesh, old_ad_lvl, connijk, nelem, ngl, max_level)
    for iel = 1:nelem
        adapt_flags[iel] = nothing_flag
    end
end

# The in-solve hook. Through the bridge the adapt flags are the caller's marks,
# handed to the glue's adapt, and this hook is not asked. It flags nothing, so
# that a run which does ask it (the glue's case_flags, or a native run_case)
# holds the mesh it is on.
function user_get_adapt_flags!(adapt_flags, inputs, old_ad_lvl, q, qe,
                               Tabs, qn, qc, qi, qr,
                               qs, qg, Pr, Ps, Pg,
                               S_micro, qsatt,
                               connijk, nelem, ngl,
                               coords,
                               max_level)
    for iel = 1:nelem
        adapt_flags[iel] = nothing_flag
    end
end


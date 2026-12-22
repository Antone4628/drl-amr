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

The pulse of the six numbers `p` at the point `(x, y)`. The first term is the
Gaussian. With `hat` at 0 the second is a zero taken from it, which leaves
its bits.
"""
function bridge_pulse(p, x, y)
    ex = bridge_bell(x, p.xc, p.sx)
    ey = bridge_bell(y, p.yc, p.sy)
    return p.A*ex*ey - p.A*p.hat*(bridge_ring(x, p.xc, p.sx)*ey + ex*bridge_ring(y, p.yc, p.sy))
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
    if (inputs[:backend] == CPU())
        for iel_g = 1:mesh.nelem
            for j=1:mesh.ngl, i=1:mesh.ngl

                ip = mesh.connijk[iel_g,i,j]
                x, y = mesh.x[ip], mesh.y[ip]

                q.qn[ip,1] = bridge_pulse(p, x, y)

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
        k = initialize_gpu!(inputs[:backend])
        k(q.qn, q.qe, mesh.x, mesh.y, xc, yc, sx, sy, A, hat; ndrange = (mesh.npoin))
    end
    println(" Initialize fields for 2D AD ........................ DONE ")

    return q
end

@kernel function initialize_gpu!(qn, qe, x, y, xc, yc, sx, sy, A, hat)
    ip = @index(Global, Linear)

    T = eltype(x)
    x = x[ip]
    y = y[ip]


    a1 = ((x - xc)/sx)^2
    a2 = ((y - yc)/sy)^2
    qn[ip,1] = A*(T(1) - hat*(a1 + a2))*exp(-a1)*exp(-a2)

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

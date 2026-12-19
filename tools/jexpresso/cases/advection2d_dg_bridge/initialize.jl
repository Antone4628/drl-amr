# The pulse of the bridge's case, written once. The initial condition below
# and the exact solution in user_analytic.jl both call these functions, so the
# two cannot drift apart.
#
# The pulse is A * exp(-((x - xc)/sx)^2) * exp(-((y - yc)/sy)^2), with xc the
# middle of the domain on x. Each factor is a function of one coordinate, so
# the exact solution on a periodic domain is a product of two sums over images.
bridge_pulse_parameters() = (yc = 8.0, sx = 1.0, sy = 1.0, A = 1.0)

function bridge_profile_x(x, xc)
    p = bridge_pulse_parameters()
    return exp(-((x - xc)/p.sx)^2)
end

function bridge_profile_y(y)
    p = bridge_pulse_parameters()
    return exp(-((y - p.yc)/p.sy)^2)
end

bridge_pulse(x, y, xc) = bridge_pulse_parameters().A*bridge_profile_x(x, xc)*bridge_profile_y(y)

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
    if (inputs[:backend] == CPU())
        xc = (maximum(mesh.x) + minimum(mesh.x))/2
        for iel_g = 1:mesh.nelem
            for j=1:mesh.ngl, i=1:mesh.ngl

                ip = mesh.connijk[iel_g,i,j]
                x, y = mesh.x[ip], mesh.y[ip]

                q.qn[ip,1] = bridge_pulse(x, y, xc)

             #Store initial background state for plotting and analysis of pertuebations
                q.qe[ip,1] = 0.0
            end
        end
    else
        p = bridge_pulse_parameters()
        xc = TFloat((maximum(mesh.x) + minimum(mesh.x))/2)
        yc = TFloat(p.yc)
        sx = TFloat(p.sx)
        sy = TFloat(p.sy)
        A = TFloat(p.A)
        k = initialize_gpu!(inputs[:backend])
        k(q.qn, q.qe, mesh.x, mesh.y, xc, yc, sx, sy, A; ndrange = (mesh.npoin))
    end
    println(" Initialize fields for 2D AD ........................ DONE ")

    return q
end

@kernel function initialize_gpu!(qn, qe, x, y, xc, yc, sx, sy, A)
    ip = @index(Global, Linear)

    T = eltype(x)
    x = x[ip]
    y = y[ip]


    a1 = -((x - xc)/sx)^2
    a2 = -((y - yc)/sy)^2
    qn[ip,1] = A*exp(a1)*exp(a2)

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

# The exact solution of the bridge's case: the pulse of initialize.jl carried
# at the velocity of user_flux.jl. It holds no number of its own for either.
#
# The solver reads a case's user_analytic.jl for a function named
# user_analytic_solution, which its plotting overlays. This file defines none,
# so the solver's own path does nothing with it. The function below is called
# by JexpressoGlue, for the true error it returns to training.
#
# The pulse's six numbers are read where initialize.jl reads them: from the
# inputs of the run, which in the solver's module is the global `inputs`.
#
# The sums over images are in initialize.jl (`bridge_axis_sums`,
# `bridge_field`), where the initial condition calls them too.

"""
    bridge_exact!(out, x, y, t, lo, hi, periodic, p)

The exact solution of the pulse `p` at the points and the time given, written
to `out[k, 1]`: `bridge_field` with the pulse carried by the velocity for the
time `t`.
"""
function bridge_exact!(out, x, y, t, lo, hi, periodic, p)
    u, v = advection_velocity()
    for k in eachindex(x)
        out[k, 1] = bridge_field(p, x[k], y[k], u*t, v*t, lo, hi, periodic)
    end
    return out
end

"""
    user_exact_solution!(out, x, y, t, lo, hi, periodic)

Fill `out[k, 1]` with the exact solution at the point `(x[k], y[k])` and the
time `t`, for every `k`. `lo` and `hi` are the domain's corners and `periodic`
says which axes wrap. `out` has one column per solution variable, and this
case has one. The pulse is the one the run's reset gave: `inputs` here is the
global of the solver's module, the same inputs `initialize` is handed.
"""
function user_exact_solution!(out, x, y, t, lo, hi, periodic)
    return bridge_exact!(out, x, y, t, lo, hi, periodic, bridge_pulse_parameters(inputs))
end

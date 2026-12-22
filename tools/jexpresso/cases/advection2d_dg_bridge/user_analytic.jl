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
    bridge_exact!(out, x, y, t, lo, hi, periodic, p)

The exact solution of the pulse `p` at the points and the time given, written
to `out[k, 1]`. It is `bridge_pulse` with each factor replaced by its sum
along its axis.
"""
function bridge_exact!(out, x, y, t, lo, hi, periodic, p)
    u, v = advection_velocity()
    for k in eachindex(x)
        gx, rx = bridge_axis_sums(x[k], p.xc, p.sx, u*t, lo[1], hi[1], periodic[1])
        gy, ry = bridge_axis_sums(y[k], p.yc, p.sy, v*t, lo[2], hi[2], periodic[2])
        out[k, 1] = p.A*gx*gy - p.A*p.hat*(rx*gy + gx*ry)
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

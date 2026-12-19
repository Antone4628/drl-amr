# The exact solution of the bridge's case: the pulse of initialize.jl carried
# at the velocity of user_flux.jl. It holds no number of its own for either.
#
# The solver reads a case's user_analytic.jl for a function named
# user_analytic_solution, which its plotting overlays. This file defines none,
# so the solver's own path does nothing with it. The function below is called
# by JexpressoGlue, for the true error it returns to training.

# The largest term a sum over images may leave out, against a pulse of height 1.
const BRIDGE_IMAGE_TOLERANCE = 1.0e-30

"""
    bridge_image_count(width, extent)

How many images of the pulse are summed on each side of the nearest one, on a
periodic axis of length `extent`: the least count, and at least 1, for which
the nearest image left out is below `BRIDGE_IMAGE_TOLERANCE`. With the pulse's
center wrapped into the domain, that image is at least `count * extent` away
from every point of the domain.
"""
bridge_image_count(width, extent) = max(1, ceil(Int, width*sqrt(-log(BRIDGE_IMAGE_TOLERANCE))/extent))

"""
    bridge_axis_sum(profile, s, center, shift, lo, hi, wraps, width)

One coordinate's factor of the exact solution at the point `s`. `profile` is
that factor at time 0, a pulse of width `width` about `center`, and `shift` is
how far the velocity has carried it. On an axis that wraps, the carried center
is wrapped into [lo, hi) and the pulse is summed over its images. On a walled
axis it is the carried pulse alone: nothing enters through a wall.
"""
function bridge_axis_sum(profile, s, center, shift, lo, hi, wraps, width)
    wraps || return profile(s - shift)
    extent = hi - lo
    moved = lo + mod(center + shift - lo, extent) - center
    count = bridge_image_count(width, extent)
    total = 0.0
    for k in -count:count
        total += profile(s - moved - k*extent)
    end
    return total
end

"""
    user_exact_solution!(out, x, y, t, lo, hi, periodic)

Fill `out[k, 1]` with the exact solution at the point `(x[k], y[k])` and the
time `t`, for every `k`. `lo` and `hi` are the domain's corners and `periodic`
says which axes wrap. `out` has one column per solution variable, and this
case has one.
"""
function user_exact_solution!(out, x, y, t, lo, hi, periodic)
    p = bridge_pulse_parameters()
    u, v = advection_velocity()
    xc = (lo[1] + hi[1])/2
    along_x(s) = bridge_profile_x(s, xc)
    for k in eachindex(x)
        gx = bridge_axis_sum(along_x, x[k], xc, u*t, lo[1], hi[1], periodic[1], p.sx)
        gy = bridge_axis_sum(bridge_profile_y, y[k], p.yc, v*t, lo[2], hi[2], periodic[2], p.sy)
        out[k, 1] = p.A*gx*gy
    end
    return out
end

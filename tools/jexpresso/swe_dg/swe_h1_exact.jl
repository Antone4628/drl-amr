# Exact linear solution of the SWE_Hierarchy_1 wave (lane L1, rung 2).
#
# Written from the formula alone. Linearized about rest at depth h0, with the
# initial elevation A exp(-r^2 / (2 sigma^2)) and zero velocity, the elevation
# is the Hankel-transform integral
#
#   eta(r, t) = A sigma^2 int_0^inf k exp(-k^2 sigma^2 / 2) J0(k r) cos(c k t) dk
#
# with c = scale * sqrt(g h0) and r measured from the basin's center. The
# depth is h0 + eta. scale = 1 is the case; scale = 1.1 is the planted defect.
# The integrand is negligible beyond k sigma = 14 (its Gaussian factor is
# below exp(-98) there), so the integral is taken on [0, 14 / sigma].
#
# Closed basin (lane L1, rungs 3 to 5). For linear shallow water a free-slip
# wall is a mirror for the surface, so the exact solution in the 40 km basin
# is the ring above plus its mirror images, centered at
# (20 + 40 i, 20 + 40 j) km. eta_basin sums them for |i|, |j| <= nring. A term
# whose center is more than c t + 10 sigma away is skipped: the linear wave at
# a point depends only on the initial state within c t of it, where that
# term's Gaussian is below exp(-50) of its amplitude.
module SWE_H1Exact

using SpecialFunctions: besselj0, besselj1
using QuadGK: quadgk

export eta, crest, deta_dr, eta_basin, grad_basin

const H0    = 1000.0
const AMP   = 1.0
const SIGMA = 3000.0
const GRAV  = 9.81
const C0    = sqrt(GRAV * H0)
const XC    = 20000.0
const YC    = 20000.0
const KMAX  = 14.0 / SIGMA
const NSEG  = 64
const KNOTS = collect(range(0.0, KMAX; length = NSEG + 1))
# Absolute tolerance on the integral: 1e-13 m on eta.
const ATOL  = 1e-13 / (AMP * SIGMA^2)

"""
    eta(r, t; scale = 1.0)

The exact linear elevation at distance `r` from the center at time `t`, with
the wave speed sqrt(g h0) multiplied by `scale`.
"""
function eta(r, t; scale = 1.0)
    c = scale * C0
    f(k) = k * exp(-0.5 * (k * SIGMA)^2) * besselj0(k * r) * cos(c * k * t)
    val, _ = quadgk(f, KNOTS...; rtol = 1e-12, atol = ATOL)
    return AMP * SIGMA^2 * val
end

# Golden-section search for the maximum of f on [a, b], to an interval of tol.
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

"""
    crest(t; scale = 1.0, rmax = 20000.0, dr = 20.0, tol = 1e-6, dcurv = 50.0)

The crest of eta(., t) on 0 <= r <= rmax: the largest value on a grid of step
`dr`, then a golden-section search on that point +/- dr to `tol`. Returns the
crest's r, its height, and the curvature d2eta/dr2 there by a central
difference of step `dcurv`.
"""
function crest(t; scale = 1.0, rmax = 20000.0, dr = 20.0, tol = 1e-6, dcurv = 50.0)
    rs = collect(0.0:dr:rmax)
    vals = [eta(r, t; scale = scale) for r in rs]
    i = argmax(vals)
    a = max(0.0, rs[i] - dr)
    b = min(rmax, rs[i] + dr)
    r = golden_max(x -> eta(x, t; scale = scale), a, b, tol)
    hgt = eta(r, t; scale = scale)
    curv = (eta(r + dcurv, t; scale = scale) - 2hgt + eta(r - dcurv, t; scale = scale)) / dcurv^2
    return (r = r, height = hgt, curv = curv)
end

# --- The closed basin -------------------------------------------------------

const BASIN_L     = 40000.0
const SKIP_SIGMAS = 10.0
# Absolute tolerance on the integral of d(eta)/dr: 1e-13 AMP / SIGMA.
const ATOL_D      = 1e-13 / SIGMA^3

"""
    deta_dr(r, t; scale = 1.0)

d(eta)/dr of the single ring at amplitude AMP:
-A sigma^2 int_0^inf k^2 exp(-k^2 sigma^2 / 2) J1(k r) cos(c k t) dk,
since d J0(k r)/dr = -k J1(k r).
"""
function deta_dr(r, t; scale = 1.0)
    c = scale * C0
    f(k) = k^2 * exp(-0.5 * (k * SIGMA)^2) * besselj1(k * r) * cos(c * k * t)
    val, _ = quadgk(f, KNOTS...; rtol = 1e-12, atol = ATOL_D)
    return -AMP * SIGMA^2 * val
end

# Center of image (i, j); (0, 0) is the basin's own center.
image_center(i, j) = (XC + BASIN_L * i, YC + BASIN_L * j)

"""
    eta_basin(x, y, t; amp = AMP, nring = 1, scale = 1.0, skip = true)

The exact linear elevation in the closed basin at amplitude `amp`: the sum of
eta over the image centers with |i|, |j| <= `nring`. With `skip`, a term whose
center is farther than c t + 10 sigma is left out.
"""
function eta_basin(x, y, t; amp = AMP, nring = 1, scale = 1.0, skip = true)
    c = scale * C0
    s = 0.0
    for i in -nring:nring, j in -nring:nring
        cx, cy = image_center(i, j)
        r = hypot(x - cx, y - cy)
        (skip && r - c * t > SKIP_SIGMAS * SIGMA) && continue
        s += eta(r, t; scale = scale)
    end
    return (amp / AMP) * s
end

"""
    grad_basin(x, y, t; amp = AMP, nring = 1, scale = 1.0, skip = true)

The gradient (d/dx, d/dy) of eta_basin, term by term from deta_dr.
"""
function grad_basin(x, y, t; amp = AMP, nring = 1, scale = 1.0, skip = true)
    c = scale * C0
    gx = 0.0
    gy = 0.0
    for i in -nring:nring, j in -nring:nring
        cx, cy = image_center(i, j)
        dx = x - cx
        dy = y - cy
        r = hypot(dx, dy)
        (skip && r - c * t > SKIP_SIGMAS * SIGMA) && continue
        r == 0.0 && continue
        d = deta_dr(r, t; scale = scale)
        gx += d * dx / r
        gy += d * dy / r
    end
    return ((amp / AMP) * gx, (amp / AMP) * gy)
end

end # module SWE_H1Exact

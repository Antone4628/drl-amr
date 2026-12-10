# Order rung for the DG sibling of SWE_Hierarchy_1 (lane L1, rung 3).
#
# The error of a run is measured against an exact solution at the mesh's own
# nodes, by the mesh's own quadrature:
#   E = || q - q0 - q_exact || / || q_exact ||,
#   ||f||^2 = sum_e sum_ij w_i w_j Je[e,i,j] f(node)^2,
# with q the first npoin entries of the state vector (the depth h for
# ShallowWater, q for AdvDiff) and q0 the rest state (1000 m, or 0).
# The order between meshes of n and 2n elements a side is log2(E_n / E_2n).
#
# Usage (from any directory; the script changes to the Jexpresso clone):
#   julia --project=<Jexpresso> swe_h1_order.jl oracle
#       The closed-basin oracle's own checks (no case).
#   julia --project=<Jexpresso> swe_h1_order.jl exact ShallowWater <case> <amp> <outdir>
#       The error norm and the round-off indicator applied to exact fields
#       written into the case's state vector, and to the case's initial state.
#   julia --project=<Jexpresso> swe_h1_order.jl run <eqs> <case> <amp> <dt> <tend> <outdir> <statefile>
#       The case integrated to tend with step dt; its error at t = 0 and at
#       tend; the final depth written to <statefile>.
#   julia --project=<Jexpresso> swe_h1_order.jl diff <statefile A> <statefile B>
#       A evaluated at B's nodes by A's own element polynomials (B is the finer
#       mesh, or the same mesh); the L2 difference on B's quadrature.
#   julia --project=<Jexpresso> swe_h1_order.jl decompose <statefile> [<statefile> ...]
#       For ShallowWater state files: the error against the closed-basin
#       oracle at the file's time, split into its basin mean and the rest.
#   julia --project=<Jexpresso> swe_h1_order.jl odd <+A statefile> <-A statefile> [<+A statefile> <-A statefile>]
#       The odd part of two ShallowWater runs at amplitudes +A and -A, per
#       unit amplitude, against the closed-basin oracle at unit amplitude;
#       its mirror-antisymmetric part, its basin mean, and the even part's
#       basin mean. With a second pair (the same mesh at another dt), the
#       change between the two pairs.
#   julia --project=<Jexpresso> swe_h1_order.jl synth <template statefile> <amp> <scale> <offset_m> <tilt_m> <out statefile>
#       h0 + scale * eta_B(amp) + offset + tilt * (x / L - 1/2) on the
#       template's mesh and time, written as a state file of amplitude amp.
#   julia --project=<Jexpresso> swe_h1_order.jl swapxy <in statefile> <out statefile>
#       The state file with x and y exchanged (the control of the odd mode's
#       mirror about y = L/2).
#   julia --project=<Jexpresso> swe_h1_order.jl line <subject statefile> <statefile> [...]
#       The depth on y = 20 km from each file, and the largest difference
#       from the subject behind the subject's crest and over the window.
#   eqs: ShallowWater or AdvDiff. case: a directory under problems/<eqs>/ of
#   the Jexpresso clone, which supplies its own :gmsh_filename.
#   amp: the case's amplitude (checked against the case for ShallowWater; 1.0
#   for AdvDiff, whose oracle is the unit Gaussian).
#
# The case set-up mirrors swe_h1_driver.jl, which mirrors the steps of
# test/test_swe_hierarchy1_wave_speed.jl (mk/playground c8f9112de).
# Every result line starts with "P13_". Single process only.

const MODE = ARGS[1]
const ROOT = "/Users/antonechacartegui/projects/drl-amr-agent/Jexpresso"

include(joinpath(@__DIR__, "swe_h1_exact.jl"))
using .SWE_H1Exact: eta, deta_dr, eta_basin, grad_basin

p13(name, vals...) = println("P13_", name, " ", join(string.(vals), " "))

const SWE_H0 = 1000.0
const BL     = SWE_H1Exact.BASIN_L
const SIG    = SWE_H1Exact.SIGMA

# ---------------------------------------------------------------------------
# Oracle checks (C0)
# ---------------------------------------------------------------------------
function run_oracle()
    A = SWE_H1Exact.AMP
    times = (0.0, 45.0, 90.0)
    grid = 0.0:1000.0:BL

    # (a) no image: equal to rung 2's oracle.
    da = 0.0
    for t in times, x in grid, y in grid
        v = eta_basin(x, y, t; nring = 0)
        w = eta(hypot(x - SWE_H1Exact.XC, y - SWE_H1Exact.YC), t)
        da = max(da, abs(v - w))
    end
    p13("ORACLE_A_NOIMAGE_MAXDIFF", da / A)

    # (b) with images, against the single ring within 5 km of the center.
    for t in times
        db = 0.0
        n = 0
        for x in 15000.0:250.0:25000.0, y in 15000.0:250.0:25000.0
            r = hypot(x - SWE_H1Exact.XC, y - SWE_H1Exact.YC)
            r <= 5000.0 || continue
            db = max(db, abs(eta_basin(x, y, t; nring = 1) - eta(r, t)))
            n += 1
        end
        p13("ORACLE_B_CENTER_MAXDIFF", "t=", t, "points=", n, "rel=", db / A)
    end

    # (c0) d(eta)/dr against a central difference of eta, step 1 m.
    dc = 0.0
    for t in (45.0, 90.0), r in (3000.0, 6000.0, 9000.0, 12000.0)
        d = deta_dr(r, t)
        fd = (eta(r + 1.0, t) - eta(r - 1.0, t)) / 2.0
        dc = max(dc, abs(d - fd) / (A / SIG))
        p13("ORACLE_C0_DERIV", "t=", t, "r=", r, "deta_dr=", d, "fd=", fd)
    end
    p13("ORACLE_C0_DERIV_MAXDIFF_REL", dc)

    # (c) the normal gradient on every wall, every 500 m; the tangential
    # gradient alongside, to show the derivative is not zero everywhere.
    wall = 0.0:500.0:BL
    for t in times
        gn = 0.0
        gt = 0.0
        for s in wall
            for (x, y, nrm) in ((0.0, s, 1), (BL, s, 1), (s, 0.0, 2), (s, BL, 2))
                g = grad_basin(x, y, t; nring = 1)
                gn = max(gn, abs(g[nrm]))
                gt = max(gt, abs(g[3 - nrm]))
            end
        end
        p13("ORACLE_C_WALL_GRAD", "t=", t, "normal_rel=", gn / (A / SIG),
            "tangential_rel=", gt / (A / SIG))
    end

    # (d) the next ring of images, without the skip, over the basin.
    for t in times
        dd = 0.0
        for x in grid, y in grid
            v1 = eta_basin(x, y, t; nring = 1, skip = false)
            v2 = eta_basin(x, y, t; nring = 2, skip = false)
            dd = max(dd, abs(v2 - v1))
        end
        p13("ORACLE_D_NEXT_RING_MAXDIFF", "t=", t, "rel=", dd / A)
    end

    # (e) the largest term the skip drops: eta at r = c t + 10 sigma.
    for t in times
        r = SWE_H1Exact.C0 * t + SWE_H1Exact.SKIP_SIGMAS * SIG
        p13("ORACLE_E_SKIP_EDGE", "t=", t, "r=", r, "rel=", abs(eta(r, t)) / A)
    end

    # (f) recorded: at t = 0 the image sum against the case's single
    # Gaussian, on the walls.
    df = 0.0
    for s in wall
        for (x, y) in ((0.0, s), (BL, s), (s, 0.0), (s, BL))
            r = hypot(x - SWE_H1Exact.XC, y - SWE_H1Exact.YC)
            g = A * exp(-r^2 / (2SIG^2))
            df = max(df, abs(eta_basin(x, y, 0.0; nring = 1) - g))
        end
    end
    p13("ORACLE_F_T0_WALL_VS_GAUSSIAN", "rel=", df / A)
end

if MODE == "oracle"
    t_or = @elapsed run_oracle()
    p13("ORACLE_SECONDS", t_or)
    println("P13_END order oracle")
    exit(0)
end

# ---------------------------------------------------------------------------
# State files
# ---------------------------------------------------------------------------
const MAGIC = 13130013

function write_state(path, eqs, amp, q0, t, mesh, w, Je, q)
    nelem = mesh.nelem; ngl = mesh.ngl; npoin = mesh.npoin
    open(path, "w") do io
        write(io, Int64(MAGIC), Int64(eqs == "ShallowWater" ? 1 : 2),
              Int64(nelem), Int64(ngl), Int64(npoin))
        write(io, Float64(amp), Float64(q0), Float64(t))
        write(io, Float64[mesh.coords[1, ip] for ip in 1:npoin])
        write(io, Float64[mesh.coords[2, ip] for ip in 1:npoin])
        write(io, Int64[mesh.connijk[e, i, j] for e in 1:nelem, i in 1:ngl, j in 1:ngl])
        write(io, Float64[w[i] for i in 1:ngl])
        write(io, Float64[Je[e, i, j] for e in 1:nelem, i in 1:ngl, j in 1:ngl])
        write(io, Float64[q[ip] for ip in 1:npoin])
    end
end

function read_state(path)
    open(path, "r") do io
        hdr = Vector{Int64}(undef, 5); read!(io, hdr)
        hdr[1] == MAGIC || error("$path: not a state file")
        nelem, ngl, npoin = hdr[3], hdr[4], hdr[5]
        fh = Vector{Float64}(undef, 3); read!(io, fh)
        x = Vector{Float64}(undef, npoin); read!(io, x)
        y = Vector{Float64}(undef, npoin); read!(io, y)
        conn = Array{Int64}(undef, nelem, ngl, ngl); read!(io, conn)
        w = Vector{Float64}(undef, ngl); read!(io, w)
        Je = Array{Float64}(undef, nelem, ngl, ngl); read!(io, Je)
        q = Vector{Float64}(undef, npoin); read!(io, q)
        eof(io) || error("$path: trailing bytes")
        return (eqs = hdr[2], nelem = nelem, ngl = ngl, npoin = npoin,
                amp = fh[1], q0 = fh[2], t = fh[3],
                x = x, y = y, conn = conn, w = w, Je = Je, q = q)
    end
end

# The L2 norm by a mesh's own quadrature, given its connectivity, weights and
# Jacobians.
function l2norm(f, conn, w, Je)
    nelem, ngl, _ = size(conn)
    s = 0.0
    for e in 1:nelem, j in 1:ngl, i in 1:ngl
        s += w[i] * w[j] * Je[e, i, j] * f[conn[e, i, j]]^2
    end
    return sqrt(s)
end

# ---------------------------------------------------------------------------
# Mesh-to-mesh difference
# ---------------------------------------------------------------------------
function lagrange(nodes, s)
    n = length(nodes)
    l = ones(n)
    for i in 1:n, m in 1:n
        m == i && continue
        l[i] *= (s - nodes[m]) / (nodes[i] - nodes[m])
    end
    return l
end

# Affine map of element e of state S from nodes (1,1), (ngl,1), (1,ngl),
# checked at every node to tol; returns the map and the nodes' reference
# coordinates along i and j.
function element_map(S, e; tol = 1e-6)
    ngl = S.ngl
    X(ip) = (S.x[ip], S.y[ip])
    ips = S.conn[e, :, :]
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
    return (ips = ips, toref = toref, xi = xi, eta = eta)
end

function centroid(S, e)
    ngl = S.ngl
    sx = 0.0; sy = 0.0
    for j in 1:ngl, i in 1:ngl
        ip = S.conn[e, i, j]
        sx += S.x[ip]; sy += S.y[ip]
    end
    return (sx / ngl^2, sy / ngl^2)
end

function run_diff(pa, pb)
    A = read_state(pa)
    B = read_state(pb)
    A.eqs == B.eqs || error("states of different equations")
    p13("DIFF_A", pa, "nelem=", A.nelem, "ngl=", A.ngl, "amp=", A.amp, "t=", A.t)
    p13("DIFF_B", pb, "nelem=", B.nelem, "ngl=", B.ngl, "amp=", B.amp, "t=", B.t)
    A.t == B.t || error("states at different times")
    A.q0 == B.q0 || error("states with different rest states")
    q0 = A.q0
    pertA = A.q .- q0
    pertB = B.q .- q0

    # A's elements by their cell on a uniform grid of A's element size.
    na = round(Int, sqrt(A.nelem))
    na^2 == A.nelem || error("A is not a square mesh")
    xmin = minimum(A.x); xmax = maximum(A.x); ymin = minimum(A.y); ymax = maximum(A.y)
    hx = (xmax - xmin) / na; hy = (ymax - ymin) / na
    cell(p) = (clamp(floor(Int, (p[1] - xmin) / hx), 0, na - 1),
               clamp(floor(Int, (p[2] - ymin) / hy), 0, na - 1))
    bycell = Dict{Tuple{Int,Int},Int}()
    for e in 1:A.nelem
        k = cell(centroid(A, e))
        haskey(bycell, k) && error("two elements of A in cell $k")
        bycell[k] = e
    end
    length(bycell) == A.nelem || error("A's cells are incomplete")
    maps = Dict{Int,Any}()

    IA = zeros(B.npoin)
    for e in 1:B.nelem
        ea = bycell[cell(centroid(B, e))]
        m = get!(() -> element_map(A, ea), maps, ea)
        for j in 1:B.ngl, i in 1:B.ngl
            ip = B.conn[e, i, j]
            s, r = m.toref((B.x[ip], B.y[ip]))
            (abs(s) <= 1 + 1e-9 && abs(r) <= 1 + 1e-9) ||
                error("node $ip of B lies outside element $ea of A")
            lx = lagrange(m.xi, s)
            ly = lagrange(m.eta, r)
            v = 0.0
            for jj in 1:A.ngl, ii in 1:A.ngl
                v += pertA[m.ips[ii, jj]] * lx[ii] * ly[jj]
            end
            IA[ip] = v
        end
    end

    nB = l2norm(pertB, B.conn, B.w, B.Je)
    d = pertB .- IA
    nd = l2norm(d, B.conn, B.w, B.Je)
    p13("DIFF", "abs=", nd, "normB=", nB, "rel=", nd / nB)
    dn = pertB ./ B.amp .- IA ./ A.amp
    nnB = l2norm(pertB ./ B.amp, B.conn, B.w, B.Je)
    nnd = l2norm(dn, B.conn, B.w, B.Je)
    p13("DIFF_PER_AMPLITUDE", "abs=", nnd, "normB=", nnB, "rel=", nnd / nnB)
end

if MODE == "diff"
    t_d = @elapsed run_diff(ARGS[2], ARGS[3])
    p13("DIFF_SECONDS", t_d)
    println("P13_END order diff")
    exit(0)
end

# ---------------------------------------------------------------------------
# The error of a ShallowWater state file split into its basin mean and the
# rest: e = (h - h0) - eta_B at the file's time; mean = int e / int 1, both
# by the file's quadrature; ||e||^2 = ||mean||^2 + ||e - mean||^2.
# ---------------------------------------------------------------------------
function run_decompose(path)
    S = read_state(path)
    S.eqs == 1 || error("$path: decompose is for ShallowWater states")
    p13("DECOMP_STATE", path, "nelem=", S.nelem, "ngl=", S.ngl, "amp=", S.amp, "t=", S.t)
    ex = zeros(S.npoin)
    cache = Dict{Tuple{Int,Int},Float64}()
    for ip in 1:S.npoin
        x = S.x[ip]; y = S.y[ip]
        fx = min(x, BL - x); fy = min(y, BL - y)
        a, b = fx <= fy ? (fx, fy) : (fy, fx)
        key = (round(Int, a * 1e8), round(Int, b * 1e8))
        ex[ip] = get!(cache, key) do
            eta_basin(a, b, S.t; amp = S.amp, nring = 1)
        end
    end
    pert = S.q .- S.q0
    err = pert .- ex
    one_ = ones(S.npoin)
    area = l2norm(one_, S.conn, S.w, S.Je)^2
    # Integrals by the quadrature: int f = sum w_i w_j Je f.
    integ(f) = begin
        s = 0.0
        for e in 1:S.nelem, j in 1:S.ngl, i in 1:S.ngl
            s += S.w[i] * S.w[j] * S.Je[e, i, j] * f[S.conn[e, i, j]]
        end
        s
    end
    mean_err = integ(err) / area
    nx = l2norm(ex, S.conn, S.w, S.Je)
    ne = l2norm(err, S.conn, S.w, S.Je)
    nrest = l2norm(err .- mean_err, S.conn, S.w, S.Je)
    p13("DECOMP_MASS", "area=", area, "int_pert=", integ(pert), "int_exact=", integ(ex),
        "int_err=", integ(err))
    p13("DECOMP", "rel_total=", ne / nx, "mean_err_m=", mean_err,
        "rel_mean_part=", abs(mean_err) * sqrt(area) / nx,
        "rel_rest=", nrest / nx, "abs_total=", ne, "abs_rest=", nrest, "norm_exact=", nx,
        "max_abs_rest=", maximum(abs, err .- mean_err))
end

if MODE == "decompose"
    for p in ARGS[2:end]
        t_c = @elapsed run_decompose(p)
        p13("DECOMP_SECONDS", t_c)
    end
    println("P13_END order decompose")
    exit(0)
end

# ---------------------------------------------------------------------------
# The odd part of two runs at amplitudes +A and -A. For ShallowWater state
# files hp (amplitude A > 0) and hm (amplitude -A) of one mesh and time:
#   O = (hp - hm) / (2A)    the odd part per unit amplitude (h0 cancels),
#   V = (hp + hm) / 2 - h0  the even part, in metres.
# Against the closed-basin oracle at unit amplitude, eta1, at the files' time:
#   E = ||O - eta1|| / ||eta1||, by the mesh's own quadrature;
#   ||(O - O o M) / 2|| / ||eta1||, with M the mirror x -> L - x;
#   the basin mean of O - eta1, relative, and the rest;
#   the basin mean of V in metres (the drift).
# With a second pair, the same mesh at another dt, it also reports
#   ||O' - O|| / ||eta1|| and |E' - E| / E.
# ---------------------------------------------------------------------------
function same_mesh(S, T)
    (S.nelem == T.nelem && S.ngl == T.ngl && S.npoin == T.npoin) || return false
    return isequal(S.x, T.x) && isequal(S.y, T.y) && isequal(S.conn, T.conn) &&
           isequal(S.w, T.w) && isequal(S.Je, T.Je)
end

# The closed-basin oracle at unit amplitude at a state file's nodes and time,
# through the basin's symmetry, as in the other modes.
function oracle_unit(S)
    ex = zeros(S.npoin)
    cache = Dict{Tuple{Int,Int},Float64}()
    for ip in 1:S.npoin
        x = S.x[ip]; y = S.y[ip]
        fx = min(x, BL - x); fy = min(y, BL - y)
        a, b = fx <= fy ? (fx, fy) : (fy, fx)
        key = (round(Int, a * 1e8), round(Int, b * 1e8))
        ex[ip] = get!(cache, key) do
            eta_basin(a, b, S.t; amp = 1.0, nring = 1)
        end
    end
    return ex
end

# Mirror pairs from a state file's arrays, by the rule of mirror_pairs in
# swe_h1_probes.jl: the mirror element is the one whose centroid is the image
# of this element's centroid, keyed to the metre, and inside it the node
# whose coordinates are the image within tol.
function state_mirror_pairs(S, mapxy; tol = 1e-6)
    key(p) = (round(Int, p[1]), round(Int, p[2]))
    byc = Dict{Tuple{Int,Int},Int}()
    for e in 1:S.nelem
        byc[key(centroid(S, e))] = e
    end
    pairs = Tuple{Int,Int}[]
    unpaired = 0
    for e in 1:S.nelem
        e2 = get(byc, key(mapxy(centroid(S, e)...)), 0)
        if e2 == 0
            unpaired += S.ngl^2
            continue
        end
        for j in 1:S.ngl, i in 1:S.ngl
            ip = S.conn[e, i, j]
            tx, ty = mapxy(S.x[ip], S.y[ip])
            found = 0
            for j2 in 1:S.ngl, i2 in 1:S.ngl
                ip2 = S.conn[e2, i2, j2]
                if abs(S.x[ip2] - tx) <= tol && abs(S.y[ip2] - ty) <= tol
                    found = ip2
                    break
                end
            end
            if found == 0
                unpaired += 1
            else
                push!(pairs, (ip, found))
            end
        end
    end
    return pairs, unpaired
end

# int f by a state file's quadrature.
function integ_state(S, f)
    s = 0.0
    for e in 1:S.nelem, j in 1:S.ngl, i in 1:S.ngl
        s += S.w[i] * S.w[j] * S.Je[e, i, j] * f[S.conn[e, i, j]]
    end
    return s
end

function odd_pair(pp, pm)
    P = read_state(pp)
    M = read_state(pm)
    (P.eqs == 1 && M.eqs == 1) || error("odd: ShallowWater state files only")
    same_mesh(P, M) || error("odd: $pp and $pm are not on the same mesh")
    (P.t == M.t && P.q0 == M.q0) || error("odd: different times or rest depths")
    A = P.amp
    (A > 0 && M.amp == -A) || error("odd: amplitudes $(P.amp) and $(M.amp) are not A and -A")
    O = (P.q .- M.q) ./ (2A)
    V = (P.q .+ M.q) ./ 2 .- P.q0
    return P, A, O, V
end

function run_odd(paths)
    length(paths) in (2, 4) || error("odd: two or four state files")
    S, A, O, V = odd_pair(paths[1], paths[2])
    p13("ODD_STATES", paths[1], paths[2], "nelem=", S.nelem, "ngl=", S.ngl, "A=", A, "t=", S.t)
    ex = oracle_unit(S)
    nx = l2norm(ex, S.conn, S.w, S.Je)
    err = O .- ex
    ne = l2norm(err, S.conn, S.w, S.Je)
    E = ne / nx
    p13("ODD_ERR", "rel=", E, "abs=", ne, "norm_exact=", nx, "max_abs=", maximum(abs, err))

    pairs, unpaired = state_mirror_pairs(S, (x, y) -> (BL - x, y))
    p13("ODD_MIRROR_PAIRS", length(pairs), "unpaired=", unpaired)
    d = zeros(S.npoin)
    for (a, b) in pairs
        d[a] = (O[a] - O[b]) / 2
    end
    p13("ODD_ANTISYM_X", "rel=", l2norm(d, S.conn, S.w, S.Je) / nx, "max_abs=", maximum(abs, d))

    # The mirror about y = L/2. A strip of refined elements at small x breaks
    # the mirror in x and keeps this one.
    pairs_y, unpaired_y = state_mirror_pairs(S, (x, y) -> (x, BL - y))
    p13("ODD_MIRROR_PAIRS_Y", length(pairs_y), "unpaired=", unpaired_y)
    dy = zeros(S.npoin)
    for (a, b) in pairs_y
        dy[a] = (O[a] - O[b]) / 2
    end
    p13("ODD_ANTISYM_Y", "rel=", l2norm(dy, S.conn, S.w, S.Je) / nx, "max_abs=", maximum(abs, dy))

    area = integ_state(S, ones(S.npoin))
    m = integ_state(S, err) / area
    p13("ODD_MEAN", "mean=", m, "rel_mean_part=", abs(m) * sqrt(area) / nx,
        "rel_rest=", l2norm(err .- m, S.conn, S.w, S.Je) / nx)
    p13("EVEN_MEAN", "drift_m=", integ_state(S, V) / area, "max_abs_even=", maximum(abs, V))

    if length(paths) == 4
        S2, A2, O2, V2 = odd_pair(paths[3], paths[4])
        same_mesh(S, S2) || error("odd: the second pair is on another mesh")
        (S2.t == S.t && A2 == A) || error("odd: the second pair has another time or amplitude")
        p13("ODD_STATES_2", paths[3], paths[4])
        E2 = l2norm(O2 .- ex, S.conn, S.w, S.Je) / nx
        p13("ODD_ERR_2", "rel=", E2)
        p13("ODD_DT", "rel_field_change=", l2norm(O2 .- O, S.conn, S.w, S.Je) / nx,
            "rel_error_change=", abs(E2 - E) / E)
        p13("EVEN_MEAN_2", "drift_m=", integ_state(S, V2) / area, "max_abs_even=", maximum(abs, V2))
    end
end

if MODE == "odd"
    t_o = @elapsed run_odd(ARGS[2:end])
    p13("ODD_SECONDS", t_o)
    println("P13_END order odd")
    exit(0)
end

# A synthetic state for the odd mode's control: h0 + scale * eta_B(amp, t)
# + offset + tilt * (x / L - 1/2) on the template's mesh and time.
function run_synth(tpl, amp, scale, offset, tilt, out)
    S = read_state(tpl)
    S.eqs == 1 || error("synth: ShallowWater template only")
    ex = oracle_unit(S)
    q = [S.q0 + scale * (amp * ex[ip]) + offset + tilt * (S.x[ip] / BL - 0.5) for ip in 1:S.npoin]
    open(out, "w") do io
        write(io, Int64(MAGIC), Int64(1), Int64(S.nelem), Int64(S.ngl), Int64(S.npoin))
        write(io, Float64(amp), Float64(S.q0), Float64(S.t))
        write(io, S.x)
        write(io, S.y)
        write(io, S.conn)
        write(io, S.w)
        write(io, S.Je)
        write(io, q)
    end
    p13("SYNTH", out, "amp=", amp, "scale=", scale, "offset=", offset, "tilt=", tilt,
        "t=", S.t, "bytes=", filesize(out))
end

if MODE == "synth"
    run_synth(ARGS[2], parse(Float64, ARGS[3]), parse(Float64, ARGS[4]),
              parse(Float64, ARGS[5]), parse(Float64, ARGS[6]), ARGS[7])
    println("P13_END order synth")
    exit(0)
end

# ---------------------------------------------------------------------------
# swapxy: a state file with x and y exchanged, for the control of the mirror
# about y = L/2 (a field antisymmetric in x becomes one antisymmetric in y).
# ---------------------------------------------------------------------------
function run_swapxy(inp, out)
    S = read_state(inp)
    open(out, "w") do io
        write(io, Int64(MAGIC), Int64(S.eqs), Int64(S.nelem), Int64(S.ngl), Int64(S.npoin))
        write(io, Float64(S.amp), Float64(S.q0), Float64(S.t))
        write(io, S.y)
        write(io, S.x)
        write(io, S.conn)
        write(io, S.w)
        write(io, S.Je)
        write(io, S.q)
    end
    p13("SWAPXY", inp, out, "bytes=", filesize(out))
end

if MODE == "swapxy"
    run_swapxy(ARGS[2], ARGS[3])
    println("P13_END order swapxy")
    exit(0)
end

# ---------------------------------------------------------------------------
# line: the depth on y = 20 km for x in [0, 20 km], every 10 m, from state
# files, by each element's own polynomial on the elements whose bottom edge
# is the line (side A of the line probe). The first file is the subject. For
# each other file, the largest |h_subject - h_other| behind the subject's
# crest (x from the crest to 20 km) and over the whole window.
# ---------------------------------------------------------------------------
const LINE_Y  = 20000.0
const LINE_XS = collect(0.0:10.0:20000.0)

function line_depth(S; tol = 1e-6)
    v = fill(NaN, length(LINE_XS))
    for e in 1:S.nelem
        ips = S.conn[e, :, :]
        ys = [S.y[ip] for ip in ips]
        xs = [S.x[ip] for ip in ips]
        abs(minimum(ys) - LINE_Y) <= tol || continue
        xa, xb = extrema(xs)
        em = element_map(S, e)
        for (k, x) in enumerate(LINE_XS)
            (isnan(v[k]) && xa - tol <= x <= xb + tol) || continue
            s, r = em.toref((x, LINE_Y))
            lx = lagrange(em.xi, s)
            ly = lagrange(em.eta, r)
            h = 0.0
            for j in 1:S.ngl, i in 1:S.ngl
                h += S.q[em.ips[i, j]] * lx[i] * ly[j]
            end
            v[k] = h
        end
    end
    any(isnan, v) && error("line: no element above y = $LINE_Y holds some x")
    return v
end

function run_line(paths)
    length(paths) >= 2 || error("line: a subject and at least one other file")
    S = read_state(paths[1])
    hs = line_depth(S)
    k0 = argmax(hs)
    xc = LINE_XS[k0]
    p13("LINE_CREST", paths[1], "x=", xc, "height=", hs[k0] - S.q0, "amp=", S.amp,
        "t=", S.t, "nelem=", S.nelem)
    behind = LINE_XS .>= xc
    for p in paths[2:end]
        T = read_state(p)
        T.t == S.t || error("line: $p is at another time")
        hr = line_depth(T)
        kr = argmax(hr)
        p13("LINE_CREST", p, "x=", LINE_XS[kr], "height=", hr[kr] - T.q0, "amp=", T.amp,
            "t=", T.t, "nelem=", T.nelem)
        d = abs.(hs .- hr)
        kb = argmax(ifelse.(behind, d, -1.0))
        p13("LINE_DIFF", paths[1], p, "max_behind=", d[kb], "x_at=", LINE_XS[kb],
            "max_all=", maximum(d), "x_at_all=", LINE_XS[argmax(d)])
    end
end

if MODE == "line"
    t_l = @elapsed run_line(ARGS[2:end])
    p13("LINE_SECONDS", t_l)
    println("P13_END order line")
    exit(0)
end

# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
using Jexpresso, MPI, PartitionedArrays, SciMLBase
include(joinpath(@__DIR__, "swe_h1_probes.jl"))

const EQS     = ARGS[2]
const CASE    = ARGS[3]
const AMP     = parse(Float64, ARGS[4])
const CASEDIR = joinpath(ROOT, "problems", EQS, CASE)
EQS in ("ShallowWater", "AdvDiff") || error("unknown eqs $EQS")
const Q0 = EQS == "ShallowWater" ? SWE_H0 : 0.0

if MODE == "exact"
    const DT = NaN
    const TEND = 90.0
    const OUTDIR = ARGS[5]
    const STATEFILE = ""
    EQS == "ShallowWater" || error("exact mode is for ShallowWater")
elseif MODE == "run"
    const DT = parse(Float64, ARGS[5])
    const TEND = parse(Float64, ARGS[6])
    const OUTDIR = ARGS[7]
    const STATEFILE = ARGS[8]
else
    error("unknown mode $MODE")
end

# The closed-basin oracle at every node, through the basin's symmetry: each
# node is folded into 0 <= a <= b <= L/2 and keyed to 1e-8 m.
function swe_oracle_nodes(mesh, t, amp)
    out = zeros(mesh.npoin)
    cache = Dict{Tuple{Int,Int},Float64}()
    for ip in 1:mesh.npoin
        x = mesh.coords[1, ip]; y = mesh.coords[2, ip]
        fx = min(x, BL - x); fy = min(y, BL - y)
        a, b = fx <= fy ? (fx, fy) : (fy, fx)
        key = (round(Int, a * 1e8), round(Int, b * 1e8))
        out[ip] = get!(cache, key) do
            eta_basin(a, b, t; amp = amp, nring = 1)
        end
    end
    return out, length(cache)
end

# The advection oracle: the unit Gaussian of the case, centered at (0, 8) and
# moved by c t, summed over the periodic images on [-5, 5] x [0, 20].
function adv_oracle_nodes(mesh, t)
    cx, cy = Jexpresso.advection_velocity()
    (cx, cy) == (0.5, 1.0) || error("advection velocity $((cx, cy)) is not (0.5, 1.0)")
    out = zeros(mesh.npoin)
    for ip in 1:mesh.npoin
        x = mesh.coords[1, ip]; y = mesh.coords[2, ip]
        s = 0.0
        for i in -2:2, j in -2:2
            s += exp(-(x - 0.0 - cx * t - 10.0 * i)^2 - (y - 8.0 - cy * t - 20.0 * j)^2)
        end
        out[ip] = s
    end
    return out, mesh.npoin
end

oracle_nodes(mesh, t) = EQS == "ShallowWater" ? swe_oracle_nodes(mesh, t, AMP) : adv_oracle_nodes(mesh, t)

function quad_l2(f, params)
    mesh = params.mesh
    ngl = mesh.ngl
    s = 0.0
    for e in 1:mesh.nelem, j in 1:ngl, i in 1:ngl
        s += params.ω[i] * params.ω[j] * params.metrics.Je[e, i, j] * f[mesh.connijk[e, i, j]]^2
    end
    return sqrt(s)
end

function report_error(tag, q, ex, params)
    err = (q .- Q0) .- ex
    ne = quad_l2(err, params)
    nx = quad_l2(ex, params)
    p13("ERR", tag, "abs=", ne, "norm_exact=", nx, "rel=", ne / nx,
        "max_abs=", maximum(abs, err))
    return ne / nx
end

# Half the difference between q and its mirror image under x -> L - x, by the
# quadrature, relative to the norm of the exact perturbation.
function report_roundoff(tag, q, ex, params, pairs)
    d = zeros(length(q))
    for (a, b) in pairs
        d[a] = (q[a] - q[b]) / 2
    end
    p13("ROUNDOFF_X", tag, "rel=", quad_l2(d, params) / quad_l2(ex, params),
        "max_abs=", maximum(abs, d))
end

@eval Jexpresso begin
    ENERGY_EQUATION_THETA = Ref(false)
    parsed_equations = $EQS
    parsed_equations_case_name = $CASE
    user_input_file = $(joinpath(CASEDIR, "user_inputs.jl"))
end

for file in ("user_inputs.jl", "user_flux.jl", "user_source.jl", "user_bc.jl",
             "user_primitives.jl", "initialize.jl")
    Base.include(Jexpresso, joinpath(CASEDIR, file))
end

if EQS == "ShallowWater"
    Jexpresso._SWE_H1_AMPLITUDE == AMP || error("case amplitude $(Jexpresso._SWE_H1_AMPLITUDE) is not $AMP")
    Jexpresso._SWE_H1_H0 == SWE_H0 || error("case depth $(Jexpresso._SWE_H1_H0) is not $SWE_H0")
    Jexpresso._SWE_H1_SIGMA == SIG || error("case sigma is not $SIG")
    Jexpresso._SWE_H1_DOMAIN_LENGTH == BL || error("case domain is not $BL")
end

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const MYRANK = MPI.Comm_rank(COMM)
MPI.Comm_size(COMM) == 1 || error("swe_h1_order: single process only")

cd(ROOT)
with_mpi() do distribute
    inputs = Jexpresso.user_inputs()
    over = Dict{Symbol,Any}(
        :tend                 => TEND,
        :diagnostics_at_times => [0.0, TEND],
        :ndiagnostics_outputs => 2,
        :output_dir           => OUTDIR,
        :outformat            => "none",
        :lwrite_initial       => false,
        :lprecompile_warmup   => false,
    )
    MODE == "run" && (over[:Δt] = DT)
    merge!(inputs, over)
    Jexpresso.mod_inputs_user_inputs!(inputs, MYRANK)
    inputs[:output_dir] = OUTDIR
    @eval Jexpresso inputs = $inputs

    p13("CASE", EQS, CASE, "mode=", MODE, "amp=", AMP, "AD=", inputs[:AD],
        "flux=", get(inputs, :numerical_flux, "none"), "lvisc=", inputs[:lvisc],
        "nop=", inputs[:nop], "dt=", inputs[:Δt], "tend=", inputs[:tend],
        "solver=", typeof(inputs[:ode_solver]),
        "exact_integration=", inputs[:lexact_integration],
        "mesh=", inputs[:gmsh_filename])

    sem, model = Jexpresso.sem_setup(inputs, MPI.Comm_size(COMM), distribute)
    q = Jexpresso.initialize(sem.mesh.SD, 0, sem.mesh, inputs, OUTDIR, Float64)
    params, u = Jexpresso.params_setup(sem, q, inputs, OUTDIR, Float64)

    mesh = params.mesh
    npoin = mesh.npoin
    p13("MESH", "nelem=", mesh.nelem, "ngl=", mesh.ngl, "npoin=", npoin,
        "length(u)=", length(u),
        "x=", extrema(mesh.coords[1, ip] for ip in 1:npoin),
        "y=", extrema(mesh.coords[2, ip] for ip in 1:npoin))

    pairs = Tuple{Int,Int}[]
    if EQS == "ShallowWater"
        pairs, unpaired = mirror_pairs(mesh, (x, y) -> (BL - x, y))
        p13("MIRROR_PAIRS", length(pairs), "unpaired=", unpaired)
    end

    q_init = u[1:npoin]
    t0 = @elapsed ex0, nkeys0 = oracle_nodes(mesh, 0.0)
    p13("ORACLE_NODES", "t=", 0.0, "keys=", nkeys0, "seconds=", t0)
    report_error("t=0.0", q_init, ex0, params)
    EQS == "ShallowWater" && p13("MASS_INITIAL", probe_mass(q_init, params))

    t1 = @elapsed ex1, nkeys1 = oracle_nodes(mesh, TEND)
    p13("ORACLE_NODES", "t=", TEND, "keys=", nkeys1, "seconds=", t1)

    if MODE == "exact"
        # C1: the exact field itself, the field scaled by 1.001, and a field
        # with a known antisymmetric part under x -> L - x.
        report_error("exact_field", Q0 .+ ex1, ex1, params)
        report_error("exact_field_x1.001", Q0 .+ 1.001 .* ex1, ex1, params)
        report_roundoff("exact_field", Q0 .+ ex1, ex1, params, pairs)
        δ = 1e-9
        tilt = [δ * mesh.coords[1, ip] / BL for ip in 1:npoin]
        report_roundoff("exact_field_plus_tilt", Q0 .+ ex1 .+ tilt, ex1, params, pairs)
        anti = [δ * (mesh.coords[1, ip] / BL - 0.5) for ip in 1:npoin]
        p13("TILT_EXPECTED", "rel=", quad_l2(anti, params) / quad_l2(ex1, params),
            "analytic_rel=", δ * BL / sqrt(12.0) / quad_l2(ex1, params))
        report_roundoff("initial_state", q_init, ex0, params, pairs)
        return nothing
    end

    tl = @elapsed sol = Jexpresso.time_loop!(inputs, params, u, model)
    p13("TIME_LOOP_SECONDS", tl)
    p13("RETCODE", sol.retcode, "successful=", Jexpresso.successful_retcode(sol))
    p13("T_END", sol.t[end], "nsaved=", length(sol.t))
    qf = sol.u[end][1:npoin]
    report_error("t=$(TEND)", qf, ex1, params)
    if EQS == "ShallowWater"
        m0 = probe_mass(q_init, params)
        m1 = probe_mass(qf, params)
        p13("MASS_FINAL", m1)
        p13("MASS_REL_CHANGE", (m1 - m0) / m0)
        p13("MIN_DEPTH_FINAL", minimum(qf))
        p13("MAX_DEPTH_FINAL", maximum(qf))
        report_roundoff("t=$(TEND)", qf, ex1, params, pairs)
    end
    write_state(STATEFILE, EQS, AMP, Q0, sol.t[end], mesh, params.ω, params.metrics.Je, qf)
    p13("STATE", STATEFILE, "bytes=", filesize(STATEFILE))
    return nothing
end

println("P13_END order ", MODE, " ", CASE)

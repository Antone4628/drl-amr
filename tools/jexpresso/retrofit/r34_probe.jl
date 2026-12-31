# r34_probe.jl: checks of the DG mortar rows (mesh.dg_ncf_*, mesh.dg_ncfp_*)
# and of the periodic face pairs (mesh.dg_face_*) on a 2D DG mesh whose 2:1
# faces may lie on a periodic side.
#
# A case file includes this file and calls r34_probe(mesh) from initialize,
# which receives the mesh after its last build. Each call prints:
#
#   R34CHK INFO      call <n> nelem <N> ...
#   R34CHK PASS|FAIL call <n> nelem <N> <check> | <reading>
#   R34CHK SKIP      call <n> nelem <N> <check> | no mortar rows to check
#
# The probe first finds every 2:1 pair of element sides from coordinates
# alone. A pair across a periodic side is found by moving the child by one
# domain length in x, in y or in both. The rows are then read against those
# pairs, with the same move applied wherever a check compares the child's
# coordinates with the parent's. The probe changes nothing in the mesh.
#
# It is r33_probe.jl with the move added and one new check, cover: every
# element side on the domain boundary is in exactly one row (a periodic pair,
# a mortar row or a wall row), and each periodic pair matches node for node
# one domain length apart.

const R34_CALLS = Ref(0)

r34_say(a...) = (println("R34CHK ", a...); flush(stdout))

function r34_probe(mesh)
    R34_CALLS[] += 1
    ngl  = Int(mesh.ngl)
    nel  = Int(mesh.nelem)
    n2   = ngl * ngl
    np   = Int(mesh.npoin)
    nrow = length(mesh.dg_ncf_c)
    npar = length(mesh.dg_ncfp_p)
    nfac = length(mesh.dg_face_eL)
    nbfc = length(mesh.dg_bfac_e)
    head = string("call ", R34_CALLS[], " nelem ", nel, " ")
    line(ok, name, reading) = r34_say(ok ? "PASS " : "FAIL ", head, name, " | ", reading)
    skip(name) = r34_say("SKIP ", head, name, " | no mortar rows to check")
    stopped(name, err) = line(false, name, string("the check stopped: ", first(sprint(showerror, err), 200)))

    r34_say("INFO ", head, "rows ", nrow, ", parent rows ", npar, ", face rows ", nfac,
            ", wall rows ", nbfc, ", points ", np, ", glue entries ", length(mesh.non_conforming_facets))
    if np != nel * n2
        line(false, "dg_numbering", string(np, " points on ", nel, " elements: the mesh is not numbered for DG"))
        return nothing
    end

    X(ip) = Float64(mesh.coords[1, ip])
    Y(ip) = Float64(mesh.coords[2, ip])
    # Point k of slice lf of element e, in the order build_dg_faces_2D! uses.
    sl(e, lf, k) = lf == 1 ? Int(mesh.connijk[e, 1,   k]) :
                   lf == 2 ? Int(mesh.connijk[e, ngl, k]) :
                   lf == 3 ? Int(mesh.connijk[e, k,   1]) :
                             Int(mesh.connijk[e, k, ngl])
    function cent(e)
        cx = 0.0; cy = 0.0
        for (a, b) in ((1, 1), (1, ngl), (ngl, ngl), (ngl, 1))
            ip = Int(mesh.connijk[e, a, b])
            cx += X(ip) / 4; cy += Y(ip) / 4
        end
        return cx, cy
    end
    ends(e, lf) = (X(sl(e, lf, 1)), Y(sl(e, lf, 1)), X(sl(e, lf, ngl)), Y(sl(e, lf, ngl)))
    function side_len(e, lf)
        ax, ay, bx, by = ends(e, lf)
        return hypot(bx - ax, by - ay)
    end
    # Position s of (x, y) along side (p, lp), 0 at its first node and 1 at its
    # last, and the distance d of (x, y) from the side's line in side lengths.
    function along(p, lp, x, y)
        ax, ay, bx, by = ends(p, lp)
        tx = bx - ax; ty = by - ay
        l2 = tx * tx + ty * ty
        s = ((x - ax) * tx + (y - ay) * ty) / l2
        d = abs((x - ax) * ty - (y - ay) * tx) / l2
        return s, d
    end
    tol = 1.0e-10

    # The domain's extent, and the moves that carry a point to its periodic
    # image: none first, then one domain length in x, in y and in both.
    xlo = Inf; xhi = -Inf; ylo = Inf; yhi = -Inf
    for ip = 1:np
        xlo = min(xlo, X(ip)); xhi = max(xhi, X(ip))
        ylo = min(ylo, Y(ip)); yhi = max(yhi, Y(ip))
    end
    Lx = xhi - xlo
    Ly = yhi - ylo
    moves = ((0.0, 0.0), (Lx, 0.0), (-Lx, 0.0), (0.0, Ly), (0.0, -Ly),
             (Lx, Ly), (Lx, -Ly), (-Lx, Ly), (-Lx, -Ly))
    moved(s) = s[1] != 0.0 || s[2] != 0.0

    # Every 2:1 pair of sides, from coordinates: after the move, the two ends
    # of side (c, lc) lie on side (p, lp), which is twice as long, and the two
    # elements lie on opposite sides of it. The value is the child's move.
    geo = Dict{NTuple{4,Int},Tuple{Float64,Float64}}()
    for p = 1:nel, lp = 1:4
        Lp = side_len(p, lp)
        ax, ay, bx, by = ends(p, lp)
        pcx, pcy = cent(p)
        sp = (pcx - ax) * (by - ay) - (pcy - ay) * (bx - ax)
        for c = 1:nel
            c == p && continue
            ccx, ccy = cent(c)
            for lc = 1:4
                abs(side_len(c, lc) - Lp / 2) <= 1.0e-8 * Lp || continue
                x1, y1, x2, y2 = ends(c, lc)
                for mv in moves
                    sx = mv[1]; sy = mv[2]
                    sc = (ccx + sx - ax) * (by - ay) - (ccy + sy - ay) * (bx - ax)
                    sp * sc < 0 || continue
                    s1, d1 = along(p, lp, x1 + sx, y1 + sy)
                    s2, d2 = along(p, lp, x2 + sx, y2 + sy)
                    (d1 <= tol && d2 <= tol && min(s1, s2) >= -tol && max(s1, s2) <= 1 + tol) || continue
                    geo[(c, lc, p, lp)] = (sx, sy)
                    break
                end
            end
        end
    end
    geo_par = Set{Tuple{Int,Int}}()
    geo_par_moved = Set{Tuple{Int,Int}}()
    geo_moved = 0
    for (k, s) in geo
        push!(geo_par, (k[3], k[4]))
        if moved(s)
            geo_moved += 1
            push!(geo_par_moved, (k[3], k[4]))
        end
    end

    rc(i)   = Int(mesh.dg_ncf_c[i])
    rp(i)   = Int(mesh.dg_ncf_p[i])
    rlfc(i) = Int(mesh.dg_ncf_lfc[i])
    rlfp(i) = Int(mesh.dg_ncf_lfp[i])
    rh(i)   = Int(mesh.dg_ncf_half[i])
    rkey(i) = (rc(i), rlfc(i), rp(i), rlfp(i))
    # The move of row i's child: the one its geometric pair was found with.
    rmove(i) = get(geo, rkey(i), (0.0, 0.0))

    # count: the rows against the geometric pairs, the parent rows against the
    # coarse sides, each parent row's two child rows, and how many of each lie
    # across a periodic side.
    try
        paired = 0
        used = zeros(Int, nrow)
        par_moved = 0
        for r = 1:npar
            a = Int(mesh.dg_ncfp_h1[r]); b = Int(mesh.dg_ncfp_h2[r])
            p = Int(mesh.dg_ncfp_p[r]);  lp = Int(mesh.dg_ncfp_lfp[r])
            ok = 1 <= a <= nrow && 1 <= b <= nrow && a != b
            if ok
                used[a] += 1; used[b] += 1
                ok = rp(a) == p && rp(b) == p && rlfp(a) == lp && rlfp(b) == lp &&
                     rh(a) == 1 && rh(b) == 2 && rc(a) != rc(b)
            end
            paired += ok
            par_moved += (p, lp) in geo_par_moved
        end
        once = count(==(1), used)
        row_moved = count(i -> haskey(geo, rkey(i)) && moved(geo[rkey(i)]), 1:nrow)
        ok = nrow == length(geo) && npar == length(geo_par) && paired == npar && once == nrow &&
             row_moved == geo_moved && par_moved == length(geo_par_moved)
        line(ok, "count",
             string(nrow, " rows for ", length(geo), " geometric 2:1 pairs, ", row_moved, " rows for ", geo_moved,
                    " pairs across a periodic side, ", npar, " parent rows for ", length(geo_par),
                    " coarse sides, ", par_moved, " parent rows for ", length(geo_par_moved),
                    " coarse sides across a periodic side, ", paired, " of ", npar,
                    " parent rows hold their own half 1 and half 2 rows, ", once, " of ", nrow,
                    " rows are in one parent row"))
    catch err
        stopped("count", err)
    end

    # cover: every element side on the domain boundary is in exactly one row,
    # as one side of a periodic pair, as a mortar child or parent side, or as
    # a wall side. Each periodic pair holds two boundary sides whose nodes
    # match one for one, one domain length apart, and its normal is unit and
    # points out of its first element.
    try
        tb = 1.0e-8 * max(Lx, Ly)
        function on_bdy(e, lf)
            ax, ay, bx, by = ends(e, lf)
            return (abs(ax - xlo) <= tb && abs(bx - xlo) <= tb) ||
                   (abs(ax - xhi) <= tb && abs(bx - xhi) <= tb) ||
                   (abs(ay - ylo) <= tb && abs(by - ylo) <= tb) ||
                   (abs(ay - yhi) <= tb && abs(by - yhi) <= tb)
        end
        uses = Dict{Tuple{Int,Int},Int}()
        for e = 1:nel, lf = 1:4
            if on_bdy(e, lf)
                uses[(e, lf)] = 0
            end
        end
        function bump!(k)
            haskey(uses, k) || return false
            uses[k] += 1
            return true
        end
        nb = length(uses)
        inpair = 0; inmort = 0; inwall = 0
        nper = 0; aligned = 0
        for f = 1:nfac
            kL = (Int(mesh.dg_face_eL[f]), Int(mesh.dg_face_lfL[f]))
            kR = (Int(mesh.dg_face_eR[f]), Int(mesh.dg_face_lfR[f]))
            bL = bump!(kL)
            bR = bump!(kR)
            (bL || bR) || continue
            nper += 1
            inpair += Int(bL) + Int(bR)
            ok = bL && bR
            if ok
                rev = Bool(mesh.dg_face_revR[f])
                dx0 = 0.0; dy0 = 0.0
                for k = 1:ngl
                    ipL = sl(kL[1], kL[2], k)
                    ipR = sl(kR[1], kR[2], rev ? ngl - k + 1 : k)
                    dx = X(ipL) - X(ipR); dy = Y(ipL) - Y(ipR)
                    if k == 1
                        dx0 = dx; dy0 = dy
                    end
                    ok = ok && abs(dx - dx0) <= tb && abs(dy - dy0) <= tb
                end
                ok = ok && ((abs(abs(dx0) - Lx) <= tb && abs(dy0) <= tb) ||
                            (abs(dx0) <= tb && abs(abs(dy0) - Ly) <= tb))
                nx = Float64(mesh.dg_face_nx[f]); ny = Float64(mesh.dg_face_ny[f])
                ax, ay, bx, by = ends(kL[1], kL[2])
                ecx, ecy = cent(kL[1])
                ok = ok && abs(hypot(nx, ny) - 1) <= 1.0e-12 &&
                     nx * ((ax + bx) / 2 - ecx) + ny * ((ay + by) / 2 - ecy) > 0
            end
            aligned += Int(ok)
        end
        for i = 1:nrow
            inmort += Int(bump!((rc(i), rlfc(i))))
        end
        for r = 1:npar
            inmort += Int(bump!((Int(mesh.dg_ncfp_p[r]), Int(mesh.dg_ncfp_lfp[r]))))
        end
        for f = 1:nbfc
            inwall += Int(bump!((Int(mesh.dg_bfac_e[f]), Int(mesh.dg_bfac_lf[f]))))
        end
        none  = count(==(0), values(uses))
        twice = count(>(1), values(uses))
        line(none == 0 && twice == 0 && aligned == nper, "cover",
             string(nb, " sides on the domain boundary: ", inpair, " in ", nper, " periodic pairs, ",
                    inmort, " in mortar rows, ", inwall, " in wall rows, ", none, " in no row, ",
                    twice, " in more than one row, ", aligned, " of ", nper,
                    " periodic pairs match node for node one domain length apart"))
    catch err
        stopped("cover", err)
    end

    if nrow == 0
        for name in ("slices", "facet_table", "half", "normal", "jacobians", "side_lengths")
            skip(name)
        end
        r34_say("END  ", head)
        return nothing
    end

    # One INFO line a row: what the row holds, the child's move and the
    # direction of the parent's slice, from its first node to its last.
    for i = 1:nrow
        try
            ax, ay, bx, by = ends(rp(i), rlfp(i))
            L = hypot(bx - ax, by - ay)
            ccx, ccy = cent(rc(i)); pcx, pcy = cent(rp(i))
            mv = rmove(i)
            pf = i <= length(mesh.non_conforming_facets) ? Int(mesh.non_conforming_facets[i][3]) : 0
            r34_say("INFO ", head, "row ", i, ": child ", rc(i), " at (", round(ccx, digits=4), ", ", round(ccy, digits=4),
                    ") slice ", rlfc(i), ", parent ", rp(i), " at (", round(pcx, digits=4), ", ", round(pcy, digits=4),
                    ") slice ", rlfp(i), " facet ", pf, ", half ", rh(i),
                    ", child moved by (", round(mv[1], digits=4), ", ", round(mv[2], digits=4),
                    "), normal (", round(Float64(mesh.dg_ncf_nx[i]), digits=6), ", ", round(Float64(mesh.dg_ncf_ny[i]), digits=6),
                    "), parent slice runs (", round((bx - ax) / L, digits=6), ", ", round((by - ay) / L, digits=6), ")")
        catch err
            r34_say("INFO ", head, "row ", i, ": not printed: ", first(sprint(showerror, err), 120))
        end
    end

    # slices: each row is a geometric 2:1 pair, and every child trace point,
    # after the move, lies on the parent's side.
    try
        ingeo = count(i -> haskey(geo, rkey(i)), 1:nrow)
        on = 0
        for i = 1:nrow
            mv = rmove(i)
            for k = 1:ngl
                ip = sl(rc(i), rlfc(i), k)
                s, d = along(rp(i), rlfp(i), X(ip) + mv[1], Y(ip) + mv[2])
                on += Int(d <= tol && s >= -tol && s <= 1 + tol)
            end
        end
        line(ingeo == nrow && on == nrow * ngl, "slices",
             string(ingeo, " of ", nrow, " rows are a geometric 2:1 pair, ", on, " of ", nrow * ngl,
                    " child trace points lie on the parent's side"))
    catch err
        stopped("slices", err)
    end

    # facet_table: the slice ids against the map from the model's facet number
    # (facets 1, 2, 3, 4 are slices 1, 2, 4, 3; the child's facet is the
    # opposite one), and the glue's two lists of trace points against the slices.
    try
        if length(mesh.non_conforming_facets) != nrow
            line(false, "facet_table", string(length(mesh.non_conforming_facets), " glue entries for ", nrow, " rows"))
        else
            pmap = (1, 2, 4, 3)
            cmap = (2, 1, 3, 4)
            good = 0
            traces = 0
            perfacet = zeros(Int, 4)
            for i = 1:nrow
                pf = Int(mesh.non_conforming_facets[i][3])
                if 1 <= pf <= 4
                    perfacet[pf] += 1
                    good += Int(rlfp(i) == pmap[pf] && rlfc(i) == cmap[pf])
                end
                tc = all(k -> Int(mesh.IPc_list[k, i]) == sl(rc(i), rlfc(i), k), 1:ngl)
                tp = all(k -> Int(mesh.IPp_list[k, i]) == sl(rp(i), rlfp(i), k), 1:ngl)
                traces += Int(tc && tp)
            end
            line(good == nrow && traces == nrow, "facet_table",
                 string(good, " of ", nrow, " rows follow the map, rows on facets 1 to 4: ", join(perfacet, ", "),
                        ", ", traces, " of ", nrow, " rows equal their two glue traces"))
        end
    catch err
        stopped("facet_table", err)
    end

    # half: node k of the child's trace, after the move, sits at 0.5 + s_k/2
    # (half 1) or s_k/2 (half 2) along the parent's slice, s_k being the
    # parent's own node k.
    try
        good = 0
        for i = 1:nrow
            h = rh(i)
            (h == 1 || h == 2) || continue
            mv = rmove(i)
            ok = true
            for k = 1:ngl
                ipp = sl(rp(i), rlfp(i), k)
                sk, _ = along(rp(i), rlfp(i), X(ipp), Y(ipp))
                ipc = sl(rc(i), rlfc(i), k)
                s, _ = along(rp(i), rlfp(i), X(ipc) + mv[1], Y(ipc) + mv[2])
                ok = ok && abs(s - ((h == 1 ? 0.5 : 0.0) + sk / 2)) <= tol
            end
            good += Int(ok)
        end
        line(good == nrow, "half",
             string(good, " of ", nrow, " rows sit node for node on the half of the parent's trace their half names"))
    catch err
        stopped("half", err)
    end

    # normal: unit length, perpendicular to the child's slice, from the child's
    # centroid, after the move, toward the parent's.
    try
        good = 0
        for i = 1:nrow
            nx = Float64(mesh.dg_ncf_nx[i]); ny = Float64(mesh.dg_ncf_ny[i])
            ax, ay, bx, by = ends(rc(i), rlfc(i))
            L = hypot(bx - ax, by - ay)
            ccx, ccy = cent(rc(i)); pcx, pcy = cent(rp(i))
            mv = rmove(i)
            good += Int(abs(hypot(nx, ny) - 1) <= 1.0e-12 &&
                        abs(nx * (bx - ax) + ny * (by - ay)) <= 1.0e-12 * L &&
                        nx * (pcx - ccx - mv[1]) + ny * (pcy - ccy - mv[2]) > 0)
        end
        line(good == nrow, "normal",
             string(good, " of ", nrow, " normals are unit, perpendicular to the child's slice and point from child to parent"))
    catch err
        stopped("normal", err)
    end

    # jacobians: each stored value is half the length of its own side.
    try
        good = 0
        for i = 1:nrow
            Lc = side_len(rc(i), rlfc(i)); Lp = side_len(rp(i), rlfp(i))
            Jc = Float64(mesh.dg_ncf_Jfc[i]); Jp = Float64(mesh.dg_ncf_Jfp[i])
            good += Int(abs(Jc - Lc / 2) <= 1.0e-12 * Lc && abs(Jp - Lp / 2) <= 1.0e-12 * Lp)
        end
        line(good == nrow, "jacobians",
             string(good, " of ", nrow, " rows hold half the length of the child's side and half the length of the parent's"))
    catch err
        stopped("jacobians", err)
    end

    # side_lengths: the parent's side is twice as long as the child's. Inside
    # the domain the two sides share their end nodes. Across a periodic side
    # they are different nodes of the mesh file, so the two lengths agree only
    # as far as the file's coordinates do. The tolerance is the one
    # build_dg_faces_2D! uses to match the two sides of a face, 1e-8 of the
    # length. The largest relative difference is printed.
    try
        good = 0
        worst = 0.0
        over = 0
        for i = 1:nrow
            Lc = side_len(rc(i), rlfc(i)); Lp = side_len(rp(i), rlfp(i))
            m = abs(Lp - 2 * Lc) / Lp
            worst = max(worst, m)
            good += Int(m <= 1.0e-8)
            over += Int(m > 2.0e-12)
        end
        line(good == nrow, "side_lengths",
             string(good, " of ", nrow, " parent sides are twice the child's side to 1e-8, largest relative difference ",
                    worst, ", ", over, " rows above 2e-12"))
    catch err
        stopped("side_lengths", err)
    end

    r34_say("END  ", head)
    return nothing
end

# r33_probe.jl: checks of the DG mortar rows (mesh.dg_ncf_*, mesh.dg_ncfp_*)
# on a 2D DG mesh with 2:1 faces.
#
# A case file includes this file and calls r33_probe(mesh) from initialize,
# which receives the mesh after its last build. Each call prints:
#
#   R33CHK INFO      call <n> nelem <N> ...
#   R33CHK PASS|FAIL call <n> nelem <N> <check> | <reading>
#   R33CHK SKIP      call <n> nelem <N> <check> | no mortar rows to check
#
# The probe first finds every 2:1 pair of element sides from coordinates
# alone, then reads the rows against that. It changes nothing in the mesh.
# A 2:1 face across a periodic side is not found by coordinates, so the probe
# is for meshes whose 2:1 faces are all inside the domain.

const R33_CALLS = Ref(0)

r33_say(a...) = (println("R33CHK ", a...); flush(stdout))

function r33_probe(mesh)
    R33_CALLS[] += 1
    ngl  = Int(mesh.ngl)
    nel  = Int(mesh.nelem)
    n2   = ngl * ngl
    np   = Int(mesh.npoin)
    nrow = length(mesh.dg_ncf_c)
    npar = length(mesh.dg_ncfp_p)
    head = string("call ", R33_CALLS[], " nelem ", nel, " ")
    line(ok, name, reading) = r33_say(ok ? "PASS " : "FAIL ", head, name, " | ", reading)
    skip(name) = r33_say("SKIP ", head, name, " | no mortar rows to check")
    stopped(name, err) = line(false, name, string("the check stopped: ", first(sprint(showerror, err), 200)))

    r33_say("INFO ", head, "rows ", nrow, ", parent rows ", npar, ", points ", np,
            ", glue entries ", length(mesh.non_conforming_facets))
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

    # Every 2:1 pair of sides, from coordinates: the two ends of side (c, lc)
    # lie on side (p, lp), which is twice as long, and the two elements lie on
    # opposite sides of it.
    geo = Set{NTuple{4,Int}}()
    for p = 1:nel, lp = 1:4
        Lp = side_len(p, lp)
        ax, ay, bx, by = ends(p, lp)
        pcx, pcy = cent(p)
        sp = (pcx - ax) * (by - ay) - (pcy - ay) * (bx - ax)
        for c = 1:nel
            c == p && continue
            ccx, ccy = cent(c)
            sc = (ccx - ax) * (by - ay) - (ccy - ay) * (bx - ax)
            sp * sc < 0 || continue
            for lc = 1:4
                abs(side_len(c, lc) - Lp / 2) <= 1.0e-8 * Lp || continue
                x1, y1, x2, y2 = ends(c, lc)
                s1, d1 = along(p, lp, x1, y1)
                s2, d2 = along(p, lp, x2, y2)
                (d1 <= tol && d2 <= tol && min(s1, s2) >= -tol && max(s1, s2) <= 1 + tol) || continue
                push!(geo, (c, lc, p, lp))
            end
        end
    end
    geo_par = Set((g[3], g[4]) for g in geo)

    rc(i)   = Int(mesh.dg_ncf_c[i])
    rp(i)   = Int(mesh.dg_ncf_p[i])
    rlfc(i) = Int(mesh.dg_ncf_lfc[i])
    rlfp(i) = Int(mesh.dg_ncf_lfp[i])
    rh(i)   = Int(mesh.dg_ncf_half[i])

    # count: the rows against the geometric pairs, the parent rows against the
    # coarse sides, and each parent row's two child rows.
    try
        paired = 0
        used = zeros(Int, nrow)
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
        end
        once = count(==(1), used)
        ok = nrow == length(geo) && npar == length(geo_par) && paired == npar && once == nrow
        line(ok, "count",
             string(nrow, " rows for ", length(geo), " geometric 2:1 pairs, ", npar, " parent rows for ",
                    length(geo_par), " coarse sides, ", paired, " of ", npar,
                    " parent rows hold their own half 1 and half 2 rows, ", once, " of ", nrow,
                    " rows are in one parent row"))
    catch err
        stopped("count", err)
    end

    if nrow == 0
        for name in ("slices", "facet_table", "half", "normal", "jacobians")
            skip(name)
        end
        r33_say("END  ", head)
        return nothing
    end

    # One INFO line a row: what the row holds and the direction of the parent's
    # slice, from its first node to its last.
    for i = 1:nrow
        try
            ax, ay, bx, by = ends(rp(i), rlfp(i))
            L = hypot(bx - ax, by - ay)
            ccx, ccy = cent(rc(i)); pcx, pcy = cent(rp(i))
            pf = i <= length(mesh.non_conforming_facets) ? Int(mesh.non_conforming_facets[i][3]) : 0
            r33_say("INFO ", head, "row ", i, ": child ", rc(i), " at (", round(ccx, digits=4), ", ", round(ccy, digits=4),
                    ") slice ", rlfc(i), ", parent ", rp(i), " at (", round(pcx, digits=4), ", ", round(pcy, digits=4),
                    ") slice ", rlfp(i), " facet ", pf, ", half ", rh(i),
                    ", normal (", round(Float64(mesh.dg_ncf_nx[i]), digits=6), ", ", round(Float64(mesh.dg_ncf_ny[i]), digits=6),
                    "), parent slice runs (", round((bx - ax) / L, digits=6), ", ", round((by - ay) / L, digits=6), ")")
        catch err
            r33_say("INFO ", head, "row ", i, ": not printed: ", first(sprint(showerror, err), 120))
        end
    end

    # slices: each row is a geometric 2:1 pair, and every child trace point
    # lies on the parent's side.
    try
        ingeo = count(i -> (rc(i), rlfc(i), rp(i), rlfp(i)) in geo, 1:nrow)
        on = 0
        for i = 1:nrow, k = 1:ngl
            ip = sl(rc(i), rlfc(i), k)
            s, d = along(rp(i), rlfp(i), X(ip), Y(ip))
            on += d <= tol && s >= -tol && s <= 1 + tol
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
                    good += rlfp(i) == pmap[pf] && rlfc(i) == cmap[pf]
                end
                tc = all(k -> Int(mesh.IPc_list[k, i]) == sl(rc(i), rlfc(i), k), 1:ngl)
                tp = all(k -> Int(mesh.IPp_list[k, i]) == sl(rp(i), rlfp(i), k), 1:ngl)
                traces += tc && tp
            end
            line(good == nrow && traces == nrow, "facet_table",
                 string(good, " of ", nrow, " rows follow the map, rows on facets 1 to 4: ", join(perfacet, ", "),
                        ", ", traces, " of ", nrow, " rows equal their two glue traces"))
        end
    catch err
        stopped("facet_table", err)
    end

    # half: node k of the child's trace sits at 0.5 + s_k/2 (half 1) or s_k/2
    # (half 2) along the parent's slice, s_k being the parent's own node k.
    try
        good = 0
        for i = 1:nrow
            h = rh(i)
            (h == 1 || h == 2) || continue
            ok = true
            for k = 1:ngl
                ipp = sl(rp(i), rlfp(i), k)
                sk, _ = along(rp(i), rlfp(i), X(ipp), Y(ipp))
                ipc = sl(rc(i), rlfc(i), k)
                s, _ = along(rp(i), rlfp(i), X(ipc), Y(ipc))
                ok &= abs(s - ((h == 1 ? 0.5 : 0.0) + sk / 2)) <= tol
            end
            good += ok
        end
        line(good == nrow, "half",
             string(good, " of ", nrow, " rows sit node for node on the half of the parent's trace their half names"))
    catch err
        stopped("half", err)
    end

    # normal: unit length, perpendicular to the child's slice, from the child's
    # centroid toward the parent's.
    try
        good = 0
        for i = 1:nrow
            nx = Float64(mesh.dg_ncf_nx[i]); ny = Float64(mesh.dg_ncf_ny[i])
            ax, ay, bx, by = ends(rc(i), rlfc(i))
            L = hypot(bx - ax, by - ay)
            ccx, ccy = cent(rc(i)); pcx, pcy = cent(rp(i))
            good += abs(hypot(nx, ny) - 1) <= 1.0e-12 &&
                    abs(nx * (bx - ax) + ny * (by - ay)) <= 1.0e-12 * L &&
                    nx * (pcx - ccx) + ny * (pcy - ccy) > 0
        end
        line(good == nrow, "normal",
             string(good, " of ", nrow, " normals are unit, perpendicular to the child's slice and point from child to parent"))
    catch err
        stopped("normal", err)
    end

    # jacobians: half the length of each side, and the parent's is twice the child's.
    try
        good = 0
        for i = 1:nrow
            Lc = side_len(rc(i), rlfc(i)); Lp = side_len(rp(i), rlfp(i))
            Jc = Float64(mesh.dg_ncf_Jfc[i]); Jp = Float64(mesh.dg_ncf_Jfp[i])
            good += abs(Jc - Lc / 2) <= 1.0e-12 * Lc && abs(Jp - Lp / 2) <= 1.0e-12 * Lp &&
                    abs(Jp - 2 * Jc) <= 1.0e-12 * Lp
        end
        line(good == nrow, "jacobians",
             string(good, " of ", nrow, " rows hold the two half side lengths, with Jfp = 2 Jfc"))
    catch err
        stopped("jacobians", err)
    end

    r33_say("END  ", head)
    return nothing
end


# Appended by the R3.7 scratch-case block. The case's own initialize is renamed
# r37_case_initialize above and its in-solve flag hook r37_banked_adapt_flags!.
# The methods below take their places. initialize keeps the mesh it was given,
# so that the flag hook can find element centroids, and the flag hook picks its
# flags by the environment variable R37_MODE:
#
#   banked  the case's own flags, from the solution (the default)
#   quiet   no flag on any element, at every adapt
#   cycle   the first adapt refines the level-0 element that spans
#           -2.5 < x < 0 and 10 < y < 15, the second adapt coarsens its four
#           children, and every later adapt flags nothing
#
# Each call prints one line: R37HOOK call <k> mode <m> nelem <N> refine <r> coarsen <c>.

R37_CALLS = 0
R37_MESH = nothing

function initialize(SD::NSD_2D, PT, mesh::St_mesh, inputs, OUTPUT_DIR::String, TFloat)
    global R37_MESH = mesh
    return r37_case_initialize(SD, PT, mesh, inputs, OUTPUT_DIR, TFloat)
end

function user_get_adapt_flags!(adapt_flags, inputs, old_ad_lvl, q, qe,
                               Tabs, qn, qc, qi, qr,
                               qs, qg, Pr, Ps, Pg,
                               S_micro, qsatt,
                               connijk, nelem, ngl,
                               coords,
                               max_level)
    global R37_CALLS += 1
    k = R37_CALLS
    mode = get(ENV, "R37_MODE", "banked")
    if mode == "banked"
        r37_banked_adapt_flags!(adapt_flags, inputs, old_ad_lvl, q, qe,
                                Tabs, qn, qc, qi, qr,
                                qs, qg, Pr, Ps, Pg,
                                S_micro, qsatt,
                                connijk, nelem, ngl,
                                coords,
                                max_level)
    elseif mode == "quiet"
        for iel = 1:nelem
            adapt_flags[iel] = nothing_flag
        end
    elseif mode == "cycle"
        mesh = R37_MESH
        (mesh !== nothing && mesh.nelem == nelem) ||
            error("R37 hook: the mesh kept by initialize does not have the $nelem elements the hook was called with")
        for iel = 1:nelem
            cx = 0.0
            cy = 0.0
            for (i, j) in ((1, 1), (ngl, 1), (1, ngl), (ngl, ngl))
                ip  = connijk[iel, i, j]
                cx += mesh.x[ip] / 4
                cy += mesh.y[ip] / 4
            end
            inbox = -2.5 < cx < 0.0 && 10.0 < cy < 15.0
            if k == 1 && inbox && old_ad_lvl[iel] < max_level
                adapt_flags[iel] = refine_flag
            elseif k == 2 && inbox && old_ad_lvl[iel] > 0
                adapt_flags[iel] = coarsen_flag
            else
                adapt_flags[iel] = nothing_flag
            end
        end
    else
        error("R37 hook: R37_MODE is \"$mode\", expected banked, quiet or cycle")
    end
    nr = count(==(refine_flag), view(adapt_flags, 1:nelem))
    nc = count(==(coarsen_flag), view(adapt_flags, 1:nelem))
    println("R37HOOK call $k mode $mode nelem $nelem refine $nr coarsen $nc")
end

# r32_probe.jl: checks of mesh.poin_in_bdy_edge on a 2D DG mesh.
#
# A case file includes this file and calls r32_probe(mesh) from initialize,
# which receives the mesh after it is built. Each call prints one line per
# check:
#
#   R32CHK PASS|FAIL call <n> nelem <N> <check> | <reading>
#   R32CHK INFO      call <n> nelem <N> ...
#
# The checks read the table only. They change nothing in the mesh.

const R32_CALLS = Ref(0)

r32_say(a...) = (println("R32CHK ", a...); flush(stdout))

function r32_probe(mesh)
    R32_CALLS[] += 1
    ngl  = Int(mesh.ngl)
    nel  = Int(mesh.nelem)
    n2   = ngl * ngl
    np   = Int(mesh.npoin)
    tab  = mesh.poin_in_bdy_edge
    nb   = size(tab, 1)
    head = string("call ", R32_CALLS[], " nelem ", nel, " ")
    tags = [t === nothing ? "" : String(t) for t in mesh.bdy_edge_type]
    line(ok, name, reading) = r32_say(ok ? "PASS " : "FAIL ", head, name, " | ", reading)

    r32_say("INFO ", head, "rows ", nb, ", points ", np, ", tags ", join(sort(unique(tags)), ","))
    if np != nel * n2
        line(false, "dg_numbering", string(np, " points on ", nel, " elements: the mesh is not numbered for DG"))
        return nothing
    end

    # The four slices of element e, in the order build_dg_faces_2D! uses.
    slice(e, lf) = lf == 1 ? [Int(mesh.connijk[e, 1,   k]) for k = 1:ngl] :
                   lf == 2 ? [Int(mesh.connijk[e, ngl, k]) for k = 1:ngl] :
                   lf == 3 ? [Int(mesh.connijk[e, k,   1]) for k = 1:ngl] :
                             [Int(mesh.connijk[e, k, ngl]) for k = 1:ngl]
    # Under DG, point ip belongs to element (ip - 1) ÷ ngl^2 + 1.
    owner(ip) = 1 <= ip <= np ? (ip - 1) ÷ n2 + 1 : 0

    # Membership: every id of a row is an id of the row's own element.
    foreign = 0
    rows_foreign = 0
    for b = 1:nb
        e = Int(mesh.bdy_edge_in_elem[b])
        f = count(k -> owner(Int(tab[b, k])) != e, 1:ngl)
        foreign += f
        rows_foreign += f > 0
    end
    line(foreign == 0, "membership",
         string(foreign, " of ", nb * ngl, " ids foreign, ", rows_foreign, " of ", nb, " rows hold a foreign id"))

    # Slice: the row equals one slice of its element, forward or reversed.
    lf_of = zeros(Int, nb)
    nrev = 0
    for b = 1:nb
        e = Int(mesh.bdy_edge_in_elem[b])
        row = [Int(tab[b, k]) for k = 1:ngl]
        for lf = 1:4
            s = slice(e, lf)
            if row == s
                lf_of[b] = lf
            elseif row == reverse(s)
                lf_of[b] = lf
                nrev += 1
            end
        end
    end
    nslice = count(!=(0), lf_of)
    line(nslice == nb, "slice",
         string(nslice, " of ", nb, " rows equal a slice of their element, ", nrev, " of them reversed"))

    # On the boundary: every point of a row lies on a side of the bounding box.
    x0, x1 = extrema(@view mesh.coords[1, 1:np])
    y0, y1 = extrema(@view mesh.coords[2, 1:np])
    tol = 1.0e-8 * max(x1 - x0, y1 - y0)
    off = 0
    for b = 1:nb, k = 1:ngl
        ip = Int(tab[b, k])
        if !(1 <= ip <= np)
            off += 1
            continue
        end
        x = mesh.coords[1, ip]
        y = mesh.coords[2, ip]
        d = min(abs(x - x0), abs(x - x1), abs(y - y0), abs(y - y1))
        off += d > tol
    end
    line(off == 0, "on_boundary", string(off, " of ", nb * ngl, " points off the boundary"))

    # Order: a row starts at the edge's first vertex and ends at its second.
    # Row b is the b-th tagged edge. The vertex id of a corner point comes from
    # cell_node_ids through the corner slots the DG node builder uses.
    try
        edges = findall(t -> t !== nothing, mesh.edge_type)
        if length(edges) != nb
            line(false, "order", string(length(edges), " tagged edges for ", nb, " rows: no map from rows to edges"))
        else
            function vertex_of(e, ip)
                loc = ip - (e - 1) * n2
                j = (loc - 1) ÷ ngl + 1
                i = loc - (j - 1) * ngl
                nid = mesh.cell_node_ids[e]
                (i, j) == (1, 1)     && return Int(nid[2])
                (i, j) == (1, ngl)   && return Int(nid[1])
                (i, j) == (ngl, ngl) && return Int(nid[3])
                (i, j) == (ngl, 1)   && return Int(nid[4])
                return 0
            end
            good = 0
            for b = 1:nb
                e  = Int(mesh.bdy_edge_in_elem[b])
                ia = Int(tab[b, 1])
                ib = Int(tab[b, ngl])
                (owner(ia) == e && owner(ib) == e) || continue
                v1 = Int(mesh.conn_unique_edges[edges[b]][1])
                v2 = Int(mesh.conn_unique_edges[edges[b]][2])
                good += vertex_of(e, ia) == v1 && vertex_of(e, ib) == v2
            end
            line(good == nb, "order", string(good, " of ", nb, " rows run from the edge's first vertex to its second"))
        end
    catch err
        line(false, "order", string("the check stopped: ", first(sprint(showerror, err), 200)))
    end

    # Agreement with the face builder: the wall rows and the boundary-flux rows
    # name the same sides. The builder places its rows from cell_face_ids.
    walls = [b for b = 1:nb if !startswith(tags[b], "periodic")]
    mine  = Set((Int(mesh.bdy_edge_in_elem[b]), lf_of[b]) for b in walls)
    bfac  = Set((Int(mesh.dg_bfac_e[f]), Int(mesh.dg_bfac_lf[f])) for f = 1:length(mesh.dg_bfac_e))
    agree = length(intersect(mine, bfac))
    line(agree == length(walls) && agree == length(bfac), "builder_agreement",
         string(length(walls), " wall rows, ", length(bfac), " boundary-flux rows, ", agree, " sides in both"))

    r32_say("END  ", head)
    return nothing
end

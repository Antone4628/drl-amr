# Probes for the flat-bottom SWE case and its DG sibling (lane L1, rung 1).
# Every probe reads the state vector: h is its first npoin entries.
# Single process only.

# Mass: sum over elements and nodes of w_i w_j Je[e,i,j] h[connijk[e,i,j]].
# Under DiscGal connijk gives each element its own nodes, so every degree of
# freedom is weighted once, by its own element (the DG mass matrix diagonal).
# Under ContGal it is the quadrature of h over the mesh, as in the reference test.
function probe_mass(h, params)
    ngl = params.mesh.ngl
    m = 0.0
    for e in 1:params.mesh.nelem, j in 1:ngl, i in 1:ngl
        ip = params.mesh.connijk[e, i, j]
        m += params.ω[i] * params.ω[j] * params.metrics.Je[e, i, j] * h[ip]
    end
    return m
end

# Oracle for the initial mass, built from the case's constants only:
# h0 L^2 + A (int_0^L exp(-(x - L/2)^2 / (2 sigma^2)) dx)^2, the 1D integral by
# composite Simpson on n intervals.
function oracle_mass(h0, A, sigma, L; n = 400_000)
    x0 = 0.5 * L
    dx = L / n
    f(x) = exp(-(x - x0)^2 / (2 * sigma^2))
    s = f(0.0) + f(L)
    for k in 1:n-1
        s += (isodd(k) ? 4.0 : 2.0) * f(k * dx)
    end
    I1 = s * dx / 3
    return h0 * L^2 + A * I1^2, A * I1^2
end

function element_centroids(mesh)
    ngl = mesh.ngl
    c = zeros(2, mesh.nelem)
    for e in 1:mesh.nelem
        sx = 0.0; sy = 0.0
        for j in 1:ngl, i in 1:ngl
            ip = mesh.connijk[e, i, j]
            sx += mesh.coords[1, ip]
            sy += mesh.coords[2, ip]
        end
        c[1, e] = sx / ngl^2
        c[2, e] = sy / ngl^2
    end
    return c
end

# Pairs every node with its mirror image under `mapxy`, element by element:
# the mirror element is the one whose centroid is the image of this element's
# centroid (keyed to the nearest metre), and inside it the node whose
# coordinates are the image within `tol`. Returns the pairs and the count of
# nodes left without a partner.
function mirror_pairs(mesh, mapxy; tol = 1e-6)
    ngl = mesh.ngl
    cen = element_centroids(mesh)
    key(x, y) = (round(Int, x), round(Int, y))
    byc = Dict{Tuple{Int,Int},Int}()
    for e in 1:mesh.nelem
        byc[key(cen[1, e], cen[2, e])] = e
    end
    pairs = Tuple{Int,Int}[]
    unpaired = 0
    for e in 1:mesh.nelem
        mx, my = mapxy(cen[1, e], cen[2, e])
        e2 = get(byc, key(mx, my), 0)
        if e2 == 0
            unpaired += ngl^2
            continue
        end
        for j in 1:ngl, i in 1:ngl
            ip = mesh.connijk[e, i, j]
            tx, ty = mapxy(mesh.coords[1, ip], mesh.coords[2, ip])
            found = 0
            for j2 in 1:ngl, i2 in 1:ngl
                ip2 = mesh.connijk[e2, i2, j2]
                if abs(mesh.coords[1, ip2] - tx) <= tol && abs(mesh.coords[2, ip2] - ty) <= tol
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

function mirror_maps(L)
    return (("x", (x, y) -> (L - x, y)),
            ("y", (x, y) -> (x, L - y)),
            ("diag", (x, y) -> (y, x)))
end

# Largest |h(node) - h(mirror)| over all pairs, for each of the three maps.
function probe_symmetry(h, mesh, L)
    out = Tuple{String,Float64,Int,Int}[]
    for (name, f) in mirror_maps(L)
        pairs, unpaired = mirror_pairs(mesh, f)
        d = 0.0
        for (a, b) in pairs
            d = max(d, abs(h[a] - h[b]))
        end
        push!(out, (name, d, length(pairs), unpaired))
    end
    return out
end

# Bridge B2.1, controls: what the mesh of a running case holds, read before any
# state code is written.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path. The
# process runs in a directory of its own, outside the clone, with `meshes`
# linked in, with INSOLVE_TEND=2.0 and OPENBLAS_NUM_THREADS=1.
#
# It uses the glue as B1.4 left it and no state code: it loads the case in
# B21_CASE_DIR, builds its mesh, starts a run and takes it to the deck's end
# time, and at the start and after every adapt it reads the fields of the
# mesh the run is on (`run.prob.p.mesh`, never the built case's) and prints
# what it finds. Every line is a `record`: a control observes and declares
# nothing. The fields are read here directly because this is a probe; in the
# glue every such read will be a function of `internals.jl`.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B21_G = JexpressoGlue
const B21_TREE = "4d878ee8d4880433418f6ca7766aec9f7b77d04a"
const B21_BLOB = "79072abf9e7a58d37833bc038737ba9ddb9bf53e"
const B21_DIR = get(ENV, "B21_CASE_DIR", "")

b21_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b21_record(label, key, values...) = b21_line("record", label, key, values...)

"The fields of the mesh the run is on, as `record` lines under `label`."
function b21_mesh(label, run)
    mesh = B21_G.run_mesh(run)
    inputs = B21_G.run_inputs(run)
    params = run.prob.p
    nelem = Int(mesh.nelem)
    npoin = Int(mesh.npoin)
    ngl = Int(mesh.ngl)
    coords = mesh.coords
    conn = mesh.connijk
    levels = mesh.ad_lvl

    # Types and shapes.
    b21_record(label, "nelem", nelem, typeof(mesh.nelem))
    b21_record(label, "npoin", npoin, typeof(mesh.npoin))
    b21_record(label, "ngl", ngl, typeof(mesh.ngl))
    b21_record(label, "nsd", mesh.nsd, typeof(mesh.nsd))
    b21_record(label, "neqs", params.neqs, typeof(params.neqs))
    b21_record(label, "ad_lvl", typeof(levels), length(levels))
    b21_record(label, "coords", typeof(coords), join(size(coords), "x"))
    b21_record(label, "connijk", typeof(conn), join(size(conn), "x"))
    b21_record(label, "x_y_lengths", length(mesh.x), length(mesh.y))

    # coords against x and y.
    b21_record(label, "coords_row1_equals_x", coords[1, 1:npoin] == mesh.x[1:npoin])
    b21_record(label, "coords_row2_equals_y", coords[2, 1:npoin] == mesh.y[1:npoin])
    b21_record(label, "coords_row3_all_zero", size(coords, 1) >= 3 && all(iszero, view(coords, 3, 1:npoin)))

    # The domain: the extrema of the coordinates, beside the mesh's own fields.
    lo = (minimum(view(coords, 1, 1:npoin)), minimum(view(coords, 2, 1:npoin)))
    hi = (maximum(view(coords, 1, 1:npoin)), maximum(view(coords, 2, 1:npoin)))
    extent = (hi[1] - lo[1], hi[2] - lo[2])
    b21_record(label, "domain_lo", repr(lo[1]), repr(lo[2]))
    b21_record(label, "domain_hi", repr(hi[1]), repr(hi[2]))
    b21_record(label, "mesh_min_fields", repr(mesh.xmin), repr(mesh.ymin), mesh.xmin == lo[1], mesh.ymin == lo[2])
    b21_record(label, "mesh_max_fields", repr(mesh.xmax), repr(mesh.ymax), mesh.xmax == hi[1], mesh.ymax == hi[2])

    # The boundary-edge list.
    tags = mesh.bdy_edge_type
    b21_record(label, "nedges_bdy", mesh.nedges_bdy)
    b21_record(label, "bdy_edge_type", typeof(tags), length(tags))
    b21_record(label, "bdy_edge_periodic_tags", count(t -> t !== nothing && startswith(String(t), "periodic"), tags))
    b21_record(label, "poin_in_bdy_edge", join(size(mesh.poin_in_bdy_edge), "x"))
    b21_record(label, "bdy_edge_in_elem", length(mesh.bdy_edge_in_elem))
    b21_record(label, "dg_bfac_rows", length(mesh.dg_bfac_e))
    b21_record(label, "dg_faces", length(mesh.dg_face_eL), "ncf", length(mesh.dg_ncf_c), "ncfp", length(mesh.dg_ncfp_p))

    # Each element from its four corner nodes.
    hx = zeros(nelem); hy = zeros(nelem); cx = zeros(nelem); cy = zeros(nelem)
    skew = 0.0
    oriented = true
    mean_against_mid = 0.0
    for e in 1:nelem
        p11 = conn[e, 1, 1]; pn1 = conn[e, ngl, 1]; p1n = conn[e, 1, ngl]; pnn = conn[e, ngl, ngl]
        xs = (coords[1, p11], coords[1, pn1], coords[1, p1n], coords[1, pnn])
        ys = (coords[2, p11], coords[2, pn1], coords[2, p1n], coords[2, pnn])
        # Axis-aligned: i runs along x and j along y, so the two corners on a
        # side of constant i share an x and those of constant j share a y.
        skew = max(skew, abs(xs[3] - xs[1]) / extent[1], abs(xs[4] - xs[2]) / extent[1],
                   abs(ys[2] - ys[1]) / extent[2], abs(ys[4] - ys[3]) / extent[2])
        oriented &= xs[2] > xs[1] && ys[3] > ys[1]
        hx[e] = maximum(xs) - minimum(xs); hy[e] = maximum(ys) - minimum(ys)
        cx[e] = (maximum(xs) + minimum(xs)) / 2; cy[e] = (maximum(ys) + minimum(ys)) / 2
        mean_against_mid = max(mean_against_mid, abs(sum(xs) / 4 - cx[e]) / extent[1], abs(sum(ys) / 4 - cy[e]) / extent[2])
    end
    b21_record(label, "worst_corner_skew_over_extent", skew)
    b21_record(label, "i_ascends_in_x_and_j_in_y", oriented)
    b21_record(label, "worst_corner_mean_against_midpoint_over_extent", mean_against_mid)
    b21_record(label, "hx_extrema", repr(minimum(hx)), repr(maximum(hx)))
    b21_record(label, "hy_extrema", repr(minimum(hy)), repr(maximum(hy)))

    # Against a uniform base grid, as contract/checks.py asks it
    # (uniform_base_violations), every deviation as a fraction of the extent.
    bx = hx .* 2.0 .^ levels; by = hy .* 2.0 .^ levels
    b21_record(label, "base_cell", repr(bx[1]), repr(by[1]))
    b21_record(label, "worst_base_size_deviation_over_extent",
               max(maximum(abs.(bx .- bx[1])) / extent[1], maximum(abs.(by .- by[1])) / extent[2]))
    b21_record(label, "whole_cells_deviation_over_extent",
               max(abs(round(extent[1] / bx[1]) * bx[1] - extent[1]) / extent[1],
                   abs(round(extent[2] / by[1]) * by[1] - extent[2]) / extent[2]))
    cellx = round.((cx .- lo[1]) ./ hx .- 0.5); celly = round.((cy .- lo[2]) ./ hy .- 0.5)
    b21_record(label, "worst_centroid_deviation_over_extent",
               max(maximum(abs.(lo[1] .+ (cellx .+ 0.5) .* hx .- cx)) / extent[1],
                   maximum(abs.(lo[2] .+ (celly .+ 0.5) .* hy .- cy)) / extent[2]))
    area = sum(hx .* hy)
    b21_record(label, "area_relative_deviation", abs(area - extent[1] * extent[2]) / (extent[1] * extent[2]))

    # Levels, and the elements that are all four children of one parent cell.
    for level in sort!(unique(levels))
        b21_record(label, "elements_at_level", level, count(==(level), levels))
    end
    groups = Dict{Tuple{Int,Int,Int},Int}()
    for e in 1:nelem
        levels[e] >= 1 || continue
        key = (Int(levels[e]), div(Int(cellx[e]), 2), div(Int(celly[e]), 2))
        groups[key] = get(groups, key, 0) + 1
    end
    b21_record(label, "elements_in_complete_families", 4 * count(==(4), values(groups)))
    b21_record(label, "parent_cells_with_fewer_than_four", count(<(4), values(groups)))
    b21_record(label, "levels_match_sizes", B21_G.levels_from_size(mesh) == levels .- minimum(levels))

    # The globals' sources.
    for key in (:tinit, :tend, :Δt, :amr_freq, :amr_max_level, :amr_start_time)
        b21_record(label, "input", repr(key), typeof(inputs[key]), repr(inputs[key]))
    end
    step = B21_G.solver_step(inputs, mesh)
    b21_record(label, "solver_step", typeof(step), repr(step), repr(Float64(step)))
    b21_record(label, "interval", repr(inputs[:amr_freq] * inputs[:Δt]))
    b21_record(label, "run_time", repr(run.time), "segments", run.segments, "adapts", run.adapts)
    return nothing
end

function b21_main()
    case = B21_G.load_case(B21_DIR; equations="AdvDiff", expected_tree=B21_TREE, expected_mesh_blob=B21_BLOB)
    built = B21_G.build_mesh(case)
    run = B21_G.start_run(built)
    b21_mesh("start", run)
    while true
        B21_G.advance!(run)
        B21_G.finished(run) && break
        B21_G.adapt!(run, B21_G.case_flags(run))
        b21_mesh("adapt $(run.adapts)", run)
    end
    b21_record("end", "run_time", repr(run.time), "segments", run.segments, "adapts", run.adapts)
    return nothing
end

b21_record("process", "julia", VERSION)
b21_record("process", "cwd", pwd())
b21_record("process", "active_project", Base.active_project())
b21_record("process", "case_dir", B21_DIR)
b21_record("process", "INSOLVE_TEND", get(ENV, "INSOLVE_TEND", "(unset)"))
b21_record("process", "openblas_env", get(ENV, "OPENBLAS_NUM_THREADS", "unset"))
isdir(B21_DIR) || error("B21_CASE_DIR is not a directory: \"$B21_DIR\"")
b21_main()
b21_line("sequence_done")

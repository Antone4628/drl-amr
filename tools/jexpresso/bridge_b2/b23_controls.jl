# Bridge B2.3, controls: what the forest of a running case holds, read before
# any family code is written.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path. The
# process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# It uses the glue as B2.2 left it and no family code. B23_MESH names one of
# four meshes, B23_CASES is the bank's `cases` directory, and the case's own
# selectors (INSOLVE_TEND, INSOLVE_SCRIPT, WALL_MESH, WALL_PREADAPT) are the
# caller's:
#
#   replay    advection2d_dg_insolve_native, periodic on both axes
#   walled    advection2d_dg_insolve_walled on its default mesh, walls on both
#   channel   the same case with WALL_MESH set to the natively periodic channel
#   l2        advection2d_dg_insolve_l2_native, level 2, with INSOLVE_SCRIPT=1
#
# It loads the case, builds its mesh, starts a run and takes it to the deck's
# end time. At the start and after every adapt it walks the p4est forest of
# the model the run holds, tree by tree and leaf by leaf, and says:
#
#   - whether leaf k of the walk is element k of the solver's mesh: the
#     quadrant's level against `ad_lvl`, and the quadrant's integer position
#     in its tree against the element's centroid in one base cell, under one
#     of the eight orientations a tree's frame can have against x and y;
#   - which leaves are sibling families, three ways: by p4est's own
#     `p4est_quadrant_is_family` on four consecutive leaves of a tree, by
#     integer arithmetic on the quadrants, and by grouping the elements'
#     centroids by parent cell on the uniform base;
#   - how p4est's child id of a family's members compares with the contract's
#     child order, c = ix + 2 iy, worked out from centroids.
#
# Every line is a `record`: a control observes and declares nothing. The
# forest is reached here directly because this is a probe; in the glue every
# such reach will be a function of `internals.jl`.
#
# A bad pointer ends the process with no message, so the last `record` line
# before the end of the file says how far a walk got.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B23_G = JexpressoGlue
# The two packages by the path the glue will use: Jexpresso loads both by
# `using` (src/Jexpresso.jl lines 119 and 120).
const B23_P4 = Jexpresso.P4est_wrapper
const B23_GP = Jexpresso.GridapP4est
# Git's tree hash of each case directory in drl-amr and git's blob hash of its
# mesh file, written here and not read from the glue.
const B23_MESHES = Dict(
    "replay" => (case="advection2d_dg_insolve_native",
                 tree="4d878ee8d4880433418f6ca7766aec9f7b77d04a", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (case="advection2d_dg_insolve_walled",
                 tree="79d9f1ce792e1e7ef7110547f06173be278ec85e", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
    "channel" => (case="advection2d_dg_insolve_walled",
                  tree="79d9f1ce792e1e7ef7110547f06173be278ec85e", blob="dc462d1d17d2d52794c500a407bdec8823d45c0f"),
    "l2" => (case="advection2d_dg_insolve_l2_native",
             tree="55cb71e9f55149a38787040b4b10cf0277f7a1b7", blob="e1bdda5ee95f839b972b6fce3cadaa5732112149"),
)
const B23_MESH = get(ENV, "B23_MESH", "")
const B23_CASES = get(ENV, "B23_CASES", "")
# p4est's finest level: a tree's side is 2^30 integer units.
const B23_MAXLEVEL = 30
const B23_ROOT = 1 << B23_MAXLEVEL

b23_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b23_record(label, key, values...) = b23_line("record", label, key, values...)
b23_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")

"What `f` threw, as text, or the empty string if it returned."
function b23_thrown(f)
    try
        f()
        return ""
    catch err
        return sprint(showerror, err)
    end
end

"A quadrant's side in integer units."
b23_len(level) = 1 << (B23_MAXLEVEL - level)

"A quadrant's child id from its integer position: 0 at level 0."
function b23_child(level, x, y)
    level == 0 && return 0
    shift = B23_MAXLEVEL - level
    return ((x >> shift) & 1) + 2 * ((y >> shift) & 1)
end

"""
The leaves of the model's forest in the order of the walk: for each its tree
(0-based), level, integer position and p4est's child id, and `families`, the
1-based index of the first leaf of every four consecutive leaves of one tree
that `p4est_quadrant_is_family` accepts. `offsets` says every tree's
`quadrants_offset` is the number of leaves walked before it.
"""
function b23_forest(model)
    ptr = model.ptr_pXest
    trees = Int[]
    levels = Int[]
    xs = Int[]
    ys = Int[]
    child = Int[]
    families = Int[]
    offsets = true
    header = nothing
    GC.@preserve model begin
        forest = unsafe_load(ptr)
        conn = unsafe_load(forest.connectivity)
        header = (mpisize=Int(forest.mpisize), first=Int(forest.first_local_tree), last=Int(forest.last_local_tree),
                  conn_trees=Int(conn.num_trees), local_quadrants=Int(forest.local_num_quadrants),
                  global_quadrants=Int(forest.global_num_quadrants))
        for t in header.first:header.last
            tree = unsafe_load(B23_P4.p4est_tree_array_index(forest.trees, t))
            nq = Int(tree.quadrants.elem_count)
            base = length(levels)
            Int(tree.quadrants_offset) == base || (offsets = false)
            for i in 0:nq-1
                q = B23_P4.p4est_quadrant_array_index(tree.quadrants, i)
                quad = unsafe_load(q)
                push!(trees, t)
                push!(levels, Int(quad.level))
                push!(xs, Int(quad.x))
                push!(ys, Int(quad.y))
                push!(child, Int(B23_P4.p4est_quadrant_child_id(q)))
            end
            j = 0
            while j + 3 < nq
                q0 = B23_P4.p4est_quadrant_array_index(tree.quadrants, j)
                q1 = B23_P4.p4est_quadrant_array_index(tree.quadrants, j + 1)
                q2 = B23_P4.p4est_quadrant_array_index(tree.quadrants, j + 2)
                q3 = B23_P4.p4est_quadrant_array_index(tree.quadrants, j + 3)
                if B23_P4.p4est_quadrant_is_family(q0, q1, q2, q3) != 0
                    push!(families, base + j + 1)
                    j += 4
                else
                    j += 1
                end
            end
        end
    end
    return (header=header, trees=trees, levels=levels, xs=xs, ys=ys, child=child, families=families, offsets=offsets)
end

"The name of one of the eight orientations: which axis the tree's first axis lies along, and the two signs."
b23_orientation(code) = string((code & 4) != 0 ? "yx" : "xy", (code & 1) != 0 ? "-" : "+", (code & 2) != 0 ? "-" : "+")

"The forest of the model the run holds against the mesh the run is on, as `record` lines under `label`."
function b23_reading(label, run)
    mesh = B23_G.run_mesh(run)
    model = run.partitioned_model
    n = Int(mesh.nelem)
    ad = mesh.ad_lvl
    lo, hi = B23_G.mesh_extrema(mesh)
    cx, cy = B23_G.mesh_corners(mesh)
    c, h = B23_G.element_geometry(cx, cy)

    b23_record(label, "nelem", n)
    for level in sort!(unique(ad))
        b23_record(label, "elements_at_level", level, count(==(level), ad))
    end
    b23_record(label, "run_time", repr(run.time), "segments", run.segments, "adapts", run.adapts)
    b23_record(label, "model", nameof(typeof(model)), "pXest_type", typeof(model.pXest_type),
               "ptr_type", typeof(model.ptr_pXest), "ptr", string(model.ptr_pXest),
               "is_p4est", model.pXest_type isa B23_GP.P4estType)
    b23_record(label, "walk", "begins")
    started = time()
    forest = b23_forest(model)
    seconds = time() - started
    b23_record(label, "walk", "ended", "seconds", repr(seconds))
    hd = forest.header
    leaves = length(forest.levels)
    b23_record(label, "forest", "mpisize", hd.mpisize, "first_tree", hd.first, "last_tree", hd.last,
               "connectivity_trees", hd.conn_trees, "local_quadrants", hd.local_quadrants,
               "global_quadrants", hd.global_quadrants, "leaves_walked", leaves, "offsets_agree", forest.offsets)
    if leaves != n
        b23_record(label, "stopped", "the walk found $leaves leaves and the mesh has $n elements")
        return nothing
    end

    # --- Leaf k against element k: the level ---
    b23_record(label, "levels", "leaf_level_equals_ad_lvl", count(k -> forest.levels[k] == ad[k], 1:n), "of", n,
               "finest_leaf_level", maximum(forest.levels))

    # --- Leaf k against element k: the position ---
    # The element's base cell, from its centroid and its size times 2^level, and
    # where its centroid sits inside that cell as fractions; the quadrant's
    # center inside its tree as fractions. A tree is one base cell, turned one
    # of eight ways.
    basecell = Vector{Tuple{Int,Int}}(undef, n)
    fit = Dict{Int,Int}()
    cells_of_tree = Dict{Int,Set{Tuple{Int,Int}}}()
    for k in 1:n
        scale = 2.0^ad[k]
        bx = floor(Int, (c[k, 1] - lo[1]) / (h[k, 1] * scale))
        by = floor(Int, (c[k, 2] - lo[2]) / (h[k, 2] * scale))
        basecell[k] = (bx, by)
        fx = (c[k, 1] - lo[1]) / (h[k, 1] * scale) - bx
        fy = (c[k, 2] - lo[2]) / (h[k, 2] * scale) - by
        half = b23_len(forest.levels[k]) / 2
        u = (forest.xs[k] + half) / B23_ROOT
        v = (forest.ys[k] + half) / B23_ROOT
        mask = 0
        for code in 0:7
            a, b = (code & 4) != 0 ? (v, u) : (u, v)
            (code & 1) != 0 && (a = 1 - a)
            (code & 2) != 0 && (b = 1 - b)
            (abs(a - fx) <= 1.0e-6 && abs(b - fy) <= 1.0e-6) && (mask |= 1 << code)
        end
        t = forest.trees[k]
        fit[t] = get(fit, t, 255) & mask
        push!(get!(cells_of_tree, t, Set{Tuple{Int,Int}}()), basecell[k])
    end
    ntrees = length(cells_of_tree)
    all_cells = Set{Tuple{Int,Int}}()
    for cells in values(cells_of_tree)
        union!(all_cells, cells)
    end
    b23_record(label, "trees", "with_leaves", ntrees, "in_one_base_cell", count(s -> length(s) == 1, values(cells_of_tree)),
               "distinct_base_cells", length(all_cells))
    by_fit = Dict{String,Int}()
    for mask in values(fit)
        name = mask == 255 ? "any" : mask == 0 ? "none" : join((b23_orientation(code) for code in 0:7 if (mask >> code) & 1 == 1), ",")
        by_fit[name] = get(by_fit, name, 0) + 1
    end
    for name in sort!(collect(keys(by_fit)))
        b23_record(label, "tree_orientation", name, "trees", by_fit[name])
    end

    # --- Families, three ways ---
    by_p4est = Set{NTuple{4,Int}}((s, s + 1, s + 2, s + 3) for s in forest.families)
    by_integers = Set{NTuple{4,Int}}()
    runs_across_trees = 0
    runs_not_family = 0
    for s in 1:n-3
        level = forest.levels[s]
        level >= 1 || continue
        all(k -> forest.levels[k] == level, s:s+3) || continue
        if !all(k -> forest.trees[k] == forest.trees[s], s:s+3)
            runs_across_trees += 1
            continue
        end
        len = b23_len(level)
        x0, y0 = forest.xs[s], forest.ys[s]
        family = x0 % (2 * len) == 0 && y0 % (2 * len) == 0 &&
                 (forest.xs[s+1], forest.ys[s+1]) == (x0 + len, y0) &&
                 (forest.xs[s+2], forest.ys[s+2]) == (x0, y0 + len) &&
                 (forest.xs[s+3], forest.ys[s+3]) == (x0 + len, y0 + len)
        family ? push!(by_integers, (s, s + 1, s + 2, s + 3)) : (runs_not_family += 1)
    end
    groups = Dict{Tuple{Int,Int,Int},Vector{Int}}()
    for e in 1:n
        ad[e] >= 1 || continue
        cellx = round(Int, (c[e, 1] - lo[1]) / h[e, 1] - 0.5)
        celly = round(Int, (c[e, 2] - lo[2]) / h[e, 2] - 0.5)
        push!(get!(groups, (Int(ad[e]), div(cellx, 2), div(celly, 2)), Int[]), e)
    end
    by_geometry = Set{NTuple{4,Int}}()
    for members in values(groups)
        length(members) == 4 && push!(by_geometry, Tuple(sort(members)))
    end
    in_family = fill(false, n)
    for members in by_p4est, e in members
        in_family[e] = true
    end
    b23_record(label, "families", "by_p4est", length(by_p4est), "by_integers", length(by_integers),
               "by_geometry", length(by_geometry), "p4est_equals_integers", by_p4est == by_integers,
               "p4est_equals_geometry", by_p4est == by_geometry)
    b23_record(label, "family_elements", "in_a_family", count(in_family),
               "at_level_1_or_above_in_none", count(e -> ad[e] >= 1 && !in_family[e], 1:n),
               "parent_cells_with_fewer_than_four", count(m -> length(m) < 4, values(groups)))
    for level in sort!(unique([forest.levels[s] for s in forest.families]))
        b23_record(label, "families_at_level", level, count(s -> forest.levels[s] == level, forest.families))
    end
    b23_record(label, "runs_of_four_at_one_level", "across_two_trees", runs_across_trees,
               "in_one_tree_and_no_family", runs_not_family)

    # --- The child order ---
    # p4est's child id of every leaf against the id from its integer position;
    # then, for each family, the contract's child index of its four members in
    # walk order, from their centroids against the family's mean.
    b23_record(label, "child_id", "p4est_equals_integers", count(k -> forest.child[k] == b23_child(forest.levels[k], forest.xs[k], forest.ys[k]), 1:n),
               "of", n, "family_members_in_id_order", count(s -> all(k -> forest.child[s+k] == k, 0:3), forest.families),
               "of_families", length(forest.families))
    orders = Dict{String,Int}()
    order_of_tree = Dict{Int,Set{String}}()
    for s in forest.families
        mx = sum(c[s+k, 1] for k in 0:3) / 4
        my = sum(c[s+k, 2] for k in 0:3) / 4
        order = join(((c[s+k, 1] > mx ? 1 : 0) + 2 * (c[s+k, 2] > my ? 1 : 0) for k in 0:3), "")
        orders[order] = get(orders, order, 0) + 1
        push!(get!(order_of_tree, forest.trees[s], Set{String}()), order)
    end
    for order in sort!(collect(keys(orders)))
        b23_record(label, "child_order_by_coordinates", order, "families", orders[order])
    end
    b23_record(label, "child_order_by_tree", "trees_with_families", length(order_of_tree),
               "trees_with_one_order", count(s -> length(s) == 1, values(order_of_tree)))
    return nothing
end

function b23_main()
    spec = B23_MESHES[B23_MESH]
    directory = joinpath(B23_CASES, spec.case)
    case = B23_G.load_case(directory; equations="AdvDiff", expected_tree=spec.tree, expected_mesh_blob=spec.blob)
    b23_record("process", "output_dir", abspath(case.output_dir))
    b23_record("process", "mesh_file", case.mesh_file)
    for key in (:tend, :Δt, :amr_freq, :amr_max_level, :lamr, :lpreadapt)
        b23_record("process", "input", repr(key), repr(case.inputs[key]))
    end
    built = B23_G.build_mesh(case)
    run = B23_G.start_run(built)
    b23_reading("start", run)
    while true
        B23_G.advance!(run)
        B23_G.finished(run) && break
        B23_G.adapt!(run, B23_G.case_flags(run))
        b23_reading("adapt $(run.adapts)", run)
    end
    b23_record("end", "run_time", repr(run.time), "segments", run.segments, "adapts", run.adapts)
    for (key, value) in B23_G.run_summary(run)
        b23_record("end", "summary", key, value)
    end
    return nothing
end

b23_record("process", "julia", VERSION)
b23_record("process", "cwd", pwd())
b23_record("process", "active_project", Base.active_project())
b23_record("process", "mesh", B23_MESH)
b23_record("process", "cases", B23_CASES)
for variable in ("INSOLVE_TEND", "INSOLVE_DT_OUT", "INSOLVE_SCRIPT", "WALL_MESH", "WALL_PREADAPT", "WALL_LAMR",
                 "WALL_STATIC", "WALL_GRID_ONLY", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b23_record("process", "env", variable, get(ENV, variable, "(unset)"))
end
b23_record("process", "p4est_wrapper", pkgversion(B23_P4), basename(pkgdir(B23_P4)), B23_P4.p4est_lib)
b23_record("process", "gridapp4est", pkgversion(B23_GP), basename(pkgdir(B23_GP)))
b23_record("process", "sizes", "quadrant", sizeof(B23_P4.p4est_quadrant_t), "tree", sizeof(B23_P4.p4est_tree_t),
           "forest", sizeof(B23_P4.p4est_t), "sc_array", sizeof(B23_P4.sc_array_t))
haskey(B23_MESHES, B23_MESH) || error("B23_MESH must be one of replay, walled, channel, l2; it is \"$B23_MESH\"")
isdir(B23_CASES) || error("B23_CASES is not a directory: \"$B23_CASES\"")
b23_main()
b23_line("sequence_done")

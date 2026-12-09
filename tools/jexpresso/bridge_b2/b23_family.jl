# Bridge B2.3: the sequence both hosts run against the glue's `family`,
# `can_refine` and `can_coarsen`.
#
# Plain Julia runs this file as its script; `b23_family.py` includes it into
# Main through juliacall. Jexpresso's project is the active project and
# `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B23_MESH names the mesh and B23_CASES is the bank's `cases` directory. The
# case's own selectors are the caller's, and five combinations are declared:
#
#   replay    INSOLVE_TEND=2.0, or unset for the full length
#   walled    INSOLVE_TEND=2.0 WALL_PREADAPT=corner_ll, WALL_MESH unset
#   channel   the same with WALL_MESH naming gate2d_4x4_channel_native.msh
#   l2        INSOLVE_TEND=3 INSOLVE_SCRIPT=1
#
# With any other combination the signals that depend on the run are printed as
# `undeclared` lines and not judged.
#
# It loads the case, builds its mesh, starts a run and takes it to the deck's
# end time. The state is read at the start, after every adapt and after the
# last segment, and each reading is judged against the signals of beat 1 that
# live on the Julia side (T3, L2, Y1, E2, B2, Q2, F3 and N1), one `check` line
# each. R3 is judged once, on a family made here. H1 is judged at the end.
# Each reading is also printed as `state` lines, compared between the two
# hosts outside the process (A1).
#
# B23_MODE says who composes the run:
#   steps   this file: the load, the build, the start and every call
#   host    nobody here: the file defines its reporters and judges R3, and
#           the host (`b23_family.py`) makes every call itself
#
# The reporters rebuild the family array by a second route, from centroids
# alone, and read the solver's levels directly: this is a probe. Nothing here
# writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B23_G = JexpressoGlue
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
# By declared run: the segments, the adapts and the final hashes of the
# solution, `coords` and `ad_lvl` (recipes sections 8.23, 8.24 and 8.26).
const B23_FINAL = Dict(
    "replay_short" => (4, 3, ("3b93e6c3bccd7b14", "2c46e6ddcf21bc6a", "648b02f6f694041f")),
    "replay_full" => (40, 39, ("287fafb5af06f458", "9223370acfdbd0d4", "b8f7dfdb78ee421f")),
    "walled" => (4, 3, ("4480350ae1fa6460", "df696f3df9d44a45", "648b02f6f694041f")),
    "channel" => (4, 3, ("9c3cbe7c8bc04def", "3f695949f1472b94", "648b02f6f694041f")),
    "l2" => (6, 5, ("1489fe83dbf8b2d1", "d8869bfa211b295d", "cf980a5d75f51fde")),
)
# By declared run: the elements with a complete family row at the start and
# after each adapt (what B2.2's one finding counted), and the elements at
# level 1 or above with an empty row (B2.3's control). The reading after the
# last segment is on the last adapt's mesh.
const B23_COMPLETE = Dict(
    "replay_short" => [8, 16, 16, 16],
    "walled" => [4, 16, 16, 16],
    "channel" => [4, 16, 16, 16],
    "l2" => [8, 12, 24, 24, 28, 24],
    "replay_full" => [8, 16, 16, 16, 24, 24, 24, 20, 20, 16, 8, 16, 16, 16, 24, 24, 24, 20, 20, 16,
                      16, 24, 20, 16, 24, 24, 24, 20, 20, 16, 16, 24, 24, 16, 24, 24, 24, 20, 20, 16],
)
const B23_EMPTY = Dict(
    "replay_short" => [0, 0, 0, 0],
    "walled" => [0, 0, 0, 0],
    "channel" => [0, 0, 0, 0],
    "l2" => [0, 0, 3, 3, 0, 0],
    "replay_full" => zeros(Int, 40),
)
const B23_MODE = get(ENV, "B23_MODE", "")
const B23_MESH = get(ENV, "B23_MESH", "")
const B23_CASES = get(ENV, "B23_CASES", "")

"The declared run this process is, or the empty string."
function b23_declared_run()
    tend = get(ENV, "INSOLVE_TEND", "")
    script = get(ENV, "INSOLVE_SCRIPT", "")
    wall_mesh = get(ENV, "WALL_MESH", "")
    corner = get(ENV, "WALL_PREADAPT", "") == "corner_ll"
    B23_MESH == "replay" && tend == "2.0" && return "replay_short"
    B23_MESH == "replay" && tend == "" && return "replay_full"
    B23_MESH == "walled" && tend == "2.0" && corner && wall_mesh == "" && return "walled"
    B23_MESH == "channel" && tend == "2.0" && corner && endswith(wall_mesh, "gate2d_4x4_channel_native.msh") &&
        return "channel"
    B23_MESH == "l2" && tend == "3" && script == "1" && return "l2"
    return ""
end

const B23_RUN = b23_declared_run()
const B23_FAILED = Ref(0)
const B23_KEPT = Ref{Any}(nothing)

b23_line(parts...) = (println(join(parts, '\t')); flush(stdout))
function b23_check(signal, ok::Bool, detail...)
    ok || (B23_FAILED[] += 1)
    b23_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end
"A check that is judged only on a declared run."
b23_judge(signal, ok::Bool, detail...) =
    B23_RUN == "" ? (b23_line("undeclared", signal, ok, detail...); ok) : b23_check(signal, ok, detail...)
b23_record(key, values...) = b23_line("record", key, values...)
b23_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b23_hex(x) = string(hash(x); base=16)

"What `f` threw, as text, or the empty string if it returned."
function b23_thrown(f)
    try
        f()
        return ""
    catch err
        return sprint(showerror, err)
    end
end

"Which mesh a reading is on, 1-based: 1 at the start, k + 1 after adapt k, and `last` after the last segment."
function b23_reading_index(label, last)
    label == "start" && return 1
    label == "end" && return last
    return parse(Int, split(label)[2]) + 1
end

# R3: `family_rows` on a family made here. A mesh on [0, 2] x [0, 4]: the
# cell (1, 0) as element 1, and the four children of cell (0, 0) as elements
# 2 to 5 in the order a turned tree gives them, the contract's children 2, 0,
# 3 and 1.
function b23_pure()
    lo = [0.0, 0.0]
    hi = [2.0, 4.0]
    c = [1.5 1.0; 0.25 1.5; 0.25 0.5; 0.75 1.5; 0.75 0.5]
    h = [1.0 2.0; 0.5 1.0; 0.5 1.0; 0.5 1.0; 0.5 1.0]
    tree = [1, 0, 0, 0, 0]
    level = [0, 1, 1, 1, 1]

    family = fill(Int32(0), 0, 0)
    can_coarsen = fill(true, 0)
    text = b23_thrown(() -> ((family, can_coarsen) = B23_G.family_rows([2], tree, level, c, h, lo, hi)))
    b23_check("R3", isempty(text), "a_turned_family_passes", b23_oneline(text))
    b23_check("R3", family isa Matrix{Int32} && size(family) == (5, 4) &&
              can_coarsen isa Vector{Bool} && length(can_coarsen) == 5, "types_and_shapes")
    # Child 0 is element 3 (position 2), child 1 element 5 (position 4),
    # child 2 element 2 (position 1) and child 3 element 4 (position 3).
    row = Int32[2, 4, 1, 3]
    b23_check("R3", all(e -> vec(family[e, :]) == row, 2:5) && all(==(-1), view(family, 1, :)) &&
              can_coarsen == [false, true, true, true, true], "the_family's_rows", vec(family[2, :]))
    text = b23_thrown(() -> ((family, can_coarsen) = B23_G.family_rows(Int[], tree, level, c, h, lo, hi)))
    b23_check("R3", isempty(text) && all(==(-1), family) && count(can_coarsen) == 0, "no_family_gives_empty_rows",
              b23_oneline(text))

    function refused(name, needle, starts, tree_, level_, c_)
        message = b23_thrown(() -> B23_G.family_rows(starts, tree_, level_, c_, h, lo, hi))
        b23_check("R3", occursin(needle, message), string(name, "_throws"))
        b23_record("R3_message", name, b23_oneline(message))
        return nothing
    end
    moved = copy(c)
    moved[5, 2] = 0.6
    refused("not_quadrants", "not the four quadrants of one cell", [2], tree, level, moved)
    doubled = copy(c)
    doubled[5, :] = doubled[4, :]
    refused("one_quadrant_twice", "not the four quadrants of one cell", [2], tree, level, doubled)
    refused("two_families", "in another family already", [2, 2], tree, level, c)
    refused("two_levels", "at levels", [2], tree, [0, 1, 1, 1, 2], c)
    refused("two_trees", "in trees", [2], [1, 0, 0, 0, 1], level, c)
    refused("level_zero", "at levels", [2], tree, [0, 0, 0, 0, 0], c)
    refused("past_the_end", "is said to start at leaf", [3], tree, level, c)
    refused("lengths", "leaves with", [2], [1, 0, 0, 0], level, c)
    return nothing
end

# --- The reporters: used by this file and by the Python host ---------------------

"One reading of the state, judged and printed. `state` is what `mesh_state(run)` just returned."
function b23_report_state(label, run, state)
    label = string(label)
    mesh = B23_G.run_mesh(run)
    n = Int(mesh.nelem)
    family, can_refine, can_coarsen = state.family, state.can_refine, state.can_coarsen
    level, c, h, lo, hi = state.level, state.centroid, state.h, state.domain_lo, state.domain_hi

    # T3: types and shapes.
    b23_check("T3", state isa B23_G.MeshState && family isa Matrix{Int32} && size(family) == (n, 4) &&
              can_refine isa Vector{Bool} && length(can_refine) == n &&
              can_coarsen isa Vector{Bool} && length(can_coarsen) == n, label, "types_and_shapes")
    b23_check("T3", all(x -> -1 <= x < n, family), label, "every_entry_is_minus_one_or_a_position")

    # L2: the glue's leaves against the mesh. One leaf an element, each at its
    # element's level, and every tree's elements in one base cell of its own.
    leaves = B23_G.forest_leaves(run.partitioned_model)
    b23_check("L2", length(leaves.level) == n && length(leaves.tree) == n, label, "one_leaf_an_element",
              length(leaves.level), n)
    b23_check("L2", leaves.level == mesh.ad_lvl && leaves.level == level, label, "every_leaf_at_its_element's_level")
    cells = Dict{Int,Set{Tuple{Int,Int}}}()
    for e in 1:n
        scale = 2.0^level[e]
        cell = (floor(Int, (c[e, 1] - lo[1]) / (h[e, 1] * scale)), floor(Int, (c[e, 2] - lo[2]) / (h[e, 2] * scale)))
        push!(get!(cells, leaves.tree[e], Set{Tuple{Int,Int}}()), cell)
    end
    distinct = Set{Tuple{Int,Int}}()
    for set in values(cells)
        union!(distinct, set)
    end
    b23_check("L2", all(set -> length(set) == 1, values(cells)) && length(distinct) == length(cells), label,
              "each_tree_in_one_base_cell_of_its_own", length(cells), length(distinct))

    # Y1: the same array from centroids alone. An element's cell on the grid
    # of its own level, its parent cell, and its child index from the parity.
    groups = Dict{Tuple{Int,Int,Int},Vector{Int}}()
    cellx = [round(Int, (c[e, 1] - lo[1]) / h[e, 1] - 0.5) for e in 1:n]
    celly = [round(Int, (c[e, 2] - lo[2]) / h[e, 2] - 0.5) for e in 1:n]
    for e in 1:n
        level[e] >= 1 || continue
        push!(get!(groups, (Int(level[e]), div(cellx[e], 2), div(celly[e], 2)), Int[]), e)
    end
    rebuilt = fill(Int32(-1), n, 4)
    for members in values(groups)
        length(members) == 4 || continue
        row = fill(Int32(-1), 4)
        for e in members
            row[mod(cellx[e], 2) + 2 * mod(celly[e], 2) + 1] = e - 1
        end
        for e in members
            rebuilt[e, :] = row
        end
    end
    b23_check("Y1", rebuilt == family, label, "equal_to_the_rows_from_centroids", count(rebuilt .!= family))

    # E2: the counts, and what a row may hold.
    filled = [count(>=(0), view(family, e, :)) for e in 1:n]
    complete = count(==(4), filled)
    empty_above = count(e -> filled[e] == 0 && level[e] >= 1, 1:n)
    b23_check("E2", all(k -> k == 0 || k == 4, filled), label, "every_row_is_empty_or_complete")
    b23_check("E2", all(e -> filled[e] == 0 || (e - 1) in view(family, e, :), 1:n), label, "a_complete_row_holds_its_own_position")
    b23_check("E2", all(e -> filled[e] == 0 || all(m -> view(family, m + 1, :) == view(family, e, :), view(family, e, :)), 1:n),
              label, "a_family's_members_carry_one_row")
    b23_check("E2", complete % 4 == 0 && complete == 4 * count(==(4), map(length, collect(values(groups)))), label,
              "complete_rows", complete, "families", div(complete, 4))
    if B23_RUN == ""
        b23_line("undeclared", "E2", label, "complete_and_empty_above_level_0", complete, empty_above)
    else
        index = b23_reading_index(label, length(B23_COMPLETE[B23_RUN]))
        b23_check("E2", complete == B23_COMPLETE[B23_RUN][index], label, "complete_rows_as_declared", complete)
        b23_check("E2", empty_above == B23_EMPTY[B23_RUN][index], label, "empty_rows_at_level_1_or_above_as_declared",
                  empty_above)
    end

    # B2: no row joins two trees.
    b23_check("B2", all(e -> filled[e] == 0 || all(m -> leaves.tree[m + 1] == leaves.tree[e], view(family, e, :)), 1:n),
              label, "no_row_joins_two_trees")

    # Q2: the two masks.
    b23_check("Q2", can_refine == [l < state.max_level for l in level], label, "can_refine", count(can_refine),
              "max_level", state.max_level)
    b23_check("Q2", can_coarsen == [k == 4 for k in filled], label, "can_coarsen", count(can_coarsen))

    # N1 and F3: a second call changes nothing and returns new arrays.
    before = B23_G.run_summary(run)
    began = time()
    second = B23_G.mesh_state(run)
    seconds = time() - began
    b23_check("N1", B23_G.run_summary(run) == before, label, "run_summary_unchanged_by_a_call")
    b23_record("mesh_state_s", label, seconds)
    names = (:level, :neighbors, :neighbor_wrap, :family, :can_refine, :can_coarsen, :centroid, :h)
    b23_check("F3", all(getfield(second, f) == getfield(state, f) for f in names), label, "two_calls_equal")
    b23_check("F3", all(getfield(second, f) !== getfield(state, f) for f in names), label, "two_calls_distinct_arrays")
    if label == "start"
        B23_KEPT[] = (state, copy(family), copy(can_refine), copy(can_coarsen))
    elseif label == "end" && B23_KEPT[] !== nothing
        kept, kept_family, kept_refine, kept_coarsen = B23_KEPT[]
        b23_check("F3", kept.family == kept_family && kept.can_refine == kept_refine && kept.can_coarsen == kept_coarsen,
                  label, "the_start's_state_is_unchanged", size(kept.family, 1))
    end

    # A1: the reading, as lines both hosts print alike.
    b23_line("state", label, "n_active", state.n_active)
    b23_line("state", label, "time", repr(state.time))
    b23_line("state", label, "max_level", state.max_level)
    for f in (:level, :family, :can_refine, :can_coarsen)
        b23_line("state", label, string("hash of ", f), b23_hex(getfield(state, f)))
    end
    b23_line("state", label, "complete_rows", complete, "can_refine", count(can_refine))
    return nothing
end

"After the last reading: the run's counts and its final hashes."
function b23_close(run)
    final = Dict(B23_G.run_summary(run))
    got = (final["hash of solution"], final["hash of coords"], final["hash of ad_lvl"])
    if B23_RUN == ""
        b23_line("undeclared", "H1", "segments_and_adapts", run.segments, run.adapts)
        b23_line("undeclared", "H1", "final_hashes", got...)
    else
        segments, adapts, hashes = B23_FINAL[B23_RUN]
        b23_check("H1", (run.segments, run.adapts) == (segments, adapts), "segments_and_adapts", run.segments, run.adapts)
        b23_check("H1", got == hashes, "final_hashes", got...)
    end
    b23_line("result", "family", B23_FAILED[] == 0 ? "OK" : "FAIL", B23_FAILED[])
    b23_line("sequence_done")
    return nothing
end

# --- The composition, for mode `steps` --------------------------------------------

function b23_run_all()
    spec = B23_MESHES[B23_MESH]
    directory = joinpath(B23_CASES, spec.case)
    case = B23_G.load_case(directory; equations="AdvDiff", expected_tree=spec.tree, expected_mesh_blob=spec.blob)
    built = B23_G.build_mesh(case)
    run = B23_G.start_run(built)
    b23_report_state("start", run, B23_G.mesh_state(run))
    while true
        B23_G.advance!(run)
        B23_G.finished(run) && break
        B23_G.adapt!(run, B23_G.case_flags(run))
        b23_report_state("adapt $(run.adapts)", run, B23_G.mesh_state(run))
    end
    b23_report_state("end", run, B23_G.mesh_state(run))
    b23_close(run)
    return run
end

b23_record("julia", VERSION)
b23_record("cwd", pwd())
b23_record("active_project", Base.active_project())
b23_record("mode", B23_MODE)
b23_record("mesh", B23_MESH)
b23_record("cases", B23_CASES)
b23_record("declared_run", B23_RUN == "" ? "(none)" : B23_RUN)
for variable in ("INSOLVE_TEND", "INSOLVE_DT_OUT", "INSOLVE_SCRIPT", "WALL_MESH", "WALL_PREADAPT", "WALL_LAMR",
                 "WALL_STATIC", "WALL_GRID_ONLY", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b23_record("env", variable, get(ENV, variable, "(unset)"))
end
b23_record("glue_dir", pkgdir(JexpressoGlue))
B23_MODE in ("steps", "host") || error("B23_MODE must be steps or host; it is \"$B23_MODE\"")
haskey(B23_MESHES, B23_MESH) || error("B23_MESH must be one of replay, walled, channel, l2; it is \"$B23_MESH\"")
isdir(B23_CASES) || error("B23_CASES is not a directory: \"$B23_CASES\"")

b23_pure()
B23_MODE == "steps" && b23_run_all()
B23_MODE == "host" && b23_record("host", "the reporters are defined; the host makes the calls")

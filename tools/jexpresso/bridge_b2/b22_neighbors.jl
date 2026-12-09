# Bridge B2.2: the sequence both hosts run against the glue's `neighbors` and
# `neighbor_wrap`.
#
# Plain Julia runs this file as its script; `b22_neighbors.py` includes it into
# Main through juliacall. Jexpresso's project is the active project and
# `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B22_MESH names the mesh and B22_CASES is the bank's `cases` directory. The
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
# live on the Julia side (T2, K1, E1, P2, F2, N1 and the counts of W1), one
# `check` line each. R2 is judged once, on face lists made here. H1 is judged
# at the end. Each reading is also printed as `state` lines, compared between
# the two hosts outside the process (A1), and as one `wrap` line, compared
# outside the process with the solver's own printed lines (W1).
#
# B22_MODE says who composes the run:
#   steps   this file: the load, the build, the start and every call
#   host    nobody here: the file defines its reporters and judges R2, and
#           the host (`b22_neighbors.py`) makes every call itself
#
# The reporters read the solver's mesh directly where a signal needs a second
# route to a number: this is a probe. Nothing here writes `Jexpresso.rank`,
# `isdefined(Jexpresso, :rank)` or `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B22_G = JexpressoGlue
# Git's tree hash of each case directory in drl-amr and git's blob hash of its
# mesh file, written here and not read from the glue. Then what beat 1
# declares for the mesh: `periodic`, and at the start the entries at 0 or
# above, the faces with no neighbor and the wrap flags.
const B22_MESHES = Dict(
    "replay" => (case="advection2d_dg_insolve_native",
                 tree="4d878ee8d4880433418f6ca7766aec9f7b77d04a", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e",
                 periodic=[true, true], start=(94, 0, 16)),
    "walled" => (case="advection2d_dg_insolve_walled",
                 tree="79d9f1ce792e1e7ef7110547f06173be278ec85e", blob="0d1ec56bcb456496855d1855a6d19374e0e898af",
                 periodic=[false, false], start=(60, 18, 0)),
    "channel" => (case="advection2d_dg_insolve_walled",
                  tree="79d9f1ce792e1e7ef7110547f06173be278ec85e", blob="dc462d1d17d2d52794c500a407bdec8823d45c0f",
                  periodic=[true, false], start=(70, 9, 9)),
    "l2" => (case="advection2d_dg_insolve_l2_native",
             tree="55cb71e9f55149a38787040b4b10cf0277f7a1b7", blob="e1bdda5ee95f839b972b6fce3cadaa5732112149",
             periodic=[true, true], start=(286, 0, 32)),
)
# By declared run: the segments, the adapts and the final hashes of the
# solution, `coords` and `ad_lvl` (recipes sections 8.23 and 8.24 for the
# replay case, B2.2's controls for the others).
const B22_FINAL = Dict(
    "replay_short" => (4, 3, ("3b93e6c3bccd7b14", "2c46e6ddcf21bc6a", "648b02f6f694041f")),
    "replay_full" => (40, 39, ("287fafb5af06f458", "9223370acfdbd0d4", "b8f7dfdb78ee421f")),
    "walled" => (4, 3, ("4480350ae1fa6460", "df696f3df9d44a45", "648b02f6f694041f")),
    "channel" => (4, 3, ("9c3cbe7c8bc04def", "3f695949f1472b94", "648b02f6f694041f")),
    "l2" => (6, 5, ("1489fe83dbf8b2d1", "d8869bfa211b295d", "cf980a5d75f51fde")),
)
const B22_MODE = get(ENV, "B22_MODE", "")
const B22_MESH = get(ENV, "B22_MESH", "")
const B22_CASES = get(ENV, "B22_CASES", "")

"The declared run this process is, or the empty string."
function b22_declared_run()
    tend = get(ENV, "INSOLVE_TEND", "")
    script = get(ENV, "INSOLVE_SCRIPT", "")
    wall_mesh = get(ENV, "WALL_MESH", "")
    corner = get(ENV, "WALL_PREADAPT", "") == "corner_ll"
    B22_MESH == "replay" && tend == "2.0" && return "replay_short"
    B22_MESH == "replay" && tend == "" && return "replay_full"
    B22_MESH == "walled" && tend == "2.0" && corner && wall_mesh == "" && return "walled"
    B22_MESH == "channel" && tend == "2.0" && corner && endswith(wall_mesh, "gate2d_4x4_channel_native.msh") &&
        return "channel"
    B22_MESH == "l2" && tend == "3" && script == "1" && return "l2"
    return ""
end

const B22_RUN = b22_declared_run()
const B22_FAILED = Ref(0)
const B22_KEPT = Ref{Any}(nothing)
# Whether a 2:1 face across the wrap has been met on x and on y.
const B22_WRAP_MORTAR = [false, false]

b22_line(parts...) = (println(join(parts, '\t')); flush(stdout))
function b22_check(signal, ok::Bool, detail...)
    ok || (B22_FAILED[] += 1)
    b22_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end
"A check that is judged only on a declared run."
b22_judge(signal, ok::Bool, detail...) =
    B22_RUN == "" ? (b22_line("undeclared", signal, ok, detail...); ok) : b22_check(signal, ok, detail...)
b22_record(key, values...) = b22_line("record", key, values...)
b22_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b22_hex(x) = string(hash(x); base=16)

"What `f` threw, as text, or the empty string if it returned."
function b22_thrown(f)
    try
        f()
        return ""
    catch err
        return sprint(showerror, err)
    end
end

# R2: `face_neighbors` on face lists made here. Two hand-made meshes on
# [0, 2] x [0, 4]. The first is a 2 by 2 grid of 1 by 2 cells, elements 1 to 4
# in rows from the bottom left. The second is the cell (1, 0) as element 1 and
# the four children of cell (0, 0) as elements 2 to 5 in child order.
function b22_pure()
    lo = [0.0, 0.0]
    hi = [2.0, 4.0]
    walls = [false, false]
    c4 = [0.5 1.0; 1.5 1.0; 0.5 3.0; 1.5 3.0]
    h4 = [1.0 2.0; 1.0 2.0; 1.0 2.0; 1.0 2.0]
    none = (Int[], Int[], Int[], Int[], Int[])
    grid = ([1, 3, 1, 2], [2, 4, 3, 4], [2, 2, 4, 4], [1, 1, 3, 3])

    neighbors = fill(Int32(0), 0, 0, 0)
    wrap = fill(true, 0, 0)
    text = b22_thrown(() -> ((neighbors, wrap) = B22_G.face_neighbors(grid, none, c4, h4, lo, hi, walls)))
    b22_check("R2", isempty(text), "a_walled_grid_passes", b22_oneline(text))
    b22_check("R2", neighbors isa Array{Int32,3} && size(neighbors) == (4, 4, 2) &&
              wrap isa Matrix{Bool} && size(wrap) == (4, 4), "types_and_shapes")
    # Element 1's x-max neighbor is element 2, position 1; its y-max neighbor
    # is element 3, position 2; its x-min and y-min sides are walls.
    b22_check("R2", vec(neighbors[1, :, 1]) == Int32[-1, 1, -1, 2] && all(==(-1), view(neighbors, :, :, 2)) &&
              count(>=(0), neighbors) == 8 && count(wrap) == 0, "the_grid's_entries", vec(neighbors[1, :, 1]))

    function refused(name, needle, conforming, mortar, c, h, periodic)
        message = b22_thrown(() -> B22_G.face_neighbors(conforming, mortar, c, h, lo, hi, periodic))
        b22_check("R2", occursin(needle, message), string(name, "_throws"))
        b22_record("R2_message", name, b22_oneline(message))
        return nothing
    end
    refused("no_touch", "touch in 0 ways", ([1], [4], [2], [1]), none, c4, h4, walls)
    refused("two_ways", "touch in 2 ways", ([1], [2], [2], [1]), none, c4, h4, [true, true])
    refused("wrong_slice", "say faces", ([1], [2], [1], [2]), none, c4, h4, walls)
    refused("slot_twice", "already", ([1, 1], [2, 2], [2, 2], [1, 1]), none, c4, h4, walls)
    refused("lengths", "different lengths", ([1, 3], [2], [2], [1]), none, c4, h4, walls)

    c5 = [1.5 1.0; 0.25 0.5; 0.75 0.5; 0.25 1.5; 0.75 1.5]
    h5 = [1.0 2.0; 0.5 1.0; 0.5 1.0; 0.5 1.0; 0.5 1.0]
    nothing4 = (Int[], Int[], Int[], Int[])
    # Children 3 and 5 on their x-max sides against the parent's x-min side:
    # the lower child has half 2 and the upper half 1.
    halves = ([3, 5], [1, 1], [2, 1], [2, 2], [1, 1])
    text = b22_thrown(() -> ((neighbors, wrap) = B22_G.face_neighbors(nothing4, halves, c5, h5, lo, hi, walls)))
    b22_check("R2", isempty(text), "a_2:1_face_passes", b22_oneline(text))
    b22_check("R2", size(neighbors) == (5, 4, 2) && vec(neighbors[1, 1, :]) == Int32[2, 4] &&
              neighbors[3, 2, 1] == 0 && neighbors[5, 2, 1] == 0 && neighbors[3, 2, 2] == -1 &&
              count(>=(0), neighbors) == 4, "the_2:1_face's_entries", vec(neighbors[1, 1, :]))
    refused("wrong_half", "the solver's half is 1", nothing4, ([3], [1], [1], [2], [1]), c5, h5, walls)
    refused("wrong_child_slice", "say faces", nothing4, ([3], [1], [2], [1], [1]), c5, h5, walls)
    return nothing
end

# --- The reporters: used by this file and by the Python host ---------------------

"One reading of the state, judged and printed. `state` is what `mesh_state(run)` just returned."
function b22_report_state(label, run, state)
    label = string(label)
    spec = B22_MESHES[B22_MESH]
    mesh = B22_G.run_mesh(run)
    n = Int(mesh.nelem)
    neighbors, wrap = state.neighbors, state.neighbor_wrap

    # T2: types and shapes.
    b22_check("T2", state isa B22_G.MeshState && neighbors isa Array{Int32,3} && size(neighbors) == (n, 4, 2) &&
              wrap isa Matrix{Bool} && size(wrap) == (n, 4), label, "types_and_shapes")
    b22_check("T2", all(x -> -1 <= x < n, neighbors), label, "every_entry_is_minus_one_or_a_position")

    # K1: the same array by the solver's own local ids, entry for entry.
    rebuilt = fill(Int32(-1), n, 4, 2)
    for f in eachindex(mesh.dg_face_eL)
        a, b = mesh.dg_face_eL[f], mesh.dg_face_eR[f]
        rebuilt[a, mesh.dg_face_lfL[f], 1] = b - 1
        rebuilt[b, mesh.dg_face_lfR[f], 1] = a - 1
    end
    for idx in eachindex(mesh.dg_ncf_c)
        c, p = mesh.dg_ncf_c[idx], mesh.dg_ncf_p[idx]
        rebuilt[c, mesh.dg_ncf_lfc[idx], 1] = p - 1
        rebuilt[p, mesh.dg_ncf_lfp[idx], 3 - mesh.dg_ncf_half[idx]] = c - 1
    end
    b22_check("K1", rebuilt == neighbors, label, "equal_to_the_array_by_the_solver's_ids",
              count(rebuilt .!= neighbors))

    # E1: the counts against the lists.
    nconf, nhalf, nrows = length(mesh.dg_face_eL), length(mesh.dg_ncf_c), length(mesh.dg_ncfp_p)
    nedges = size(mesh.poin_in_bdy_edge, 1)
    entries = count(>=(0), neighbors)
    doubled = count(>=(0), view(neighbors, :, :, 2))
    bare = count(==(-1), view(neighbors, :, :, 1))
    b22_check("E1", entries == 2 * nconf + 2 * nhalf, label, "entries", entries, "conforming", nconf, "halves", nhalf)
    b22_check("E1", doubled == nrows, label, "faces_with_two", doubled, "parent_rows", nrows)
    b22_check("E1", bare == nedges, label, "faces_with_none", bare, "boundary_edges", nedges)

    # W1: the flags, counted through the lists. The comparison with the
    # solver's printed lines is made outside the process, on the `wrap` line.
    wrap_conf = count(f -> wrap[mesh.dg_face_eL[f], mesh.dg_face_lfL[f]], eachindex(mesh.dg_face_eL))
    wrap_rows = count(r -> wrap[mesh.dg_ncfp_p[r], mesh.dg_ncfp_lfp[r]], eachindex(mesh.dg_ncfp_p))
    flags = count(wrap)
    b22_check("W1", flags == 2 * wrap_conf + 3 * wrap_rows, label, "flags", flags, "conforming", wrap_conf,
              "parent_faces", wrap_rows)
    for r in eachindex(mesh.dg_ncfp_p)
        wrap[mesh.dg_ncfp_p[r], mesh.dg_ncfp_lfp[r]] || continue
        B22_WRAP_MORTAR[mesh.dg_ncfp_lfp[r] <= 2 ? 1 : 2] = true
    end
    b22_line("wrap", label, "conforming", wrap_conf, "parent_faces", wrap_rows, "flags", flags)
    if label == "start"
        b22_judge("E1", (entries, bare) == spec.start[1:2], label, "entries_and_faces_with_none", entries, bare)
        b22_judge("W1", flags == spec.start[3], label, "flags_at_the_start", flags)
    end

    # P2: the axes, on real walls.
    b22_check("P2", state.periodic == spec.periodic, label, "periodic", state.periodic)

    # N1 and F2: a second call changes nothing and returns new arrays.
    before = B22_G.run_summary(run)
    began = time()
    second = B22_G.mesh_state(run)
    seconds = time() - began
    b22_check("N1", B22_G.run_summary(run) == before, label, "run_summary_unchanged_by_a_call")
    b22_record("mesh_state_s", label, seconds)
    names = (:level, :neighbors, :neighbor_wrap, :centroid, :h)
    b22_check("F2", all(getfield(second, f) == getfield(state, f) for f in names), label, "two_calls_equal")
    b22_check("F2", all(getfield(second, f) !== getfield(state, f) for f in names), label, "two_calls_distinct_arrays")
    if label == "start"
        B22_KEPT[] = (state, copy(neighbors), copy(wrap))
    elseif label == "end" && B22_KEPT[] !== nothing
        kept, kept_neighbors, kept_wrap = B22_KEPT[]
        b22_check("F2", kept.neighbors == kept_neighbors && kept.neighbor_wrap == kept_wrap, label,
                  "the_start's_state_is_unchanged", size(kept.neighbors, 1))
    end

    # A1: the reading, as lines both hosts print alike.
    b22_line("state", label, "n_active", state.n_active)
    b22_line("state", label, "time", repr(state.time))
    b22_line("state", label, "periodic", repr(state.periodic))
    for f in (:level, :neighbors, :neighbor_wrap, :centroid, :h)
        b22_line("state", label, string("hash of ", f), b22_hex(getfield(state, f)))
    end
    return nothing
end

"After the last reading: the run's counts and its final hashes."
function b22_close(run)
    final = Dict(B22_G.run_summary(run))
    got = (final["hash of solution"], final["hash of coords"], final["hash of ad_lvl"])
    if B22_RUN == ""
        b22_line("undeclared", "H1", "segments_and_adapts", run.segments, run.adapts)
        b22_line("undeclared", "H1", "final_hashes", got...)
    else
        segments, adapts, hashes = B22_FINAL[B22_RUN]
        b22_check("H1", (run.segments, run.adapts) == (segments, adapts), "segments_and_adapts", run.segments, run.adapts)
        b22_check("H1", got == hashes, "final_hashes", got...)
    end
    b22_record("wrap_mortar_met", "x", B22_WRAP_MORTAR[1], "y", B22_WRAP_MORTAR[2])
    B22_RUN == "replay_full" &&
        b22_check("W1", all(B22_WRAP_MORTAR), "a_wrap_mortar_on_each_axis", B22_WRAP_MORTAR[1], B22_WRAP_MORTAR[2])
    b22_line("result", "neighbors", B22_FAILED[] == 0 ? "OK" : "FAIL", B22_FAILED[])
    b22_line("sequence_done")
    return nothing
end

# --- The composition, for mode `steps` --------------------------------------------

function b22_run_all()
    spec = B22_MESHES[B22_MESH]
    directory = joinpath(B22_CASES, spec.case)
    case = B22_G.load_case(directory; equations="AdvDiff", expected_tree=spec.tree, expected_mesh_blob=spec.blob)
    built = B22_G.build_mesh(case)
    run = B22_G.start_run(built)
    b22_report_state("start", run, B22_G.mesh_state(run))
    while true
        B22_G.advance!(run)
        B22_G.finished(run) && break
        B22_G.adapt!(run, B22_G.case_flags(run))
        b22_report_state("adapt $(run.adapts)", run, B22_G.mesh_state(run))
    end
    b22_report_state("end", run, B22_G.mesh_state(run))
    b22_close(run)
    return run
end

b22_record("julia", VERSION)
b22_record("cwd", pwd())
b22_record("active_project", Base.active_project())
b22_record("mode", B22_MODE)
b22_record("mesh", B22_MESH)
b22_record("cases", B22_CASES)
b22_record("declared_run", B22_RUN == "" ? "(none)" : B22_RUN)
for variable in ("INSOLVE_TEND", "INSOLVE_DT_OUT", "INSOLVE_SCRIPT", "WALL_MESH", "WALL_PREADAPT", "WALL_LAMR",
                 "WALL_STATIC", "WALL_GRID_ONLY", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b22_record("env", variable, get(ENV, variable, "(unset)"))
end
b22_record("glue_dir", pkgdir(JexpressoGlue))
B22_MODE in ("steps", "host") || error("B22_MODE must be steps or host; it is \"$B22_MODE\"")
haskey(B22_MESHES, B22_MESH) || error("B22_MESH must be one of replay, walled, channel, l2; it is \"$B22_MESH\"")
isdir(B22_CASES) || error("B22_CASES is not a directory: \"$B22_CASES\"")

b22_pure()
B22_MODE == "steps" && b22_run_all()
B22_MODE == "host" && b22_record("host", "the reporters are defined; the host makes the calls")

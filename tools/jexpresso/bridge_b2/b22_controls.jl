# Bridge B2.2, controls: what the face lists of a running case hold, read
# before any neighbor code is written.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path. The
# process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# It uses the glue as B2.1 left it and no neighbor code. B22_MESH names one of
# four meshes, B22_CASES is the bank's `cases` directory, and the case's own
# selectors (INSOLVE_TEND, INSOLVE_SCRIPT, WALL_MESH, WALL_PREADAPT) are the
# caller's:
#
#   replay    advection2d_dg_insolve_native, periodic on both axes
#   walled    advection2d_dg_insolve_walled on its default mesh, walls on both
#   channel   the same case with WALL_MESH set to the natively periodic channel
#   l2        advection2d_dg_insolve_l2_native, level 2, with INSOLVE_SCRIPT=1
#
# It loads the case, builds its mesh, starts a run and takes it to the deck's
# end time. At the start and after every adapt it reads the face lists of the
# mesh the run is on and works out, from the elements' corner coordinates
# alone, where each listed pair of elements touches: which axis, which side,
# and whether through the periodic wrap. It then says how that agrees with
# the solver's own local ids (`lf`, `half`), which sides of which elements no
# list claims, and which of those lie on the domain's rim.
#
# Every line is a `record`: a control observes and declares nothing. The
# fields are read here directly because this is a probe; in the glue every
# such read will be a function of `internals.jl`.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B22_G = JexpressoGlue
# Git's tree hash of each case directory in drl-amr and git's blob hash of its
# mesh file, written here and not read from the glue.
const B22_MESHES = Dict(
    "replay" => (case="advection2d_dg_insolve_native",
                 tree="4d878ee8d4880433418f6ca7766aec9f7b77d04a", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (case="advection2d_dg_insolve_walled",
                 tree="79d9f1ce792e1e7ef7110547f06173be278ec85e", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
    "channel" => (case="advection2d_dg_insolve_walled",
                  tree="79d9f1ce792e1e7ef7110547f06173be278ec85e", blob="dc462d1d17d2d52794c500a407bdec8823d45c0f"),
    "l2" => (case="advection2d_dg_insolve_l2_native",
             tree="55cb71e9f55149a38787040b4b10cf0277f7a1b7", blob="e1bdda5ee95f839b972b6fce3cadaa5732112149"),
)
const B22_MESH = get(ENV, "B22_MESH", "")
const B22_CASES = get(ENV, "B22_CASES", "")
# The tolerance of contract/checks.py, as a fraction of the domain's extent.
const B22_RTOL = 1.0e-9

b22_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b22_record(label, key, values...) = b22_line("record", label, key, values...)
b22_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")

"What `f` threw, as text, or the empty string if it returned."
function b22_thrown(f)
    try
        f()
        return ""
    catch err
        return sprint(showerror, err)
    end
end

"""
Every way element q is a face neighbor of element p, as `(axis, side, wrap)`:
axis 1 is x and 2 is y, side 0 is p's minimum side and 1 its maximum, and
`wrap` says the two touch through the periodic wrap. Along the axis,
`delta = c_q - c_p - s (h_p + h_q) / 2` is 0 for an adjacent q and `-s L` for
one across the wrap (the solver contract v2, section 5.6, M5); along the face
the two must overlap. The wrap is tried on both axes, whatever the mesh.
"""
function b22_matches(c, h, lo, hi, p, q)
    found = Tuple{Int,Int,Bool}[]
    for axis in 1:2
        t = 3 - axis
        extent = hi[axis] - lo[axis]
        tol = B22_RTOL * extent
        tolt = B22_RTOL * (hi[t] - lo[t])
        abs(c[q, t] - c[p, t]) <= abs(h[p, t] - h[q, t]) / 2 + tolt || continue
        for side in 0:1
            s = 2 * side - 1
            delta = c[q, axis] - c[p, axis] - s * (h[p, axis] + h[q, axis]) / 2
            abs(delta) <= tol && push!(found, (axis, side, false))
            abs(delta + s * extent) <= tol && push!(found, (axis, side, true))
        end
    end
    return found
end

"The face lists of the mesh the run is on, as `record` lines under `label`."
function b22_faces(label, run)
    mesh = B22_G.run_mesh(run)
    n = Int(mesh.nelem)
    levels = mesh.ad_lvl
    lo, hi = B22_G.mesh_extrema(mesh)
    xs, ys = B22_G.mesh_corners(mesh)
    c, h = B22_G.element_geometry(xs, ys)

    b22_record(label, "nelem", n)
    for level in sort!(unique(levels))
        b22_record(label, "elements_at_level", level, count(==(level), levels))
    end
    b22_record(label, "run_time", repr(run.time), "segments", run.segments, "adapts", run.adapts)
    b22_record(label, "domain", repr(lo), repr(hi))
    for name in (:dg_face_eL, :dg_face_eR, :dg_face_lfL, :dg_face_lfR, :dg_ncf_c, :dg_ncf_p, :dg_ncf_half,
                 :dg_ncf_lfc, :dg_ncf_lfp, :dg_ncfp_p, :dg_ncfp_lfp, :dg_ncfp_h1, :dg_ncfp_h2, :dg_bfac_e)
        field = getfield(mesh, name)
        b22_record(label, "list", name, typeof(field), length(field))
    end

    # sides[e, f + 1] counts the face objects that claim side f of element e,
    # f = 2 (axis - 1) + side: the contract's face, and the solver's slice less one.
    sides = zeros(Int, n, 4)
    wrapped = fill(false, n, 4)

    # --- Conforming faces ---
    eL, eR, lfL, lfR = mesh.dg_face_eL, mesh.dg_face_eR, mesh.dg_face_lfL, mesh.dg_face_lfR
    once = 0
    lf_agree = 0
    same_level = 0
    left_is_lower_id = 0
    wrap_axis = [0, 0]
    for f in eachindex(eL)
        a, b = Int(eL[f]), Int(eR[f])
        levels[a] == levels[b] && (same_level += 1)
        a < b && (left_is_lower_id += 1)
        found = b22_matches(c, h, lo, hi, a, b)
        length(found) == 1 || continue
        once += 1
        axis, side, wrap = found[1]
        fa = 2 * (axis - 1) + side
        fb = xor(fa, 1)
        (lfL[f] - 1 == fa && lfR[f] - 1 == fb) && (lf_agree += 1)
        sides[a, fa + 1] += 1
        sides[b, fb + 1] += 1
        if wrap
            wrap_axis[axis] += 1
            wrapped[a, fa + 1] = true
            wrapped[b, fb + 1] = true
        end
    end
    b22_record(label, "conforming", "faces", length(eL), "matched_once", once, "lf_agree", lf_agree,
               "same_level", same_level, "left_is_lower_id", left_is_lower_id)
    b22_record(label, "conforming_wrap", "x", wrap_axis[1], "y", wrap_axis[2])

    # --- 2:1 faces: one entry per child half ---
    child, parent, half = mesh.dg_ncf_c, mesh.dg_ncf_p, mesh.dg_ncf_half
    lfc, lfp = mesh.dg_ncf_lfc, mesh.dg_ncf_lfp
    m_once = 0
    m_lf_agree = 0
    one_level = 0
    m_wrap = [0, 0]
    # By the parent's face, 0 to 3: how many halves, and on how many the
    # solver's `half` is 2 for the lower child and 1 for the upper.
    half_seen = zeros(Int, 4)
    half_agree = zeros(Int, 4)
    entry_slot = fill(-1, length(child))
    parent_faces = Dict{Tuple{Int,Int},Vector{Int}}()
    for idx in eachindex(child)
        ch, pa = Int(child[idx]), Int(parent[idx])
        levels[ch] == levels[pa] + 1 && (one_level += 1)
        found = b22_matches(c, h, lo, hi, ch, pa)
        length(found) == 1 || continue
        m_once += 1
        axis, side, wrap = found[1]
        t = 3 - axis
        fc = 2 * (axis - 1) + side
        fp = xor(fc, 1)
        slot = c[ch, t] > c[pa, t] ? 1 : 0
        entry_slot[idx] = slot
        (lfc[idx] - 1 == fc && lfp[idx] - 1 == fp) && (m_lf_agree += 1)
        half_seen[fp + 1] += 1
        2 - half[idx] == slot && (half_agree[fp + 1] += 1)
        sides[ch, fc + 1] += 1
        row = get!(parent_faces, (pa, fp), [0, 0])
        row[slot + 1] += 1
        if wrap
            m_wrap[axis] += 1
            wrapped[ch, fc + 1] = true
            wrapped[pa, fp + 1] = true
        end
    end
    for (pa, fp) in keys(parent_faces)
        sides[pa, fp + 1] += 1
    end
    both_slots_once = count(row -> row == [1, 1], values(parent_faces))
    wrap_parent_faces = count(key -> wrapped[key[1], key[2] + 1], keys(parent_faces))
    b22_record(label, "mortar", "halves", length(child), "matched_once", m_once, "lf_agree", m_lf_agree,
               "one_level", one_level)
    b22_record(label, "mortar_wrap_halves", "x", m_wrap[1], "y", m_wrap[2])
    b22_record(label, "mortar_parent_faces", "found", length(parent_faces), "both_slots_once", both_slots_once,
               "rows", length(mesh.dg_ncfp_p), "across_the_wrap", wrap_parent_faces)
    for f in 0:3
        b22_record(label, "half_by_parent_face", f, "halves", half_seen[f + 1], "two_less_half_is_slot", half_agree[f + 1])
    end
    rows = eachindex(mesh.dg_ncfp_p)
    b22_record(label, "parent_rows", "h1_is_upper", count(r -> entry_slot[mesh.dg_ncfp_h1[r]] == 1, rows),
               "h2_is_lower", count(r -> entry_slot[mesh.dg_ncfp_h2[r]] == 0, rows))

    # --- The sides no list claims, against the domain's rim ---
    rim = [0, 0]
    empty_on_rim = [0, 0]
    empty_off_rim = 0
    for e in 1:n, f in 0:3
        axis = div(f, 2) + 1
        side = f % 2
        s = 2 * side - 1
        corner = side == 1 ? hi[axis] : lo[axis]
        on = abs(c[e, axis] + s * h[e, axis] / 2 - corner) <= B22_RTOL * (hi[axis] - lo[axis])
        on && (rim[axis] += 1)
        sides[e, f + 1] == 0 || continue
        on ? (empty_on_rim[axis] += 1) : (empty_off_rim += 1)
    end
    b22_record(label, "sides", "all", 4 * n, "claimed_once", count(==(1), sides), "unclaimed", count(==(0), sides),
               "claimed_more", count(>(1), sides))
    b22_record(label, "rim_sides", "x", rim[1], "y", rim[2])
    b22_record(label, "unclaimed_on_rim", "x", empty_on_rim[1], "y", empty_on_rim[2], "off_rim", empty_off_rim)
    tags = String[tag === nothing ? "" : String(tag) for tag in mesh.bdy_edge_type]
    b22_record(label, "boundary_edges", "rows", size(mesh.poin_in_bdy_edge, 1), "tags", length(tags),
               "distinct", join(sort!(unique(tags)), ","), "flux_rows", length(mesh.dg_bfac_e))

    # --- What a neighbor array built from these lists would hold ---
    b22_record(label, "predicted", "entries", 2 * once + 2 * m_once, "empty_faces", count(==(0), sides),
               "faces_with_two", both_slots_once, "wrap_flags", count(wrapped))

    # --- The state as B2.1 reads it: the first real walls for `periodic` ---
    periodic = Ref("")
    text = b22_thrown(() -> (periodic[] = repr(B22_G.mesh_state(run).periodic)))
    b22_record(label, "mesh_state_periodic", isempty(text) ? periodic[] : string("threw: ", b22_oneline(text)))

    # --- The elements that are all four children of one parent cell ---
    groups = Dict{Tuple{Int,Int,Int},Int}()
    for e in 1:n
        levels[e] >= 1 || continue
        cellx = round(Int, (c[e, 1] - lo[1]) / h[e, 1] - 0.5)
        celly = round(Int, (c[e, 2] - lo[2]) / h[e, 2] - 0.5)
        key = (Int(levels[e]), div(cellx, 2), div(celly, 2))
        groups[key] = get(groups, key, 0) + 1
    end
    b22_record(label, "elements_in_complete_families", 4 * count(==(4), values(groups)),
               "parent_cells_with_fewer_than_four", count(<(4), values(groups)))
    return nothing
end

function b22_main()
    spec = B22_MESHES[B22_MESH]
    directory = joinpath(B22_CASES, spec.case)
    case = B22_G.load_case(directory; equations="AdvDiff", expected_tree=spec.tree, expected_mesh_blob=spec.blob)
    b22_record("process", "output_dir", abspath(case.output_dir))
    b22_record("process", "mesh_file", case.mesh_file)
    text = b22_thrown(() -> B22_G.check_run_deck(case.inputs))
    b22_record("process", "check_run_deck", isempty(text) ? "passes" : string("threw: ", b22_oneline(text)))
    for key in (:tend, :Δt, :amr_freq, :amr_max_level, :lamr, :lpreadapt)
        b22_record("process", "input", repr(key), repr(case.inputs[key]))
    end
    built = B22_G.build_mesh(case)
    run = B22_G.start_run(built)
    b22_faces("start", run)
    while true
        B22_G.advance!(run)
        B22_G.finished(run) && break
        B22_G.adapt!(run, B22_G.case_flags(run))
        b22_faces("adapt $(run.adapts)", run)
    end
    b22_record("end", "run_time", repr(run.time), "segments", run.segments, "adapts", run.adapts)
    for (key, value) in B22_G.run_summary(run)
        b22_record("end", "summary", key, value)
    end
    return nothing
end

b22_record("process", "julia", VERSION)
b22_record("process", "cwd", pwd())
b22_record("process", "active_project", Base.active_project())
b22_record("process", "mesh", B22_MESH)
b22_record("process", "cases", B22_CASES)
for variable in ("INSOLVE_TEND", "INSOLVE_DT_OUT", "INSOLVE_SCRIPT", "WALL_MESH", "WALL_PREADAPT", "WALL_LAMR",
                 "WALL_STATIC", "WALL_GRID_ONLY", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b22_record("process", "env", variable, get(ENV, variable, "(unset)"))
end
haskey(B22_MESHES, B22_MESH) || error("B22_MESH must be one of replay, walled, channel, l2; it is \"$B22_MESH\"")
isdir(B22_CASES) || error("B22_CASES is not a directory: \"$B22_CASES\"")
b22_main()
b22_line("sequence_done")

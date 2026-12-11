# Bridge B3.1, controls: what the glue's `adapt!` does with flags handed to it
# at an episode's start, read before `apply_marks` is designed.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path. The
# process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# It uses the glue as B2.4 left it and bypasses nothing: every episode is a
# `reset_run`, and every adapt is `adapt!` with a `Vector{Cint}` made here, in
# the solver's vocabulary (0 nothing, 1 refine, 2 coarsen). No adapt follows an
# `advance!`: each one is made at the episode's initial time.
#
# B31_LEG chooses what runs, and B31_CASES is the bank's `cases` directory:
#
#   bridge   the bridge's own case, `advection2d_dg_bridge` (base mesh at level
#            0, the deck's maximum level 3), on the mesh B31_MESH names:
#            `periodic`, `walled` or `channel`. Three episodes:
#              A  two adapts whose flags all say nothing
#              C  one element refined; then a coarsen flag on a level-0
#                 element; then on one, two, three and all four members of
#                 the family the refine made
#              B  the element that holds one fixed point refined four times in
#                 a row: to levels 1, 2 and 3, and once more at level 3, which
#                 is the deck's maximum
#   level1   `advection2d_dg_insolve_native` (preadapted, the deck's maximum
#            level 1), started once by `start_run`: one refine flag on an
#            element that is already at level 1
#
# At each adapt it records the flags, each flagged element with its level and
# the state's two masks for it, whether `adapt!` returned or threw, its time
# and its full collections, whether the flags vector was written, the run's
# summary before and after (count, finest level, levels against sizes, mass,
# the solution's hash), the mass's change, the levels' histogram, whether
# `mesh_state` accepts the new mesh and what it counts there, and what became
# of each flagged element, read from the centroids and sizes on both sides.
#
# Every line is a `record`: a control observes and declares nothing.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B31_G = JexpressoGlue
# Each mesh file's name and git's blob hash of it, and git's tree hash of the
# bridge's case, written here and not read from the glue.
const B31_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
    "channel" => (file="gate2d_4x4_channel_native.msh", blob="dc462d1d17d2d52794c500a407bdec8823d45c0f"),
)
const B31_BRIDGE_CASE = "advection2d_dg_bridge"
const B31_BRIDGE_TREE = "21975615b8eb336ce32e3a6f055ebdf9e22c6b7f"
const B31_LEVEL1_CASE = "advection2d_dg_insolve_native"
const B31_LEG = get(ENV, "B31_LEG", "")
const B31_MESH = get(ENV, "B31_MESH", "")
const B31_CASES = get(ENV, "B31_CASES", "")
# The fixed point of episode B and the level-0 element of episode C, as
# fractions of the domain. Neither lies on an element's side at any level
# through 5.
const B31_POINT = (0.26, 0.26)
const B31_OTHER = (0.76, 0.76)
const B31_SUMMARY_KEYS = ("time", "nelem", "finest level", "levels match sizes", "mass", "hash of solution")

b31_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b31_record(label, key, values...) = b31_line("record", label, key, values...)
b31_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b31_hash(value) = string(hash(value); base=16)

"What `f` threw, as one line of text, or the empty string if it returned."
function b31_thrown(f)
    try
        f()
        return ""
    catch err
        return b31_oneline(sprint(showerror, err))
    end
end

"The contract's state of a run, or `nothing` with a record of what `mesh_state` threw."
function b31_state(label, run)
    try
        return B31_G.mesh_state(run)
    catch err
        b31_record(label, "mesh_state", "threw", b31_oneline(sprint(showerror, err)))
        return nothing
    end
end

"The one element of a state that holds the point at fractions `at` of the domain: a 1-based index."
function b31_containing(state, at)
    x = state.domain_lo[1] + at[1] * (state.domain_hi[1] - state.domain_lo[1])
    y = state.domain_lo[2] + at[2] * (state.domain_hi[2] - state.domain_lo[2])
    found = [e for e in 1:state.n_active
             if abs(state.centroid[e, 1] - x) < state.h[e, 1] / 2 && abs(state.centroid[e, 2] - y) < state.h[e, 2] / 2]
    length(found) == 1 || error("$(length(found)) elements hold the point ($x, $y); the control expects one.")
    return found[1]
end

"""
What became of element `p` of `before` on the mesh of `after`, read from the
centroids and sizes alone: `held` if an element of the same center and size is
there, `coarsened` if a larger one holds its center, `refined into k` if k
smaller ones lie inside it, and the three counts otherwise.
"""
function b31_fate(before, p, after)
    cx, cy = before.centroid[p, 1], before.centroid[p, 2]
    hx, hy = before.h[p, 1], before.h[p, 2]
    tolx = 1.0e-9 * (before.domain_hi[1] - before.domain_lo[1])
    toly = 1.0e-9 * (before.domain_hi[2] - before.domain_lo[2])
    same = 0
    smaller = 0
    larger = 0
    for q in 1:after.n_active
        dx = abs(after.centroid[q, 1] - cx)
        dy = abs(after.centroid[q, 2] - cy)
        qx, qy = after.h[q, 1], after.h[q, 2]
        if dx <= tolx && dy <= toly && abs(qx - hx) <= tolx && abs(qy - hy) <= toly
            same += 1
        elseif qx < hx - tolx && dx < hx / 2 && dy < hy / 2
            smaller += 1
        elseif qx > hx + tolx && dx < qx / 2 && dy < qy / 2
            larger += 1
        end
    end
    (same, smaller, larger) == (1, 0, 0) && return "held"
    (same, smaller, larger) == (0, 0, 1) && return "coarsened"
    (same, larger) == (0, 0) && smaller > 0 && return string("refined into ", smaller)
    return string("same ", same, " smaller ", smaller, " larger ", larger)
end

"The levels of the mesh a run is on, as `record` lines: how many elements at each."
function b31_levels(label, run)
    levels = B31_G.mesh_levels(B31_G.run_mesh(run))
    for level in sort!(unique(levels))
        b31_record(label, "elements_at_level", level, count(==(level), levels))
    end
    return nothing
end

"What a state counts, as `record` lines."
function b31_counts(label, state)
    b31_record(label, "state", "n_active", state.n_active, "max_level", state.max_level,
               "finest", maximum(state.level), "mesh_epoch", state.mesh_epoch, "time", repr(state.time),
               "dt_stable", repr(state.dt_stable))
    b31_record(label, "neighbors", "entries", count(>=(0), state.neighbors),
               "sides_with_none", count(==(-1), view(state.neighbors, :, :, 1)),
               "sides_with_two", count(>=(0), view(state.neighbors, :, :, 2)),
               "wrap_flags", count(state.neighbor_wrap))
    b31_record(label, "family", "entries", count(>=(0), state.family), "can_coarsen", count(state.can_coarsen),
               "can_refine", count(state.can_refine), "above_max_level", count(>(state.max_level), state.level))
    return nothing
end

"""
One adapt of a run at its present time: flags 1 at `refine` and 2 at `coarsen`
(1-based elements of the run's present mesh), 0 elsewhere. Returns the state
after it, or `nothing` when the state before could not be read, `adapt!` threw
or `mesh_state` refused the new mesh.
"""
function b31_adapt(label, run, refine::Vector{Int}, coarsen::Vector{Int})
    before = b31_state(label, run)
    before === nothing && return nothing
    n = before.n_active
    flags = zeros(Cint, n)
    for p in refine
        flags[p] = 1
    end
    for p in coarsen
        flags[p] = 2
    end
    kept = copy(flags)
    b31_record(label, "flags", "refine", count(==(1), flags), "coarsen", count(==(2), flags), "of", n)
    flagged = vcat(refine, coarsen)
    for p in flagged
        b31_record(label, "flagged", flags[p] == 1 ? "refine" : "coarsen", "element", p, "level", before.level[p],
                   "centroid", repr(before.centroid[p, :]), "can_refine", before.can_refine[p],
                   "can_coarsen", before.can_coarsen[p])
    end
    summary_before = Dict(B31_G.run_summary(run))

    sweeps = Base.gc_num().full_sweep
    started = time()
    thrown = b31_thrown(() -> B31_G.adapt!(run, flags))
    seconds = time() - started
    b31_record(label, "adapt", thrown == "" ? "returned" : "threw", thrown, "seconds", repr(seconds),
               "full_collections", Base.gc_num().full_sweep - sweeps)
    b31_record(label, "flags_vector_unchanged", flags == kept)
    b31_record(label, "run", "time", repr(run.time), "tspan", repr(run.prob.tspan), "adapts", run.adapts,
               "segments", run.segments, "glue_epoch", B31_G.mesh_epoch())
    thrown == "" || return nothing

    summary_after = Dict(B31_G.run_summary(run))
    for key in B31_SUMMARY_KEYS
        b31_record(label, "summary", key, get(summary_before, key, "(absent)"), get(summary_after, key, "(absent)"))
    end
    mass_before = tryparse(Float64, get(summary_before, "mass", ""))
    mass_after = tryparse(Float64, get(summary_after, "mass", ""))
    if mass_before !== nothing && mass_after !== nothing
        b31_record(label, "mass_change", repr(mass_after - mass_before), "relative",
                   repr((mass_after - mass_before) / mass_before))
    end
    b31_levels(label, run)

    after = b31_state(label, run)
    after === nothing && return nothing
    b31_counts(label, after)
    for p in flagged
        b31_record(label, "fate", flags[p] == 1 ? "refine" : "coarsen", "element", p, b31_fate(before, p, after))
    end
    changed = count(p -> b31_fate(before, p, after) != "held", 1:n)
    b31_record(label, "elements_not_held", changed, "of", n, "flagged", length(flagged))
    return after
end

"The first state of an episode, with its counts as `record` lines, or `nothing`."
function b31_first(label, run)
    state = b31_state(label, run)
    state === nothing && return nothing
    b31_counts(label, state)
    b31_levels(label, run)
    for (key, value) in B31_G.run_summary(run)
        b31_record(label, "summary_at_start", key, value)
    end
    return state
end

function b31_bridge()
    spec = B31_MESHES[B31_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B31_CASES, B31_BRIDGE_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_BRIDGE_TREE,
                           expected_mesh_blob=spec.blob)
    inputs = case.inputs
    deck_freq = inputs[:amr_freq]
    b31_record("process", "output_dir", abspath(case.output_dir))
    b31_record("process", "mesh_file", case.mesh_file)
    for key in (:amr_freq, :amr_max_level, :lamr, :lpreadapt, :tinit, :tend, :Δt)
        b31_record("process", "input", repr(key), haskey(inputs, key) ? repr(inputs[key]) : "(absent)")
    end
    built = B31_G.build_mesh(case)
    B31_G.start_run(built)

    # --- Episode A: two adapts whose flags all say nothing ---
    run = B31_G.reset_run(case; amr_freq=deck_freq)
    if b31_first("A start", run) !== nothing
        b31_adapt("A nothing 1", run, Int[], Int[]) === nothing ||
            b31_adapt("A nothing 2", run, Int[], Int[])
    end

    # --- Episode C: a refine, then coarsen flags that ask for less than a family ---
    run = B31_G.reset_run(case; amr_freq=deck_freq)
    state = b31_first("C start", run)
    if state !== nothing
        state = b31_adapt("C refine one", run, [b31_containing(state, B31_POINT)], Int[])
    end
    if state !== nothing
        state = b31_adapt("C coarsen at level 0", run, Int[], [b31_containing(state, B31_OTHER)])
    end
    for k in 1:4
        state === nothing && break
        members = findall(==(1), state.level)
        if length(members) < k
            b31_record("C coarsen $k of a family", "skipped", "elements_at_level_1", length(members))
            break
        end
        state = b31_adapt("C coarsen $k of a family", run, Int[], members[1:k])
    end

    # --- Episode B: the element at one point refined four times in a row ---
    run = B31_G.reset_run(case; amr_freq=deck_freq)
    state = b31_first("B start", run)
    for step in 1:4
        state === nothing && break
        e = b31_containing(state, B31_POINT)
        state = b31_adapt("B refine $step from level $(state.level[e])", run, [e], Int[])
    end
    b31_record("end", "glue_epoch", B31_G.mesh_epoch())
    b31_record("end", "case_tree_after", B31_G.case_tree(directory))
    return nothing
end

function b31_level1()
    directory = joinpath(B31_CASES, B31_LEVEL1_CASE)
    b31_record("process", "case_tree_before", B31_G.case_tree(directory))
    case = B31_G.load_case(directory; equations="AdvDiff")
    inputs = case.inputs
    b31_record("process", "output_dir", abspath(case.output_dir))
    b31_record("process", "mesh_file", case.mesh_file)
    for key in (:amr_freq, :amr_max_level, :lamr, :lpreadapt, :preadapt_max_level, :tinit, :tend, :Δt)
        b31_record("process", "input", repr(key), haskey(inputs, key) ? repr(inputs[key]) : "(absent)")
    end
    built = B31_G.build_mesh(case)
    run = B31_G.start_run(built)
    state = b31_first("L start", run)
    if state !== nothing
        e = findfirst(==(1), state.level)
        if e === nothing
            b31_record("L refine at the deck's maximum", "skipped", "no element at level 1")
        else
            b31_adapt("L refine at the deck's maximum", run, [e], Int[])
        end
    end
    b31_record("end", "case_tree_after", B31_G.case_tree(directory))
    return nothing
end

b31_record("process", "julia", VERSION)
b31_record("process", "cwd", pwd())
b31_record("process", "active_project", Base.active_project())
b31_record("process", "leg", B31_LEG)
b31_record("process", "mesh", B31_MESH)
b31_record("process", "cases", B31_CASES)
for variable in ("BRIDGE_MESH", "INSOLVE_TEND", "INSOLVE_DT_OUT", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b31_record("process", "env", variable, get(ENV, variable, "(unset)"))
end
B31_LEG in ("bridge", "level1") || error("B31_LEG must be bridge or level1; it is \"$B31_LEG\"")
if B31_LEG == "bridge"
    haskey(B31_MESHES, B31_MESH) || error("B31_MESH must be one of periodic, walled, channel; it is \"$B31_MESH\"")
    isdir(joinpath(B31_CASES, B31_BRIDGE_CASE)) || error("B31_CASES holds no $B31_BRIDGE_CASE: \"$B31_CASES\"")
    b31_bridge()
else
    isdir(joinpath(B31_CASES, B31_LEVEL1_CASE)) || error("B31_CASES holds no $B31_LEVEL1_CASE: \"$B31_CASES\"")
    b31_level1()
end
b31_line("sequence_done")

# Bridge B4.1, controls: what GridapP4est's forest-only call does to the forest
# a run holds and what it hands back, read before `dry_run` is designed.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path. The
# process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# It uses the glue as B3.4 left it and changes nothing in it. Every episode is
# a `reset_run` and every real round is the glue's `apply_marks`. Before each
# real round the control makes the forest-only call by hand, on the model the
# run holds, with the flags that round would hand to the solver:
#
#   `GridapP4est._refine_coarsen_balance!(model, flags)` and then
#   `GridapP4est.pXest_destroy` on the forest it returns.
#
# B41_MESH names the mesh of the bridge's own case, `advection2d_dg_bridge`
# (`periodic` or `walled`, both 4 by 4 at a maximum level of 3), and B41_CASES
# is the bank's `cases` directory. The episodes and the marks are B3.2's
# control's (`bridge_b3/b32_controls.jl`), so every count has a pin.
#
# This file reads forest pointers, which the glue's own files never do outside
# `internals.jl`. Every read is made while the model is held, under
# `GC.@preserve`. It never reads through a forest's `user_pointer`, and it
# never reads a forest after destroying it. A read through a bad pointer ends
# the process with no message: the log then stops at its last line.
#
# Expected, written before any run:
#
#   E1  `map` over `model.dmodel.models` gives an `MPIArray` of vectors whose
#       one item is the very vector handed in.
#   E2  The call returns a non-null `Ptr{p4est_t}` that is not the held
#       forest's pointer, and the held model's pointer is the one it was.
#   E3  At each of the seventeen rounds the returned forest has B3.2's count:
#       A 16, 19, 19, 19, 16; B 19, 31, 43, 43; C 64, 67; D 64, 67, 79;
#       E 64, 67, 67. The flags written back, read as marks, differ from the
#       round's marks at 0, 0, 1, 3, 0; 0, 3, 3, 1; 0, 4; 0, 0, 6; 0, 3, 0
#       elements. They equal what `walk_levels` reads from the old state's
#       levels and the returned forest's leaf levels. The count is the old
#       count plus 3 for each refine flag and less 3 for each four coarsen
#       flags, and the coarsen flags come in fours.
#   E4  The real round that follows gives the predicted count, and its
#       report's `realized` equals the prediction, at all seventeen. In
#       episodes A and B the solution's hash is B3.1's.
#   E5  With flags that are not filtered: a coarsen flag on a level-0 element
#       predicts 19 elements and writes back no flag; a refine flag on the
#       level-3 element predicts 55 elements with four refine flags. The
#       forest call applies no maximum level.
#   E6  After every call nothing the run holds has moved: the run's problem,
#       model and solution vector are the same objects; its time, segments,
#       adapts and the epoch are the same; the state's twelve arrays and ten
#       globals, the solution, the node coordinates and the mass matrix are
#       bit for bit what they were; `run_summary` prints the same text; the
#       held forest's pointer, its leaves, p4est's checksum of it and its
#       revision counter are the same.
#   E7  What the call does write on the held forest: its `user_pointer` is
#       then the address of the flags vector, and its quadrants' payload is
#       the flags that were asked for. Less sure, from p4est's header and not
#       from a run: before any call, after a reset and after an adapt, the
#       held forest's data size is already 4 bytes and its `user_pointer` is
#       already not null, left by the adapt that built it.
#   E8  Three hundred calls in a row with the same flags give the same count
#       and the same flags each time, and E6 holds after the last and after a
#       forced collection.
#
# Every line is a `record`: a control observes and declares nothing. No time
# printed here is a signal.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B41_G = JexpressoGlue
const B41_GP = Jexpresso.GridapP4est
const B41_P = Jexpresso.P4est_wrapper
const B41_PA = Jexpresso.PartitionedArrays
# Each mesh file's name and git's blob hash of it, and git's tree hash of the
# bridge's case, written here and not read from the glue.
const B41_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
)
const B41_CASE = "advection2d_dg_bridge"
const B41_TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
const B41_MESH = get(ENV, "B41_MESH", "")
const B41_CASES = get(ENV, "B41_CASES", "")
# Addresses, as fractions of the domain: B3.2's control's.
const B41_POINT = (0.26, 0.26)
const B41_OTHER = (0.76, 0.76)
const B41_INNER = ((0.3125, 0.3125), (0.4375, 0.3125), (0.3125, 0.4375), (0.4375, 0.4375))
const B41_CORNER = ((0.0625, 0.0625), (0.1875, 0.0625), (0.0625, 0.1875), (0.1875, 0.1875))
# The solution's hash after a round of episodes A and B, from B3.1's evidence
# (recipes section 8.29): the base mesh, one refine, the family merged again,
# level 2 and level 3.
const B41_HASHES = Dict(
    "periodic" => (base="fdb1360e50f68aab", one="72e67fe62d94429b", merged="e3ae1f0f5c9ffc04",
                   two="2470b61847653b3d", three="308aca41206acc62"),
    "walled" => (base="52ca43e34c1e8797", one="338ec60a09e1a60a", merged="715a3f1d16982a2f",
                 two="35b6fb2971e29354", three="73dadba6dd813e9b"),
)
const B41_HASH_AT = Dict(
    "A hold" => :base, "A refine" => :one, "A coarsen0" => :one, "A three" => :one, "A four" => :merged,
    "B chain1" => :one, "B chain2" => :two, "B chain3" => :three, "B max" => :three,
)
const B41_ARRAYS = (:level, :neighbors, :neighbor_wrap, :family, :can_refine, :can_coarsen, :centroid, :h,
                    :attributes, :domain_lo, :domain_hi, :periodic)
const B41_GLOBALS = (:n_active, :ndim, :nvar, :max_level, :mesh_epoch, :time, :interval_T, :dt_base, :amr_freq,
                     :dt_stable)
const B41_REPEATS = 300

b41_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b41_record(label, key, values...) = b41_line("record", label, key, values...)
b41_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")

"What `f` returned and the empty string, or `nothing` and what it threw as one line."
function b41_try(f)
    try
        return f(), ""
    catch err
        return nothing, b41_oneline(sprint(showerror, err))
    end
end

"Whether two arrays have one size and pairwise the same bits."
b41_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))

"The one element of a state that holds the point at fractions `at` of the domain: a 1-based index."
function b41_containing(state, at)
    x = state.domain_lo[1] + at[1] * (state.domain_hi[1] - state.domain_lo[1])
    y = state.domain_lo[2] + at[2] * (state.domain_hi[2] - state.domain_lo[2])
    found = [e for e in 1:state.n_active
             if abs(state.centroid[e, 1] - x) < state.h[e, 1] / 2 && abs(state.centroid[e, 2] - y) < state.h[e, 2] / 2]
    length(found) == 1 || error("$(length(found)) elements hold the point ($x, $y); the control expects one.")
    return found[1]
end

"A round of marks: `everywhere` on every element, then each `address => mark`."
function b41_marks(state, everywhere, where_marks...)
    marks = fill(Int8(everywhere), state.n_active)
    for (address, mark) in where_marks
        marks[b41_containing(state, address)] = mark
    end
    return marks
end

"The solver's flags 0, 1 and 2 as the contract's marks 0, 1 and -1, in a fresh vector."
function b41_as_marks(flags)
    out = Vector{Int8}(undef, length(flags))
    for (e, flag) in enumerate(flags)
        out[e] = flag == 0 ? Int8(0) : flag == 1 ? Int8(1) : flag == 2 ? Int8(-1) :
                 error("Flag $e is $flag after the call; the solver's flags are 0, 1 and 2.")
    end
    return out
end

# --- A forest, read through its pointer ----------------------------------------------
# The caller holds the model, or has not yet destroyed the forest, for the
# whole of each call.

"Every leaf's level in p4est's order, tree by tree: the walk of the glue's `forest_leaves`."
function b41_levels(ptr)
    forest = unsafe_load(ptr)
    levels = Int32[]
    for t in Int(forest.first_local_tree):Int(forest.last_local_tree)
        tree = unsafe_load(B41_P.p4est_tree_array_index(forest.trees, t))
        for i in 0:Int(tree.quadrants.elem_count)-1
            leaf = unsafe_load(B41_P.p4est_quadrant_array_index(tree.quadrants, i))
            push!(levels, Int32(leaf.level))
        end
    end
    return levels
end

"""
Every leaf's payload as a `Cint`, in p4est's order, or `nothing` when the
forest's data size is not that of a `Cint` or a leaf holds no payload. It
reads each quadrant's own data and never the forest's `user_pointer`.
"""
function b41_payload(ptr)
    forest = unsafe_load(ptr)
    forest.data_size == sizeof(Cint) || return nothing
    payload = Cint[]
    for t in Int(forest.first_local_tree):Int(forest.last_local_tree)
        tree = unsafe_load(B41_P.p4est_tree_array_index(forest.trees, t))
        for i in 0:Int(tree.quadrants.elem_count)-1
            leaf = unsafe_load(B41_P.p4est_quadrant_array_index(tree.quadrants, i))
            data = leaf.p.user_data
            data == C_NULL && return nothing
            push!(payload, unsafe_load(Ptr{Cint}(data)))
        end
    end
    return payload
end

b41_tally(::Nothing) = "none"
b41_tally(v) = string("nothing ", count(==(0), v), " refine ", count(==(1), v), " coarsen ", count(==(2), v),
                      " other ", count(x -> !(0 <= x <= 2), v))

"What the forest the run holds carries besides its leaves, as one record."
function b41_facts(label, run)
    model = run.partitioned_model
    facts, thrown = b41_try() do
        GC.@preserve model begin
            ptr = model.ptr_pXest
            forest = unsafe_load(ptr)
            (data_size=Int(forest.data_size), null=forest.user_pointer == C_NULL, revision=Int(forest.revision),
             quadrants=Int(forest.local_num_quadrants), payload=b41_tally(b41_payload(ptr)))
        end
    end
    if facts === nothing
        b41_record(label, "held_forest", "threw", thrown)
    else
        b41_record(label, "held_forest", "data_size", facts.data_size, "user_pointer_is_null", facts.null,
                   "revision", facts.revision, "quadrants", facts.quadrants, "payload", facts.payload)
    end
    return nothing
end

# --- Everything a call must leave alone -----------------------------------------------

"What the run holds now, with copies of what could be written in place."
function b41_snap(run)
    model = run.partitioned_model
    params = run.prob.p
    ptr = model.ptr_pXest
    forest, checksum = GC.@preserve model (unsafe_load(ptr), B41_P.p4est_checksum(ptr))
    return (
        ids=(objectid(run.prob), objectid(model), objectid(run.u)),
        counters=(run.time, run.segments, run.adapts, B41_G.mesh_epoch()),
        tspan=(run.prob.tspan[1], run.prob.tspan[2]),
        state=B41_G.mesh_state(run),
        summary=join((string(key, "=", value) for (key, value) in B41_G.run_summary(run)), ";"),
        u=copy(run.u),
        coords=copy(params.mesh.coords),
        M=copy(params.M),
        ptr=ptr,
        checksum=checksum,
        leaves=B41_G.forest_leaves(model),
        revision=Int(forest.revision),
        data_size=Int(forest.data_size),
        user_pointer=forest.user_pointer,
    )
end

"Two snapshots compared, as two records. Returns whether everything of E6 is the same."
function b41_same(label, a, b)
    arrays = count(name -> b41_bits(getfield(a.state, name), getfield(b.state, name)), B41_ARRAYS)
    globals = count(name -> getfield(a.state, name) === getfield(b.state, name), B41_GLOBALS)
    checks = (
        "run_objects" => a.ids == b.ids,
        "counters" => a.counters == b.counters,
        "tspan" => a.tspan == b.tspan,
        "state_arrays" => arrays == length(B41_ARRAYS),
        "state_globals" => globals == length(B41_GLOBALS),
        "summary" => a.summary == b.summary,
        "u_bits" => b41_bits(a.u, b.u),
        "coords_bits" => b41_bits(a.coords, b.coords),
        "M_bits" => b41_bits(a.M, b.M),
        "forest_pointer" => a.ptr == b.ptr,
        "checksum" => a.checksum == b.checksum,
        "leaves" => a.leaves == b.leaves,
        "revision" => a.revision == b.revision,
    )
    whole = all(last, checks)
    b41_record(label, "unchanged", whole, Iterators.flatten(checks)...)
    b41_record(label, "held_forest_written", "data_size", a.data_size, b.data_size, "user_pointer_moved",
               a.user_pointer != b.user_pointer, "checksum", string(b.checksum; base=16))
    return whole
end

# --- The forest-only call, by hand ----------------------------------------------------

"""
    b41_dry(label, run, flags; quiet=false)

Make the forest-only call on the model the run holds, with `flags`, and
destroy the forest it returns. `flags` is written by the call: afterward it
holds the realized flags. Returns the returned forest's count and, unless
`quiet`, its leaf levels and checksum, read before it is destroyed. With
`quiet` it prints nothing and reads nothing but the count.
"""
function b41_dry(label, run, flags::Vector{Cint}; quiet::Bool=false)
    model = run.partitioned_model
    asked = copy(flags)
    wrapped = map(_ -> flags, model.dmodel.models)
    quiet || b41_record(label, "flags_array", string(nameof(typeof(wrapped))), "is_mpi_array_of_vectors",
                        wrapped isa B41_PA.MPIArray{<:Vector}, "holds_our_vector", wrapped.item_ref[] === flags)
    held = model.ptr_pXest
    result = GC.@preserve model flags wrapped begin
        fresh = B41_GP._refine_coarsen_balance!(model, wrapped)
        (fresh isa Ptr{B41_P.p4est_t} && fresh != C_NULL) ||
            error("The call returned a $(typeof(fresh)), or a null pointer.")
        try
            n_new = Int(unsafe_load(fresh).local_num_quadrants)
            if quiet
                (n_new=n_new, levels=Int32[], checksum=UInt32(0), apart=fresh != held, ours=true, payload=true)
            else
                held_now = unsafe_load(held)
                (n_new=n_new, levels=b41_levels(fresh), checksum=B41_P.p4est_checksum(fresh), apart=fresh != held,
                 ours=held_now.user_pointer == Ptr{Cvoid}(pointer(flags)),
                 payload=b41_try(() -> b41_payload(held))[1] == asked)
            end
        finally
            B41_GP.pXest_destroy(model.pXest_type, fresh)
        end
    end
    if !quiet
        b41_record(label, "returned", "a_live_p4est_pointer", true, "not_the_held_forest", result.apart,
                   "held_pointer_as_it_was", model.ptr_pXest == held, "count", result.n_new,
                   "checksum", string(result.checksum; base=16))
        b41_record(label, "held_after_call", "user_pointer_is_our_vector", result.ours,
                   "payload_is_the_flags_asked", result.payload)
    end
    return result
end

"""
One round: the forest-only call with the flags the round would hand over, every
comparison, the same call with unfiltered flags where those differ, and then
the real round. Returns the state after it, or `nothing` when a call threw.
"""
function b41_round(label, run, marks::Vector{Int8}, expected::Int, departures::Int; raw_expected=nothing)
    before = B41_G.mesh_state(run)
    raw = B41_G.solver_flags(marks, before.n_active)
    flags = B41_G.eligible_flags(raw, before.can_refine, before.can_coarsen)
    asked = copy(flags)
    b41_record(label, "marks", "refine", count(==(1), marks), "coarsen", count(==(-1), marks), "of", length(marks),
               "flags_refine", count(==(1), asked), "flags_coarsen", count(==(2), asked))

    # The call, between two snapshots.
    snap0 = b41_snap(run)
    began = time_ns()
    out, thrown = b41_try(() -> b41_dry(label, run, flags))
    seconds = (time_ns() - began) / 1.0e9
    out === nothing && (b41_record(label, "call", "threw", thrown); return nothing)
    b41_record(label, "call_seconds_not_a_signal", repr(seconds))
    b41_same(label, snap0, b41_snap(run))

    # What it predicts.
    predicted, thrown = b41_try(() -> b41_as_marks(flags))
    predicted === nothing && (b41_record(label, "flags_written", "threw", thrown); return nothing)
    refines, coarsens = count(==(1), flags), count(==(2), flags)
    b41_record(label, "predicted", "count", out.n_new, "expected", expected, "as_expected", out.n_new == expected,
               "hold", count(==(0), predicted), "refine", refines, "coarsen", coarsens)
    b41_record(label, "count_identity", out.n_new == before.n_active + 3 * refines - 3 * div(coarsens, 4),
               "coarsens_in_fours", coarsens % 4 == 0)
    differing = count(p -> predicted[p] != marks[p], 1:before.n_active)
    b41_record(label, "predicted_differs_from_marks", differing, "expected", departures,
               "as_expected", differing == departures)
    walked, thrown = b41_try(() -> B41_G.walk_levels(before.level, before.family, out.levels))
    if walked === nothing
        b41_record(label, "walk_levels_on_the_returned_forest", "threw", thrown)
    else
        b41_record(label, "walk_levels_on_the_returned_forest", "equals_flags_written", walked[1] == predicted)
    end

    # The same call with flags that were not filtered, where they differ.
    if raw != asked
        unfiltered = copy(raw)
        snap1 = b41_snap(run)
        out_raw, thrown = b41_try(() -> b41_dry(label * " raw", run, unfiltered))
        if out_raw === nothing
            b41_record(label * " raw", "call", "threw", thrown)
        else
            b41_same(label * " raw", snap1, b41_snap(run))
            b41_record(label * " raw", "predicted", "count", out_raw.n_new, "expected", raw_expected,
                       "as_expected", out_raw.n_new == raw_expected, "refine", count(==(1), unfiltered),
                       "coarsen", count(==(2), unfiltered), "finest_level", maximum(out_raw.levels))
        end
    end

    # The real round.
    _, thrown = b41_try(() -> B41_G.apply_marks(run, marks))
    thrown == "" || (b41_record(label, "apply_marks", "threw", thrown); return nothing)
    after = B41_G.mesh_state(run)
    report, thrown = b41_try(() -> B41_G.adapt_report(before, after))
    agrees = report === nothing ? string("threw ", thrown) : report.realized == predicted
    b41_record(label, "real_round", "count", after.n_active, "equals_predicted", after.n_active == out.n_new,
               "realized_equals_predicted", agrees, "epoch", before.mesh_epoch, after.mesh_epoch)
    readings = Dict(B41_G.run_summary(run))
    pinned = haskey(B41_HASH_AT, label) ? getfield(B41_HASHES[B41_MESH], B41_HASH_AT[label]) : "(no pin)"
    b41_record(label, "solution", "mass", readings["mass"], "hash", readings["hash of solution"], "b31_hash", pinned,
               "equals_b31", pinned == "(no pin)" ? "(no pin)" : readings["hash of solution"] == pinned)
    b41_facts(label, run)
    return after
end

"The same call `B41_REPEATS` times, then a forced collection, with E6 judged after each."
function b41_repeat(label, run, marks::Vector{Int8})
    before = B41_G.mesh_state(run)
    template = B41_G.eligible_flags(B41_G.solver_flags(marks, before.n_active), before.can_refine, before.can_coarsen)
    snap0 = b41_snap(run)
    reference = copy(template)
    wanted = b41_dry(label, run, reference).n_new
    rss0 = Sys.maxrss()
    same = 0
    seconds = Float64[]
    for _ in 1:B41_REPEATS
        flags = copy(template)
        began = time_ns()
        n_new = b41_dry(label, run, flags; quiet=true).n_new
        push!(seconds, (time_ns() - began) / 1.0e9)
        same += n_new == wanted && flags == reference
    end
    ordered = sort(seconds)
    b41_record(label, "repeats", B41_REPEATS, "same_count_and_flags", same, "count", wanted)
    b41_record(label, "repeat_seconds_not_a_signal", "least", repr(ordered[1]), "middle",
               repr(ordered[div(length(ordered) + 1, 2)]), "most", repr(ordered[end]), "at_n_active", before.n_active)
    b41_record(label, "max_rss_bytes_not_a_signal", rss0, Sys.maxrss())
    b41_same(label * " after_repeats", snap0, b41_snap(run))
    GC.gc()
    b41_same(label * " after_collection", snap0, b41_snap(run))
    return nothing
end

"A new episode on the base mesh, with what its forest carries before any call."
function b41_episode(label, case, amr_freq)
    run = B41_G.reset_run(case; amr_freq=amr_freq)
    state = B41_G.mesh_state(run)
    b41_record(label, "start", "n_active", state.n_active, "finest", maximum(state.level), "epoch", state.mesh_epoch)
    b41_facts(label, run)
    return run, state
end

function b41_main()
    spec = B41_MESHES[B41_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B41_CASES, B41_CASE)
    case = B41_G.load_case(directory; equations="AdvDiff", expected_tree=B41_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b41_record("process", "mesh_file", case.mesh_file)
    built = B41_G.build_mesh(case)
    B41_G.start_run(built)
    inner = (a => -1 for a in B41_INNER)

    # --- Episode A: hold, refine, a cleared coarsen, a partly marked family, a merge ---
    run, state = b41_episode("A start", case, freq)
    state = b41_round("A hold", run, b41_marks(state, 0), 16, 0)
    state === nothing || (state = b41_round("A refine", run, b41_marks(state, 0, B41_POINT => 1), 19, 0))
    state === nothing ||
        (state = b41_round("A coarsen0", run, b41_marks(state, 0, B41_OTHER => -1), 19, 1; raw_expected=19))
    if state !== nothing
        marks = fill(Int8(0), state.n_active)
        marks[findall(==(1), state.level)[1:3]] .= -1
        state = b41_round("A three", run, marks, 19, 3)
    end
    if state !== nothing
        marks = fill(Int8(0), state.n_active)
        marks[findall(==(1), state.level)] .= -1
        state = b41_round("A four", run, marks, 16, 0)
    end

    # --- Episode B: the chain to level 3, then a cleared refine at the maximum ---
    run, state = b41_episode("B start", case, freq)
    for (link, expected, departures) in ((1, 19, 0), (2, 31, 3), (3, 43, 3))
        state === nothing && break
        state = b41_round("B chain$link", run, b41_marks(state, 0, B41_POINT => 1), expected, departures)
    end
    state === nothing ||
        (state = b41_round("B max", run, b41_marks(state, 0, B41_POINT => 1), 43, 1; raw_expected=55))

    # --- Episode C: a complete family's coarsen undone by balance ---
    run, state = b41_episode("C start", case, freq)
    state = b41_round("C all_refine", run, b41_marks(state, 1), 64, 0)
    state === nothing ||
        (state = b41_round("C undone", run, b41_marks(state, 0, inner..., (0.5625, 0.5625) => 1), 67, 4))

    # --- Episode D: a COARSEN mark that comes back REFINE, after the repeated calls ---
    run, state = b41_episode("D start", case, freq)
    state = b41_round("D all_refine", run, b41_marks(state, 1), 64, 0)
    state === nothing || (state = b41_round("D one_refine", run, b41_marks(state, 0, (0.5625, 0.3125) => 1), 67, 0))
    if state !== nothing
        marks = b41_marks(state, 0, inner..., (0.53125, 0.28125) => 1)
        _, thrown = b41_try(() -> b41_repeat("D repeat", run, marks))
        thrown == "" || b41_record("D repeat", "threw", thrown)
        state = b41_round("D coarsen_to_refine", run, marks, 79, 6)
    end

    # --- Episode E: a partly marked family beside a refine, then a merge and a refine in one adapt ---
    run, state = b41_episode("E start", case, freq)
    state = b41_round("E all_refine", run, b41_marks(state, 1), 64, 0)
    if state !== nothing
        three = (a => -1 for a in B41_INNER[1:3])
        state = b41_round("E partial", run, b41_marks(state, 0, three..., B41_INNER[4] => 1), 67, 3)
    end
    if state !== nothing
        corner = (a => -1 for a in B41_CORNER)
        state = b41_round("E mixed", run, b41_marks(state, 0, corner..., (0.5625, 0.5625) => 1), 67, 0)
    end
    b41_record("end", "glue_epoch", B41_G.mesh_epoch(), "adapts_of_the_last_run", run.adapts)
    return nothing
end

b41_record("process", "julia", VERSION)
b41_record("process", "cwd", pwd())
b41_record("process", "active_project", Base.active_project())
b41_record("process", "mesh", B41_MESH)
b41_record("process", "cases", B41_CASES)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b41_record("process", "env", variable, get(ENV, variable, "(unset)"))
end
haskey(B41_MESHES, B41_MESH) || error("B41_MESH must be periodic or walled; it is \"$B41_MESH\"")
isdir(joinpath(B41_CASES, B41_CASE)) || error("B41_CASES holds no $B41_CASE: \"$B41_CASES\"")
b41_main()
b41_line("sequence_done")

# The contract's verbs on the Julia side, as far as the bridge has built
# them: a reset onto the base mesh (bridge roadmap B2.4), one round of marks
# applied to the mesh (B3.1; the solver contract v2, sections 5.2, 5.3 and
# 6.2), the same round predicted with no mesh built (B4.1; section 6.2), the
# error indicators computed by name (B5.1; section 6.2) and one remesh
# interval advanced (B6.1; section 6.2), with the named indicators' maxima over
# it (B6.2), each variable's mass at its end (B6.3) and the auxiliary fields,
# the true error among them, folded over the same samples (B6.4). An interval
# or a round that fails inside the solver is thrown as a `RunFailure`, with
# the run marked broken (B6.5; section 6.5, V7).
#
# A reset takes the case's initial-condition parameters (B7.1; sections 6.1
# and 6.2): the case's table says what they are, and the values a reset is
# given are written to the case's inputs, where the case reads them.
# A reset also takes a level (B7.2; section 6.2): the base mesh is refined
# uniformly by that many adapts of the glue's own, and the episode starts from
# the initial condition sampled on the refined mesh.
#
# A reset also takes `output` (B8.1; section 6.5, V6): with it false the
# episode writes no frame and no checkpoint. With it true, a reset at a level
# writes the frame at the initial time again, on the refined mesh.
#
# A frame can be asked for at any time (B8.2; sections 5.5 and 6.1):
# `get_snapshot` writes one into a directory of its own, or returns the last
# one written in the episode. A reset and an interval note the frames the
# solver's own output wrote.
#
# A verb is what raises the contract's `mesh_epoch`. The loop's own functions
# (`start_run`, `advance!`, `adapt!`, `replay!`) never do, so a run driven
# through them alone, the replay regression's among them, reads epoch 0, and
# adapts made inside a verb are not counted one by one.
#
# This file names no solver internal: every reach is a function of
# internals.jl.

"The contract's `mesh_epoch`: one count for the process, never rewound."
const MESH_EPOCH = Ref(0)

"The contract's `mesh_epoch` now: how many verbs have given this process a new mesh."
mesh_epoch() = MESH_EPOCH[]


"""
One frame on disk (the solver contract v2, section 5.5): its `.pvtu` file, the
directory that holds it, which a tool reads as a run directory, the frame's
number in that directory, its time, and the `mesh_epoch` and the element count
of the mesh it shows. `pre_adapt` is true for a frame the solver's own output
wrote at an episode's start or at an interval's end, the times a round can
follow. `checkpoint` is the forest's checkpoint written with the frame, or the
empty string. It is built by keyword.
"""
Base.@kwdef struct FrameRecord
    path::String
    directory::String
    frame_index::Int
    time::Float64
    mesh_epoch::Int
    n_active::Int
    pre_adapt::Bool
    checkpoint::String
end

"The run whose frame was noted last, with that frame, or `nothing`. Only a verb sets it."
const LAST_FRAME = Ref{Union{Nothing,Tuple{RunningCase,FrameRecord}}}(nothing)

"How many frames this process has written on demand. Never rewound, so no number is used twice."
const SNAPSHOT_COUNT = Ref(0)

"The directory under a run's output directory that holds the frames written on demand."
const SNAPSHOT_DIR = "snapshots"

"""
    output_frame(run, index, time, pre_adapt, with_checkpoint)

The record of frame `index`, which the solver's own output wrote at `time`
into the run's output directory, on the mesh the run is on now. With
`with_checkpoint` the record names the forest's checkpoint beside the frame
when that file exists.
"""
function output_frame(run::RunningCase, index::Integer, time::Real, pre_adapt::Bool, with_checkpoint::Bool)
    directory = abspath(String(run_inputs(run)[:output_dir]))
    checkpoint = joinpath(directory, "iter_$(index)", "iter_$(index).p4est")
    return FrameRecord(path=joinpath(directory, "iter_$(index).pvtu"), directory=directory,
        frame_index=Int(index), time=Float64(time), mesh_epoch=MESH_EPOCH[],
        n_active=mesh_counts(run_mesh(run)).nelem, pre_adapt=pre_adapt,
        checkpoint=(with_checkpoint && isfile(checkpoint)) ? checkpoint : "")
end

"""
    note_start_frame!(run)

Note the frame at the initial time as the last frame of the episode `run`
begins. A run started with output off, or on a deck that sets
`:lwrite_initial` to false, wrote none, and the note is cleared. A reset calls
it last, after `mesh_epoch` has risen and after a reset at a level has written
the frame again on the refined mesh.
"""
function note_start_frame!(run::RunningCase)
    inputs = run_inputs(run)
    if run.output && get(inputs, :lwrite_initial, true) == true
        LAST_FRAME[] = (run, output_frame(run, solver_first_frame(inputs), inputs[:tinit], true, false))
    else
        LAST_FRAME[] = nothing
    end
    return nothing
end

"""
    check_base_mesh(levels)

Throw unless every element is at level 0. `levels` is the mesh's levels as
`mesh_levels` returns them. It reads nothing else, so it can be handed a
vector made by hand.
"""
function check_base_mesh(levels)
    above = count(>(0), levels)
    above == 0 ||
        error("$above of the mesh's $(length(levels)) elements are above level 0 after the build; reset_run starts an episode on the base mesh, so the deck must not preadapt.")
    return nothing
end


"""
    check_initial_level(level, max_level)

The level a reset starts an episode at, as an `Int`, or a throw: an integer
from 0 to `max_level`, both allowed, and not a `Bool`. It reads no run.
"""
function check_initial_level(level, max_level::Integer)
    (level isa Integer && !(level isa Bool) && 0 <= level <= max_level) ||
        error("The initial level is $(repr(level)); a reset takes an integer from 0 to the deck's maximum level, $max_level.")
    return Int(level)
end

"""
    check_uniform_level(levels, level, n_base)

Throw unless the mesh is the base mesh refined uniformly to `level`: every
element at that level, and `n_base` times 4 to the `level` of them. `levels`
is the mesh's levels as `mesh_levels` returns them and `n_base` the base
mesh's element count. It reads nothing else, so it can be handed a vector
made by hand.
"""
function check_uniform_level(levels, level::Integer, n_base::Integer)
    off = count(!=(level), levels)
    off == 0 ||
        error("$off of the mesh's $(length(levels)) elements are not at level $level after $level all-refine adapts.")
    wanted = n_base * 4^level
    length(levels) == wanted ||
        error("The mesh has $(length(levels)) elements at level $level; $n_base base elements refined uniformly give $wanted.")
    return nothing
end

"""
    sample_ic!(run)

Write the initial condition sampled on the mesh the run is on over the run's
solution, in place, and return the run. After adapts at an episode's start
the solution is the base mesh's field transferred onto the refined mesh. The
parameters of the problem the run holds carry the case's `initialize` on the
refined mesh itself (`solver_sampled_ic!`), which is what an episode at a
level starts from (the solver contract v2, section 6.2). The problem the run
holds starts from the same vector, so it starts from the sampled field too.

Refused: a replaced or a broken run; a run that has advanced, whose solution
is no longer an initial condition; and a problem that does not start from
the run's own vector.
"""
function sample_ic!(run::RunningCase)
    check_current(run)
    run.segments == 0 ||
        error("The run has advanced $(run.segments) segments; the initial condition is sampled at an episode's start only.")
    run.prob.u0 === run.u ||
        error("The problem the run holds does not start from the run's solution vector; a write in place would not reach it.")
    solver_sampled_ic!(run.u, run.prob.p)
    return run
end

"The key of a case's inputs under which a reset writes the initial-condition values it was given."
const IC_KEY = :ic_params

"""
The loaded case's initial-condition parameters (the solver contract v2,
section 6.1): their names in the case's order, and for each the least and
the greatest value a reset may give it, both allowed, and the value a run
has when a reset gives none. A case that takes no parameter has four empty
vectors. It is built by keyword.
"""
Base.@kwdef struct IcTable
    names::Vector{String}
    low::Vector{Float64}
    high::Vector{Float64}
    default::Vector{Float64}
end

"""
    ic_rows_table(rows)

An `IcTable` from a case's rows, each with a `name`, a `low`, a `high` and a
`default`. It reads no case, so it can be handed rows made by hand.

Refused: a name that is empty or given twice, and bounds that are not finite
or do not hold the default.
"""
function ic_rows_table(rows)
    names, low, high, default = String[], Float64[], Float64[], Float64[]
    for row in rows
        name = String(row.name)
        isempty(name) && error("A row of the case's table of parameters has an empty name.")
        name in names && error("The case's table of parameters has the name \"$name\" twice.")
        least, most, usual = Float64(row.low), Float64(row.high), Float64(row.default)
        (isfinite(least) && isfinite(most) && least <= usual <= most) ||
            error("The case's parameter \"$name\" has the bounds $least and $most and the default $usual; the bounds are finite and hold the default.")
        push!(names, name)
        push!(low, least)
        push!(high, most)
        push!(default, usual)
    end
    return IcTable(names=names, low=low, high=high, default=default)
end

"The loaded case's initial-condition parameters, as an `IcTable`: empty before a case is loaded and for a case that takes none."
ic_table() = ic_rows_table(solver_ic_rows())

"""
    ic_values(table, ic)

The values `ic`, one per parameter in the table's order, as the named tuple
a case reads from its inputs: the table's names as its keys, every value a
`Float64`. It reads no case, so it can be handed a table made by hand.

Refused: anything that is not a vector of numbers; a vector of `Bool`; a
count that is not the table's; and a value outside its bounds, which a value
that is not a number always is.
"""
function ic_values(table::IcTable, ic)
    (ic isa AbstractVector{<:Real} && !(eltype(ic) <: Bool)) ||
        error("The initial-condition values are a $(typeof(ic)); reset_run takes a vector of numbers, one per parameter in the table's order.")
    length(ic) == length(table.names) ||
        error("There are $(length(ic)) initial-condition values for the case's $(length(table.names)) parameters, $(table.names).")
    values = Float64[Float64(v) for v in ic]
    for (k, v) in enumerate(values)
        table.low[k] <= v <= table.high[k] ||
            error("The parameter \"$(table.names[k])\" is $v; a reset takes it from $(table.low[k]) to $(table.high[k]).")
    end
    return NamedTuple{Tuple(Symbol.(table.names))}(Tuple(values))
end

"""
    reset_run(case; amr_freq, ic=nothing, initial_level=0, output=true)

Begin an episode on the loaded case's base mesh, refined uniformly to
`initial_level`, and return its `RunningCase`: `amr_freq` is written to the
inputs, the mesh is built again by `build_mesh`, and `start_run` takes it to
the start of its first segment, replacing the run the process was on.
`mesh_epoch` rises by one, whatever the level.

The remesh interval of the episode is `amr_freq` base steps: `build_tspan`
and `adapt!` read the key when they are called.

`ic` is the episode's initial-condition values, one per parameter of
`ic_table()` in its order. They are checked by `ic_values` and written to
the inputs under `IC_KEY` before the build, and the case reads them there:
its `initialize` at the start and after every adapt, and its exact solution
at every sample. With no `ic`, or on a case that takes no parameter, the key
is taken out and the case uses its defaults.

With an `initial_level` above 0 the started run is adapted that many times
with flags that refine every element, by `adapt!`, which counts them in the
run's `adapts` and not in `mesh_epoch`. The flags pass through no filter, so
the level is checked against the deck's `:amr_max_level` first
(`check_initial_level`). The mesh is then checked (`check_uniform_level`)
and the initial condition sampled on it is written over the transferred
solution (`sample_ic!`). With output on, the frame `start_run` wrote at the
initial time on the base mesh is then written again on the refined mesh
(`rewrite_initial_frame!`).

`output` is handed to `start_run`. With `output=false` the episode writes no
`.pvd` file, no frame and no checkpoint, at its start or during any interval,
and its states are those of the same episode with output on.

Refused, with nothing changed: a case this process did not load; an
`amr_freq` below 1; an `output` that is not `true` or `false`; a deck that
sets `:linitial_refine`, whose levels the solver would not count; what
`check_initial_level` refuses; and what `ic_values` refuses. Also refused: a
built mesh with an element above level 0, and what `build_mesh` and
`start_run` refuse. When the build or the start throws, the inputs'
`amr_freq` and `IC_KEY` are put back as they were, `mesh_epoch` does not move
and the run the process was on stays the current one. When an adapt to the
level, its check, the sampling or the frame's rewrite throws, the inputs are
put back and `mesh_epoch` does not move, but the new run has already replaced
the old one: it is marked broken, and the next `reset_run` begins a new
episode.
"""
function reset_run(case::LoadedCase; amr_freq::Integer, ic=nothing, initial_level=0, output=true)
    case === LOADED[] || error("reset_run takes the case this process loaded.")
    amr_freq >= 1 || error("amr_freq is $amr_freq; a remesh interval is at least one base step.")
    output isa Bool || error("output is $(repr(output)); a reset takes true or false.")
    inputs = case.inputs
    get(inputs, :linitial_refine, false) == true &&
        error("The deck sets :linitial_refine; reset_run reaches a level by adapts of the base mesh, which the solver's levels count.")
    level = check_initial_level(initial_level, inputs[:amr_max_level])
    values = ic === nothing ? nothing : ic_values(ic_table(), ic)
    previous = inputs[:amr_freq]
    had_ic = haskey(inputs, IC_KEY)
    previous_ic = had_ic ? inputs[IC_KEY] : nothing
    function put_back()
        inputs[:amr_freq] = previous
        had_ic ? (inputs[IC_KEY] = previous_ic) : delete!(inputs, IC_KEY)
        return nothing
    end
    inputs[:amr_freq] = Int(amr_freq)
    if values === nothing || isempty(values)
        delete!(inputs, IC_KEY)
    else
        inputs[IC_KEY] = values
    end
    run = try
        built = build_mesh(case)
        check_base_mesh(mesh_levels(built.sem.mesh))
        start_run(built; again=true, output=output)
    catch
        put_back()
        rethrow()
    end
    if level > 0
        try
            n_base = mesh_counts(run_mesh(run)).nelem
            for _ in 1:level
                adapt!(run, fill(FLAG_REFINE, mesh_counts(run_mesh(run)).nelem))
            end
            check_uniform_level(mesh_levels(run_mesh(run)), level, n_base)
            sample_ic!(run)
            rewrite_initial_frame!(run)
        catch
            break_run!(run)
            put_back()
            rethrow()
        end
    end
    MESH_EPOCH[] += 1
    note_start_frame!(run)
    return run
end


"The solver's adapt flags: what the mesh reader and p4est's callbacks compare against."
const FLAG_NOTHING = Cint(0)
const FLAG_REFINE = Cint(1)
const FLAG_COARSEN = Cint(2)

"""
    solver_flags(marks, n)

One round of the contract's marks as the solver's adapt flags: a fresh
`Vector{Cint}` of length `n` with COARSEN (-1) as 2, HOLD (0) as 0 and REFINE
(1) as 1. It reads no run, so it can be handed a vector made by hand.

Refused: anything that is not a vector of integers; a vector of `Bool`, which
is an integer type here and is not a mark; a length other than `n`; a value
outside the vocabulary.
"""
function solver_flags(marks, n::Integer)
    marks isa AbstractVector{<:Integer} ||
        error("The marks are a $(typeof(marks)); apply_marks takes a vector of integers, one mark per element.")
    eltype(marks) <: Bool &&
        error("The marks are a vector of Bool; the contract's marks are the integers -1, 0 and 1.")
    length(marks) == n ||
        error("There are $(length(marks)) marks for $n elements.")
    flags = Vector{Cint}(undef, n)
    for (e, mark) in enumerate(marks)
        flags[e] = mark == 0 ? FLAG_NOTHING :
                   mark == 1 ? FLAG_REFINE :
                   mark == -1 ? FLAG_COARSEN :
                   error("The mark at position $(e - 1) is $mark; the contract's marks are -1 (COARSEN), 0 (HOLD) and 1 (REFINE).")
    end
    return flags
end

"""
    eligible_flags(flags, can_refine, can_coarsen)

The flags with the ineligible ones cleared, as a fresh vector: a refine where
`can_refine` is false and a coarsen where `can_coarsen` is false become
nothing. The two masks are the state's. It writes none of its arguments and
reads no run.

A refine at the deck's maximum level has to be cleared here: the maximum is a
rule of the case's adapt hook, which a caller's flags never pass through, and
neither the mesh reader nor p4est's refine callback tests a level. A coarsen
at level 0 or beside a refined sibling would be dropped by p4est, and is
cleared here so that what the solver receives does not rest on that. A
coarsen on some members of a complete family is eligible and passes through:
whether the family merges is the realization.
"""
function eligible_flags(flags::Vector{Cint}, can_refine, can_coarsen)
    length(flags) == length(can_refine) == length(can_coarsen) ||
        error("There are $(length(flags)) flags for masks of lengths $(length(can_refine)) and $(length(can_coarsen)).")
    kept = copy(flags)
    for e in eachindex(kept)
        if (kept[e] == FLAG_REFINE && !can_refine[e]) || (kept[e] == FLAG_COARSEN && !can_coarsen[e])
            kept[e] = FLAG_NOTHING
        end
    end
    return kept
end

"""
    apply_marks(run, marks)

Apply one round of the contract's marks to the mesh `run` is on and return
`run`, now on the realized mesh. The marks are converted by `solver_flags`,
the ineligible ones are cleared by `eligible_flags`, and `adapt!` realizes
the rest. `mesh_epoch` rises by one, for a round of all HOLD too. Time does
not advance.

Refused, with nothing changed: what `mesh_state` refuses, a replaced or a
broken run among it, and what `solver_flags` refuses. A throw out of `adapt!`
comes from the solver's rebuild: `mesh_epoch` does not move, the run is
marked broken and a `RunFailure` is thrown at stage `adapt`. The next
`reset_run` begins a new episode.
"""
function apply_marks(run::RunningCase, marks)
    state = mesh_state(run)
    flags = eligible_flags(solver_flags(marks, state.n_active), state.can_refine, state.can_coarsen)
    guard_run(run, "adapt") do
        adapt!(run, flags)
    end
    MESH_EPOCH[] += 1
    return run
end


"""
    realized_marks(flags)

The solver's realized flags as the contract's marks, in a fresh `Vector{Int8}`:
0 as HOLD (0), 1 as REFINE (1) and 2 as COARSEN (-1). It is `solver_flags`
read backward, for flags that an adapt of the forest wrote. It reads no run,
so it can be handed a vector made by hand.

Refused: a value outside the solver's vocabulary.
"""
function realized_marks(flags::Vector{Cint})
    realized = Vector{Int8}(undef, length(flags))
    for (e, flag) in enumerate(flags)
        realized[e] = flag == FLAG_NOTHING ? MARK_HOLD :
                      flag == FLAG_REFINE ? MARK_REFINE :
                      flag == FLAG_COARSEN ? MARK_COARSEN :
                      error("The realized flag at position $(e - 1) is $flag; the solver's flags are 0, 1 and 2.")
    end
    return realized
end

"""
    check_dry_count(n_old, realized, n_new)

Throw unless the count a dry run predicts is the count its realized marks
give: a refined element becomes four, and four merged siblings become one, so
`n_new` is `n_old` plus 3 for each REFINE and less 3 for each four COARSEN.
The count comes from the adapted forest and the marks from a walk over the
two forests, so a difference means one of the two readings is wrong. It reads
no run, so it can be handed values made by hand.

Refused: a number of COARSEN marks that is not a multiple of four, and a
count that the marks do not give.
"""
function check_dry_count(n_old::Integer, realized::AbstractVector{<:Integer}, n_new::Integer)
    refined = count(==(MARK_REFINE), realized)
    merged = count(==(MARK_COARSEN), realized)
    merged % 4 == 0 ||
        error("$merged elements read COARSEN in the predicted marks; siblings merge in fours.")
    wanted = n_old + 3 * refined - 3 * div(merged, 4)
    n_new == wanted ||
        error("The adapted forest has $n_new leaves, and the predicted marks give $wanted from $n_old elements.")
    return nothing
end

"""
What a dry run predicts (the solver contract v2, section 6.1): the element
count after the round, and one realized mark per element of the mesh the run
is on, in the contract's vocabulary. It is built by keyword.
"""
Base.@kwdef struct DryRecord
    n_active::Int
    realized::Vector{Int8}
end

"""
    dry_run(run, marks)

Predict what `apply_marks(run, marks)` would realize, and change nothing: the
element count afterward and the realized mark of every element, as a
`DryRecord`. The marks are converted by `solver_flags` and the ineligible
ones cleared by `eligible_flags`, as `apply_marks` does, and the forest of the
model the run holds is adapted with them, with no mesh built
(`forest_dry_run`). `realized` is by levels, as the report's is: REFINE where
an element's children would be elements afterward, COARSEN where its parent
would be, HOLD where it would be itself.

The run stays on its mesh. `mesh_epoch` does not move, no adapt is counted,
time does not advance, and the caller's marks are not written. Like
`compute_error`, and unlike the verbs above it, it gives the process no new
mesh.

Refused, with nothing changed: what `mesh_state` refuses, a replaced or a
broken run among it, and what `solver_flags` refuses. A throw from
`forest_dry_run`, `realized_marks` or `check_dry_count` leaves the run as it
was and does not mark it broken: the solver's rebuild was never entered.
"""
function dry_run(run::RunningCase, marks)
    state = mesh_state(run)
    flags = eligible_flags(solver_flags(marks, state.n_active), state.can_refine, state.can_coarsen)
    n_new = forest_dry_run(run.partitioned_model, flags)
    realized = realized_marks(flags)
    check_dry_count(state.n_active, realized, n_new)
    return DryRecord(n_active=n_new, realized=realized)
end


"""
    compute_error(run, names, reduction)

The registered indicators named in `names`, computed on the solution the run
holds now: one fresh `(n_active, n_comp)` matrix of `Float64` per name, in
the order of `names`, as a vector. The solution is read once, element by
element (`solution_values`), and `reduce_errors` runs each indicator on the
variables the reduction chooses, with `run` as the indicators' second
argument. `per_variable` gives one column per variable. `scalar` gives one
column, the declared variable's: a case with one variable declares it, and
with more than one none is declared yet.

Nothing is kept between calls and nothing the run holds is written: the
indicator and the reduction are arguments. The run stays on its mesh.
`mesh_epoch` does not move, no adapt is counted and time does not advance.
The state is not read.

Refused, with nothing changed: a replaced or a broken run, and what
`solution_values` and `reduce_errors` refuse.
"""
function compute_error(run::RunningCase, names, reduction)
    check_current(run)
    nvar = solver_nvar(run.prob.p)
    values = solution_values(run.u, run_mesh(run), nvar)
    return reduce_errors(names, String(reduction), values, run; scalar_variable=nvar == 1 ? 1 : nothing)
end

"""
What `step_interval` returns: the time the run reached, the steps the solver
took over the interval, the step it was handed, the maximum over the
interval's samples of each indicator asked for, one `(n_active, n_comp)`
matrix per name in the order asked, the number of samples, and the mass of
each variable at the time reached, one entry per variable. With no indicator
asked for, `acc` is empty and `n_samples` is 0. `frame` is the last frame the
solver's own output wrote during the interval, or `nothing`. It is built by
keyword.
"""
Base.@kwdef struct IntervalRecord
    time::Float64
    n_substeps::Int
    dt::Float64
    acc::Vector{Matrix{Float64}}
    n_samples::Int
    mass::Vector{Float64}
    frame::Union{Nothing,FrameRecord} = nothing
end

"""
    check_cadence(cadence)

The cadence as an `Int`, or a throw: an integer of at least 1, and not a
`Bool`. It reads no run.
"""
function check_cadence(cadence)
    (cadence isa Integer && !(cadence isa Bool) && cadence >= 1) ||
        error("The cadence is $(repr(cadence)); a sample is taken every so many substeps, an integer of at least 1.")
    return Int(cadence)
end

"""
    check_interval_names(names)

Throw unless every name is a registered indicator or an auxiliary field the
loaded case offers. It is `step_interval`'s refusal of a name, made before
anything is sampled, so that a name nobody registered is a refusal and never
a failure. The texts are those `find_indicator` and `prepare_aux_field` give.
"""
function check_interval_names(names)
    registered = indicator_names()
    for name in names
        name in registered && continue
        if is_aux_name(name)
            name in aux_names() ||
                error("The loaded case does not offer the auxiliary field \"$name\"; the fields it offers are $(aux_names()).")
        else
            error("No indicator is registered under the name \"$name\"; the registered names are $(indicator_names()).")
        end
    end
    return nothing
end

"""
    check_state(u, time)

Throw unless every entry of the state `u`, which is at `time`, is finite. It
reads no run, so it can be handed a vector made by hand.
"""
function check_state(u::AbstractVector, time::Real)
    bad = count(!isfinite, u)
    bad == 0 ||
        error("The state at time $(Float64(time)) is not finite: $bad of its $(length(u)) entries.")
    return nothing
end

"""
    check_masses(mass)

Return `mass`, or throw unless every variable's mass is finite. It reads no
run, so it can be handed a vector made by hand.
"""
function check_masses(mass::Vector{Float64})
    bad = findfirst(!isfinite, mass)
    bad === nothing || error("The mass of variable $bad is $(mass[bad]); a mass is finite.")
    return mass
end

"""
    interval_readers(run, names)

The readers of the auxiliary fields among `names`, by name, each prepared
once for the interval `run` is about to advance over (`prepare_aux_field`). A
name an indicator has is left out, and so is a name nothing has: both go to
`reduce_errors`, which refuses the second.

Refused: an auxiliary field the loaded case does not offer.
"""
function interval_readers(run::RunningCase, names)
    readers = Dict{String,Any}()
    registered = indicator_names()
    for name in names
        (name in registered || haskey(readers, name) || !is_aux_name(name)) && continue
        readers[name] = prepare_aux_field(name, run)
    end
    return readers
end

"""
    interval_sample(run, u, time, names, readers, reduction)
    interval_sample(run, u, names, reduction)

The named fields on the state `u`, which is at `time`, on the mesh and the
parameters of the problem `run` holds: one matrix per name, in the order of
`names`. A name with a reader in `readers` is an auxiliary field and is read
by it, at `time`. Every other name is an indicator, read as `compute_error`
reads it. `u` need not be `run.u`: inside a solve it is the integrator's
state, and `run.u` and `run.time` are still the interval's start. Nothing the
run holds is written. A state that is not finite is refused before any field
reads it.

With no reader the result is `reduce_errors`'s own, which is what the method
with no time and no readers returns.
"""
function interval_sample(run::RunningCase, u, time, names, readers, reduction)
    check_state(u, time)
    nvar = solver_nvar(run.prob.p)
    values = solution_values(u, run_mesh(run), nvar)
    declared = nvar == 1 ? 1 : nothing
    plain = String[name for name in names if !haskey(readers, name)]
    read = reduce_errors(plain, String(reduction), values, run; scalar_variable=declared)
    isempty(readers) && return read
    columns = reduction_columns(String(reduction), nvar, declared)
    out = Matrix{Float64}[]
    next = 1
    for name in names
        if haskey(readers, name)
            got = readers[name](values, columns, time)
            push!(out, check_aux_values(name, got, size(values, 1), length(columns)))
        else
            push!(out, read[next])
            next += 1
        end
    end
    return out
end

interval_sample(run::RunningCase, u, names, reduction) =
    interval_sample(run, u, run.time, names, Dict{String,Any}(), reduction)

"""
    step_interval(run, accumulate, reduction, cadence)
    step_interval(run)

Advance the run by exactly one remesh interval, `amr_freq` base steps of
time, on the mesh it is on, and return an `IntervalRecord`. The step follows
the finest level present, so the count of steps changes with the mesh while
the interval does not. The count is the integrator's own.

`accumulate` names registered indicators. For each, `acc` is its maximum,
element by element, over the interval's samples: the state the interval
starts from, the state after every `cadence`-th step, and always the state
after the last step. The first and the last are read here, before and after
the solve. The ones between are read inside it, by a sampler that changes no
state. `reduction` chooses the columns as it does for `compute_error`. With
no name, nothing is sampled and the solve runs with the output callback
alone, which is what the one-argument method does.

A name in `accumulate` may also be an auxiliary field the loaded case offers
(`aux_names`), such as `true_error`. It is folded over the same samples, each
read at the time its state is at: the run's time before and after the solve,
and the integrator's own time inside it. The contract keeps such a field out
of `acc`, and that is the adapter's to do: here every name comes back in
`acc`, in the order asked.

When the problem the run holds does not start at the run's time, which is an
interval with no round since the last one, the problem is posed again on the
same mesh (`repose!`) before the advance. After a round the problem that
`adapt!` posed is advanced as it is.

`mass` is each variable's total under the diagonal mass matrix, read once,
from the solution the interval ends on (`solution_masses`). On a periodic
mesh the interval conserves it to rounding. Nothing is read at the
interval's start.

`frame` is the last frame the solver's own output wrote during the interval,
with `pre_adapt` true when its time is the interval's end. It is `nothing`
for an interval with no output time in it and for a run with output off.

`mesh_epoch` does not move and no adapt is counted.

Refused, with nothing changed: a replaced or a broken run; a run that has
reached the deck's end time; the names given as one text; what
`check_cadence` refuses; a reduction that is not registered, or one the
solution's variables do not allow; and what `check_interval_names` refuses.

Everything after those checks is a failure: the run is marked broken, a
`RunFailure` names the stage, and the next `reset_run` begins a new episode.
The stages are `start` (a start state that is not finite, or a reader or the
start sample that throws), `solve` and `segment` (`advance!`'s, a sample
inside the solve among the first), `last sample` and `mass` (a mass that is
not finite).
"""
function step_interval(run::RunningCase, accumulate, reduction, cadence)
    check_current(run)
    finished(run) && error("The run has reached the deck's end time, $(run.time).")
    accumulate isa AbstractString &&
        error("The names are the one text \"$accumulate\"; step_interval takes a list of names.")
    names = String[String(name) for name in accumulate]
    every = check_cadence(cadence)
    String(reduction) in REDUCTIONS ||
        error("The reduction is \"$reduction\"; the registered reductions are $(collect(REDUCTIONS)).")
    check_interval_names(names)
    nvar = solver_nvar(run.prob.p)
    isempty(names) || reduction_columns(String(reduction), nvar, nvar == 1 ? 1 : nothing)
    kept = Ref(Matrix{Float64}[])
    samples = Ref(0)
    readers = guard_run(run, "start") do
        check_state(run.u, run.time)
        isempty(names) && return Dict{String,Any}()
        found = interval_readers(run, names)
        kept[] = fold_errors(kept[], interval_sample(run, run.u, run.time, names, found, reduction))
        samples[] = 1
        return found
    end
    sampler = nothing
    if !isempty(names)
        sampler = solver_sampling_callback(every) do u, t
            kept[] = fold_errors(kept[], interval_sample(run, u, t, names, readers, reduction))
            samples[] += 1
        end
    end
    run.prob.tspan[1] == run.time || repose!(run)
    frame_before = run.frame[]
    solution = advance!(run; sampler=sampler)
    steps = solver_steps(solution)
    if !isempty(names) && steps % every != 0
        guard_run(run, "last sample") do
            kept[] = fold_errors(kept[], interval_sample(run, run.u, run.time, names, readers, reduction))
            samples[] += 1
        end
    end
    params = run.prob.p
    mass = guard_run(run, "mass") do
        check_masses(solution_masses(run.u, solver_mass_matrix(params), solver_nvar(params)))
    end
    # The output callback sets the run's frame counter to the index of the
    # output time it fires at, so a counter that moved names the last frame
    # this interval wrote.
    frame = nothing
    if run.output && run.frame[] != frame_before
        index = run.frame[]
        time = Float64(run_inputs(run)[:diagnostics_at_times][index])
        frame = output_frame(run, index, time, time == run.time, true)
        LAST_FRAME[] = (run, frame)
    end
    return IntervalRecord(time=run.time, n_substeps=steps, dt=Float64(run.steps[end]),
                          acc=kept[], n_samples=samples[], mass=mass, frame=frame)
end

step_interval(run::RunningCase) = step_interval(run, String[], "scalar", 1)


"""
    get_snapshot(run; write=false)

A frame of the run, as a `FrameRecord`.

With `write=true` the run's solution is written now, on the mesh the run is
on and at the run's time, into a directory of its own:
`snapshots/snap_NNNN` under the run's output directory, where `NNNN` is the
frame's number. The numbers count the frames this process has written on
demand, from 1, across resets. The frame is not listed in `simulation.pvd`
and has no checkpoint. It becomes the last frame of the episode.

With `write=false` nothing is written. The last frame noted for this run is
returned: the frame at the initial time, a frame an interval's output wrote,
or one written on demand, whichever came last. `nothing` is returned when
the episode has none, which is a run with output off before its first frame
on demand.

The run's solution, its mesh, `mesh_epoch` and its time do not change. The
writer copies the solution into the parameters' `uaux`, which every reader
of that array fills again before it reads.

Refused: a replaced or a broken run, and a `write` that is not `true` or
`false`. When the writer throws or leaves no file, the count does not move
and the run is not marked broken.
"""
function get_snapshot(run::RunningCase; write=false)
    check_current(run)
    write isa Bool || error("write is $(repr(write)); get_snapshot takes true or false.")
    if !write
        noted = LAST_FRAME[]
        return (noted !== nothing && noted[1] === run) ? noted[2] : nothing
    end
    inputs = run_inputs(run)
    number = SNAPSHOT_COUNT[] + 1
    directory = joinpath(abspath(String(inputs[:output_dir])), SNAPSHOT_DIR, "snap_" * lpad(number, 4, '0'))
    mkpath(directory)
    solver_write_frame(run.prob.p, run.u, run.time, number, inputs; directory=directory)
    path = joinpath(directory, "iter_$(number).pvtu")
    isfile(path) || error("The writer left no file at $path.")
    SNAPSHOT_COUNT[] = number
    frame = FrameRecord(path=path, directory=directory, frame_index=number, time=run.time,
        mesh_epoch=MESH_EPOCH[], n_active=mesh_counts(run_mesh(run)).nelem,
        pre_adapt=false, checkpoint="")
    LAST_FRAME[] = (run, frame)
    return frame
end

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
    reset_run(case; amr_freq, ic=nothing)

Begin an episode on the loaded case's base mesh and return its
`RunningCase`: `amr_freq` is written to the inputs, the mesh is built again
by `build_mesh`, and `start_run` takes it to the start of its first segment,
replacing the run the process was on. `mesh_epoch` rises by one.

The remesh interval of the episode is `amr_freq` base steps: `build_tspan`
and `adapt!` read the key when they are called.

`ic` is the episode's initial-condition values, one per parameter of
`ic_table()` in its order. They are checked by `ic_values` and written to
the inputs under `IC_KEY` before the build, and the case reads them there:
its `initialize` at the start and after every adapt, and its exact solution
at every sample. With no `ic`, or on a case that takes no parameter, the key
is taken out and the case uses its defaults.

Refused, with nothing changed: a case this process did not load; an
`amr_freq` below 1; and what `ic_values` refuses. Also refused: a built mesh
with an element above level 0, and what `build_mesh` and `start_run`
refuse. When the build or the start throws, the inputs' `amr_freq` and
`IC_KEY` are put back as they were, `mesh_epoch` does not move and the run
the process was on stays the current one.
"""
function reset_run(case::LoadedCase; amr_freq::Integer, ic=nothing)
    case === LOADED[] || error("reset_run takes the case this process loaded.")
    amr_freq >= 1 || error("amr_freq is $amr_freq; a remesh interval is at least one base step.")
    values = ic === nothing ? nothing : ic_values(ic_table(), ic)
    inputs = case.inputs
    previous = inputs[:amr_freq]
    had_ic = haskey(inputs, IC_KEY)
    previous_ic = had_ic ? inputs[IC_KEY] : nothing
    inputs[:amr_freq] = Int(amr_freq)
    if values === nothing || isempty(values)
        delete!(inputs, IC_KEY)
    else
        inputs[IC_KEY] = values
    end
    run = try
        built = build_mesh(case)
        check_base_mesh(mesh_levels(built.sem.mesh))
        start_run(built; again=true)
    catch
        inputs[:amr_freq] = previous
        had_ic ? (inputs[IC_KEY] = previous_ic) : delete!(inputs, IC_KEY)
        rethrow()
    end
    MESH_EPOCH[] += 1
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
asked for, `acc` is empty and `n_samples` is 0. It is built by keyword.
"""
Base.@kwdef struct IntervalRecord
    time::Float64
    n_substeps::Int
    dt::Float64
    acc::Vector{Matrix{Float64}}
    n_samples::Int
    mass::Vector{Float64}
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
    return IntervalRecord(time=run.time, n_substeps=steps, dt=Float64(run.steps[end]),
                          acc=kept[], n_samples=samples[], mass=mass)
end

step_interval(run::RunningCase) = step_interval(run, String[], "scalar", 1)

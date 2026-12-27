# The glue's own loop: a built case run to its end time, one remesh interval
# at a time, without `time_loop!`.
#
# The solver's loop is `time_loop!` (src/kernel/solvers/TimeIntegrators.jl):
# a first `solve` over one interval, then, while the end time is not reached,
# `amr_strategy!` (src/kernel/Adaptivity/Projection.jl) and another `solve`.
# `amr_strategy!` fuses the case's adapt hook with the rebuild that realizes
# its flags. Here the two are apart: `case_flags` asks the hook, and `adapt!`
# realizes whatever flags it is handed, which is what the contract's
# `apply_marks` will call.
#
# The loop follows the solver's wherever a departure could change what a run
# writes, and the replay regression (bridge roadmap B1.4,
# `replay_regression.py`) holds it to that: a run through this file writes the
# files a native run writes, byte for byte. Three departures are deliberate and
# stand: the integrator warm-up inside `time_loop!` is not repeated, the
# output callback is the only callback of `time_loop!` that is repeated, and
# every segment is solved by one call, where `time_loop!` has one for the
# first segment and another for the rest (bridge roadmap B6.1). A verb may
# hand `advance!` a sampler of the glue's own, which runs beside the output
# callback and changes no state (bridge roadmap B6.2). A segment whose solve
# throws, or that does not end on its span's end with a finite state, is
# never taken: the run is marked broken and a `RunFailure` is thrown (bridge
# roadmap B6.5). A run can be started with output off (bridge roadmap B8.1):
# it writes no `.pvd` file and no frame, and its segments are solved with a
# callback set that holds no callback and with the same stop times. Run the
# regression after any change to this file and after every rebase of the
# solver.
#
# This file names no solver internal: every reach is a function of
# internals.jl.

"""
    check_run_deck(inputs)

Throw unless the inputs describe a run the glue's loop repeats: an in-solve
adaptive run (`:lamr`) on which the output callback is the only callback of
`time_loop!` that would fire. It runs nothing, so it can be handed a copy.
"""
function check_run_deck(inputs::Dict)
    get(inputs, :lamr, false) == true ||
        error("The deck does not set :lamr; JexpressoGlue's loop repeats the in-solve adaptive loop only.")
    for key in (:llinsolve, :lRT_problem, :lrestart, :lrestart_vtk, :lrestart_amr,
                :lpod, :RT_atmos_coupling, :lphysics_grid)
        get(inputs, key, false) == true &&
            error("The deck sets $key, a branch or a callback of time_loop! that JexpressoGlue does not repeat.")
    end
    get(inputs, :restart_time, 0.0) == 0.0 ||
        error("The deck's :restart_time is not 0; JexpressoGlue registers no restart callback.")
    isempty(get(inputs, :statistics_time, ())) ||
        error("The deck's :statistics_time is not empty; JexpressoGlue registers no statistics callback.")
    get(inputs, :statistics_online_start, Inf) == Inf ||
        error("The deck's :statistics_online_start is finite; JexpressoGlue registers no statistics callback.")
    return nothing
end

"""
    check_flags(flags, nelem)

Throw unless `flags` is a `Vector{Cint}` with one entry per element, each 0
(nothing), 1 (refine) or 2 (coarsen): the solver's vocabulary. Returns the
flags. The mesh reader copies them into a vector of its own before the
forest sees them, so this checks what the glue hands over, not what `adapt`
receives.
"""
function check_flags(flags, nelem::Integer)
    flags isa Vector{Cint} ||
        error("The adapt flags are a $(typeof(flags)), not a Vector{Cint}.")
    length(flags) == nelem ||
        error("There are $(length(flags)) adapt flags for $nelem elements.")
    bad = findfirst(f -> !(0 <= f <= 2), flags)
    bad === nothing ||
        error("Adapt flag $bad is $(flags[bad]); the solver's flags are 0, 1 and 2.")
    return flags
end

"""
A built case being run. `prob` is the problem of the segment to run next and
`partitioned_model` the model of the mesh it is on: an adapt replaces both.
`u` is the current solution vector: the initial condition, then a segment's
last state, then that state transferred onto the adapted mesh. `steps` holds
the step handed to each solve. `output` is false for a run started with
output off, which writes no frame unasked.
"""
mutable struct RunningCase
    built::BuiltCase
    prob::Any
    partitioned_model::Any
    u::Any
    time::Float64
    segments::Int
    adapts::Int
    frame::Base.RefValue{Int}
    callback::Any
    steps::Vector{Float32}
    output::Bool
end

"Whether a run has begun in this process. One run per process."
const RUN_STARTED = Ref(false)
"The run this process is on: the last one started. A later start replaces it."
const CURRENT_RUN = Ref{Union{Nothing,RunningCase}}(nothing)
"The run that failed inside the solver, or `nothing`. A later start clears it."
const BROKEN_RUN = Ref{Union{Nothing,RunningCase}}(nothing)

"""
    check_current(run)

Throw unless `run` is the run this process is on and is whole. A start with
`again=true` replaces the run before it. The two share one `inputs` and one
output directory, so the replaced run is refused wherever it could read or
write either. A run that `break_run!` marked is refused too: an adapt or a
segment of it failed inside the solver, and nothing here knows what the
solver was left holding.
"""
function check_current(run::RunningCase)
    run === CURRENT_RUN[] ||
        error("This run was replaced by a later start in this process; JexpressoGlue works on the last run started.")
    run === BROKEN_RUN[] &&
        error("An adapt or a segment of this run threw inside the solver or did not end whole, and what the solver holds for it is not known to be whole; reset_run begins a new episode.")
    return nothing
end

"""
    break_run!(run)

Mark `run` broken, so that `check_current` refuses it from here on. Called
when an adapt throws after the solver's rebuild has begun, and when a segment
or a sample of an interval fails. The next start clears the mark.
"""
function break_run!(run::RunningCase)
    BROKEN_RUN[] = run
    return nothing
end

"""
A run that could not go on: a solve threw, a segment did not end whole, a
sample or a mass was not finite, or an adapt threw inside the solver. `stage`
says where (`start`, `solve`, `segment`, `last sample`, `mass` or `adapt`),
`time` is the run's time when it failed and `detail` is the cause in words.
The run it is thrown for is marked broken. It is the one exception the Python
adapter turns into the contract's `BackendFailure` (the solver contract v2,
section 6.5, V7).
"""
struct RunFailure <: Exception
    stage::String
    time::Float64
    detail::String
end

Base.showerror(io::IO, failure::RunFailure) =
    print(io, "The run failed at stage \"", failure.stage, "\", at time ", failure.time, ": ", failure.detail)

"""
    failure_message(exception)

The text of a `RunFailure`, or `nothing` for anything else. The adapter hands
it the Julia exception a failed call carried, to tell a failure, which ends
an episode, from a refusal or a bug, which it lets through.
"""
failure_message(exception) = exception isa RunFailure ? sprint(showerror, exception) : nothing

"The first line of an exception's text, for a failure's detail."
cause_text(err) = String(first(split(sprint(showerror, err), "\n")))

"""
    fail_run!(run, stage, detail)

Mark `run` broken and throw a `RunFailure` at `stage`, with the run's time.
"""
function fail_run!(run::RunningCase, stage::AbstractString, detail::AbstractString)
    break_run!(run)
    throw(RunFailure(String(stage), run.time, String(detail)))
end

"""
    guard_run(f, run, stage)

Call `f()` and return what it returns. A throw out of it marks `run` broken
and becomes a `RunFailure` at `stage`. A `RunFailure` passes through as it
is. An interrupt marks the run broken and passes through as an interrupt: it
is the user's, and it must not read as a failure that only ends an episode.
"""
function guard_run(f, run::RunningCase, stage::AbstractString)
    try
        return f()
    catch err
        err isa RunFailure && rethrow()
        break_run!(run)
        err isa InterruptException && rethrow()
        throw(RunFailure(String(stage), run.time, cause_text(err)))
    end
end

"""
    segment_fault(t_end, t_span_end, u, return_code)

What is wrong with a segment that a solve returned, in words, or `nothing`
for a segment to take: one whose last time is the span's end by bits and
whose last state is finite in every entry. `return_code` is the solver's, as
text, and is only reported: a segment can end on `Success` with a state that
is not finite. It reads no run, so it can be handed values made by hand.
"""
function segment_fault(t_end::Real, t_span_end::Real, u::AbstractVector, return_code::AbstractString)
    short = Float64(t_end) !== Float64(t_span_end)
    bad = count(!isfinite, u)
    (short || bad > 0) || return nothing
    reached = short ? "stopped at time $(Float64(t_end)) of a span that ends at $(Float64(t_span_end))" :
                      "reached its span's end, $(Float64(t_span_end)),"
    state = bad > 0 ? "$bad of its last state's $(length(u)) entries are not finite" : "its last state is finite"
    return "The segment $reached with the return code $return_code; $state."
end

"The inputs of a run: the loaded case's own `Dict`."
run_inputs(run::RunningCase) = run.built.case.inputs

"The mesh the run is on."
run_mesh(run::RunningCase) = run.prob.p.mesh

"The run's mesh and solution now, as `name => value` pairs of text."
run_summary(run::RunningCase) = state_summary(run.prob.p, run.u, run.time)

"""
    start_run(built; again=false, output=true)

Take a built case to the start of its first segment, as `driver` and
`time_loop!` do: the initial condition, the parameters, the warm-up, the
first problem, `simulation.pvd` and the initial frame
(`problems/drivers.jl` lines 250 to 305; `TimeIntegrators.jl` lines 241 to
315). Returns a `RunningCase` at the deck's initial time.

With `output=false` the run writes nothing at its start and nothing during a
segment: no `.pvd` file, no initial frame, and a callback set that holds no
callback in place of the output callback. The stop times a solve is handed do
not change, so its steps are those of a run with output on (bridge roadmap
B8.1).

Refused: a second run in the process, unless `again` is true; a case this
process did not load; more than one MPI rank; and a deck `check_run_deck`
refuses. With `again=true` the run returned replaces the one before it, which
`advance!`, `case_flags`, `adapt!` and `mesh_state` then refuse.
"""
function start_run(built::BuiltCase; again::Bool=false, output::Bool=true)
    RUN_STARTED[] && !again && error("This process has already started a run; JexpressoGlue runs one case once per process.")
    built.case === LOADED[] || error("start_run takes the built case of the case this process loaded.")
    assert_one_rank()
    inputs = built.case.inputs
    check_run_deck(inputs)
    RUN_STARTED[] = true

    # problems/drivers.jl lines 250 to 305.
    output_dir = built.case.output_dir
    qp = solver_initialize(built.sem.mesh, inputs, output_dir)
    tspan = solver_build_tspan(inputs)
    params, u = solver_params_setup(built.sem, qp, inputs, output_dir, tspan)
    solver_warmup!(inputs, params, u, built.partitioned_model)

    # TimeIntegrators.jl line 241, then the callback of lines 406 to 471.
    prob = solver_first_problem(u, params)
    frame = Ref(0)
    pvd_path = joinpath(inputs[:output_dir], "simulation.pvd")
    run = RunningCase(built, prob, built.partitioned_model, u, Float64(inputs[:tinit]),
                      0, 0, frame, nothing, Float32[], output)
    run.callback = output ? solver_output_callback(inputs, frame, pvd_path, () -> run.partitioned_model) :
                            solver_no_callback()

    # Lines 261 to 315: the .pvd file and the initial frame. A run with output
    # off writes neither.
    lists = solver_lists_frames(inputs)
    output && lists && solver_pvd_start!(pvd_path)
    if output && get(inputs, :lwrite_initial, true) == true
        number = solver_first_frame(inputs)
        solver_write_frame(params, u, inputs[:tinit], number, inputs)
        lists && solver_pvd_entry!(pvd_path, inputs[:tinit], number)
    end
    BROKEN_RUN[] = nothing
    CURRENT_RUN[] = run
    return run
end

"""
    rewrite_initial_frame!(run)

Write the frame at the initial time again, from the mesh and the solution the
run holds now, under the number `start_run` gave it, and return true. The
`.pvd` file lists that frame already and is not written. A reset at a level
calls it after its adapts: `start_run` wrote the frame on the base mesh, and
the episode starts on the refined one (bridge roadmap B8.1).

Returns false, with nothing written, for a run started with output off and
for a deck that sets `:lwrite_initial` to false.

Refused: a replaced or a broken run, and a run that has advanced, whose
solution is no longer at the initial time.
"""
function rewrite_initial_frame!(run::RunningCase)
    check_current(run)
    run.segments == 0 ||
        error("The run has advanced $(run.segments) segments; the frame at the initial time is written at an episode's start only.")
    inputs = run_inputs(run)
    (run.output && get(inputs, :lwrite_initial, true) == true) || return false
    solver_write_frame(run.prob.p, run.u, inputs[:tinit], solver_first_frame(inputs), inputs)
    return true
end

"Whether the run has reached the deck's end time: the test of `time_loop!`'s `while` (line 808)."
finished(run::RunningCase) = run.time >= run_inputs(run)[:tend]

"""
    advance!(run; sampler=nothing)

Run one segment, the problem's own time span, and return the solution
object. Every segment is solved by `solver_solve`, the call `time_loop!`
makes for its later segments (lines 813 to 818) with a check for a state
that is not finite; the step follows the finest level present. Afterward
`run.u` is the segment's last state and `run.time` its last time.

`sampler` is a callback of the glue's own (`solver_sampling_callback`) or
nothing. With one, the segment is solved with the output callback and the
sampler in one set. With none it is solved with the output callback alone,
which is the call the replay makes. During the solve `run.u` and `run.time`
are still the segment's start.

A segment is taken only when it is whole. A throw out of the solve, the
sampler's among them, marks the run broken and is thrown on as a
`RunFailure` at stage `solve`. A solve that returns a segment
`segment_fault` faults does the same at stage `segment`. In both cases
`run.u` and `run.time` stay the segment's start.

Refused: a run that is finished, and a problem that does not start at the
run's time, which is a second `advance!` with neither an `adapt!` nor a
`repose!` between.
"""
function advance!(run::RunningCase; sampler=nothing)
    check_current(run)
    finished(run) && error("The run has reached the deck's end time, $(run.time).")
    run.prob.tspan[1] == run.time ||
        error("The next segment starts at $(run.prob.tspan[1]) and the run is at $(run.time); adapt! before advancing again.")
    inputs = run_inputs(run)
    dt = solver_step(inputs, run_mesh(run))
    push!(run.steps, dt)
    callback = sampler === nothing ? run.callback : solver_join_callbacks(run.callback, sampler)
    solution = guard_run(run, "solve") do
        solver_solve(run.prob, inputs, dt, callback)
    end
    fault = segment_fault(solution.t[end], run.prob.tspan[2], solution.u[end], solver_return_code(solution))
    fault === nothing || fail_run!(run, "segment", fault)
    run.u = solution.u[end]
    run.time = Float64(solution.t[end])
    run.segments += 1
    return solution
end

"""
    case_flags(run)

Ask the case's own adapt hook for flags on the run's current state, as
`amr_strategy!` does (`Projection.jl` lines 3125 to 3130), and return them
as a fresh `Vector{Cint}`, checked. The run is not changed, apart from the
solution being copied into the parameters' `uaux`, which the hook reads.
"""
function case_flags(run::RunningCase)
    check_current(run)
    params = run.prob.p
    solver_u2uaux!(params, run.u)
    flags = zeros(Cint, Int(params.mesh.nelem))
    solver_case_flags!(flags, run_inputs(run), params)
    return check_flags(flags, params.mesh.nelem)
end

"""
    adapt!(run, flags)

Realize `flags` on the run's mesh and carry the solution across, as
`amr_strategy!` does after its hook (`Projection.jl` lines 3141 to 3162):
`sem_setup` with the flags builds the adapted mesh and transfers `uaux`;
the initial condition and the parameters are rebuilt on the new mesh; the
transferred solution overwrites the rebuilt one; and a new problem is posed
over one remesh interval from the run's time. Time does not advance.

The flags are any checked `Vector{Cint}`, not only the hook's. The solution
is copied into `uaux` here too, so the call does not depend on `case_flags`
having run.
"""
function adapt!(run::RunningCase, flags)
    check_current(run)
    assert_one_rank()
    inputs = run_inputs(run)
    params = run.prob.p
    check_flags(flags, params.mesh.nelem)
    solver_u2uaux!(params, run.u)

    # Projection.jl lines 3141 to 3143.
    inputs[:lrestart] = false
    inputs[:lrestart_amr] = false
    sem, partitioned_model, uaux = solver_sem_setup(inputs, params.nparts, params.distribute,
        flags, run.partitioned_model, params.mesh, params.interp, params.project, params.uaux)

    # Lines 3146 to 3162.
    output_dir = run.built.case.output_dir
    qp = solver_initialize(sem.mesh, inputs, output_dir)
    tspan = [run.time, run.time + inputs[:amr_freq] * inputs[:Δt]]
    new_params, u = solver_params_setup(sem, qp, inputs, output_dir, tspan)
    solver_uaux2u!(u, uaux, new_params)

    run.prob = solver_next_problem(u, new_params)
    run.partitioned_model = partitioned_model
    run.u = u
    run.adapts += 1
    return run
end

"""
    repose!(run)

Pose the next segment on the mesh the run is on, with no rebuild: a
later-style problem over one remesh interval from the run's time, on the
parameters and the solution the run holds. It is the last thing `adapt!`
does, without the adapt, and it makes a second `advance!` possible with no
round between. No mesh is built, no adapt is counted and time does not
advance. The parameters keep the span they were built with, which nothing
in a solve reads.

An advance from a reposed problem ends on the bits an advance after a round
of all HOLD ends on (bridge B6.1's control, levels 0 to 3).
"""
function repose!(run::RunningCase)
    check_current(run)
    inputs = run_inputs(run)
    span = [run.time, run.time + inputs[:amr_freq] * inputs[:Δt]]
    run.prob = solver_pose(run.u, run.prob.p, span)
    return run
end

"""
    replay!(run)

Run a started case to the deck's end time as `time_loop!` does (lines 773
to 823): a first segment, then, while the end time is not reached, the
case's own flags, their realization and another segment. Returns the run.
"""
function replay!(run::RunningCase)
    advance!(run)
    while !finished(run)
        adapt!(run, case_flags(run))
        advance!(run)
    end
    return run
end
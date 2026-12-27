# Every name the glue reaches inside Jexpresso, GridapP4est, P4est_wrapper or
# Pkg is reached in this file and in no other (the solver contract v2, section
# 8, condition 1). The rest of the package calls the functions defined here.
# A function added here that repeats or calls solver source is added to the
# rebase twin-drift list with the file it lives in.
#
# Reached so far: the two packages' directories and versions, and Pkg's git
# hashes (B1.1); MPI, Dates and PartitionedArrays through Jexpresso, and
# Jexpresso's module as a namespace to bind and include into (B1.2); the
# solver's start after `sem_setup`, its two forms of `solve`, the adapt
# hook, the rebuild with flags and the output callback (B1.3); the mesh's
# counts, levels, corner coordinates, extrema and boundary-edge list, read
# for the contract's state (B2.1); the conforming and the 2:1 face lists of
# the DG build, read for the state's neighbors (B2.2); the forest of the
# model a run holds, walked for the state's families, and the wrapper
# package's directory and version (B2.3); GridapP4est's forest-only adapt
# and the destroy of the forest it returns, for the contract's dry run
# (B4.1). Repeated and not reached: the layout of the solution vector, read
# element by element for the contract's indicators (B5.1).
# Read for the indicators themselves (B5.2): the LGL nodes and weights, the
# mortar's interpolation and the conforming faces' reversal flags.
# Built for the interval accumulators (B6.2): a sampling callback of the glue's
# own, from the solver's callback types, and its join with the output callback.
# Read for the interval's mass (B6.3): the parameters' diagonal mass matrix.
# Reached for the contract's true error (B6.4): the loaded case's exact
# solution, by its name, and the integrator's time at a sample.
# Read for the contract's failure (B6.5): the return code of a solve, as text.
# Found for the contract's parameterized reset (B7.1): the loaded case's
# table of initial-condition parameters, by its name.
# Read for the contract's reset at a level (B7.2): the initial condition the
# parameters of a problem were built with.
# Built for output control (B8.1): a callback set that holds no callback.
# Changed for the frame on demand (B8.2): the frame writer takes the directory
# it writes into.

"The root directory of the Jexpresso source this process loaded."
jexpresso_root() = pkgdir(Jexpresso)

"The version of GridapP4est that Jexpresso loaded."
gridapp4est_version() = pkgversion(Jexpresso.GridapP4est)

"The package directory of the GridapP4est that Jexpresso loaded."
gridapp4est_root() = pkgdir(Jexpresso.GridapP4est)

"Git's hash of a directory's content, as `git rev-parse <commit>:<directory>` prints it."
tree_hex(path::AbstractString) = bytes2hex(Pkg.GitTools.tree_hash(path))

"Git's hash of one file's content, as `git rev-parse <commit>:<file>` prints it."
blob_hex(path::AbstractString) = bytes2hex(Pkg.GitTools.blob_hash(path))

# --- MPI, reached through Jexpresso -------------------------------------------
# Jexpresso loads MPI; the glue cannot load it by name. These repeat the
# standalone branch of src/run.jl, lines 81 to 87.

"Start MPI as `src/run.jl` does, by a bare `MPI.Init()`, unless it is started."
function mpi_start!()
    Jexpresso.MPI.Initialized() || Jexpresso.MPI.Init()
    return nothing
end

"The communicator that `src/run.jl` binds as `comm` in a standalone run."
mpi_world() = Jexpresso.MPI.COMM_WORLD

"The number of MPI ranks in the world communicator."
mpi_size() = Jexpresso.MPI.Comm_size(Jexpresso.MPI.COMM_WORLD)

"This process's rank in the world communicator."
mpi_rank() = Jexpresso.MPI.Comm_rank(Jexpresso.MPI.COMM_WORLD)

"MPI's state as `name => value` pairs of text, for a probe."
function mpi_state()
    started = Jexpresso.MPI.Initialized()
    ended = Jexpresso.MPI.Finalized()
    live = started && !ended
    return [
        "initialized" => string(started),
        "finalized" => string(ended),
        "size" => live ? string(mpi_size()) : "",
        "rank" => live ? string(mpi_rank()) : "",
        "thread level" => live ? string(Jexpresso.MPI.Query_thread()) : "",
    ]
end

# --- Jexpresso's module as a namespace -----------------------------------------
# src/run.jl is a script that `run_case` includes into Jexpresso's module, so
# its assignments are globals of that module and the files it includes define
# their functions there. The glue repeats both from outside.
#
# A name Jexpresso only imports must never be written against its module here
# or in a probe: `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` and
# `getglobal(Jexpresso, :rank)` each bind `rank` to LinearAlgebra's function
# for the life of the process, and the assignment below then fails. The three
# functions take the name as a value and look nothing up while compiling.

"""
    solver_bind!(name, value)

Make `name` a global of Jexpresso's module holding `value`, as an assignment
at the top level of `src/run.jl` does.
"""
solver_bind!(name::Symbol, value) = Core.eval(Jexpresso, Expr(:(=), name, QuoteNode(value)))

"Whether Jexpresso's module owns `name`, read from its list of names: it binds nothing."
solver_owns(name::Symbol) = name in names(Jexpresso; all=true)

"The value of a global that Jexpresso's module owns."
function solver_value(name::Symbol)
    solver_owns(name) || error("Jexpresso's module does not own the name $name.")
    return Core.eval(Jexpresso, name)
end

"Include a file into Jexpresso's module, as `src/run.jl` includes a case's files."
solver_include(path::AbstractString) = Base.include(Jexpresso, path)

# --- Dates and PartitionedArrays, reached through Jexpresso --------------------

"A time stamp in the format `src/run.jl` gives an output directory (lines 287 to 303)."
output_stamp() = Jexpresso.Dates.format(Jexpresso.Dates.now(), "dduyyyy-HHMMSS")

"""
The `distribute` closure that `src/run.jl` hands to `driver` (lines 420 to 430).
`with_mpi` returns what its block returns and frees nothing, so the closure
outlives the call: it holds the world communicator and no other state.
"""
take_distribute() = Jexpresso.PartitionedArrays.with_mpi(identity)

# --- Calls into the solver -------------------------------------------------------
# Each goes through `Base.invokelatest`. A running function sees the methods
# that existed when it was entered: the loader has just included a case's
# files, and a direct call would not see what they define. `sem_setup` is the
# hard form of that: it is the solver's own function, and it calls the case's
# preadapt hook several calls down. `invokelatest` takes the newest world at
# the call, and everything below it runs there.

"The case's `user_inputs()`, as `src/run.jl` line 177 calls it."
solver_user_inputs() = Base.invokelatest(solver_value(:user_inputs))

"Drop any prefetched cache payload: `src/run.jl` line 175."
solver_clear_prefetched!() = Base.invokelatest(Jexpresso.je_clear_prefetched_caches!)

"""
Fill the deck's defaults: `src/run.jl` line 278, `src/io/mod_inputs.jl` line 4.
It reads the globals `parsed_equations`, `parsed_equations_case_name` and
`user_input_file` of Jexpresso's module, and prints the deck as a table.
"""
solver_fill_defaults!(inputs::Dict, rank::Integer) =
    Base.invokelatest(Jexpresso.mod_inputs_user_inputs!, inputs, rank)

"""
`ENERGY_EQUATION_THETA`, the constant `Ref` of `src/run.jl` lines 335 to 338,
which `src/kernel/physics/soundSpeed.jl` reads. Evaluated in Jexpresso's
module in `run.jl`'s own words, so a second evaluation leaves the constant.
"""
function solver_set_energy_flag!(inputs::Dict)
    Core.eval(Jexpresso, :(
        if !@isdefined(ENERGY_EQUATION_THETA)
            const ENERGY_EQUATION_THETA = Ref{Bool}(false)
        end
    ))
    solver_value(:ENERGY_EQUATION_THETA)[] = (inputs[:energy_equation] == "theta")
    return nothing
end

"""
`sem_setup` as `driver` calls it at a run's start: `problems/drivers.jl` line
213, `src/kernel/infrastructure/sem_setup.jl` line 132. Returns its named
tuple and the partitioned model.
"""
solver_sem_setup(inputs::Dict, nparts::Integer, distribute) =
    Base.invokelatest(Jexpresso.sem_setup, inputs, nparts, distribute)

# --- The mesh, read ---------------------------------------------------------------

"""
    mesh_summary(sem)

Counts and hashes of the mesh in `sem_setup`'s named tuple, as `name => value`
pairs of text, for a probe. The fields are `St_mesh`'s
(`src/kernel/mesh/meshStructs.jl`): the face lists are those of the DG build
(`dg_face_*` conforming, `dg_ncf_*` one entry per mortar child half,
`dg_ncfp_*` one row per mortar parent face).
"""
function mesh_summary(sem)
    mesh = sem.mesh
    levels = mesh.ad_lvl
    return [
        "nelem" => string(mesh.nelem),
        "npoin" => string(mesh.npoin),
        "ngl" => string(mesh.ngl),
        "nsd" => string(mesh.nsd),
        "levels" => string(length(levels)),
        "elements at level 0" => string(count(==(0), levels)),
        "elements at level 1" => string(count(==(1), levels)),
        "conforming faces" => string(length(mesh.dg_face_eL)),
        "mortar child halves" => string(length(mesh.dg_ncf_c)),
        "mortar parent faces" => string(length(mesh.dg_ncfp_p)),
        "hash of coords" => string(hash(mesh.coords); base=16),
        "hash of connijk" => string(hash(mesh.connijk); base=16),
        "hash of ad_lvl" => string(hash(levels); base=16),
    ]
end

"Whether the inputs ask for the CPU backend, as `problems/drivers.jl` line 238 tests it."
solver_backend_is_cpu(inputs::Dict) = inputs[:backend] == Jexpresso.KernelAbstractions.CPU()

# --- The run after sem_setup -------------------------------------------------------
# What `driver` does after `sem_setup` (problems/drivers.jl lines 250 to 305),
# what `time_loop!` does around its two forms of `solve`
# (src/kernel/solvers/TimeIntegrators.jl lines 241, 548 to 549, 773 to 784 and
# 807 to 823) and what `amr_strategy!` calls
# (src/kernel/Adaptivity/Projection.jl lines 3119 to 3165). Each call goes
# through `invokelatest`: `initialize` and the adapt hook are the case's own
# functions, and `solve` reaches the case's flux several calls down.

"The floating-point type `driver` and `amr_strategy!` pass on: the solver's `TFloat`."
solver_float() = Jexpresso.TFloat

"The case's `initialize`, as `driver` calls it: `problems/drivers.jl` line 250."
solver_initialize(mesh, inputs::Dict, output_dir::AbstractString) =
    Base.invokelatest(solver_value(:initialize), mesh.SD, 0, mesh, inputs, String(output_dir), solver_float())

"The first segment's time span: `problems/drivers.jl` line 260, `src/io/mod_inputs.jl` line 1720."
solver_build_tspan(inputs::Dict) = Base.invokelatest(Jexpresso.build_tspan, inputs, solver_float())

"""
`params_setup`, as `driver` (line 283) and `amr_strategy!` (line 3151) call
it. Returns the parameters and the solution vector. The parameters carry
`interp`, `project`, `nparts` and `distribute`, which an adapt reads back.
"""
solver_params_setup(sem, qp, inputs::Dict, output_dir::AbstractString, tspan) =
    Base.invokelatest(Jexpresso.params_setup, sem, qp, inputs, String(output_dir), solver_float(), tspan)

"The warm-up `driver` runs before the time loop (line 305). It restores the state it advances."
solver_warmup!(inputs::Dict, params, u, partitioned_model) =
    Base.invokelatest(Jexpresso.precompile_warmup_run!, inputs, params, u, partitioned_model, false, nothing)

"The first segment's problem: `TimeIntegrators.jl` line 241."
solver_first_problem(u, params) = Base.invokelatest(
    Jexpresso.ODEProblem{true, Jexpresso.FullSpecialize}, Jexpresso.rhs!, u, params.tspan, params)

"A later segment's problem, as `amr_strategy!` builds it: `Projection.jl` lines 3159 to 3162."
solver_next_problem(u, params) =
    Base.invokelatest(Jexpresso.ODEProblem, Jexpresso.rhs!, u, params.tspan, params)

"""
The step a solve is handed: `TimeIntegrators.jl` lines 548 to 549 and 810 to
811. It follows the finest level present, not the deck's maximum. On one rank
the reduction over ranks is the maximum itself.
"""
solver_step(inputs::Dict, mesh) = Float32(inputs[:Δt] / (2.0^(maximum(mesh.ad_lvl; init=0))))

"""
A segment's `solve`, one form for every segment: the later segments' call
(`TimeIntegrators.jl` lines 813 to 818) with the first segment's check for a
state that is not finite, in its one-rank form (lines 731 to 771). The first
segment's own call (lines 773 to 784) also passes a `saveat` range over the
whole run and its stop times sorted. Neither changes the state a segment ends
on: bridge B6.1's control read one final state from both calls, bit for bit,
on every problem it posed.
"""
function solver_solve(prob, inputs::Dict, dt, callback)
    unstable(dt_, u_, p_, t_) = !all(isfinite, u_)
    return Base.invokelatest(Jexpresso.solve, prob, inputs[:ode_solver];
        dt=Float32(dt), callback=callback, tstops=inputs[:diagnostics_at_times],
        save_everystep=false, adaptive=inputs[:ode_adaptive_solver],
        unstable_check=unstable, saveat=[])
end

"The steps a solve took: the integrator's own count of accepted steps."
solver_steps(solution) = Int(solution.stats.naccept)

"""
The return code a solve ended with, as text: `Success` for a segment that ran
to its end, `Unstable` when the check for a state that is not finite stopped
it. It is read for a failure's message and never judged. The integrator runs
that check before every step but the first and not after the last, so a
segment can end on `Success` with a state that is not finite (bridge B6.5's
control).
"""
solver_return_code(solution) = string(solution.retcode)

"""
A later segment's problem over `span`, on parameters that exist already:
`solver_next_problem` with a span of its own. Nothing the right-hand side
reads depends on the span the parameters were built with.
"""
solver_pose(u, params, span) = Base.invokelatest(Jexpresso.ODEProblem, Jexpresso.rhs!, u, span, params)

"Copy the solution vector into the node-by-variable array: `Projection.jl` line 3125."
solver_u2uaux!(params, u) = Base.invokelatest(
    Jexpresso.u2uaux!, @view(params.uaux[:, :]), u, params.neqs, params.mesh.npoin)

"Copy a node-by-variable array into a solution vector: `Projection.jl` line 3158."
solver_uaux2u!(u, uaux, params) =
    Base.invokelatest(Jexpresso.uaux2u!, u, uaux, params.neqs, params.mesh.npoin)

"""
    solver_sampled_ic!(u, params)

Write into the solution vector `u` the initial condition that `params` were
built with: the case's `initialize` sampled on the parameters' mesh, as
`params_setup` packs it (`src/kernel/infrastructure/params_setup.jl` lines
293 to 300). The parameters keep it in `qp.qn`, one column per variable.
After an adapt the solution vector holds the transferred solution instead
(`Projection.jl` line 3158), and this writes the sampled one back. Returns
`u`. A reset calls it before any solve has run on these parameters.

Refused: a `qp.qn` with fewer rows than the mesh has nodes or fewer columns
than there are variables, and a vector whose length is not theirs.
"""
function solver_sampled_ic!(u::AbstractVector, params)
    sampled = params.qp.qn
    npoin, nvar = Int(params.mesh.npoin), Int(params.neqs)
    (size(sampled, 1) >= npoin && size(sampled, 2) >= nvar) ||
        error("The parameters' initial condition is $(size(sampled)); JexpressoGlue reads $npoin nodes and $nvar variables from it.")
    length(u) == npoin * nvar ||
        error("The solution vector has $(length(u)) entries for $npoin nodes and $nvar variables.")
    solver_uaux2u!(u, sampled, params)
    return u
end

"""
Fill `flags` by the case's adapt hook, as `amr_strategy!` does through
`do_adapt!`: `Projection.jl` lines 3127 to 3130 and 3099 to 3113. The hook
reads `params.uaux`, so the solution is copied there first.
"""
function solver_case_flags!(flags, inputs::Dict, params)
    mp = params.mp
    Base.invokelatest(Jexpresso.do_adapt!, flags, inputs, params.mesh, params.uaux, params.qp,
        mp.Tabs, mp.qn, mp.qc, mp.qi, mp.qr, mp.qs, mp.qg, mp.Pr, mp.Ps, mp.Pg,
        mp.S_micro, mp.qsatt)
    return flags
end

"""
`sem_setup` with flags, as `amr_strategy!` calls it: `Projection.jl` line
3143. It builds the adapted mesh and returns the named tuple, the new model
and `uaux` transferred onto the new mesh. The mesh reader copies the flags
into a `Vector{Cint}` of its own (`src/kernel/mesh/mesh.jl` lines 1934 to
1939); the caller's vector is not written.
"""
solver_sem_setup(inputs::Dict, nparts::Integer, distribute, flags, partitioned_model, mesh, interp, project, uaux) =
    Base.invokelatest(Jexpresso.sem_setup, inputs, nparts, distribute, flags, partitioned_model, mesh, interp, project, uaux)

# --- Output: the initial frame and the output callback ---------------------------
# `time_loop!` writes the initial frame itself (TimeIntegrators.jl lines 285 to
# 315) and every later frame from a callback it builds as a closure over its
# own variables (lines 406 to 471). The closure cannot be borrowed, so its
# lines are repeated here.

"Whether frames are listed in `simulation.pvd`: `TimeIntegrators.jl` line 258, on rank 0."
solver_lists_frames(inputs::Dict) = inputs[:outformat] == Jexpresso.VTK()

"Start `simulation.pvd`: `TimeIntegrators.jl` lines 261 to 268, the branch of a run that is not a restart."
solver_pvd_start!(path::AbstractString) = Base.invokelatest(Jexpresso.init_pvd_file, path)

"Add one frame to `simulation.pvd`: `TimeIntegrators.jl` lines 311 and 458."
solver_pvd_entry!(path::AbstractString, time, frame::Integer) =
    Base.invokelatest(Jexpresso.append_pvd_entry, path, time, "iter_$(frame).pvtu")

"The initial frame's number: `TimeIntegrators.jl` line 285."
solver_first_frame(inputs::Dict) =
    something(findfirst(x -> x == inputs[:tinit], inputs[:diagnostics_at_times]), 1)

"""
Write one frame: the `write_output` call of `TimeIntegrators.jl` lines 293 to
309 (the initial frame) and 437 to 450 (the callback), which differ only in
where the state comes from.

`directory` is where the frame's files go: `iter_<frame>.pvtu` and, beside it,
the directory `iter_<frame>`. It is the run's output directory unless the
caller names another, as a frame written on demand does (bridge roadmap B8.2).
The writer copies the solution into `params.uaux` before it writes the file.
"""
function solver_write_frame(params, u, time, frame::Integer, inputs::Dict; directory=inputs[:output_dir])
    dsgs = inputs[:lvisc] == true &&
        (params.VT == Jexpresso.DSGS() || params.VT == Jexpresso.DSGS_MHD() || params.VT == Jexpresso.DSGS_SW())
    Base.invokelatest(Jexpresso.write_output, params.SD, u, params.uaux, time, frame,
        params.mesh, params.mp,
        params.connijk_original, params.poin_in_bdy_face_original,
        params.x_original, params.y_original, params.z_original,
        String(directory), inputs,
        params.qp.qvars, params.qp.qoutvars,
        inputs[:outformat];
        nvar=params.qp.neqs, qexact=params.qp.qe,
        μ_dsgs_pnode=dsgs ? params.μ_dsgs_pnode : nothing,
        schlieren=Base.invokelatest(Jexpresso.maybe_compute_schlieren, inputs, params, u),
        Minv=params.Minv)
    return nothing
end

"""
    solver_output_callback(inputs, frame, pvd_path, current_model)

The output callback of `time_loop!` (`TimeIntegrators.jl` lines 406 to 471),
alone in a callback set: at each time in `:diagnostics_at_times` it prints the
time, computes the CFL number, writes a frame, lists it in the `.pvd` file
and, under `:lamr`, writes the forest's checkpoint.

`frame` holds the number of the frame being written. `current_model` is a
function of no arguments that returns the partitioned model of the mesh the
run is on: the solver's closure reads that from a variable its loop
reassigns at every adapt. The mesh itself is read from the integrator's own
parameters, which are the current problem's.

The solver's functions are called directly here: the callback runs inside a
`solve` that was entered through `invokelatest`.
"""
function solver_output_callback(inputs::Dict, frame::Base.RefValue{Int}, pvd_path::AbstractString, current_model)
    dosetimes = inputs[:diagnostics_at_times]
    lists = solver_lists_frames(inputs)
    function condition(u, t, integrator)
        index = findfirst(x -> x == t, dosetimes)
        index === nothing && return false
        frame[] = index
        return true
    end
    function affect!(integrator)
        index = frame[]
        params = integrator.p
        Jexpresso.println_rank(" #  t=", integrator.t; msg_rank=0)
        dt = solver_step(inputs, params.mesh)
        Jexpresso.computeCFL(params.mesh.npoin, params.qp.neqs, params.mp,
            params.uaux[:, end], Float32(dt), params.mesh.Δeffective_s,
            integrator, params.SD; visc=inputs[:μ])
        solver_write_frame(params, integrator.u, integrator.t, index, inputs)
        lists && solver_pvd_entry!(pvd_path, integrator.t, index)
        if get(inputs, :lamr, false)
            Jexpresso._ensure_amr_loaded!()
            Jexpresso.write_p4est_checkpoint(inputs[:output_dir], index, current_model())
        end
        return nothing
    end
    return Jexpresso.CallbackSet(Jexpresso.DiscreteCallback(condition, affect!))
end

# --- A sampler inside a solve -------------------------------------------------------
# The contract's interval accumulators are sampled between a solve's steps
# (bridge roadmap B6.2). The solver has no callback for that, so this one is
# the glue's own, built from the callback types the output callback is built
# from.

"""
    solver_sampling_callback(sample!, cadence)

A callback that hands the integrator's state and its time to `sample!` after
every `cadence`-th accepted step of the solve it is given to. The steps are
counted here, from 1 at the solve's first step, so one callback serves one
solve. `sample!` takes the state vector and the time that state is at, and
must not write the state.

The state is marked not modified after a sample, so the integrator
re-evaluates nothing, and the callback saves no point, so the solution a
solve returns holds what it holds without it. Bridge B6.2's control read one
final state, bit for bit, with this callback and without it.

The solver's function is called directly here: the callback runs inside a
`solve` that was entered through `invokelatest`.
"""
function solver_sampling_callback(sample!, cadence::Integer)
    steps = Ref(0)
    function condition(u, t, integrator)
        steps[] += 1
        return steps[] % cadence == 0
    end
    function affect!(integrator)
        sample!(integrator.u, Float64(integrator.t))
        Jexpresso.u_modified!(integrator, false)
        return nothing
    end
    return Jexpresso.DiscreteCallback(condition, affect!; save_positions=(false, false))
end

"The output callback's set and a sampler in one set, the output callback first."
solver_join_callbacks(callback, sampler) = Jexpresso.CallbackSet(callback, sampler)

"""
A callback set that holds no callback: what a run started with output off is
solved with (bridge roadmap B8.1). A sampler joins it as it joins the output
callback's set.
"""
solver_no_callback() = Jexpresso.CallbackSet()

# --- The run, read ------------------------------------------------------------------

"""
Each element's level as its size implies it: the base-2 logarithm of the
widest element's x extent over the element's own, rounded. It reads the
corner nodes through `connijk` and never `ad_lvl`, so it can be compared with
`ad_lvl` less its minimum. It assumes axis-aligned elements of one base
width.
"""
function levels_from_size(mesh)
    ngl = mesh.ngl
    width = map(1:mesh.nelem) do e
        xs = (mesh.x[mesh.connijk[e, 1, 1]], mesh.x[mesh.connijk[e, ngl, 1]],
              mesh.x[mesh.connijk[e, 1, ngl]], mesh.x[mesh.connijk[e, ngl, ngl]])
        maximum(xs) - minimum(xs)
    end
    widest = maximum(width)
    return [round(Int, log2(widest / w)) for w in width]
end

"""
    state_summary(params, u, time)

The mesh and the solution of a run at one time, as `name => value` pairs of
text, for a probe. `params` is a problem's parameters and `u` its solution
vector.
"""
function state_summary(params, u, time)
    mesh = params.mesh
    levels = mesh.ad_lvl
    npoin = Int(mesh.npoin)
    mass = ndims(params.M) == 1 && params.neqs == 1 ?
        string(dot(params.M, view(u, 1:npoin))) : "not computed"
    return [
        "time" => string(time),
        "nelem" => string(mesh.nelem),
        "npoin" => string(npoin),
        "elements at level 0" => string(count(==(0), levels)),
        "elements at level 1" => string(count(==(1), levels)),
        "finest level" => string(maximum(levels; init=0)),
        "levels match sizes" => string(levels_from_size(mesh) == levels .- minimum(levels)),
        "mass" => mass,
        "hash of solution" => string(hash(u); base=16),
        "hash of coords" => string(hash(mesh.coords); base=16),
        "hash of ad_lvl" => string(hash(levels); base=16),
    ]
end

# --- The mesh of a run, read for the contract's state ----------------------------
# The fields are `St_mesh`'s (src/kernel/mesh/meshStructs.jl). Under the DG
# build in 2D `connijk` is nelem by ngl by ngl by 1, with i ascending in x and
# j in y (src/kernel/mesh/mesh.jl lines 2338 and 5393 to 5440), and `coords`
# has one row per axis and one column per node, three rows always (lines 2288
# and 6502 to 6509). Rows 1 and 2 hold what `x` and `y` hold.

"The mesh's element count, node count, nodes per element side and dimension, as `Int`s."
mesh_counts(mesh) =
    (nelem=Int(mesh.nelem), npoin=Int(mesh.npoin), ngl=Int(mesh.ngl), nsd=Int(mesh.nsd))

"Each element's refinement level as the solver holds it: `ad_lvl`, counted from the mesh the reader built."
mesh_levels(mesh) = mesh.ad_lvl

"""
    mesh_corners(mesh)

The x and the y coordinates of each element's four corner nodes, as two
`(nelem, 4)` matrices. The columns are the lattice corners (1,1), (ngl,1),
(1,ngl) and (ngl,ngl), in that order.
"""
function mesh_corners(mesh)
    nelem, ngl = Int(mesh.nelem), Int(mesh.ngl)
    xs = Matrix{Float64}(undef, nelem, 4)
    ys = Matrix{Float64}(undef, nelem, 4)
    for e in 1:nelem
        for (k, (i, j)) in enumerate(((1, 1), (ngl, 1), (1, ngl), (ngl, ngl)))
            ip = mesh.connijk[e, i, j]
            xs[e, k] = mesh.coords[1, ip]
            ys[e, k] = mesh.coords[2, ip]
        end
    end
    return xs, ys
end

"The domain's lower and upper corners: the extrema of the node coordinates on each axis."
function mesh_extrema(mesh)
    npoin = Int(mesh.npoin)
    x = view(mesh.coords, 1, 1:npoin)
    y = view(mesh.coords, 2, 1:npoin)
    return [minimum(x), minimum(y)], [maximum(x), maximum(y)]
end

"""
    mesh_boundary_edges(mesh)

The boundary-edge list: each edge's tag, the empty string for an edge with
none, and its nodes' x and y coordinates as two `(nedges, ngl)` matrices.
Under the DG build the list holds the tagged edges, less the periodic-tagged
ones on a natively periodic mesh, with point ids rebuilt from `connijk`
(`mesh.jl` lines 3012 to 3125 and the assignment at 3158). The face census
fails the build when an element side is claimed by nothing (lines 5857 to
5899), so every wall side is a row here.
"""
function mesh_boundary_edges(mesh)
    points = mesh.poin_in_bdy_edge
    nedges, ngl = size(points, 1), Int(mesh.ngl)
    tags = String[tag === nothing ? "" : String(tag) for tag in mesh.bdy_edge_type]
    length(tags) == nedges ||
        error("The mesh has $(length(tags)) boundary-edge tags for $nedges boundary edges.")
    xs = Matrix{Float64}(undef, nedges, ngl)
    ys = Matrix{Float64}(undef, nedges, ngl)
    for edge in 1:nedges, k in 1:ngl
        ip = points[edge, k]
        xs[edge, k] = mesh.coords[1, ip]
        ys[edge, k] = mesh.coords[2, ip]
    end
    return tags, xs, ys
end

"""
    mesh_conforming_faces(mesh)

The conforming face list of the DG build: for each face its two elements and
each one's slice of the face, as the solver's own four vectors (`dg_face_eL`,
`dg_face_eR`, `dg_face_lfL`, `dg_face_lfR`). The elements are the solver's
1-based ids. A slice is 1 for x-min, 2 for x-max, 3 for y-min and 4 for y-max
(`meshStructs.jl` lines 257 to 263). A face across the wrap of a natively
periodic mesh is a row like any other (`mesh.jl` lines 5576 to 5609). The
vectors are the solver's: the caller reads them and writes nothing.
"""
mesh_conforming_faces(mesh) =
    (mesh.dg_face_eL, mesh.dg_face_eR, mesh.dg_face_lfL, mesh.dg_face_lfR)

"""
    mesh_mortar_faces(mesh)

The 2:1 face list of the DG build, one entry per child half: the child, the
parent, `half`, and the child's and the parent's slice of the face, as the
solver's own five vectors (`dg_ncf_c`, `dg_ncf_p`, `dg_ncf_half`,
`dg_ncf_lfc`, `dg_ncf_lfp`). `half` is 1 for the child on the upper half of
the parent's side and 2 for the lower: the mesh reader takes it from p4est's
glue and turns it over on the parent's y faces (`mesh.jl` lines 2578 to
2587), and the flux uses it as the half of `interp`
(`src/kernel/operators/dg_fluxes.jl` lines 297 to 308). The vectors are the
solver's: the caller reads them and writes nothing.
"""
mesh_mortar_faces(mesh) =
    (mesh.dg_ncf_c, mesh.dg_ncf_p, mesh.dg_ncf_half, mesh.dg_ncf_lfc, mesh.dg_ncf_lfp)

"The number of 2:1 parent faces: one row of `dg_ncfp_p` for each."
mesh_mortar_parent_count(mesh) = length(mesh.dg_ncfp_p)

"The number of solution variables: the parameters' `neqs`."
solver_nvar(params) = Int(params.neqs)

# --- The solution, read element by element for the contract's indicators ---------
# The solution vector holds one variable after another, each over all nodes:
# entry (v - 1) * npoin + ip is variable v at node ip. That is the layout
# `u2uaux!` unpacks (src/kernel/operators/rhs.jl lines 29 to 35) and
# `params_setup` packs (src/kernel/infrastructure/params_setup.jl lines 293
# to 296). It is repeated here and the solver's function is not called: the
# solver unpacks into the parameters' `uaux`, and a read for an indicator
# writes nothing a run holds.

"""
    solution_values(u, mesh, nvar)

The solution vector `u` element by element, as a fresh
`(nelem, ngl, ngl, nvar)` array of `Float64`: entry `[e, i, j, v]` is
variable `v` at the node `connijk[e, i, j, 1]`. Under the DG build each
element owns its nodes, so no value is read twice. It takes the vector and
the mesh and no run, so it can be handed the state inside a solve.

Refused: a vector whose length is not `npoin * nvar`, and a `connijk` that
is not `(nelem, ngl, ngl, 1)`, which is the 2D form.
"""
function solution_values(u::AbstractVector, mesh, nvar::Integer)
    npoin, nelem, ngl = Int(mesh.npoin), Int(mesh.nelem), Int(mesh.ngl)
    length(u) == npoin * nvar ||
        error("The solution vector has $(length(u)) entries for $npoin nodes and $nvar variables.")
    connijk = mesh.connijk
    size(connijk) == (nelem, ngl, ngl, 1) ||
        error("connijk has size $(size(connijk)); JexpressoGlue reads a 2D mesh's, ($nelem, $ngl, $ngl, 1).")
    return gather_values(u, connijk, npoin, nelem, ngl, Int(nvar))
end

"""
The loop of `solution_values`, behind a call of its own: `mesh.connijk` has
no type the compiler knows where it is read, and here it does.
"""
function gather_values(u, connijk, npoin::Int, nelem::Int, ngl::Int, nvar::Int)
    values = Array{Float64,4}(undef, nelem, ngl, ngl, nvar)
    for v in 1:nvar, j in 1:ngl, i in 1:ngl, e in 1:nelem
        values[e, i, j, v] = u[(v - 1) * npoin + connijk[e, i, j, 1]]
    end
    return values
end

# --- The mass matrix, read for the contract's mass --------------------------------
# Under the DG build the parameters' `M` is a vector with one entry per node:
# the row sum of the node's element mass matrix, which under collocated LGL
# quadrature is the product of the node's two weights and the element's
# Jacobian (src/kernel/infrastructure/element_matrices.jl, the DG method of
# `matrix_wrapper`, with `build_mass_matrix!` and `DSS_mass!`). Its sum is the
# domain's area, and its product with one variable's nodal values is the LGL
# quadrature of that variable. An adapt builds a new one, so it is read from
# the parameters of the problem a run holds, at every call. The vector is the
# solver's: the caller reads it and writes nothing.

"""
    solver_mass_matrix(params)

The diagonal mass matrix of a problem's parameters, one entry per node.
Refused: anything but a `Vector{Float64}` with one entry per node of the
parameters' mesh, which is a build whose mass matrix is not diagonal or not
in double precision.
"""
function solver_mass_matrix(params)
    M = params.M
    M isa Vector{Float64} ||
        error("The mass matrix is a $(typeof(M)); JexpressoGlue's mass reads a Vector{Float64}, the diagonal of the DG build.")
    npoin = Int(params.mesh.npoin)
    length(M) == npoin ||
        error("The mass matrix has $(length(M)) entries for $npoin nodes.")
    return M
end

"""
    solution_masses(u, M, nvar)

The total of each variable of the solution vector `u` under the diagonal mass
matrix `M`: a fresh `Vector{Float64}` of `nvar` entries, entry `v` the product
of `M` with variable `v`'s nodal values, which are entries
`(v - 1) * npoin + 1` to `v * npoin` of `u` (the layout `solution_values`
reads). For one variable it is the mass `state_summary` prints, by the same
call. It takes arrays and no run, so it can be handed vectors made by hand.

Refused: a vector whose length is not `nvar` times the length of `M`.
"""
function solution_masses(u::AbstractVector, M::AbstractVector, nvar::Integer)
    npoin = length(M)
    length(u) == npoin * nvar ||
        error("The solution vector has $(length(u)) entries for $npoin nodes and $nvar variables.")
    return Float64[dot(M, view(u, ((v - 1) * npoin + 1):(v * npoin))) for v in 1:nvar]
end

# --- The basis and the mortar's interpolation, read for the contract's indicators --
# `sem_setup` returns the LGL nodes as `ξ` and the weights as `ω`
# (src/kernel/infrastructure/sem_setup.jl, its two returns). The parameters
# carry the weights and not the nodes (params_setup.jl, the tuple of a run
# with no Laguerre elements), so the nodes are read from a build's named
# tuple. They follow the polynomial order alone, so one build's nodes serve
# every mesh of its run. `interp` is `build_projection_1d`'s
# (src/kernel/Adaptivity/Projection.jl lines 215 to 256): `interp[b, a, h]`
# evaluates a parent's trace at node `b` of child half `h`, and half 1 is the
# upper half of the parent's side, the half `dg_ncf_half` holds. The arrays
# are the solver's: the caller reads them and writes nothing.

"The LGL nodes on [-1, 1], from a build's named tuple. Refused: nodes that are not a `Vector{Float64}`."
function solver_nodes(sem)
    nodes = sem.ξ
    nodes isa Vector{Float64} ||
        error("The solver's nodes are a $(typeof(nodes)); JexpressoGlue's indicators read a Vector{Float64}.")
    return nodes
end

"The LGL weights, from a problem's parameters. Refused: weights that are not a `Vector{Float64}`."
function solver_weights(params)
    weights = params.ω
    weights isa Vector{Float64} ||
        error("The solver's weights are a $(typeof(weights)); JexpressoGlue's indicators read a Vector{Float64}.")
    return weights
end

"The mortar's interpolation, `(ngl, ngl, 2)`, from a problem's parameters. Refused: anything but an `Array{Float64,3}`."
function solver_interp(params)
    interp = params.interp
    interp isa Array{Float64,3} ||
        error("The mortar's interp is a $(typeof(interp)); JexpressoGlue's indicators read an Array{Float64,3}.")
    return interp
end

"""
    mesh_face_reversals(mesh)

For each conforming face, whether its second element's trace runs against
the first's: the solver's `dg_face_revR`, which the flux reads beside the
four vectors of `mesh_conforming_faces`
(`src/kernel/operators/dg_fluxes.jl` line 170).
"""
mesh_face_reversals(mesh) = mesh.dg_face_revR

# --- The forest of a run's model, read for the contract's families ---------------
# The model is GridapP4est's `OctreeDistributedDiscreteModel`, a mutable struct
# that holds the p4est forest of the mesh it describes as a raw pointer
# (`ptr_pXest`; OctreeDistributedDiscreteModels.jl lines 284 to 348 of the
# verified package). Its finalizer destroys the forest (lines 492 to 509), so
# the pointer is read only while the model is held, under `GC.@preserve`, and
# nothing read through it leaves this file. The solver reads the same two
# fields for its checkpoint (src/io/write_output.jl lines 1557 to 1558) and
# walks the forest in this order to refill its levels at a restart
# (`read_ad_lvl_from_p4est`, src/kernel/mesh/mesh.jl lines 6247 to 6268).
# Indices into a forest's trees and a tree's leaves are 0-based
# (P4est_wrapper's api_fixes.jl lines 11 to 21 and 45 to 53).

"The version of P4est_wrapper that Jexpresso loaded."
p4est_wrapper_version() = pkgversion(Jexpresso.P4est_wrapper)

"The package directory of the P4est_wrapper that Jexpresso loaded."
p4est_wrapper_root() = pkgdir(Jexpresso.P4est_wrapper)

"""
    forest_leaves(model)

The leaves of the model's forest in p4est's order, tree by tree: for each
leaf its tree (0-based) and its level, as two `Vector{Int}`, and `starts`,
the 1-based index of the first of every four consecutive leaves of one tree
that p4est calls a family (`p4est_quadrant_is_family`, the test its coarsening
applies). Leaf k is the solver's element k: GridapP4est numbers a model's
cells by this walk (PXestTypeMethods.jl lines 367 to 379 and 2157 to 2180).

Refused: a forest that is not a 2D p4est; one on more than one rank; a tree
whose own offset is not the walk's count; and a walk whose count of leaves
is not the forest's own.
"""
function forest_leaves(model)
    model.pXest_type isa Jexpresso.GridapP4est.P4estType ||
        error("The model's forest is a $(typeof(model.pXest_type)); JexpressoGlue walks a 2D p4est only.")
    ptr = model.ptr_pXest
    (ptr isa Ptr{Jexpresso.P4est_wrapper.p4est_t} && ptr != C_NULL) ||
        error("The model's forest pointer is a $(typeof(ptr)), or null; JexpressoGlue walks a live 2D p4est only.")
    tree_of = Int[]
    level = Int[]
    starts = Int[]
    GC.@preserve model begin
        forest = unsafe_load(ptr)
        forest.mpisize == 1 ||
            error("The forest is on $(forest.mpisize) ranks; JexpressoGlue walks a forest on one.")
        for t in Int(forest.first_local_tree):Int(forest.last_local_tree)
            tree = unsafe_load(Jexpresso.P4est_wrapper.p4est_tree_array_index(forest.trees, t))
            leaves = Int(tree.quadrants.elem_count)
            base = length(level)
            tree.quadrants_offset == base ||
                error("Tree $t starts at leaf $(tree.quadrants_offset) by its own offset and at leaf $base by the walk.")
            for i in 0:leaves-1
                leaf = unsafe_load(Jexpresso.P4est_wrapper.p4est_quadrant_array_index(tree.quadrants, i))
                push!(tree_of, t)
                push!(level, Int(leaf.level))
            end
            # A family is four consecutive leaves of one tree, so the scan
            # never looks across a tree's end.
            j = 0
            while j + 3 < leaves
                q0 = Jexpresso.P4est_wrapper.p4est_quadrant_array_index(tree.quadrants, j)
                q1 = Jexpresso.P4est_wrapper.p4est_quadrant_array_index(tree.quadrants, j + 1)
                q2 = Jexpresso.P4est_wrapper.p4est_quadrant_array_index(tree.quadrants, j + 2)
                q3 = Jexpresso.P4est_wrapper.p4est_quadrant_array_index(tree.quadrants, j + 3)
                if Jexpresso.P4est_wrapper.p4est_quadrant_is_family(q0, q1, q2, q3) != 0
                    push!(starts, base + j + 1)
                    j += 4
                else
                    j += 1
                end
            end
        end
        length(level) == forest.local_num_quadrants ||
            error("The walk found $(length(level)) leaves and the forest holds $(forest.local_num_quadrants).")
    end
    return (tree=tree_of, level=level, starts=starts)
end

# --- The forest-only adapt, for the contract's dry run -----------------------------
# The adapt of a model is `_refine_coarsen_balance!` followed by the model
# build (OctreeDistributedDiscreteModels.jl lines 1593 to 1676 of the verified
# package). The first half alone copies the model's forest, refines, coarsens
# and balances the copy with the callbacks every adapt uses, writes the
# realized flags over the flags it was handed (`pXest_update_flags!`, lines
# 554 to 603) and returns the copy's pointer, which is the caller's to
# destroy. Before it copies, it writes the forest it was given: each
# quadrant's payload is set from the flags and the forest's `user_pointer` to
# their address (line 1607). It changes none of that forest's quadrants, and
# nothing reads the payload or the pointer outside an adapt, which sets both
# first. The copy is destroyed here, and its pointer never leaves this file.

"""
    forest_dry_run(model, flags)

The leaf count one adapt with `flags` would give the model's forest, with no
mesh built. `flags` is the solver's flags, one per element, and it is
overwritten: afterward it holds the realized flags, 0 for an element that
would stay, 1 for one that would be refined and 2 for one that would be merged
with its siblings. The caller hands in a vector it does not need back.

The adapted forest is destroyed before the call returns. The model's own
forest keeps its leaves; its quadrants' payload and its `user_pointer` are
left as the call wrote them.

Refused before anything is written: a forest that is not a 2D p4est; a
pointer that is null or of another type; a forest on more than one rank; and
flags that do not number the forest's leaves. Refused afterward: an adapted
forest whose pointer is null, and a model's forest whose `user_pointer` is
not the address of `flags`, which would mean the realized flags were written
somewhere else.
"""
function forest_dry_run(model, flags::Vector{Cint})
    model.pXest_type isa Jexpresso.GridapP4est.P4estType ||
        error("The model's forest is a $(typeof(model.pXest_type)); JexpressoGlue adapts a 2D p4est only.")
    held = model.ptr_pXest
    (held isa Ptr{Jexpresso.P4est_wrapper.p4est_t} && held != C_NULL) ||
        error("The model's forest pointer is a $(typeof(held)), or null; JexpressoGlue adapts a live 2D p4est only.")
    # One vector per rank, as the mesh reader hands them over (mesh.jl lines
    # 1934 to 1939). On one rank the one item is `flags` itself.
    per_rank = map(_ -> flags, model.dmodel.models)
    leaves = 0
    written = false
    GC.@preserve model flags per_rank begin
        forest = unsafe_load(held)
        forest.mpisize == 1 ||
            error("The forest is on $(forest.mpisize) ranks; JexpressoGlue adapts a forest on one.")
        forest.local_num_quadrants == length(flags) ||
            error("There are $(length(flags)) flags for a forest of $(forest.local_num_quadrants) leaves.")
        adapted = Jexpresso.GridapP4est._refine_coarsen_balance!(model, per_rank)
        adapted == C_NULL && error("The forest-only adapt returned a null pointer.")
        try
            leaves = Int(unsafe_load(adapted).local_num_quadrants)
            written = unsafe_load(held).user_pointer == Ptr{Cvoid}(pointer(flags))
        finally
            Jexpresso.GridapP4est.pXest_destroy(model.pXest_type, adapted)
        end
    end
    written ||
        error("The model's forest does not point at the flags after the call; the realized flags are not in them.")
    return leaves
end


# --- The case's exact solution, for the contract's true error ---------------------
# A case that has an exact solution defines `user_exact_solution!` in its
# `user_analytic.jl`, which the loader includes with the case's other files
# (bridge roadmap B6.4). The name is the glue's own convention: the solver
# reads that file for another function, which its plotting overlays, and does
# nothing with this one. The function is fetched once for an interval and
# called at every sample: `solver_owns` lists every name of the solver's
# module, which is too much to do at each sample.

"Whether the loaded case defines an exact solution."
solver_has_exact() = solver_owns(:user_exact_solution!)

"The loaded case's exact solution, as a function. Refused: a case that defines none."
function solver_exact_function()
    solver_has_exact() ||
        error("The loaded case defines no user_exact_solution!; it has no exact solution to compare a solution with.")
    return solver_value(:user_exact_solution!)
end

"""
    solver_exact_solution!(exact, out, x, y, time, lo, hi, periodic)

Fill `out`, one row per point and one column per variable, with the exact
solution at the points `(x[k], y[k])` and at `time`, by the case's function
`exact` (`solver_exact_function`). `lo` and `hi` are the domain's corners and
`periodic` says which axes wrap. Returns `out`.

The call goes through `invokelatest`, as every call of a case's function
does: the case's files were included after this package was compiled.
"""
function solver_exact_solution!(exact, out::Matrix{Float64}, x::Vector{Float64}, y::Vector{Float64},
                                time::Real, lo, hi, periodic)
    Base.invokelatest(exact, out, x, y, Float64(time), lo, hi, periodic)
    return out
end


# --- The case's initial-condition parameters, for the contract's reset -----------
# A case that takes parameters defines `user_ic_parameters()` in one of its
# files (bridge roadmap B7.1): a tuple of rows, each with a `name`, a `low`, a
# `high` and a `default`. The name is the glue's own convention, as
# `user_exact_solution!` is, and the solver does nothing with it. The case
# reads the values a reset gives from its inputs, under the key the glue's
# reset writes them to.

"Whether the loaded case defines a table of initial-condition parameters."
solver_has_ic() = solver_owns(:user_ic_parameters)

"""
    solver_ic_rows()

The rows of the loaded case's table of initial-condition parameters, as the
case returns them, or an empty tuple for a case that defines none. The call
goes through `invokelatest`, as every call of a case's function does.
"""
solver_ic_rows() = solver_has_ic() ? Base.invokelatest(solver_value(:user_ic_parameters)) : ()
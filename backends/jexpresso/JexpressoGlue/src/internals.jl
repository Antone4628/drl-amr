# Every name the glue reaches inside Jexpresso, GridapP4est, P4est_wrapper or
# Pkg is reached in this file and in no other (the solver contract v2, section
# 8, condition 1). The rest of the package calls the functions defined here.
# A function added here that repeats or calls solver source is added to the
# rebase twin-drift list with the file it lives in.
#
# Reached so far: the two packages' directories and versions, and Pkg's git
# hashes (B1.1); MPI, Dates and PartitionedArrays through Jexpresso, and
# Jexpresso's module as a namespace to bind and include into (B1.2).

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
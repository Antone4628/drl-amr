# A case loaded without `run_case`, and its mesh built by `sem_setup`.
#
# The solver runs a case from `src/run.jl`, a script that `run_case` includes
# into the solver's module: it starts MPI, includes the case's files, builds
# the inputs, makes the output directory and hands everything to `driver`,
# which calls `sem_setup` first. `load_case` repeats that script up to the
# call of `driver`, and `build_mesh` repeats `driver` up to `sem_setup`'s
# return. Until the replay regression is green (bridge roadmap B1.4) the two
# follow the script wherever a departure could change what a run writes.
#
# This file names no solver internal: every reach is a function of
# internals.jl.

"""
The six files of a case directory that `src/run.jl` includes, in its order
(lines 133 to 135, less the driver).
"""
const CASE_FILES = (
    "user_inputs.jl", "user_flux.jl", "user_source.jl",
    "user_bc.jl", "initialize.jl", "user_primitives.jl",
)

"The two files `src/run.jl` includes when a case has them (lines 136 and 137)."
const OPTIONAL_CASE_FILES = ("user_analytic.jl", "user_plot.jl")

"""
    case_tree(directory)

Git's tree hash of a case directory's content, as `git rev-parse
<commit>:<directory>` prints it for a tracked directory. It is a walk of the
disk, so a file git does not track counts.
"""
function case_tree(directory::AbstractString)
    isdir(directory) || error("The case directory $directory does not exist.")
    return tree_hex(directory)
end

"""
    check_case(directory; expected_tree=nothing)

Throw unless `directory` holds the six files of a case and, when
`expected_tree` is given, its content hashes to that value. Returns the hash.
It loads nothing, so it can be handed a scratch copy.
"""
function check_case(directory::AbstractString; expected_tree=nothing)
    for name in CASE_FILES
        isfile(joinpath(directory, name)) || error("The case directory $directory has no $name.")
    end
    found = case_tree(directory)
    if expected_tree !== nothing && found != expected_tree
        error(string(
            "The case directory ", directory, " does not hold the content the caller expects:",
            "\n  expected tree ", expected_tree,
            "\n  found tree    ", found,
            "\nA file that git does not track, such as a .DS_Store or a .jexpresso_cache, also changes the hash.",
        ))
    end
    return found
end

"""
    assert_one_rank(size=mpi_size())

Throw unless the process is the only MPI rank. The contract's element order
holds for one rank only (the solver contract v2, section 5.2). The size is an
argument so that a probe can hand it 2.
"""
function assert_one_rank(size::Integer=mpi_size())
    size == 1 || error("JexpressoGlue runs on one MPI rank; this process is one of $size.")
    return nothing
end

"""
A case as `load_case` leaves it: where it came from, what its content hashed
to, and the inputs `src/run.jl` would have handed to `driver`. `inputs` is the
same `Dict` that is bound as `inputs` in the solver's module, not a copy.
"""
struct LoadedCase
    directory::String
    equations::String
    name::String
    tree::String
    mesh_file::String
    mesh_blob::String
    inputs::Dict
    output_dir::String
end

"The case this process has loaded, or `nothing`. One case per process."
const LOADED = Ref{Union{Nothing,LoadedCase}}(nothing)

"Whether a load has begun in this process. A load that throws partway is not retried."
const LOAD_STARTED = Ref(false)

"""
    load_case(directory; equations, name=nothing, expected_tree=nothing, expected_mesh_blob=nothing)

Load the case in `directory` as `src/run.jl` would, without `run_case` and
without `problems/drivers.jl`, and return a `LoadedCase`. `equations` is the
name `run_case` takes first (`"AdvDiff"`); `name` is the case's, the
directory's own name unless given. The two expected values are git's tree hash
of the directory and git's blob hash of the deck's mesh file; a value that is
given and differs stops the load.

The working directory is the caller's and matters: the deck names its mesh and
its output directory relative to it.

Refused: a second load in the process; `JEXPRESSO_COUPLED`; a deck that sets
`:use_named_tuples`; a deck whose `:output_dir` is `"none"`, which would write
into the case directory. CI mode is not offered.
"""
function load_case(directory::AbstractString; equations::AbstractString, name=nothing,
                   expected_tree=nothing, expected_mesh_blob=nothing)
    LOAD_STARTED[] && error("This process has already loaded, or tried to load, a case; JexpressoGlue loads one case per process.")
    lowercase(get(ENV, "JEXPRESSO_COUPLED", "")) in ("1", "true", "yes", "on") &&
        error("JEXPRESSO_COUPLED is set; JexpressoGlue repeats the standalone branch of src/run.jl only.")
    case_dir = String(rstrip(abspath(directory), '/'))
    eqs = String(equations)
    case_name = name === nothing ? basename(case_dir) : String(name)
    tree = check_case(case_dir; expected_tree)
    LOAD_STARTED[] = true

    # src/run.jl lines 81 to 87. `rank` is bound before anything else: until
    # it is, the name means LinearAlgebra's function in the solver's module.
    mpi_start!()
    assert_one_rank()
    solver_bind!(:rank, mpi_rank())
    solver_bind!(:comm, mpi_world())
    solver_bind!(:nparts, mpi_size())

    # Lines 94 to 106: the two names and the paths.
    user_input_file = string(case_dir, "/user_inputs.jl")
    solver_bind!(:parsed_equations, eqs)
    solver_bind!(:parsed_equations_case_name, case_name)
    solver_bind!(:case_name_dir, case_dir)
    solver_bind!(:user_input_file, user_input_file)

    # Lines 133 to 165, less the driver: the six files, then the optional two.
    for file in CASE_FILES
        solver_include(string(case_dir, "/", file))
    end
    has_optional = [isfile(string(case_dir, "/", file)) for file in OPTIONAL_CASE_FILES]
    for (file, present) in zip(OPTIONAL_CASE_FILES, has_optional)
        present && solver_include(string(case_dir, "/", file))
    end

    # Lines 175 to 193: the inputs, and the six keys in the script's order.
    solver_clear_prefetched!()
    inputs = solver_user_inputs()
    inputs isa Dict || error("The case's user_inputs() returned a $(typeof(inputs)), not a Dict.")
    solver_bind!(:inputs, inputs)
    inputs[:_case_dir] = case_dir
    inputs[:_has_analytic] = has_optional[1]
    inputs[:_has_user_plot] = has_optional[2]
    inputs[:_parsed_equations] = eqs
    inputs[:_parsed_case_name] = case_name
    inputs[:_user_input_file] = user_input_file

    # Line 278: the defaults.
    solver_fill_defaults!(inputs, mpi_rank())
    get(inputs, :use_named_tuples, false) == true &&
        error("The deck sets :use_named_tuples; JexpressoGlue keeps the inputs as a Dict.")
    inputs[:output_dir] == "none" &&
        error("The deck's :output_dir is \"none\", which writes into the case directory; JexpressoGlue refuses it.")

    # The mesh file, by content. Not in src/run.jl.
    mesh_file = ""
    mesh_blob = ""
    if get(inputs, :lread_gmsh, false) == true
        mesh_file = abspath(String(inputs[:gmsh_filename]))
        isfile(mesh_file) || error("The deck's mesh $(inputs[:gmsh_filename]) is not a file under the working directory $(pwd()).")
        mesh_blob = blob_hex(mesh_file)
        if expected_mesh_blob !== nothing && mesh_blob != expected_mesh_blob
            error(string(
                "The mesh ", mesh_file, " is not the file the caller expects:",
                "\n  expected blob ", expected_mesh_blob,
                "\n  found blob    ", mesh_blob,
            ))
        end
    end

    # Lines 287 to 325: the output directory, the restart keys, the deck's copy.
    leaf = inputs[:loverwrite_output] ? "output" : string("output-", output_stamp())
    output_dir = joinpath(inputs[:output_dir], eqs, case_name, leaf)
    inputs[:output_dir] = output_dir
    solver_bind!(:OUTPUT_DIR, output_dir)
    isdir(output_dir) || mkpath(output_dir)
    haskey(inputs, :restart_output_file_path) ||
        (inputs[:restart_output_file_path] = joinpath(output_dir, "restart"))
    if haskey(inputs, :lrestart)
        if inputs[:lrestart] == true && !haskey(inputs, :restart_input_file_path)
            inputs[:restart_input_file_path] = inputs[:restart_output_file_path]
        end
    else
        inputs[:lrestart] = false
    end
    cp(user_input_file, joinpath(output_dir, "user_inputs.jl"); force=true)

    # Lines 335 to 338.
    solver_set_energy_flag!(inputs)

    case = LoadedCase(case_dir, eqs, case_name, tree, mesh_file, mesh_blob, inputs, output_dir)
    LOADED[] = case
    return case
end

"""
A loaded case with its mesh built: `sem_setup`'s named tuple and the
partitioned model, as `driver` holds them after `problems/drivers.jl` line 213.
The named tuple carries `mesh`, `metrics`, `matrix`, `interp`, `project`,
`nparts` and `distribute` among its fields.
"""
struct BuiltCase
    case::LoadedCase
    sem::NamedTuple
    partitioned_model::Any
end

"""
    build_mesh(case)

Build the loaded case's mesh by `sem_setup`, as `driver` does at a run's start
(`problems/drivers.jl` lines 193 to 213, the standalone branch), and return a
`BuiltCase`. It may be called again on the same case: each call is a fresh
`sem_setup`.

Refused: a case this process did not load; more than one MPI rank; a backend
that is not the CPU; and the three branches of `driver` that are not repeated
here (`:lspherical_shell`, `:lwarmup`, `:lgrid_only`).
"""
function build_mesh(case::LoadedCase)
    case === LOADED[] || error("build_mesh takes the case this process loaded.")
    assert_one_rank()
    inputs = case.inputs
    solver_backend_is_cpu(inputs) || error("The deck's :backend is not the CPU; JexpressoGlue builds on the CPU only.")
    for key in (:lspherical_shell, :lwarmup, :lgrid_only)
        get(inputs, key, false) == true &&
            error("The deck sets $key, a branch of driver that JexpressoGlue does not repeat.")
    end
    distribute = take_distribute()
    sem, partitioned_model = solver_sem_setup(inputs, mpi_size(), distribute)
    return BuiltCase(case, sem, partitioned_model)
end

"The counts and hashes of a built case's mesh, as `name => value` pairs of text."
build_summary(built::BuiltCase) = mesh_summary(built.sem)
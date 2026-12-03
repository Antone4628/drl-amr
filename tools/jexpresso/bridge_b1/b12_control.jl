# Bridge B1.2: the native control.
#
# One case run by Jexpresso's own `run_case`, in a plain Julia process, with a
# report of what `src/run.jl` leaves behind in Jexpresso's module: which names
# it binds there (before the run and after it), the state of MPI, and the
# `inputs` it built, one line per key in sorted order. The glue's loader repeats
# those lines of `run.jl`; this report is what its result is compared with.
# Nothing here loads the glue, and nothing is declared: every line is a record.
#
#   cd <a working directory with meshes linked in>
#   julia --startup-file=no --project=<Jexpresso> b12_control.jl AdvDiff advection2d_dg_insolve_native
#
# Lines are tab-separated. `record owned <stage> <name> <true|false>` (before
# and after), `record defined after <name> <true|false>`,
# `record value <name> <repr>`, `input <key> <type> <repr>`; the last line is
# `control_done b12_native`.

using Jexpresso

# Names that run.jl, drivers.jl or a case's files bind in Jexpresso's module.
const NAMES = (
    :inputs, :parsed_equations, :parsed_equations_case_name, :parsed_CI_mode,
    :case_name_dir, :user_input_file, :driver_file, :OUTPUT_DIR,
    :comm, :rank, :nparts, :_is_coupled, :JEXPRESSO_COUPLING_ENABLED,
    :val_lsaturation, :ENERGY_EQUATION_THETA, :TFloat, :TInt,
    :driver, :sem_setup, :user_inputs, :initialize, :user_flux!,
    :user_get_preadapt_flags!, :user_get_adapt_flags!, :advection_velocity,
)

# The ones whose value is short enough to print.
const VALUES = (
    :parsed_equations, :parsed_equations_case_name, :parsed_CI_mode,
    :case_name_dir, :user_input_file, :driver_file, :OUTPUT_DIR,
    :rank, :nparts, :_is_coupled, :JEXPRESSO_COUPLING_ENABLED,
    :val_lsaturation, :ENERGY_EQUATION_THETA, :TFloat, :TInt,
)

function line(parts...)
    println(join((string(p) for p in parts), "\t"))
    flush(stdout)
    return nothing
end

"A value as one line of text."
function text(value)
    shown = try
        repr(value)
    catch err
        string("(repr failed: ", typeof(err), ")")
    end
    return replace(shown, "\n" => "\\n", "\t" => "\\t")
end

"""
Which of NAMES Jexpresso's module owns, read from the module's own list of
names. Before the run this is the only question asked: `isdefined(Jexpresso,
:rank)` would bind `rank` in Jexpresso to LinearAlgebra's exported function,
and run.jl's own `rank = ...` then fails ("cannot assign a value to imported
variable"). A list of names binds nothing.
"""
function report_owned(stage)
    owned = Set(names(Jexpresso; all=true))
    for name in NAMES
        line("record", "owned", stage, name, name in owned)
    end
    return nothing
end

"After the run only: `isdefined` resolves a name the module merely imports."
function report_defined(stage)
    for name in NAMES
        line("record", "defined", stage, name, isdefined(Jexpresso, name))
    end
    return nothing
end

function report_mpi(stage)
    MPI = Jexpresso.MPI
    line("record", "mpi_initialized", stage, MPI.Initialized())
    line("record", "mpi_finalized", stage, MPI.Finalized())
    if MPI.Initialized() && !MPI.Finalized()
        line("record", "mpi_size", stage, MPI.Comm_size(MPI.COMM_WORLD))
        line("record", "mpi_rank", stage, MPI.Comm_rank(MPI.COMM_WORLD))
        line("record", "mpi_thread_level", stage, MPI.Query_thread())
        line("record", "get_mpi_comm_is_world", stage, Jexpresso.get_mpi_comm() == MPI.COMM_WORLD)
    end
    return nothing
end

function report_values()
    for name in VALUES
        shown = isdefined(Jexpresso, name) ? text(getglobal(Jexpresso, name)) : "(undefined)"
        line("record", "value", name, shown)
    end
    return nothing
end

function report_inputs()
    if !isdefined(Jexpresso, :inputs)
        line("record", "inputs_type", "(undefined)")
        return nothing
    end
    inputs = getglobal(Jexpresso, :inputs)
    line("record", "inputs_type", typeof(inputs))
    line("record", "inputs_count", length(inputs))
    for key in sort!(collect(keys(inputs)); by=string)
        value = inputs[key]
        line("input", text(key), typeof(value), text(value))
    end
    return nothing
end

length(ARGS) == 2 || error("usage: b12_control.jl <equations directory> <case directory>")

# run_case overwrites ARGS, so the two names are taken first.
const EQUATIONS = String(ARGS[1])
const CASE = String(ARGS[2])

line("control", "b12_native", EQUATIONS, CASE)
line("record", "julia", VERSION)
line("record", "cwd", pwd())
line("record", "active_project", Base.active_project())
line("record", "jexpresso_root", pkgdir(Jexpresso))
line("record", "INSOLVE_TEND", get(ENV, "INSOLVE_TEND", "(unset)"))
line("record", "JEXPRESSO_COUPLED", get(ENV, "JEXPRESSO_COUPLED", "(unset)"))
line("record", "loaded_case_dir", "before", text(Jexpresso._LOADED_CASE_DIR[]))
line("record", "case_file_times", "before", length(Jexpresso._CASE_FILE_MTIMES))
report_owned("before")
report_mpi("before")

started = time()
Jexpresso.run_case(EQUATIONS, CASE)
line("record", "run_case_seconds", round(time() - started; digits=2))

# Each statement below is a new top-level statement, so it sees what the run
# defined.
report_owned("after")
report_defined("after")
report_mpi("after")
report_values()
line("record", "loaded_case_dir", "after", text(Jexpresso._LOADED_CASE_DIR[]))
line("record", "case_file_times", "after", length(Jexpresso._CASE_FILE_MTIMES))
line("record", "cwd_after", pwd())
report_inputs()
line("control_done", "b12_native")

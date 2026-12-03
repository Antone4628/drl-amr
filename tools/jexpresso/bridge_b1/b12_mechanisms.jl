# Bridge B1.2: the mechanism control.
#
# The glue's loader will do four things Julia allows but that are easy to get
# wrong: include a case's files into another module and call what they define;
# bind globals in a module it does not own; take the `distribute` closure out
# of PartitionedArrays' `with_mpi`; and reach Dates through Jexpresso. Each is
# tried here on the smallest instance, on scratch modules where the subject is
# Julia and in Jexpresso's module where the subject is Jexpresso. No case is
# loaded and the glue is not loaded. Nothing is declared: every line is a
# record of what Julia did, and a mechanism that throws is recorded, not fatal.
#
#   cd <a scratch directory>
#   julia --startup-file=no --project=<Jexpresso> b12_mechanisms.jl
#
# Lines are tab-separated: `mech <id> <what> ok <value>` or
# `mech <id> <what> threw <type> <message>`. The last line is
# `control_done b12_mechanisms`.

using Jexpresso

function line(parts...)
    println(join((string(p) for p in parts), "\t"))
    flush(stdout)
    return nothing
end

"Run `f` and describe what happened, as text."
function outcome(f)
    try
        return string("ok\t", f())
    catch err
        message = replace(sprint(showerror, err), "\n" => " | ", "\t" => " ")
        return string("threw\t", typeof(err), "\t", first(message, 400))
    end
end

mech(id, what, f) = line("mech", id, what, outcome(f))

"Bind `name` to `value` in module `m`, as an assignment at its top level."
bind!(m::Module, name::Symbol, value) = Core.eval(m, Expr(:(=), name, value))

const DIR = mktempdir()
file(name, text) = (path = joinpath(DIR, name); write(path, text); path)

line("control", "b12_mechanisms")
line("record", "julia", VERSION)
line("record", "cwd", pwd())
line("record", "active_project", Base.active_project())

# ---------------------------------------------------------------------------
# A. Include a file into another module, then call what it defined.
# ---------------------------------------------------------------------------

const SCRATCH = Module(:B12Scratch)

const FILE_A1 = file("a1.jl", "b12_a1() = 41\n")
const FILE_A2 = file("a2.jl", "b12_a2() = 42\n")
const FILE_A3 = file("a3.jl", "b12_a3() = 43\n")
const FILE_A4 = file("a4.jl", "b12_a4() = 44\n")
const FILE_A5 = file("a5.jl", "b12_a5() = 45\n")

# One function body: include, then call directly.
function a1_include_then_call()
    Base.include(SCRATCH, FILE_A1)
    return getglobal(SCRATCH, :b12_a1)()
end

# One function body: include, then call through invokelatest.
function a2_include_then_invokelatest()
    Base.include(SCRATCH, FILE_A2)
    return Base.invokelatest(getglobal(SCRATCH, :b12_a2))
end

# Two top-level statements: the include is one, the call is the next.
a3_call() = getglobal(SCRATCH, :b12_a3)()

# The callee case: a function that existed before the include calls the new
# function (as sem_setup calls a case's preadapt hook). Called directly from
# the body that did the include, and through invokelatest.
a4_old_caller() = getglobal(SCRATCH, :b12_a4)()
a5_old_caller() = getglobal(SCRATCH, :b12_a5)()

function a4_include_then_old_caller()
    Base.include(SCRATCH, FILE_A4)
    return a4_old_caller()
end

function a5_include_then_old_caller_latest()
    Base.include(SCRATCH, FILE_A5)
    return Base.invokelatest(a5_old_caller)
end

mech("A1", "include then direct call, one function body", a1_include_then_call)
mech("A2", "include then invokelatest, one function body", a2_include_then_invokelatest)
Base.include(SCRATCH, FILE_A3)
mech("A3", "include at top level, call in the next statement", a3_call)
mech("A4", "include then an older function that calls the new one, directly", a4_include_then_old_caller)
mech("A5", "include then the same through invokelatest", a5_include_then_old_caller_latest)

# ---------------------------------------------------------------------------
# B. Bind a global in a module from outside it.
# ---------------------------------------------------------------------------

Base.include(SCRATCH, file("b1.jl", "b12_reader() = b12_bound\n"))

function b1_bind_then_read()
    bind!(SCRATCH, :b12_bound, "AdvDiff")
    return getglobal(SCRATCH, :b12_reader)()
end

mech("B1", "bind a new global, read it from a function of that module, one body", b1_bind_then_read)
mech("B2", "rebind it", () -> (bind!(SCRATCH, :b12_bound, "again"); getglobal(SCRATCH, :b12_reader)()))

const GUARDED_CONST = :(
    if !@isdefined(B12_CONST)
        const B12_CONST = Ref{Bool}(false)
    end
)
mech("B3", "a const inside an if, evaluated once", () -> (Core.eval(SCRATCH, GUARDED_CONST); getglobal(SCRATCH, :B12_CONST)[]))
mech("B4", "the same evaluated again, then set", () -> (Core.eval(SCRATCH, GUARDED_CONST); getglobal(SCRATCH, :B12_CONST)[] = true; getglobal(SCRATCH, :B12_CONST)[]))

# A name that a package the module uses also exports: `rank`, with
# LinearAlgebra. Four fresh modules, one question each.
function module_using_linearalgebra(name::Symbol)
    m = Module(name)
    Core.eval(m, :(using LinearAlgebra))
    return m
end

const RANK_A = module_using_linearalgebra(:B12RankA)
const RANK_B = module_using_linearalgebra(:B12RankB)
const RANK_C = module_using_linearalgebra(:B12RankC)
const RANK_D = module_using_linearalgebra(:B12RankD)

mech("B5", "bind rank before anything looks it up", () -> (bind!(RANK_A, :rank, 0); getglobal(RANK_A, :rank)))
mech("B6", "isdefined(m, :rank), then bind rank", () -> (isdefined(RANK_B, :rank); bind!(RANK_B, :rank, 0); getglobal(RANK_B, :rank)))
mech("B7", "names(m; all=true), then bind rank", () -> (names(RANK_C; all=true); bind!(RANK_C, :rank, 0); getglobal(RANK_C, :rank)))
mech("B8", "rank == 0 read in a module that never bound it", () -> Core.eval(RANK_D, :(rank == 0)))

# ---------------------------------------------------------------------------
# C. Jexpresso's module.
# ---------------------------------------------------------------------------

const JX = Jexpresso

mech("C1", "rank owned by Jexpresso, by its list of names", () -> :rank in names(JX; all=true))
mech("C2", "rank resolved in Jexpresso, by Base.isbindingresolved", () -> Base.isbindingresolved(JX, :rank))
mech("C3", "a time stamp from Dates reached through Jexpresso", () -> JX.Dates.format(JX.Dates.now(), "dduyyyy-HHMMSS"))
mech("C4", "PartitionedArrays reached through Jexpresso", () -> typeof(JX.PartitionedArrays))
mech("C5", "MPI initialized before", () -> JX.MPI.Initialized())
mech("C6", "MPI.Init() with no argument", () -> JX.MPI.Init())
mech("C7", "thread level", () -> JX.MPI.Query_thread())
mech("C8", "size and rank of COMM_WORLD", () -> (JX.MPI.Comm_size(JX.MPI.COMM_WORLD), JX.MPI.Comm_rank(JX.MPI.COMM_WORLD)))

const TAKEN = Ref{Any}(nothing)
mech("C9", "with_mpi(identity): the type of what it returns", () -> (TAKEN[] = JX.PartitionedArrays.with_mpi(identity); typeof(TAKEN[])))
mech("C10", "it is a function", () -> TAKEN[] isa Function)
mech("C11", "its fields", () -> fieldnames(typeof(TAKEN[])))
mech("C12", "its comm is COMM_WORLD", () -> TAKEN[].comm == JX.MPI.COMM_WORLD)
mech("C13", "called on LinearIndices((1,)), as the writers call it", () -> typeof(TAKEN[](LinearIndices((1,)))))
mech("C14", "a second with_mpi(identity) is the same object", () -> JX.PartitionedArrays.with_mpi(identity) === TAKEN[])
mech("C15", "MPI still initialized and not finalized", () -> (JX.MPI.Initialized(), JX.MPI.Finalized()))

# Binding and including into Jexpresso's own module, under scratch names.
const FILE_C = file("c.jl", "b12_mechanism_included() = 7\n")

function c16_include_into_solver()
    Base.include(JX, FILE_C)
    return Base.invokelatest(getglobal(JX, :b12_mechanism_included))
end

mech("C16", "include into Jexpresso then invokelatest, one function body", c16_include_into_solver)
mech("C17", "bind a new global in Jexpresso", () -> (bind!(JX, :b12_mechanism_bound, "x"); getglobal(JX, :b12_mechanism_bound)))
mech("C18", "both names are now owned by Jexpresso", () -> (owned = names(JX; all=true); (:b12_mechanism_included in owned, :b12_mechanism_bound in owned)))
mech("C19", "rank still not owned by Jexpresso", () -> :rank in names(JX; all=true))

line("control_done", "b12_mechanisms")

# The contract's error indicators by name (bridge roadmap B5.1; the solver
# contract v2, section 6.2): where an indicator is registered, the two
# reductions from the solution's variables to the returned columns, and the
# computation itself on arrays.
#
# An indicator is a function `f(values, context)`. `values` is one variable's
# nodal values element by element, `(nelem, ngl, ngl)`. `context` is whatever
# the caller of `reduce_errors` hands over: the running case when a verb
# calls, for an indicator that reads the mesh's faces. It returns a
# `Vector{Float64}` with one value per element, each finite and not negative.
#
# A reduction chooses which variables an indicator runs on. It never combines
# two variables' values: they may be in different units, and normalization is
# the agent's.
#
# Nothing is kept between calls: the indicator and the reduction are
# arguments. Every array returned from here is made for that call and never
# written again, as in state.jl.
#
# This file names no solver internal and reads no run: its inputs are names
# and arrays.

"The reductions from the solution's variables to the returned columns, by name."
const REDUCTIONS = ("scalar", "per_variable")

"The registered indicators, `name => function`, in the order registered."
const INDICATORS = Pair{String,Any}[]

"The registered indicators' names, in the order registered, as a fresh vector."
indicator_names() = String[first(entry) for entry in INDICATORS]

"""
    error_names()

What `compute_error` accepts: the registered indicators' names and the
reductions' names, as two fresh vectors of `String`.
"""
error_names() = (indicator_names(), String[name for name in REDUCTIONS])

"""
    register_indicator!(name, indicator)

Register `indicator` under `name`. The glue registers its own indicators when
it is loaded. A probe may register one more before a backend is built, and
`error_names` then lists it.

Refused: a name that is not text or is empty, a name already registered, and
an indicator that is not a function.
"""
function register_indicator!(name, indicator)
    (name isa AbstractString && !isempty(name)) ||
        error("An indicator is registered under a name, a text that is not empty; this one is $(repr(name)).")
    name in indicator_names() &&
        error("An indicator is already registered under the name \"$name\".")
    indicator isa Function ||
        error("The indicator registered as \"$name\" is a $(typeof(indicator)), not a function.")
    push!(INDICATORS, String(name) => indicator)
    return nothing
end

"The function registered under `name`. Refused: a name that is not registered."
function find_indicator(name::AbstractString)
    for (registered, indicator) in INDICATORS
        registered == name && return indicator
    end
    error("No indicator is registered under the name \"$name\"; the registered names are $(indicator_names()).")
end

"""
    reduction_columns(reduction, nvar, scalar_variable)

The variables a reduction runs an indicator on, as a vector of 1-based
indices: every variable for `per_variable`, and the one declared variable
for `scalar`. `scalar_variable` is that declaration, or `nothing`.

Refused: a reduction that is not registered; `scalar` with no variable
declared; and a declared variable the solution does not have.
"""
function reduction_columns(reduction::AbstractString, nvar::Integer, scalar_variable)
    reduction in REDUCTIONS ||
        error("The reduction is \"$reduction\"; the registered reductions are $(collect(REDUCTIONS)).")
    reduction == "per_variable" && return collect(1:Int(nvar))
    scalar_variable === nothing &&
        error("The scalar reduction reads one declared variable, and none is declared for a solution of $nvar variables.")
    (scalar_variable isa Integer && 1 <= scalar_variable <= nvar) ||
        error("The declared scalar variable is $(repr(scalar_variable)); the solution has variables 1 to $nvar.")
    return [Int(scalar_variable)]
end

"""
    check_indicator_values(name, got, nelem)

Return what the indicator registered as `name` returned, or throw: a
`Vector{Float64}` with one value per element, each finite and not negative.
"""
function check_indicator_values(name::AbstractString, got, nelem::Integer)
    got isa Vector{Float64} ||
        error("The indicator \"$name\" returned a $(typeof(got)), not a Vector{Float64}.")
    length(got) == nelem ||
        error("The indicator \"$name\" returned $(length(got)) values for $nelem elements.")
    bad = findfirst(x -> !(isfinite(x) && x >= 0), got)
    bad === nothing ||
        error("The indicator \"$name\" returned $(got[bad]) at position $(bad - 1); a value is finite and not negative.")
    return got
end

"""
    reduce_errors(names, reduction, values, context; scalar_variable=nothing)

One fresh `(nelem, n_comp)` matrix of `Float64` per name, in the order of
`names`. `values` is the solution element by element,
`(nelem, ngl, ngl, nvar)`, as `solution_values` returns it. Column `c` of a
matrix is the indicator on the `c`-th variable the reduction chose
(`reduction_columns`). `context` is handed to every indicator as its second
argument.

Every name and the reduction are checked before any indicator runs. Each
indicator is handed a copy of its variable's values, so one that writes them
changes nothing for the next. It reads no run, so it can be handed arrays
made by hand.

Refused: names given as one text; what `find_indicator` and
`reduction_columns` refuse; and a return `check_indicator_values` refuses.
"""
function reduce_errors(names, reduction::AbstractString, values::Array{Float64,4}, context; scalar_variable=nothing)
    names isa AbstractString &&
        error("The names are the one text \"$names\"; compute_error takes a list of names.")
    wanted = String[String(name) for name in names]
    columns = reduction_columns(reduction, size(values, 4), scalar_variable)
    indicators = [find_indicator(name) for name in wanted]
    nelem = size(values, 1)
    out = Matrix{Float64}[]
    for (name, indicator) in zip(wanted, indicators)
        matrix = Matrix{Float64}(undef, nelem, length(columns))
        for (c, v) in enumerate(columns)
            # `invokelatest`: an indicator registered after the caller was
            # entered is newer than the world the caller runs in.
            got = Base.invokelatest(indicator, values[:, :, :, v], context)
            matrix[:, c] = check_indicator_values(name, got, nelem)
        end
        push!(out, matrix)
    end
    return out
end
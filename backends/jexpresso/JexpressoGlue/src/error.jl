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
# This file names no solver internal. The registry, the reductions and the
# indicators' arithmetic read no run: their inputs are names and arrays. The
# two registered indicators at its foot read the run they are handed, through
# functions of internals.jl and loop.jl.
#
# An auxiliary field is training-only and is never an indicator (bridge
# roadmap B6.4; the solver contract v2, section 6.2): `compute_error` does not
# know it. It is registered apart, as a function that prepares a reader for
# one interval on one mesh, with a test of whether the loaded case offers it.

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


"""
    fold_errors(kept, reading)

The elementwise maximum of two readings of the same indicators, as fresh
matrices: what an interval's accumulator holds after one more sample. Each
argument is a vector of matrices as `reduce_errors` returns it, one per
name. An empty `kept` is an accumulator before its first sample, and the
result is then a copy of `reading`. Neither argument is written. It reads no
run, so it can be handed arrays made by hand.

Refused: two readings that differ in their number of matrices or in a
matrix's size.
"""
function fold_errors(kept::Vector{Matrix{Float64}}, reading::Vector{Matrix{Float64}})
    isempty(kept) && return Matrix{Float64}[copy(matrix) for matrix in reading]
    length(kept) == length(reading) ||
        error("The accumulator holds $(length(kept)) indicators and the sample has $(length(reading)).")
    out = Matrix{Float64}[]
    for (a, b) in zip(kept, reading)
        size(a) == size(b) ||
            error("The accumulator holds a matrix of size $(size(a)) and the sample's is $(size(b)).")
        push!(out, max.(a, b))
    end
    return out
end


# --- The modal indicator's arithmetic, on arrays -------------------------------
# An element's nodal values on the LGL lattice are a polynomial of degree N in
# each direction, N = ngl - 1, and so a sum of products of Legendre
# polynomials. The indicator is the L2 norm over the element of the terms with
# max(k, l) = N: the solution less its projection onto degree N - 1 in each
# direction. It carries the element's area and is divided by no norm of the
# solution. A constant added to the solution does not change it.

"""
    legendre_values(N, x)

The Legendre polynomials P_0 to P_N at `x`, by the three-term recurrence, as
a fresh `Vector{Float64}`.
"""
function legendre_values(N::Integer, x::Real)
    p = zeros(Float64, N + 1)
    p[1] = 1.0
    N >= 1 && (p[2] = x)
    for k in 2:N
        p[k + 1] = ((2k - 1) * x * p[k] - (k - 1) * p[k - 1]) / k
    end
    return p
end

"""
    nodal_to_modal(nodes, weights)

The matrix that takes nodal values at the LGL `nodes` to Legendre
coefficients: row `k + 1` gives the coefficient of P_k. It is the inverse of
the matrix of P_k at the nodes, in closed form: LGL quadrature with N + 1
nodes is exact for every product P_k P_l but the last, whose discrete norm is
2 / N where the others' is 2 / (2k + 1).

Refused: fewer than two nodes, and weights that do not number the nodes.
"""
function nodal_to_modal(nodes::Vector{Float64}, weights::Vector{Float64})
    N = length(nodes) - 1
    N >= 1 || error("There are $(length(nodes)) nodes; a Legendre transform needs at least two.")
    length(weights) == N + 1 || error("There are $(length(weights)) weights for $(N + 1) nodes.")
    Vi = Matrix{Float64}(undef, N + 1, N + 1)
    for i in 1:N + 1
        p = legendre_values(N, nodes[i])
        for k in 0:N
            γ = k < N ? 2 / (2k + 1) : 2 / N
            Vi[k + 1, i] = p[k + 1] * weights[i] / γ
        end
    end
    return Vi
end

"""
    check_lattice(name, values, n, nelem)

Throw unless `values` is one variable's nodal values for `nelem` elements on
a lattice of `n` nodes a side. `name` is the indicator's, for the message.
"""
function check_lattice(name::AbstractString, values::Array{Float64,3}, n::Integer, nelem::Integer)
    (size(values, 2) == n && size(values, 3) == n) ||
        error("The indicator \"$name\" was handed values on a lattice of $(size(values, 2)) by $(size(values, 3)) nodes; the solver's has $n nodes a side.")
    size(values, 1) == nelem ||
        error("The indicator \"$name\" was handed values for $(size(values, 1)) elements; the mesh has $nelem.")
    return nothing
end

"""
    modal_indicator(values, nodes, weights, hx, hy)

For each element, the L2 norm over it of its solution's Legendre terms with
max(k, l) = N, as a fresh `Vector{Float64}`. `values` is one variable's nodal
values, `(nelem, ngl, ngl)`, the second index along x. `hx` and `hy` are the
elements' extents. It reads no run, so it can be handed arrays made by hand.

Refused: what `nodal_to_modal` and `check_lattice` refuse.
"""
function modal_indicator(values::Array{Float64,3}, nodes::Vector{Float64}, weights::Vector{Float64}, hx, hy)
    N = length(nodes) - 1
    Vi = nodal_to_modal(nodes, weights)
    check_lattice("modal", values, N + 1, length(hx))
    length(hy) == length(hx) || error("There are $(length(hx)) x extents and $(length(hy)) y extents.")
    γ = Float64[2 / (2k + 1) for k in 0:N]
    out = Vector{Float64}(undef, size(values, 1))
    for e in axes(values, 1)
        A = Vi * values[e, :, :] * transpose(Vi)
        s = 0.0
        for l in 0:N, k in 0:N
            max(k, l) == N && (s += A[k + 1, l + 1]^2 * γ[k + 1] * γ[l + 1])
        end
        out[e] = sqrt(hx[e] * hy[e] / 4 * s)
    end
    return out
end


# --- The face-jump indicator's arithmetic, on arrays ---------------------------
# For each element, the mean absolute jump of the solution over the part of
# its boundary that has a neighbor, by LGL quadrature on each face. On a 2:1
# face the jump is taken at each child half's nodes, against the parent's
# trace evaluated there by the mortar's interpolation, as the flux pairs the
# two. Each piece of a face adds the same integral to both of its elements. A
# wall adds nothing and is left out of the length. A constant added to the
# solution does not change it.

"""
    face_trace(values, e, lf)

Element `e`'s nodal values on one of its sides, ascending along the side, as
a fresh vector. `lf` is the solver's slice of the face lists: 1 for x-min, 2
for x-max, 3 for y-min and 4 for y-max.

Refused: a slice outside 1 to 4.
"""
function face_trace(values::Array{Float64,3}, e::Integer, lf::Integer)
    n = size(values, 2)
    return lf == 1 ? Float64[values[e, 1, k] for k in 1:n] :
           lf == 2 ? Float64[values[e, n, k] for k in 1:n] :
           lf == 3 ? Float64[values[e, k, 1] for k in 1:n] :
           lf == 4 ? Float64[values[e, k, n] for k in 1:n] :
           error("A face's slice is 1 to 4; this one is $lf.")
end

"The length of element `e`'s side on slice `lf`: its y extent on an x face, its x extent on a y face."
side_length(hx, hy, e::Integer, lf::Integer) = lf <= 2 ? hy[e] : hx[e]

"The integral of |a - b| over a side of length `s`, by LGL quadrature with `weights`."
function jump_integral(a, b, weights, s)
    total = 0.0
    for k in eachindex(weights)
        total += weights[k] * abs(a[k] - b[k])
    end
    return s / 2 * total
end

"""
    face_jump_indicator(values, faces, mortars, interp, weights, hx, hy)

For each element, its mean absolute jump over its interior boundary, as a
fresh `Vector{Float64}`, 0 for an element with no neighbor. `values` is one
variable's nodal values, `(nelem, ngl, ngl)`. `faces` is the conforming face
list as five vectors: each face's two elements, each one's slice, and whether
the second's trace is reversed. `mortars` is the 2:1 face list as five
vectors, one entry per child half: the child, the parent, the half, and the
child's and the parent's slice. `interp` is the mortar's interpolation,
`(ngl, ngl, 2)`: `interp[:, :, half]` takes the parent's trace to the child
half's nodes. `hx` and `hy` are the elements' extents. It reads no run, so
it can be handed arrays made by hand.

Refused: what `check_lattice` and `face_trace` refuse; an `interp` that is
not `(ngl, ngl, 2)`; weights that do not number the nodes; and a half that
is not 1 or 2.
"""
function face_jump_indicator(values::Array{Float64,3}, faces, mortars, interp::Array{Float64,3}, weights::Vector{Float64}, hx, hy)
    n = length(weights)
    check_lattice("face_jump", values, n, length(hx))
    length(hy) == length(hx) || error("There are $(length(hx)) x extents and $(length(hy)) y extents.")
    size(interp) == (n, n, 2) ||
        error("The mortar's interp has size $(size(interp)); the indicator \"face_jump\" reads ($n, $n, 2).")
    nelem = size(values, 1)
    num = zeros(Float64, nelem)
    len = zeros(Float64, nelem)
    first, second, slice_first, slice_second, reversed = faces
    for f in eachindex(first)
        eL, eR = Int(first[f]), Int(second[f])
        lfL, lfR = Int(slice_first[f]), Int(slice_second[f])
        a = face_trace(values, eL, lfL)
        b = face_trace(values, eR, lfR)
        reversed[f] && reverse!(b)
        s = side_length(hx, hy, eL, lfL)
        part = jump_integral(a, b, weights, s)
        num[eL] += part
        num[eR] += part
        len[eL] += s
        len[eR] += s
    end
    child, parent, half, slice_child, slice_parent = mortars
    for idx in eachindex(child)
        c, p, h = Int(child[idx]), Int(parent[idx]), Int(half[idx])
        (h == 1 || h == 2) || error("The 2:1 face entry $idx has half $h; a half is 1 or 2.")
        lfc, lfp = Int(slice_child[idx]), Int(slice_parent[idx])
        a = face_trace(values, c, lfc)
        b = interp[:, :, h] * face_trace(values, p, lfp)
        s = side_length(hx, hy, c, lfc)
        part = jump_integral(a, b, weights, s)
        num[c] += part
        num[p] += part
        len[c] += s
        len[p] += s
    end
    return Float64[len[e] > 0 ? num[e] / len[e] : 0.0 for e in 1:nelem]
end


# --- The true error's arithmetic, on arrays -------------------------------------
# An element's true error is the L2 norm over it of its solution less the exact
# solution, divided by nothing: the squares of the elements' values add up to
# the square of the global L2 error. The integral is by a Gauss rule, with the
# element's polynomial lifted to the rule's points and the exact solution
# evaluated there. A rule at the solver's own nodes would read nothing wherever
# the nodal values are exact, as they are at time 0 (bridge B6.4's control).

"""
    gauss_rule(m)

The Gauss-Legendre rule of `m` points on [-1, 1]: its points, ascending, and
its weights, as two fresh vectors. The points are the roots of P_m, by
Newton's iteration on the three-term recurrence of `legendre_values`.

Refused: fewer than one point.
"""
function gauss_rule(m::Integer)
    m >= 1 || error("A Gauss rule has at least one point; this one is asked for $m.")
    points = Vector{Float64}(undef, m)
    weights = Vector{Float64}(undef, m)
    for i in 1:m
        x = -cos(pi * (i - 0.25) / (m + 0.5))
        for _ in 1:100
            p = legendre_values(m, x)
            slope = m * (x * p[m + 1] - p[m]) / (x^2 - 1)
            step = p[m + 1] / slope
            x -= step
            abs(step) <= 4 * eps(Float64) && break
        end
        p = legendre_values(m, x)
        slope = m * (x * p[m + 1] - p[m]) / (x^2 - 1)
        points[i] = x
        weights[i] = 2 / ((1 - x^2) * slope^2)
    end
    return points, weights
end

"""
    lift_matrix(nodes, weights, points)

The matrix that takes nodal values at the LGL `nodes` to the values of their
polynomial at `points`: row `g` holds every Lagrange polynomial of the nodes
at `points[g]`. It is the Legendre polynomials at the points times
`nodal_to_modal`.

Refused: what `nodal_to_modal` refuses.
"""
function lift_matrix(nodes::Vector{Float64}, weights::Vector{Float64}, points::Vector{Float64})
    Vi = nodal_to_modal(nodes, weights)
    N = length(nodes) - 1
    lift = Matrix{Float64}(undef, length(points), N + 1)
    for g in eachindex(points)
        lift[g, :] = transpose(Vi) * legendre_values(N, points[g])
    end
    return lift
end

"""
    element_points(xlo, hx, ylo, hy, points)

Every element's quadrature points, as two flat vectors of x and of y. Point
`(e, g, h)`, element `e` with rule point `g` along x and `h` along y, is entry
`e + (g - 1) * nelem + (h - 1) * nelem * m`, so a vector of values at the
points reshapes to `(nelem, m, m)`.
"""
function element_points(xlo, hx, ylo, hy, points::Vector{Float64})
    nelem, m = length(hx), length(points)
    px = Vector{Float64}(undef, nelem * m * m)
    py = Vector{Float64}(undef, nelem * m * m)
    k = 0
    for h in 1:m, g in 1:m, e in 1:nelem
        k += 1
        px[k] = xlo[e] + (points[g] + 1) / 2 * hx[e]
        py[k] = ylo[e] + (points[h] + 1) / 2 * hy[e]
    end
    return px, py
end

"""
    true_error_values(values, exact, lift, weights, hx, hy)

For each element, the L2 norm over it of its solution less the exact
solution, as a fresh `Vector{Float64}`. `values` is one variable's nodal
values, `(nelem, ngl, ngl)`, the second index along x. `exact` is the exact
solution at the rule's points, `(nelem, m, m)`, the second index along x.
`lift` is `lift_matrix`'s and `weights` the rule's. `hx` and `hy` are the
elements' extents. It reads no run, so it can be handed arrays made by hand.

Refused: arrays whose sizes do not agree.
"""
function true_error_values(values::Array{Float64,3}, exact::Array{Float64,3}, lift::Matrix{Float64},
                           weights::Vector{Float64}, hx, hy)
    nelem, m = size(values, 1), length(weights)
    (size(values, 2) == size(lift, 2) && size(values, 3) == size(lift, 2) && size(lift, 1) == m) ||
        error("The values are on a lattice of $(size(values, 2)) by $(size(values, 3)) nodes and the lift is $(size(lift)), for a rule of $m points.")
    size(exact) == (nelem, m, m) ||
        error("The exact solution has size $(size(exact)); the true error reads ($nelem, $m, $m).")
    (length(hx) == nelem && length(hy) == nelem) ||
        error("There are $(length(hx)) x extents and $(length(hy)) y extents for $nelem elements.")
    out = Vector{Float64}(undef, nelem)
    for e in 1:nelem
        held = lift * values[e, :, :] * transpose(lift)
        s = 0.0
        for h in 1:m, g in 1:m
            s += weights[g] * weights[h] * (held[g, h] - exact[e, g, h])^2
        end
        out[e] = sqrt(hx[e] * hy[e] / 4 * s)
    end
    return out
end


# --- The registered indicators, on a running case ------------------------------
# Each fetches what its arithmetic needs from the run it is handed and calls
# the function above. The nodes come from the run's own build, the weights
# and the mortar's interpolation from the current problem's parameters, the
# face lists and the corner coordinates from the mesh the run is on.

"""
    check_indicator_run(name, run)

Throw unless `run` is a running case. `name` is the indicator's, for the
message. A registered indicator is handed whatever the caller of
`reduce_errors` gave as its context.
"""
function check_indicator_run(name::AbstractString, run)
    run isa RunningCase ||
        error("The indicator \"$name\" reads a running case, and it was handed a $(typeof(run)).")
    return nothing
end

"""
    element_spans(mesh)

Each element's extent on x and on y, as two fresh vectors, from the corner
nodes `mesh_corners` returns: the corner (ngl, 1) less the corner (1, 1) on
x, and the corner (1, ngl) less the corner (1, 1) on y.
"""
function element_spans(mesh)
    xs, ys = mesh_corners(mesh)
    return xs[:, 2] .- xs[:, 1], ys[:, 3] .- ys[:, 1]
end

"""
    modal_of_run(values, run)

The indicator registered as `modal`: `modal_indicator` on the mesh `run` is
on, with the solver's nodes and weights.

Refused: a context that is not a running case, and what `modal_indicator`,
`solver_nodes` and `solver_weights` refuse.
"""
function modal_of_run(values, run)
    check_indicator_run("modal", run)
    hx, hy = element_spans(run_mesh(run))
    return modal_indicator(values, solver_nodes(run.built.sem), solver_weights(run.prob.p), hx, hy)
end

"""
    face_jump_of_run(values, run)

The indicator registered as `face_jump`: `face_jump_indicator` on the mesh
`run` is on, with the solver's own face lists, paired as its flux pairs
them, and the mortar's interpolation.

Refused: a context that is not a running case, and what
`face_jump_indicator`, `solver_interp` and `solver_weights` refuse.
"""
function face_jump_of_run(values, run)
    check_indicator_run("face_jump", run)
    mesh = run_mesh(run)
    params = run.prob.p
    hx, hy = element_spans(mesh)
    faces = (mesh_conforming_faces(mesh)..., mesh_face_reversals(mesh))
    return face_jump_indicator(values, faces, mesh_mortar_faces(mesh),
                               solver_interp(params), solver_weights(params), hx, hy)
end

# The glue's own indicators, in the order `describe()` lists them.
register_indicator!("modal", modal_of_run)
register_indicator!("face_jump", face_jump_of_run)


# --- The auxiliary fields: training-only, and never indicators -----------------
# An auxiliary field is registered as two functions. `prepare(run)` is called
# once for an interval and returns a reader, `(values, columns, time)` to one
# `(nelem, n_comp)` matrix: `values` is the solution element by element as
# `solution_values` returns it, `columns` the variables the reduction chose,
# and `time` the time the values are at. `available()` says whether the loaded
# case offers the field. What a field needs of the mesh is built in `prepare`,
# since the mesh does not change inside an interval.

"The registered auxiliary fields, `name => (prepare, available)`, in the order registered."
const AUX_FIELDS = Pair{String,Any}[]

"""
    register_aux_field!(name, prepare, available)

Register an auxiliary field under `name`.

Refused: a name that is not text or is empty, a name an indicator or another
auxiliary field has, and a `prepare` or an `available` that is not a function.
"""
function register_aux_field!(name, prepare, available)
    (name isa AbstractString && !isempty(name)) ||
        error("An auxiliary field is registered under a name, a text that is not empty; this one is $(repr(name)).")
    (name in indicator_names() || is_aux_name(name)) &&
        error("The name \"$name\" is already registered.")
    (prepare isa Function && available isa Function) ||
        error("The auxiliary field registered as \"$name\" needs two functions, one to prepare a reader and one to say whether it is offered.")
    push!(AUX_FIELDS, String(name) => (prepare, available))
    return nothing
end

"Whether an auxiliary field is registered under `name`, offered by the loaded case or not."
is_aux_name(name::AbstractString) = any(first(entry) == name for entry in AUX_FIELDS)

"""
    aux_names()

The auxiliary fields the loaded case offers, by name, in the order
registered, as a fresh vector of `String`. Before a case is loaded it is
empty for every field that needs something of the case.
"""
aux_names() = String[first(entry) for entry in AUX_FIELDS if Base.invokelatest(last(entry)[2])]

"""
    prepare_aux_field(name, run)

The reader of the auxiliary field `name` for one interval of `run`.

Refused: a name that is not registered, and a field the loaded case does not
offer.
"""
function prepare_aux_field(name::AbstractString, run)
    for (registered, (prepare, available)) in AUX_FIELDS
        registered == name || continue
        Base.invokelatest(available) ||
            error("The loaded case does not offer the auxiliary field \"$name\"; the fields it offers are $(aux_names()).")
        return Base.invokelatest(prepare, run)
    end
    error("No auxiliary field is registered under the name \"$name\".")
end

"""
    check_aux_values(name, got, nelem, ncols)

Return what the reader of the auxiliary field `name` returned, or throw: a
`Matrix{Float64}` of `nelem` rows and `ncols` columns, every value finite and
not negative.
"""
function check_aux_values(name::AbstractString, got, nelem::Integer, ncols::Integer)
    got isa Matrix{Float64} ||
        error("The auxiliary field \"$name\" returned a $(typeof(got)), not a Matrix{Float64}.")
    size(got) == (nelem, ncols) ||
        error("The auxiliary field \"$name\" returned a matrix of size $(size(got)) for $nelem elements and $ncols columns.")
    bad = findfirst(x -> !(isfinite(x) && x >= 0), got)
    bad === nothing ||
        error("The auxiliary field \"$name\" returned $(got[bad]); a value is finite and not negative.")
    return got
end

"The Gauss points a side of the true error's rule: within 1e-6 of a rule at 48 on every reading of bridge B6.4's control."
const TRUE_ERROR_POINTS = 16

"""
    true_error_of_run(run)

The reader of the auxiliary field `true_error` for one interval of `run`:
each element's L2 norm of the solution less the case's exact solution, one
column per variable the reduction chose (`true_error_values`). The rule, the
lift, the points and the domain are built here, once. The reader evaluates
the exact solution at every point, at the time it is handed, and takes the
norm.

On an axis that wraps the case sums the exact solution over its images, and
on a walled axis it does not: the reader hands the case the state's
`periodic`.

Refused: a context that is not a running case, a case with no exact
solution, and what `mesh_state`, `solver_nodes` and `solver_weights` refuse.
"""
function true_error_of_run(run)
    check_indicator_run("true_error", run)
    exact = solver_exact_function()
    state = mesh_state(run)
    lo, hi, periodic = state.domain_lo, state.domain_hi, state.periodic
    xs, ys = mesh_corners(run_mesh(run))
    hx, hy = xs[:, 2] .- xs[:, 1], ys[:, 3] .- ys[:, 1]
    points, weights = gauss_rule(TRUE_ERROR_POINTS)
    lift = lift_matrix(solver_nodes(run.built.sem), solver_weights(run.prob.p), points)
    px, py = element_points(xs[:, 1], hx, ys[:, 1], hy, points)
    nelem, m = length(hx), length(points)
    return function (values, columns, time)
        found = Matrix{Float64}(undef, length(px), size(values, 4))
        solver_exact_solution!(exact, found, px, py, time, lo, hi, periodic)
        out = Matrix{Float64}(undef, nelem, length(columns))
        for (c, v) in enumerate(columns)
            out[:, c] = true_error_values(values[:, :, :, v], reshape(found[:, v], nelem, m, m),
                                          lift, weights, hx, hy)
        end
        return out
    end
end

# The glue's own auxiliary fields, in the order `describe()` lists them.
register_aux_field!("true_error", true_error_of_run, solver_has_exact)

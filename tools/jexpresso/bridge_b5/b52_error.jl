# Bridge B5.2: the glue's two registered indicators, `modal` and `face_jump`,
# with their arithmetic on arrays and the reads behind them.
#
# Plain Julia runs this file as its script (B52_MODE=steps, the default), or a
# Python host includes it for its reporters and makes the calls itself
# (B52_MODE=host; `b52_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B52_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), B52_CASES is the bank's
# `cases` directory, and B52_CONTROL is the lines file of the control's second
# version (`b52_controls.py`) on the same mesh, from which the pinned digests
# are read.
#
# It includes `bridge_b4/b41_dry_run.jl` in that file's host mode, for B4.1's
# snapshot of everything a run holds, and through it B3.2's and B3.1's files
# for their helpers. Every check here goes through `b31_check`, so one count
# of failures serves the four files.
#
# Both hosts walk one episode at its initial time, with a reading at each
# state: the base mesh, B3.1's fixed point refined three times, and one round
# of all HOLD (16, 19, 31, 43 and 43 elements, epochs 1 to 5). At time 0 the
# face jump of the solution is node noise, so each reading also runs both
# indicators, through `reduce_errors` with the run as context, on two fields
# made here by the control's own formulas: `steps` (one constant per element)
# and `wave` (a smooth periodic function sampled at the mesh's nodes).
#
# The signals judged here (the B5 explanation file, B5.2, beat 1):
#
#   G2   the registry holds `modal` and `face_jump`, in that order, and they
#        are the glue's two functions; `error_names()` lists them with the two
#        reductions
#   B6   on arrays made by hand: `nodal_to_modal` times the Legendre matrix is
#        the identity, each single mode gives a unit coefficient, data of
#        degree N - 1 give a modal value below 1e-14, P_N on the reference
#        square gives 2/3, and the recurrence gives P_0 to P_4 at 1/2 exactly
#   R2   each registered indicator refuses a context that is not a running
#        case; the arithmetic refuses values on another lattice, values for
#        another element count, an `interp` of another size, a half that is
#        not 1 or 2, and weights that do not number the nodes
#   E5   at every reading both indicators on the solution, through
#        `compute_error`, have the digests of the control's `value` lines,
#        one column of finite values that are not negative
#   F3   at every reading both indicators on `steps` and on `wave` have the
#        control's digests
#   S9   B4.1's snapshot and the parameters' `uaux` are unmoved across every
#        call; a second call returns equal bits in other arrays, with a
#        `per_variable` call between; both orders and each name alone return
#        equal bits; `per_variable` equals `scalar` (steps mode; the Python
#        host judges its own)
#   H8   a round of all HOLD leaves both indicators bit for bit, and the 15,
#        15 and 27 elements the refining rounds leave unchanged keep `modal`
#        (steps mode; the Python host judges its own)
#
# Checks: 15 when the file is included, 7 in each reading's report, and in
# steps mode 7 more at each reading, 4 for H8 and 1 at the end: 90 in the
# plain-Julia process.
#
# At every reading the reporter prints six `error` lines, alike in both hosts:
# the label, the field, the indicator, the element count and a digest of its
# bytes. `time` lines are a record, in two visits, and no signal.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B52_MODE = get(ENV, "B52_MODE", "steps")
const B52_MESH = get(ENV, "B52_MESH", "")
const B52_CASES = get(ENV, "B52_CASES", "")
const B52_CONTROL = get(ENV, "B52_CONTROL", "")
B52_MODE in ("steps", "host") || error("B52_MODE must be steps or host; it is \"$B52_MODE\"")
B52_MESH in ("periodic", "walled") || error("B52_MESH must be periodic or walled; it is \"$B52_MESH\"")
isfile(B52_CONTROL) || error("B52_CONTROL names no file: \"$B52_CONTROL\"")

# B4.1's file, for its snapshot, and through it B3.2's and B3.1's: in host
# mode none of the three runs anything.
ENV["B41_MODE"] = "host"
ENV["B41_MESH"] = B52_MESH
ENV["B41_CASES"] = B52_CASES
include(joinpath(@__DIR__, "..", "bridge_b4", "b41_dry_run.jl"))

const B52_NAMES = ["modal", "face_jump"]
const B52_FIELDS = ("solution", "steps", "wave")
const B52_LABELS = ("base16", "refine1", "refine2", "refine3", "hold")
# The elements each refining round leaves unchanged: the control's.
const B52_UNCHANGED = Dict("refine1" => 15, "refine2" => 15, "refine3" => 27)
# Calls in one timed block.
const B52_K = 200

# --- The control's pins --------------------------------------------------------------------

"The digests of the control's `value` lines, by (label, field, indicator)."
function b52_read_pins(path)
    pins = Dict{Tuple{String,String,String},String}()
    for text in eachline(path)
        fields = split(text, '\t')
        (length(fields) == 12 && fields[1] == "value") || continue
        pins[(String(fields[2]), String(fields[3]), String(fields[4]))] = String(fields[end])
    end
    wanted = length(B52_LABELS) * length(B52_FIELDS) * length(B52_NAMES)
    length(pins) == wanted ||
        error("The control's lines file holds $(length(pins)) value lines; the probe expects $wanted.")
    return pins
end
const B52_PINS = b52_read_pins(B52_CONTROL)

"The first sixteen hex digits of SHA-256 over a matrix's bytes: the control's digest."
b52_digest(matrix) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Matrix{Float64}(matrix))))))[1:16]

"A hash of the parameters' `uaux`, which B4.1's snapshot does not hold. For both hosts."
b52_aux(run) = b31_hash(run.prob.p.uaux)

# --- The three fields, by the control's formulas ---------------------------------------------

"""
A field on the run's mesh as `(nelem, ngl, ngl, 1)`: the run's solution, one
constant per element, or the control's wave at the mesh's own nodes. The two
made-up fields repeat `b52_controls.py`'s arithmetic operation for operation,
so that the indicators on them have its digests. For both hosts.
"""
function b52_field(run, kind)
    mesh = run.prob.p.mesh
    nelem, ngl, npoin = Int(mesh.nelem), Int(mesh.ngl), Int(mesh.npoin)
    kind == "solution" && return B31_G.solution_values(run.u, mesh, 1)
    values = Array{Float64,4}(undef, nelem, ngl, ngl, 1)
    if kind == "steps"
        for e in 1:nelem
            values[e, :, :, 1] .= (e % 7) * 0.125
        end
    elseif kind == "wave"
        connijk, coords = mesh.connijk, mesh.coords
        xlo, xhi = extrema(view(coords, 1, 1:npoin))
        ylo, yhi = extrema(view(coords, 2, 1:npoin))
        for j in 1:ngl, i in 1:ngl, e in 1:nelem
            ip = connijk[e, i, j, 1]
            x = (coords[1, ip] - xlo) / (xhi - xlo)
            y = (coords[2, ip] - ylo) / (yhi - ylo)
            values[e, i, j, 1] = sin(6pi * x + 0.3) * cos(4pi * y + 0.2)
        end
    else
        error("The field is \"$kind\"; the probe makes solution, steps and wave.")
    end
    return values
end

"Both registered indicators on a field, through `reduce_errors` with the run as context. For both hosts."
b52_reduce(run, kind) = B31_G.reduce_errors(B52_NAMES, "scalar", b52_field(run, kind), run; scalar_variable=1)

# --- G2: the registry ------------------------------------------------------------------------

"G2, for both hosts, once, when the file is included."
function b52_check_registry()
    names, reductions = B31_G.error_names()
    b31_check("G2", B31_G.indicator_names() == B52_NAMES, "the_registry_holds_modal_then_face_jump",
              repr(B31_G.indicator_names()))
    b31_check("G2", names == B52_NAMES && reductions == ["scalar", "per_variable"],
              "error_names_lists_the_two_indicators_and_the_two_reductions", repr(names), repr(reductions))
    b31_check("G2", B31_G.find_indicator("modal") === B31_G.modal_of_run &&
                    B31_G.find_indicator("face_jump") === B31_G.face_jump_of_run,
              "they_are_the_glue's_two_functions")
    return nothing
end

# --- B6 and R2 on arrays made by hand ---------------------------------------------------------

"The five-point LGL nodes and weights, written here and not read from the solver."
function b52_hand_basis()
    root = sqrt(3 / 7)
    return [-1.0, -root, 0.0, root, 1.0], [0.1, 49 / 90, 32 / 45, 49 / 90, 0.1]
end

"B6, for both hosts."
function b52_check_pure()
    ξ, ω = b52_hand_basis()
    N = length(ξ) - 1
    V = Float64[B31_G.legendre_values(N, ξ[i])[k + 1] for i in 1:N + 1, k in 0:N]
    Vi = B31_G.nodal_to_modal(ξ, ω)
    product = V * Vi
    for i in 1:N + 1
        product[i, i] -= 1.0
    end
    b31_check("B6", maximum(abs, product) <= 1e-14, "nodal_to_modal_times_the_legendre_matrix_is_the_identity",
              maximum(abs, product))
    unit = 0.0
    for b in 0:N, a in 0:N
        U = Float64[V[i, a + 1] * V[j, b + 1] for i in 1:N + 1, j in 1:N + 1]
        A = Vi * U * transpose(Vi)
        A[a + 1, b + 1] -= 1.0
        unit = max(unit, maximum(abs, A))
    end
    b31_check("B6", unit <= 1e-13, "each_single_mode_gives_a_unit_coefficient", unit)
    square = [2.0]
    lower = reshape(Float64[(V[i, N] + 1.0) * (V[j, N] - 0.5 * ξ[j]) for i in 1:N + 1, j in 1:N + 1], 1, N + 1, N + 1)
    top = reshape(Float64[V[i, N + 1] for i in 1:N + 1, j in 1:N + 1], 1, N + 1, N + 1)
    below = B31_G.modal_indicator(lower, ξ, ω, square, square)[1]
    b31_check("B6", below < 1e-14, "data_of_degree_N_less_1_give_nothing", below)
    highest = B31_G.modal_indicator(top, ξ, ω, square, square)[1]
    b31_check("B6", abs(highest - 2 / 3) <= 1e-14, "the_top_mode_on_the_reference_square_gives_two_thirds", highest)
    b31_check("B6", B31_G.legendre_values(4, 0.5) == [1.0, 0.5, -0.125, -0.4375, -0.2890625],
              "the_recurrence_at_one_half_is_exact", repr(B31_G.legendre_values(4, 0.5)))
    return nothing
end

"R2, for both hosts."
function b52_check_refusals()
    ξ, ω = b52_hand_basis()
    none = (Int[], Int[], Int[], Int[], Bool[])
    for name in B52_NAMES
        b31_refused("R2", "$(name)_with_a_context_that_is_no_running_case",
                    () -> B31_G.reduce_errors([name], "scalar", zeros(2, 5, 5, 1), nothing; scalar_variable=1),
                    "The indicator \"$name\" reads a running case, and it was handed a Nothing")
    end
    b31_refused("R2", "values_on_another_lattice",
                () -> B31_G.modal_indicator(zeros(2, 3, 3), ξ, ω, ones(2), ones(2)), "on a lattice of 3 by 3 nodes")
    b31_refused("R2", "values_for_another_element_count",
                () -> B31_G.modal_indicator(zeros(2, 5, 5), ξ, ω, ones(3), ones(3)),
                "values for 2 elements; the mesh has 3")
    b31_refused("R2", "an_interp_of_another_size",
                () -> B31_G.face_jump_indicator(zeros(2, 5, 5), none, none, zeros(5, 5, 3), ω, ones(2), ones(2)),
                "interp has size (5, 5, 3)")
    b31_refused("R2", "a_half_that_is_not_1_or_2",
                () -> B31_G.face_jump_indicator(zeros(2, 5, 5), none, ([1], [2], [3], [1], [2]), zeros(5, 5, 2), ω,
                                                ones(2), ones(2)), "has half 3")
    b31_refused("R2", "weights_that_do_not_number_the_nodes", () -> B31_G.nodal_to_modal(ξ, ω[1:4]),
                "4 weights for 5 nodes")
    return nothing
end

# --- The reading at one state, for both hosts ---------------------------------------------------

"""
    b52_report(label, run, got_modal, got_jump)

The reading at one state, for both hosts: the two indicators on the solution
as `compute_error` returned them under `scalar`. It runs both on `steps` and
on `wave`, prints the `error` lines and judges E5 and F3.
"""
function b52_report(label, run, got_modal, got_jump)
    solution = (Matrix{Float64}(got_modal), Matrix{Float64}(got_jump))
    nelem = Int(run.prob.p.mesh.nelem)
    for kind in B52_FIELDS
        got = kind == "solution" ? solution : Tuple(b52_reduce(run, kind))
        for (name, matrix) in zip(B52_NAMES, got)
            found = b52_digest(matrix)
            b31_line("error", label, kind, name, size(matrix, 1), found)
            pin = get(B52_PINS, (label, kind, name), "no pin")
            b31_check(kind == "solution" ? "E5" : "F3", found == pin, label, kind, name, "the_digest_is_the_control's",
                      found, pin)
        end
    end
    b31_check("E5", all(m -> size(m) == (nelem, 1) && all(x -> isfinite(x) && x >= 0, m), solution), label,
              "one_column_of_n_active_values_each_finite_and_not_negative", nelem)
    return nothing
end

"For a host: the result line."
function b52_close()
    b31_line("result", "error", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

"Nanoseconds of each of `k` calls of the glue's `compute_error` with both indicators. For both hosts."
function b52_ns(run, k)
    B31_G.compute_error(run, B52_NAMES, "scalar")
    out = Vector{Int64}(undef, k)
    for i in 1:k
        t0 = time_ns()
        B31_G.compute_error(run, B52_NAMES, "scalar")
        out[i] = Int64(time_ns() - t0)
    end
    return out
end

# --- The sequence, in steps mode ------------------------------------------------------------------

"One reading in steps mode: the calls and S9, then the report. Returns the two matrices."
function b52_step(label, run)
    snap0 = b41_snap(run)
    aux0 = b52_aux(run)
    got = B31_G.compute_error(run, B52_NAMES, "scalar")
    b41_unmoved(label * " scalar", snap0, run)
    turned = B31_G.compute_error(run, reverse(B52_NAMES), "scalar")
    b31_check("S9", b41_bits(turned[2], got[1]) && b41_bits(turned[1], got[2]), label, "the_other_order_gives_equal_bits")
    alone = (B31_G.compute_error(run, B52_NAMES[1:1], "scalar"), B31_G.compute_error(run, B52_NAMES[2:2], "scalar"))
    b31_check("S9", length(alone[1]) == 1 && length(alone[2]) == 1 && b41_bits(alone[1][1], got[1]) &&
                    b41_bits(alone[2][1], got[2]), label, "each_name_alone_gives_equal_bits")
    each = B31_G.compute_error(run, B52_NAMES, "per_variable")
    again = B31_G.compute_error(run, B52_NAMES, "scalar")
    b31_check("S9", all(k -> b41_bits(again[k], got[k]) && again[k] !== got[k], 1:2), label,
              "a_second_call_gives_equal_bits_in_other_arrays")
    b31_check("S9", all(k -> b41_bits(each[k], got[k]), 1:2), label, "per_variable_equals_scalar_with_one_variable")
    b41_unmoved(label * " after_six_calls", snap0, run)
    b31_check("S9", b52_aux(run) == aux0, label, "the_parameters'_uaux_has_not_moved")
    b52_report(label, run, got[1], got[2])
    return got
end

"Least, middle and most of a block of nanoseconds, in microseconds."
function b52_spread(ns)
    ordered = sort(ns)
    return round(ordered[1] / 1e3; digits=2), round(ordered[div(length(ordered), 2) + 1] / 1e3; digits=2),
           round(ordered[end] / 1e3; digits=2)
end

function b52_timed(label, run)
    for visit in (1, 2)
        b31_line("time", label, "glue", visit, b52_spread(b52_ns(run, B52_K))..., B52_K)
    end
    return nothing
end

function b52_main()
    spec = B31_MESHES[B52_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B52_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)

    built = B31_G.build_mesh(case)
    B31_G.start_run(built)
    run = B31_G.reset_run(case; amr_freq=freq)

    # --- The base mesh ---
    got = b52_step("base16", run)
    b52_timed("base16", run)
    counts = [B31_G.mesh_state(run).n_active]

    # --- B3.1's fixed point refined three times ---
    for number in 1:3
        label = "refine$number"
        before = B31_G.mesh_state(run)
        B31_G.apply_marks(run, b32_marks(before, 0, B31_POINT => 1))
        after = B31_G.mesh_state(run)
        record = B31_G.adapt_report(before, after)
        push!(counts, after.n_active)
        new = b52_step(label, run)
        unchanged = findall(==(0), record.new_kind)
        same = count(q -> new[1][q, 1] === got[1][record.new_to_old[q, 1] + 1, 1], unchanged)
        b31_check("H8", length(unchanged) == B52_UNCHANGED[label] && same == length(unchanged), label,
                  "every_unchanged_element_keeps_modal", length(unchanged), same)
        b31_record("unchanged_elements_that_keep_face_jump", label,
                   count(q -> new[2][q, 1] === got[2][record.new_to_old[q, 1] + 1, 1], unchanged))
        got = new
    end

    # --- One round of all HOLD ---
    B31_G.apply_marks(run, zeros(Int8, B31_G.mesh_state(run).n_active))
    push!(counts, B31_G.mesh_state(run).n_active)
    new = b52_step("hold", run)
    b31_check("H8", all(k -> b41_bits(new[k], got[k]), 1:2), "hold", "a_round_of_all_hold_leaves_both_bit_for_bit")
    b52_timed("hold43", run)
    b31_check("S9", counts == [16, 19, 31, 43, 43] && B31_G.mesh_epoch() == 5, "end",
              "five_epochs_and_no_compute_error_raised_one", repr(counts), B31_G.mesh_epoch())
    return nothing
end

b31_record("b52_mode", B52_MODE)
b31_record("control", B52_CONTROL)
b52_check_registry()
b52_check_pure()
b52_check_refusals()
if B52_MODE == "steps"
    isdir(joinpath(B52_CASES, B31_CASE)) || error("B52_CASES holds no $B31_CASE: \"$B52_CASES\"")
    b52_main()
    b52_close()
    b31_line("sequence_done")
end

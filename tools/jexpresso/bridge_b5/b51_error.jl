# Bridge B5.1: the glue's indicator registry, its two reductions and
# `compute_error`, with `solution_values`.
#
# Plain Julia runs this file as its script (B51_MODE=steps, the default), or a
# Python host includes it for its reporters and makes the calls itself
# (B51_MODE=host; `b51_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B51_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), B51_CASES is the bank's
# `cases` directory, and B51_CONTROL is the lines file of the control
# (`b51_controls.py`) on the same mesh, from which the pinned digests are read.
#
# It includes `bridge_b4/b41_dry_run.jl` in that file's host mode, for B4.1's
# snapshot of everything a run holds, and through it B3.2's and B3.1's files
# for their helpers. Every check here goes through `b31_check`, so one count
# of failures serves the four files.
#
# Production registers `modal` and `face_jump` (B5.2). This file registers two
# stand-ins after them when it is included, after it has judged the production
# registry, so a Python host includes it before it builds its backend:
#
#   standin_range     an element's largest nodal value less its smallest
#   standin_absmean   the mean of an element's absolute nodal values
#
# Both hosts walk one episode at its initial time, with a reading at each
# state: the base mesh, B3.1's fixed point refined three times, and one round
# of all HOLD (16, 19, 31, 43 and 43 elements, epochs 1 to 5).
#
# The signals judged here (the B5 explanation file, B5.1, beat 1):
#
#   R1   the production registry holds `modal` and `face_jump`, in that order,
#        and `error_names()` returns them and the two reductions;
#        `register_indicator!` refuses an
#        empty name, a name that is not text, a value that is not a function
#        and a name already registered, and keeps the order registered
#   C7   on arrays made by hand with three variables `per_variable` returns
#        `(n, 3)` with column v the indicator on variable v, `scalar` with a
#        declared variable returns that column, and `scalar` with none
#        declared, an unknown reduction, an unknown name and names given as
#        one text are refused; on the run `per_variable` equals `scalar`
#   V5   a planted indicator that returns a wrong length, a `Float32` vector,
#        a NaN or a negative value is refused by name; one that writes its
#        input leaves the next indicator's result unchanged; one that counts
#        its calls gives two different results; an unknown name is refused
#        before any indicator runs
#   L6   `solution_values` on a mesh made by hand, with its two refusals, and
#        on the run at every reading against a gather through `u2uaux!`
#   E3   at every reading the two stand-ins have the digests of the control's
#        `value` lines and equal a reading made by this file's own lines
#   S8   B4.1's snapshot and the parameters' `uaux` are unmoved across every
#        call; a second call returns equal bits in other arrays, with a
#        `per_variable` call between; a replaced and a broken run are refused
#        (steps mode)
#   M2   both orders of the two names and each name alone return equal bits
#        (steps mode; the Python host judges its own)
#   H7   a round of all HOLD leaves both stand-ins bit for bit, and the 15, 15
#        and 27 elements the refining rounds leave unchanged keep both values
#        (steps mode; the Python host judges its own)
#
# At every reading the reporter prints two `error` lines, alike in both hosts:
# the element count and a digest of each stand-in's bytes. `time` lines are a
# record, in two visits, and no signal.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B51_MODE = get(ENV, "B51_MODE", "steps")
const B51_MESH = get(ENV, "B51_MESH", "")
const B51_CASES = get(ENV, "B51_CASES", "")
const B51_CONTROL = get(ENV, "B51_CONTROL", "")
B51_MODE in ("steps", "host") || error("B51_MODE must be steps or host; it is \"$B51_MODE\"")
B51_MESH in ("periodic", "walled") || error("B51_MESH must be periodic or walled; it is \"$B51_MESH\"")
isfile(B51_CONTROL) || error("B51_CONTROL names no file: \"$B51_CONTROL\"")

# B4.1's file, for its snapshot, and through it B3.2's and B3.1's: in host
# mode none of the three runs anything.
ENV["B41_MODE"] = "host"
ENV["B41_MESH"] = B51_MESH
ENV["B41_CASES"] = B51_CASES
include(joinpath(@__DIR__, "..", "bridge_b4", "b41_dry_run.jl"))

const B51_NAMES = ["standin_range", "standin_absmean"]
# The glue's own indicators, registered when it is loaded (B5.2).
const B51_PRODUCTION = ["modal", "face_jump"]
const B51_LABELS = ("base16", "refine1", "refine2", "refine3", "hold")
# The elements each refining round leaves unchanged: the control's.
const B51_UNCHANGED = Dict("refine1" => 15, "refine2" => 15, "refine3" => 27)
# Calls in one timed block.
const B51_K = 200

# --- The two stand-ins, and six planted indicators ---------------------------------------

b51_range(values, context) =
    Float64[maximum(view(values, e, :, :)) - minimum(view(values, e, :, :)) for e in axes(values, 1)]
b51_absmean(values, context) =
    Float64[sum(abs, view(values, e, :, :)) / (size(values, 2) * size(values, 3)) for e in axes(values, 1)]

const B51_COUNT = Ref(0)
b51_plant_short(values, context) = zeros(Float64, size(values, 1) - 1)
b51_plant_float32(values, context) = zeros(Float32, size(values, 1))
b51_plant_nan(values, context) = fill(NaN, size(values, 1))
b51_plant_negative(values, context) = fill(-1.0, size(values, 1))
function b51_plant_writer(values, context)
    values .= 0.0
    return zeros(Float64, size(values, 1))
end
function b51_plant_counter(values, context)
    B51_COUNT[] += 1
    return fill(Float64(B51_COUNT[]), size(values, 1))
end
const B51_PLANTS = ["plant_short" => b51_plant_short, "plant_float32" => b51_plant_float32,
                    "plant_nan" => b51_plant_nan, "plant_negative" => b51_plant_negative,
                    "plant_writer" => b51_plant_writer, "plant_counter" => b51_plant_counter]

# --- The control's pins --------------------------------------------------------------------

"The digests of the control's `value` lines, by (label, name)."
function b51_read_pins(path)
    pins = Dict{Tuple{String,String},String}()
    for text in eachline(path)
        fields = split(text, '\t')
        (length(fields) >= 12 && fields[1] == "value" && fields[3] == "scalar") || continue
        pins[(String(fields[2]), String(fields[4]))] = String(fields[end])
    end
    length(pins) == 2 * length(B51_LABELS) ||
        error("The control's lines file holds $(length(pins)) value lines; the probe expects $(2 * length(B51_LABELS)).")
    return pins
end
const B51_PINS = b51_read_pins(B51_CONTROL)

"The first sixteen hex digits of SHA-256 over a matrix's bytes: the control's digest."
b51_digest(matrix) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Matrix{Float64}(matrix))))))[1:16]

"A hash of the parameters' `uaux`, which B4.1's snapshot does not hold. For both hosts."
b51_aux(run) = b31_hash(run.prob.p.uaux)

# --- R1: the registry, before and after the stand-ins are registered -----------------------

"R1, for both hosts, once, when the file is included. It registers the two stand-ins."
function b51_check_registry()
    names, reductions = B31_G.error_names()
    b31_check("R1", length(B31_G.INDICATORS) == 2 && B31_G.indicator_names() == B51_PRODUCTION,
              "the_production_registry_holds_the_glue's_two", length(B31_G.INDICATORS))
    b31_check("R1", names isa Vector{String} && names == B51_PRODUCTION && reductions isa Vector{String} &&
                    reductions == ["scalar", "per_variable"], "error_names_lists_the_glue's_two_and_the_two_reductions",
              repr(names), repr(reductions))
    b31_refused("R1", "an_empty_name", () -> B31_G.register_indicator!("", b51_range), "a text that is not empty")
    b31_refused("R1", "a_name_that_is_not_text", () -> B31_G.register_indicator!(5, b51_range),
                "a text that is not empty")
    b31_refused("R1", "a_value_that_is_not_a_function", () -> B31_G.register_indicator!("x", 3), "not a function")
    b31_check("R1", length(B31_G.INDICATORS) == 2, "a_refused_registration_registers_nothing", length(B31_G.INDICATORS))
    B31_G.register_indicator!("standin_range", b51_range)
    B31_G.register_indicator!("standin_absmean", b51_absmean)
    listed = vcat(B51_PRODUCTION, B51_NAMES)
    b31_check("R1", B31_G.indicator_names() == listed, "the_names_are_in_the_order_registered",
              repr(B31_G.indicator_names()))
    b31_refused("R1", "a_name_already_registered", () -> B31_G.register_indicator!("standin_range", b51_absmean),
                "already registered under the name \"standin_range\"")
    push!(B31_G.error_names()[1], "written")
    b31_check("R1", B31_G.indicator_names() == listed && B31_G.error_names()[1] == listed,
              "a_returned_list_is_fresh_and_writing_it_changes_nothing")
    return nothing
end

# --- C7 and L6 on arrays made by hand -------------------------------------------------------

"Two elements, two nodes a side, three variables: the instance of beat 1, with a third variable."
function b51_hand_values()
    values = Array{Float64,4}(undef, 2, 2, 2, 3)
    values[1, :, :, 1] = [1.0 2.0; 3.0 4.0]
    values[2, :, :, 1] = [5.0 5.0; 5.0 5.0]
    values[1, :, :, 2] = [0.0 0.0; 0.0 8.0]
    values[2, :, :, 2] = [1.0 3.0; 1.0 3.0]
    values[1, :, :, 3] = [-1.0 -1.0; -1.0 -1.0]
    values[2, :, :, 3] = [-2.0 0.0; 3.0 1.0]
    return values
end
const B51_HAND_RANGE = [3.0 8.0 0.0; 0.0 2.0 5.0]
const B51_HAND_ABSMEAN = [2.5 2.0 1.0; 5.0 2.0 1.5]

"C7 and L6 on values made by hand. For both hosts."
function b51_check_pure()
    values = b51_hand_values()
    kept = copy(values)
    reduce(names, reduction; variable=nothing) =
        B31_G.reduce_errors(names, reduction, values, nothing; scalar_variable=variable)

    each = reduce(B51_NAMES, "per_variable")
    b31_check("C7", each[1] == B51_HAND_RANGE, "per_variable_runs_the_range_on_each_variable", repr(each[1]))
    b31_check("C7", each[2] == B51_HAND_ABSMEAN, "per_variable_runs_the_mean_on_each_variable", repr(each[2]))
    b31_check("C7", each isa Vector{Matrix{Float64}} && length(each) == 2 && all(m -> size(m) == (2, 3), each),
              "one_matrix_per_name_of_n_by_three", string(typeof(each)))
    second = reduce(B51_NAMES, "scalar"; variable=2)
    b31_check("C7", all(m -> size(m) == (2, 1), second) && vec(second[1]) == B51_HAND_RANGE[:, 2] &&
                    vec(second[2]) == B51_HAND_ABSMEAN[:, 2], "scalar_with_variable_2_declared_is_that_column")
    first_ = reduce(B51_NAMES, "scalar"; variable=1)
    b31_check("C7", vec(first_[1]) == B51_HAND_RANGE[:, 1] && vec(first_[2]) == B51_HAND_ABSMEAN[:, 1],
              "scalar_with_variable_1_declared_is_that_column")
    turned = reduce(reverse(B51_NAMES), "per_variable")
    b31_check("C7", turned[1] == B51_HAND_ABSMEAN && turned[2] == B51_HAND_RANGE, "the_order_is_the_order_asked")
    b31_check("C7", b41_bits(values, kept), "the_values_are_not_written")
    none = reduce(String[], "scalar"; variable=1)
    b31_check("C7", none isa Vector{Matrix{Float64}} && isempty(none), "no_name_gives_no_matrix")
    b31_check("C7", B31_G.reduction_columns("per_variable", 3, nothing) == [1, 2, 3] &&
                    B31_G.reduction_columns("scalar", 1, 1) == [1] && B31_G.reduction_columns("scalar", 3, 2) == [2],
              "the_columns_each_reduction_reads")
    b31_refused("C7", "scalar_with_none_declared", () -> reduce(B51_NAMES, "scalar"),
                "none is declared for a solution of 3 variables")
    b31_refused("C7", "a_declared_variable_the_solution_lacks", () -> reduce(B51_NAMES, "scalar"; variable=4),
                "the solution has variables 1 to 3")
    b31_refused("C7", "an_unknown_reduction", () -> reduce(B51_NAMES, "mean"), "The reduction is \"mean\"")
    b31_refused("C7", "an_unknown_name", () -> reduce(["standin_range", "nope"], "per_variable"),
                "No indicator is registered under the name \"nope\"")
    b31_refused("C7", "names_given_as_one_text", () -> reduce("standin_range", "per_variable"), "the one text")

    # L6: eight nodes numbered backward through connijk, two variables.
    connijk = reshape(collect(8:-1:1), 2, 2, 2, 1)
    mesh = (npoin=8, nelem=2, ngl=2, connijk=connijk)
    u = Float64.(101:116)
    u_kept = copy(u)
    got = B31_G.solution_values(u, mesh, 2)
    wanted = [u[(v - 1) * 8 + connijk[e, i, j, 1]] for e in 1:2, i in 1:2, j in 1:2, v in 1:2]
    b31_check("L6", got isa Array{Float64,4} && size(got) == (2, 2, 2, 2) && got == wanted && got[1, 1, 1, 1] == 108.0 &&
                    got[2, 2, 2, 2] == 109.0, "the_gather_on_a_mesh_made_by_hand", got[1, 1, 1, 1], got[2, 2, 2, 2])
    b31_check("L6", u == u_kept, "the_vector_is_not_written")
    b31_refused("L6", "a_vector_of_the_wrong_length", () -> B31_G.solution_values(u[1:15], mesh, 2),
                "15 entries for 8 nodes and 2 variables")
    b31_refused("L6", "a_connijk_of_another_shape",
                () -> B31_G.solution_values(u, (npoin=8, nelem=2, ngl=2, connijk=reshape(connijk, 2, 2, 1, 2)), 2),
                "connijk has size (2, 2, 1, 2)")
    return nothing
end

# --- V5: the planted indicators, on arrays made by hand ---------------------------------------

"""
V5, for both hosts. It registers the six plants, so a Python host calls it
after its backend is built and its own checks of `describe()` are made.
"""
function b51_check_plants()
    for (name, plant) in B51_PLANTS
        B31_G.register_indicator!(name, plant)
    end
    values = b51_hand_values()
    kept = copy(values)
    reduce(names) = B31_G.reduce_errors(names, "per_variable", values, nothing)
    b31_refused("V5", "a_wrong_length", () -> reduce(["plant_short"]),
                "The indicator \"plant_short\" returned 1 values for 2 elements")
    b31_refused("V5", "a_Float32_vector", () -> reduce(["plant_float32"]),
                "The indicator \"plant_float32\" returned a Vector{Float32}")
    b31_refused("V5", "a_NaN", () -> reduce(["plant_nan"]), "The indicator \"plant_nan\" returned NaN at position 0")
    b31_refused("V5", "a_negative_value", () -> reduce(["plant_negative"]),
                "The indicator \"plant_negative\" returned -1.0 at position 0")
    after = reduce(["plant_writer", "standin_range"])
    b31_check("V5", after[2] == B51_HAND_RANGE && b41_bits(values, kept),
              "an_indicator_that_writes_its_input_changes_nothing_for_the_next", repr(after[2]))
    B51_COUNT[] = 0
    one = reduce(["plant_counter"])
    two = reduce(["plant_counter"])
    b31_check("V5", one[1] != two[1] && B51_COUNT[] == 6, "an_indicator_that_counts_gives_two_different_results",
              B51_COUNT[])
    b31_refused("V5", "an_unknown_name_after_a_known_one", () -> reduce(["plant_counter", "nope"]),
                "No indicator is registered under the name \"nope\"")
    b31_check("V5", B51_COUNT[] == 6, "and_no_indicator_ran_before_the_refusal", B51_COUNT[])
    good = [0.0, 2.5]
    b31_check("V5", B31_G.check_indicator_values("x", good, 2) === good, "a_good_return_is_handed_back_as_it_is")
    return nothing
end

# --- The reading at one state, for both hosts ---------------------------------------------------

"The solution element by element through the solver's own `u2uaux!`, into a fresh array."
function b51_solver_gather(run)
    mesh = run.prob.p.mesh
    npoin, nelem, ngl, nvar = Int(mesh.npoin), Int(mesh.nelem), Int(mesh.ngl), Int(run.prob.p.neqs)
    nodes = Matrix{Float64}(undef, npoin, nvar)
    Base.invokelatest(Jexpresso.u2uaux!, nodes, run.u, nvar, npoin)
    values = Array{Float64,4}(undef, nelem, ngl, ngl, nvar)
    for v in 1:nvar, j in 1:ngl, i in 1:ngl, e in 1:nelem
        values[e, i, j, v] = nodes[mesh.connijk[e, i, j, 1], v]
    end
    return values
end

"""
    b51_report(label, run, got_range, got_absmean)

The reading at one state, for both hosts: the two stand-ins as `compute_error`
returned them under `scalar`. It prints the `error` lines and judges L6 on
the run and E3.
"""
function b51_report(label, run, got_range, got_absmean)
    got = (Matrix{Float64}(got_range), Matrix{Float64}(got_absmean))
    nelem, nvar = Int(run.prob.p.mesh.nelem), Int(run.prob.p.neqs)
    for (name, matrix) in zip(B51_NAMES, got)
        b31_line("error", label, name, size(matrix, 1), b51_digest(matrix))
    end
    mine = b51_solver_gather(run)
    b31_check("L6", isequal(B31_G.solution_values(run.u, run.prob.p.mesh, nvar), mine), label,
              "solution_values_equals_the_gather_through_u2uaux")
    for (name, matrix) in zip(B51_NAMES, got)
        pin = get(B51_PINS, (label, name), "no pin")
        b31_check("E3", b51_digest(matrix) == pin, label, name, "the_digest_is_the_control's", b51_digest(matrix), pin)
    end
    own = (b51_range(mine[:, :, :, 1], nothing), b51_absmean(mine[:, :, :, 1], nothing))
    b31_check("E3", all(k -> b41_bits(vec(got[k]), own[k]), 1:2), label, "both_equal_this_file's_own_reading")
    b31_check("E3", all(m -> size(m) == (nelem, 1) && all(x -> isfinite(x) && x >= 0, m), got), label,
              "one_column_of_n_active_values_each_finite_and_not_negative", nelem)
    return nothing
end

"For a host: the result line."
function b51_close()
    b31_line("result", "error", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

"Nanoseconds of each of `k` calls of the glue's `compute_error` with both stand-ins. For both hosts."
function b51_ns(run, k)
    out = Vector{Int64}(undef, k)
    for i in 1:k
        t0 = time_ns()
        B31_G.compute_error(run, B51_NAMES, "scalar")
        out[i] = Int64(time_ns() - t0)
    end
    return out
end

# --- The sequence, in steps mode ------------------------------------------------------------------

"One reading in steps mode: the calls, S8 and M2, then the report. Returns the two matrices."
function b51_step(label, run)
    snap0 = b41_snap(run)
    aux0 = b51_aux(run)
    got = B31_G.compute_error(run, B51_NAMES, "scalar")
    b41_unmoved(label * " scalar", snap0, run)
    n = Int(run.prob.p.mesh.nelem)
    b31_check("M2", got isa Vector{Matrix{Float64}} && length(got) == 2, label, "one_matrix_per_name",
              string(typeof(got)))
    turned = B31_G.compute_error(run, reverse(B51_NAMES), "scalar")
    b31_check("M2", b41_bits(turned[2], got[1]) && b41_bits(turned[1], got[2]), label, "the_other_order_gives_equal_bits")
    alone = (B31_G.compute_error(run, B51_NAMES[1:1], "scalar"), B31_G.compute_error(run, B51_NAMES[2:2], "scalar"))
    b31_check("M2", length(alone[1]) == 1 && length(alone[2]) == 1 && b41_bits(alone[1][1], got[1]) &&
                    b41_bits(alone[2][1], got[2]), label, "each_name_alone_gives_equal_bits")
    each = B31_G.compute_error(run, B51_NAMES, "per_variable")
    again = B31_G.compute_error(run, B51_NAMES, "scalar")
    b31_check("S8", all(k -> b41_bits(again[k], got[k]) && again[k] !== got[k], 1:2), label,
              "a_second_call_gives_equal_bits_in_other_arrays")
    b31_check("C7", all(k -> size(each[k]) == (n, 1) && b41_bits(each[k], got[k]), 1:2), label,
              "per_variable_equals_scalar_with_one_variable")
    b41_unmoved(label * " after_six_calls", snap0, run)
    b31_check("S8", b51_aux(run) == aux0, label, "the_parameters'_uaux_has_not_moved")
    b51_report(label, run, got[1], got[2])
    return got
end

"Least, middle and most of a block of nanoseconds, in microseconds."
function b51_spread(ns)
    ordered = sort(ns)
    return round(ordered[1] / 1e3; digits=2), round(ordered[div(length(ordered), 2) + 1] / 1e3; digits=2),
           round(ordered[end] / 1e3; digits=2)
end

function b51_timed(label, run)
    for visit in (1, 2)
        b31_line("time", label, "glue", visit, b51_spread(b51_ns(run, B51_K))..., B51_K)
    end
    return nothing
end

"S8 in steps mode, last: the refusals on the run, the broken run and the replaced run."
function b51_refusals(case, run, freq)
    snap0 = b41_snap(run)
    b31_refused("S8", "an_unknown_name_on_the_run", () -> B31_G.compute_error(run, ["nope"], "scalar"),
                "No indicator is registered under the name \"nope\"")
    b31_refused("S8", "an_unknown_reduction_on_the_run", () -> B31_G.compute_error(run, B51_NAMES, "mean"),
                "The reduction is \"mean\"")
    b41_unmoved("S8 refusals", snap0, run)
    epoch = B31_G.mesh_epoch()
    B31_G.break_run!(run)
    b31_refused("S8", "the_broken_run_is_refused", () -> B31_G.compute_error(run, B51_NAMES, "scalar"),
                "threw inside the solver")
    fresh = B31_G.reset_run(case; amr_freq=freq)
    b31_refused("S8", "the_replaced_run_is_refused", () -> B31_G.compute_error(run, B51_NAMES, "scalar"),
                "replaced by a later start")
    answer = B31_G.compute_error(fresh, B51_NAMES, "scalar")
    b31_check("S8", all(m -> size(m) == (16, 1), answer) && B31_G.mesh_epoch() == epoch + 1,
              "the_new_run_answers_and_only_the_reset_raised_the_epoch", B31_G.mesh_epoch())
    return nothing
end

function b51_main()
    spec = B31_MESHES[B51_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B51_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)

    built = B31_G.build_mesh(case)
    B31_G.start_run(built)
    run = B31_G.reset_run(case; amr_freq=freq)

    # --- The base mesh ---
    got = b51_step("base16", run)
    b51_timed("base16", run)
    counts = [B31_G.mesh_state(run).n_active]

    # --- B3.1's fixed point refined three times ---
    for number in 1:3
        label = "refine$number"
        before = B31_G.mesh_state(run)
        B31_G.apply_marks(run, b32_marks(before, 0, B31_POINT => 1))
        after = B31_G.mesh_state(run)
        record = B31_G.adapt_report(before, after)
        push!(counts, after.n_active)
        new = b51_step(label, run)
        unchanged = findall(==(0), record.new_kind)
        same = count(q -> all(k -> new[k][q, 1] === got[k][record.new_to_old[q, 1] + 1, 1], 1:2), unchanged)
        b31_check("H7", length(unchanged) == B51_UNCHANGED[label] && same == length(unchanged), label,
                  "every_unchanged_element_keeps_both_values", length(unchanged), same)
        got = new
    end

    # --- One round of all HOLD ---
    B31_G.apply_marks(run, zeros(Int8, B31_G.mesh_state(run).n_active))
    push!(counts, B31_G.mesh_state(run).n_active)
    new = b51_step("hold", run)
    b31_check("H7", all(k -> b41_bits(new[k], got[k]), 1:2), "hold", "a_round_of_all_hold_leaves_both_bit_for_bit")
    b51_timed("hold43", run)
    b31_check("S8", counts == [16, 19, 31, 43, 43] && B31_G.mesh_epoch() == 5, "end",
              "five_epochs_and_no_compute_error_raised_one", repr(counts), B31_G.mesh_epoch())

    # --- V5 on arrays made by hand, then the refusals, which break the run and reset ---
    b51_check_plants()
    b51_refusals(case, run, freq)
    return nothing
end

b31_record("b51_mode", B51_MODE)
b31_record("control", B51_CONTROL)
b51_check_registry()
b51_check_pure()
if B51_MODE == "steps"
    isdir(joinpath(B51_CASES, B31_CASE)) || error("B51_CASES holds no $B31_CASE: \"$B51_CASES\"")
    b51_main()
    b51_close()
    b31_line("sequence_done")
end

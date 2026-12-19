# Bridge B6.4: the true error in the glue's `step_interval`, with the Gauss
# rule, the lift, `true_error_values` and the auxiliary fields beneath it, and
# the case's exact solution.
#
# Plain Julia runs this file as its script (B64_MODE=steps, the default), or a
# Python host includes it for its reporter and makes the calls itself
# (B64_MODE=host; `b64_adapter.py`). A third mode, B64_MODE=none, loads a case
# that has no exact solution, named by B64_CASE_DIR, and judges T8 alone.
# Jexpresso's project is the active project and `backends/jexpresso` is a
# package directory on the load path. The process runs in a directory of its
# own, outside the clone, with `meshes` linked in and with
# OPENBLAS_NUM_THREADS=1.
#
# B64_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), and B64_CASES is the bank's
# `cases` directory. B64_CONTROL is the lines file of this item's control
# (`b64_controls.py`) on the same mesh: its `te` lines at 16 points a side are
# the pins, the folded true error on every element. B64_B62 and B64_B61 are the
# lines files of B6.2's and B6.1's controls on the same mesh, which pin the
# indicators' `acc` and each interval's final state.
#
# It includes `b62_accumulate.jl` in that file's host mode, and through it
# B6.1's, B4.1's, B3.2's and B3.1's files, for their helpers. Every check here
# goes through `b31_check`, so one count of failures serves the files.
#
# The control's numbers are numpy's and the glue's are Julia's, so the true
# error is compared by a tolerance and never by bits: within 1e-11 of the
# control's largest value on every element.
#
# The signals judged here (the B6 explanation file, B6.4, beat 1, section 7):
#
#   T2   through the glue's verb `true_error` equals the control's values, at
#        the five states and at cadences 1, 7, n and n + 1; the sample count
#        follows the rule and every name asked comes back (steps mode)
#   T3   the kernel on arrays made by hand, the Gauss rule and the lift
#        (steps mode)
#   T4   the case's exact solution at the nodes at time 0 (steps mode)
#   T5   with `true_error` asked beside both indicators, the indicators' `acc`
#        has B6.2's control digests (by `b62_acc`) and the solution has B6.1's
#        (B6.1's A2, by `b61_after`)
#   T6   `per_variable` returns the column `scalar` returns (steps mode)
#   T7   refused, with the run as it was: `true_error` in `compute_error`, and
#        a name nothing has (steps mode; the adapter's refusals are the host's)
#   T8   a case with no exact solution offers no auxiliary field and refuses
#        the name (none mode)
#   T9   the case offers `true_error`, and the indicators are as they were
#        (steps mode)
#   T10  at a cadence of n or more the value is the elementwise maximum of the
#        field read at the interval's two ends, bit for bit (steps mode)
#   T11  a refine leaves the global true error (steps mode)
#   T15  the cost of a sample, recorded; judged only under B64_JUDGE_COST=1,
#        with nothing else running
#
# After every interval the reporters print B6.1's `interval` line, one `acc`
# line per indicator and one `true` line, alike in both hosts: the label, the
# cadence, the element count, the least and the largest value, the global
# value and the digest.
#
# Checks declared, steps mode, block by block:
#
#   block                              periodic            walled
#   the grid, 20 intervals             20 * 9 = 180        20 * 8 = 160
#     each: b61_after 5 (4 walled), b62_acc 2, b64_true 1, the sample count 1
#   T10, at 2 cadences of 5 states     10                  10
#   the kernel                         9                   9
#   the case                           3                   3
#   the refusals                       3                   3
#   per_variable: b61_after, b64_true  5 + 1 = 6           4 + 1 = 5
#   the refine                         1                   1
#   total                              212                 191
#
# In none mode: 4. In host mode this file judges 8 an interval on the periodic
# mesh and 7 on the walled (b61_after, b62_acc_report twice, b64_true), and the
# host adds its own.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using JexpressoGlue

const B64_MODE = get(ENV, "B64_MODE", "steps")
const B64_MESH = get(ENV, "B64_MESH", "")
const B64_CASES = get(ENV, "B64_CASES", "")
const B64_CONTROL = get(ENV, "B64_CONTROL", "")
const B64_B62 = get(ENV, "B64_B62", "")
const B64_B61 = get(ENV, "B64_B61", "")
const B64_CASE_DIR = get(ENV, "B64_CASE_DIR", "")
const B64_JUDGE_COST = get(ENV, "B64_JUDGE_COST", "") == "1"
B64_MODE in ("steps", "host", "none") || error("B64_MODE must be steps, host or none; it is \"$B64_MODE\"")
B64_MESH in ("periodic", "walled") || error("B64_MESH must be periodic or walled; it is \"$B64_MESH\"")
B64_MODE == "none" || isfile(B64_CONTROL) || error("B64_CONTROL names no file: \"$B64_CONTROL\"")
isfile(B64_B62) || error("B64_B62 names no file: \"$B64_B62\"")
isfile(B64_B61) || error("B64_B61 names no file: \"$B64_B61\"")

# B6.2's file, and through it B6.1's, B4.1's, B3.2's and B3.1's: in host mode
# none of the five runs anything.
ENV["B62_MODE"] = "host"
ENV["B62_MESH"] = B64_MESH
ENV["B62_CASES"] = B64_CASES
ENV["B62_CONTROL"] = B64_B62
ENV["B62_B61"] = B64_B61
include(joinpath(@__DIR__, "b62_accumulate.jl"))

const B64_FIELD = "true_error"
const B64_NAMES = ["modal", "face_jump", B64_FIELD]
# The control's lines at this many Gauss points a side are the pins: the
# glue's own count (`TRUE_ERROR_POINTS` in error.jl).
const B64_POINTS = "16"
# Declared before the first run: the true error against the control's, as a
# share of the control's largest value; the global true error across a refine,
# relative, which is the 16-point rule's own accuracy on the base mesh;
const B64_BOUND = 1.0e-11
const B64_ROUND = 1.0e-6
const B64_IMAGE = 1.5e-11
const B64_COST = Dict(0 => 1.0e-3, 3 => 2.5e-3)

# --- The control's pins ------------------------------------------------------------------

"The control's folded true error on every element, by (sequence, state, cadence), at B64_POINTS a side."
function b64_read_pins(path)
    pins = Dict{Tuple{String,String,Int},Vector{Float64}}()
    for text in eachline(path)
        fields = String.(split(text, '\t'))
        if fields[1] == "te" && length(fields) > 5 && fields[4] == B64_POINTS
            pins[(fields[2], fields[3], parse(Int, fields[5]))] = parse.(Float64, fields[6:end])
        end
    end
    isempty(pins) && error("The control's lines file holds no te line at $B64_POINTS points a side.")
    return pins
end
const B64_PINS = B64_MODE == "none" ? Dict{Tuple{String,String,Int},Vector{Float64}}() : b64_read_pins(B64_CONTROL)

# --- The reading of the true error, for both hosts -------------------------------------------

"""
    b64_true(label, sequence, state_name, cadence, values, signal="T2")

The reading of an interval's true error, for both hosts. `values` is the
array the verb returned for `true_error`, one value an element. Prints the
`true` line, judges that every element is within B64_BOUND of the control's
value for that state and cadence, as a share of the control's largest, and
returns that distance.
"""
function b64_true(label, sequence, state_name, cadence, values, signal="T2")
    got = collect(Float64, vec(values))
    pin = get(B64_PINS, (String(sequence), String(state_name), Int(cadence)), Float64[])
    b31_line("true", String(label), Int(cadence), length(got), repr(minimum(got)), repr(maximum(got)),
             repr(sqrt(sum(abs2, got))), b61_digest(got))
    off = (!isempty(pin) && length(pin) == length(got)) ? maximum(abs.(got .- pin)) / maximum(pin) : Inf
    b31_check(String(signal), off <= B64_BOUND, String(label), "the_true_error_is_the_control's", repr(off),
              length(got), length(pin))
    return off
end

"The true error of the run's solution now, at the run's time: one value an element, by the glue's own reader."
function b64_now(run)
    readers = B31_G.interval_readers(run, [B64_FIELD])
    return B31_G.interval_sample(run, run.u, run.time, [B64_FIELD], readers, "scalar")[1]
end

"For a host: the result line."
function b64_close()
    b31_line("result", "exact", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

# --- The sequence, in steps mode ---------------------------------------------------------------

"A reset, `rounds` refines of the element at B3.1's fixed point and, with `later`, an interval and one more refine."
function b64_fresh(case, freq, rounds, later)
    run = b62_fresh(case, freq, rounds)
    if later
        B31_G.step_interval(run)
        b61_refine!(run)
    end
    return run
end

"""
One interval in steps mode with both indicators and the true error: B6.1's
reading after, B6.2's `acc` lines, the true error against the control, the
sample count, and T10 at a cadence of n or more. Returns the record.
"""
function b64_interval(label, run, level, sequence, state_name, cadence)
    kept = b61_before(run)
    n = kept.state.amr_freq * 2^level
    before = cadence >= n ? b64_now(run) : nothing
    seconds = @elapsed record = B31_G.step_interval(run, B64_NAMES, "scalar", cadence)
    b31_record("seconds", label, round(seconds; digits=4))
    b61_after(label, run, kept, record.time, record.n_substeps, level, sequence, state_name)
    for (name, matrix) in zip(B62_NAMES, record.acc)
        b62_acc(label, sequence, state_name, cadence, name, matrix, "T5")
    end
    b64_true(label, sequence, state_name, cadence, record.acc[3])
    b31_check("T2", record.n_samples == b62_ruled(record.n_substeps, cadence) && length(record.acc) == 3, label,
              "the_sample_count_follows_the_rule_and_every_name_comes_back", record.n_samples, length(record.acc))
    if before !== nothing
        after = b64_now(run)
        b31_check("T10", b62_same(record.acc[3], max.(before, after)), label,
                  "two_samples_give_the_maximum_of_the_field_at_the_two_ends")
    end
    return record
end

"T3: the Gauss rule, the lift, the points and the norm, on arrays made by hand."
function b64_kernel()
    G = B31_G
    points, weights = G.gauss_rule(16)
    b31_check("T3", length(points) == 16 && issorted(points) && abs(sum(weights) - 2) <= 1.0e-13 &&
              maximum(abs.(points .+ reverse(points))) <= 1.0e-14, "the_gauss_rule_at_16_points",
              repr(sum(weights)))
    moment = sum(weights .* points .^ 30)
    b31_check("T3", abs(moment - 2 / 31) <= 1.0e-13, "the_rule_integrates_x^30", repr(moment))

    nodes = [-1.0, -sqrt(3 / 7), 0.0, sqrt(3 / 7), 1.0]
    lgl = [0.1, 49 / 90, 32 / 45, 49 / 90, 0.1]
    lift = G.lift_matrix(nodes, lgl, points)
    quartic(x) = 3 * x^4 - 2 * x^3 + x - 0.3
    b31_check("T3", size(lift) == (16, 5) && maximum(abs.(lift * quartic.(nodes) .- quartic.(points))) <= 1.0e-13,
              "the_lift_reproduces_a_polynomial_of_degree_4", string(size(lift)))

    two = G.lift_matrix([-1.0, 1.0], [1.0, 1.0], points)
    nothing_there = zeros(1, 16, 16)
    constant = G.true_error_values(fill(2.0, 1, 2, 2), nothing_there, two, weights, [2.0], [2.0])
    b31_check("T3", abs(constant[1] - 4) <= 1.0e-12, "a_constant_2_on_a_2_by_2_element_reads_4", repr(constant[1]))
    ramp = Array{Float64,3}(undef, 1, 2, 2)
    ramp[1, 1, :] .= -1.0
    ramp[1, 2, :] .= 1.0
    xi = G.true_error_values(ramp, nothing_there, two, weights, [4.0], [2.0])
    b31_check("T3", abs(xi[1] - sqrt(8 / 3)) <= 1.0e-12, "the_field_xi_on_a_4_by_2_element_reads_sqrt(8/3)",
              repr(xi[1]))

    shape(x, y) = x^4 * y^3
    held = [shape(nodes[i], nodes[j]) for _ in 1:1, i in 1:5, j in 1:5]
    exact = [shape(points[g], points[h]) for _ in 1:1, g in 1:16, h in 1:16]
    itself = G.true_error_values(held, exact, lift, weights, [4.0], [2.0])
    b31_check("T3", itself[1] <= 1.0e-12, "a_polynomial_against_itself_reads_0", repr(itself[1]))

    px, py = G.element_points([0.0, 10.0], [2.0, 4.0], [0.0, 0.0], [2.0, 2.0], points)
    X, Y = reshape(px, 2, 16, 16), reshape(py, 2, 16, 16)
    placed = all(X[2, g, h] == 10 + (points[g] + 1) / 2 * 4 && Y[1, g, h] == (points[h] + 1) / 2 * 2
                 for g in 1:16, h in 1:16)
    b31_check("T3", placed, "the_points_reshape_to_elements_by_x_by_y", length(px))

    b31_refused("T3", "an_exact_solution_of_another_size_is_refused",
                () -> G.true_error_values(held, zeros(1, 4, 4), lift, weights, [4.0], [2.0]),
                "The exact solution has size")
    b31_refused("T3", "a_gauss_rule_of_no_point_is_refused", () -> G.gauss_rule(0), "A Gauss rule has")
    return nothing
end

"T4 and T9: the case's exact solution at the nodes at time 0, and what the glue lists."
function b64_case(run)
    G = B31_G
    mesh = run.prob.p.mesh
    npoin = Int(mesh.npoin)
    x = Float64[mesh.coords[1, ip] for ip in 1:npoin]
    y = Float64[mesh.coords[2, ip] for ip in 1:npoin]
    state = G.mesh_state(run)
    found = Matrix{Float64}(undef, npoin, 1)
    G.solver_exact_solution!(G.solver_exact_function(), found, x, y, 0.0, state.domain_lo, state.domain_hi,
                             state.periodic)
    above = found[:, 1] .- run.u
    if B64_MESH == "walled"
        b31_check("T4", all(ip -> found[ip, 1] === Float64(run.u[ip]), 1:npoin),
                  "the_exact_solution_at_time_0_has_the_solution's_bits", repr(maximum(abs, above)))
    else
        b31_check("T4", minimum(above) >= 0 && 0 < maximum(above) <= B64_IMAGE,
                  "the_image_sum_is_above_the_solution_at_time_0", repr(minimum(above)), repr(maximum(above)))
    end
    b31_check("T9", G.solver_has_exact() && G.aux_names() == [B64_FIELD], "the_case_offers_true_error",
              string(G.aux_names()))
    b31_check("T9", G.error_names()[1] == ["modal", "face_jump"], "the_indicators_are_as_they_were",
              string(G.error_names()[1]))
    return nothing
end

"T15: seconds a sample of the true error, at the base mesh and at level 3. Take nothing from visit 1."
function b64_cost(case, freq)
    for (rounds, level) in ((0, 0), (3, 3))
        taken = Dict{Tuple{String,Int},Float64}()
        steps = 0
        for visit in 1:3, (what, names) in (("nothing", String[]), (B64_FIELD, [B64_FIELD]))
            run = b62_fresh(case, freq, rounds)
            seconds = @elapsed record = B31_G.step_interval(run, names, "scalar", 1)
            steps = record.n_substeps
            taken[(what, visit)] = seconds
            b31_record("time", what, "level", level, "visit", visit, repr(seconds), "steps", steps)
        end
        each = [(taken[(B64_FIELD, visit)] - taken[("nothing", visit)]) / (steps + 1) for visit in 2:3]
        b31_record("cost", "level", level, "seconds_a_sample", repr(each[1]), repr(each[2]), "bound",
                   B64_COST[level])
        B64_JUDGE_COST && b31_check("T15", maximum(each) <= B64_COST[level], "level", level,
                                    "a_sample_costs_no_more_than_its_bound", repr(maximum(each)))
    end
    return nothing
end

function b64_main()
    G = B31_G
    spec = B31_MESHES[B64_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B64_CASES, B31_CASE)
    case = G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)
    b31_record("has_analytic", case.inputs[:_has_analytic])
    built = G.build_mesh(case)
    G.start_run(built)

    # --- The grid: five states, four cadences each, both indicators and the true error ---
    for (sequence, state_name, level, rounds, later) in B62_STATES, cadence in b62_cadences(freq * 2^level)
        run = b64_fresh(case, freq, rounds, later)
        b64_interval(string(state_name, "_c", cadence), run, level, sequence, state_name, cadence)
    end

    # --- T3: the arithmetic on arrays made by hand ---
    b64_kernel()

    # --- T4 and T9: the case's exact solution at time 0 ---
    run = b62_fresh(case, freq, 0)
    b64_case(run)

    # --- T7: the refusals, on the same run ---
    held, problem = b62_held(run), run.prob
    b31_refused("T7", "compute_error_refuses_true_error",
                () -> G.compute_error(run, [B64_FIELD], "scalar"), "No indicator is registered")
    b31_refused("T7", "a_name_nothing_has_is_refused",
                () -> G.step_interval(run, [B64_FIELD, "zz"], "scalar", 1), "No indicator is registered")
    b31_check("T7", b62_held(run) == held && run.prob === problem, "the_refusals_changed_nothing", b62_held(run))

    # --- T6: per_variable on this case ---
    kept = b61_before(run)
    record = G.step_interval(run, [B64_FIELD], "per_variable", 7)
    b61_after("L0_per_variable", run, kept, record.time, record.n_substeps, 0, "base", "L0")
    b64_true("L0_per_variable", "base", "L0", 7, record.acc[1], "T6")

    # --- T11: a refine leaves the global true error ---
    run = b62_fresh(case, freq, 0)
    coarse = sqrt(sum(abs2, b64_now(run)))
    b61_refine!(run)
    fine = sqrt(sum(abs2, b64_now(run)))
    b31_line("round", "L0_to_L1", repr(coarse), repr(fine))
    b31_check("T11", abs(fine - coarse) / coarse <= B64_ROUND, "a_refine_leaves_the_global_true_error",
              repr(abs(fine - coarse) / coarse))

    # --- T15: the cost of a sample, recorded ---
    b64_cost(case, freq)
    return nothing
end

"T8: a case with no exact solution."
function b64_none()
    G = B31_G
    isdir(B64_CASE_DIR) || error("B64_CASE_DIR names no directory: \"$B64_CASE_DIR\"")
    case = G.load_case(B64_CASE_DIR; equations="AdvDiff")
    b31_record("case", case.name)
    b31_record("has_analytic", case.inputs[:_has_analytic])
    run = G.start_run(G.build_mesh(case))
    b31_check("T8", !G.solver_has_exact() && isempty(G.aux_names()),
              "a_case_with_no_exact_solution_offers_no_auxiliary_field", string(G.aux_names()))
    b31_check("T8", G.error_names()[1] == ["modal", "face_jump"], "the_indicators_are_as_they_were",
              string(G.error_names()[1]))
    held, problem = b62_held(run), run.prob
    b31_refused("T8", "true_error_is_refused_on_it",
                () -> G.step_interval(run, [B64_FIELD], "scalar", 1), "does not offer the auxiliary field")
    b31_check("T8", b62_held(run) == held && run.prob === problem, "the_refusal_changed_nothing", b62_held(run))
    return nothing
end

b31_record("b64_mode", B64_MODE)
b31_record("b64_mesh", B64_MESH)
b31_record("control", B64_CONTROL)
b31_record("b62_control", B64_B62)
b31_record("b61_control", B64_B61)
if B64_MODE == "steps"
    isdir(joinpath(B64_CASES, B31_CASE)) || error("B64_CASES holds no $B31_CASE: \"$B64_CASES\"")
    b64_main()
    b64_close()
    b31_line("sequence_done")
elseif B64_MODE == "none"
    b64_none()
    b64_close()
    b31_line("sequence_done")
end

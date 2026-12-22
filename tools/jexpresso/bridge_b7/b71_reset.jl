# Bridge B7.1: a reset that takes the case's initial-condition parameters.
#
# Plain Julia runs this file as its script (B71_MODE=steps, the default), or a
# Python host includes it for its reporters and makes the calls itself
# (B71_MODE=host; `b71_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B71_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (periodic, walled), B71_CASES is the bank's `cases`
# directory, and B71_CONTROL is the lines file of `b71_controls.py` on the
# same mesh. Everything a reset is judged against is read from that file: the
# nine sets of six numbers, each pulse's digest and mass, the digest of the
# state one interval from it ends on, and its true error at the interval's two
# ends. This file holds no copy of the pulse.
#
# The signals judged here (the B7 explanation file, B7.1, beat 1):
#
#   S1   the glue's table is the case's: six names, their bounds and defaults
#   S3   after a reset with a set the solution has the control's digest
#   S4   an interval from it ends on the control's digest, in 20 steps at time
#        0.5, and the true error at a cadence past the step count is the
#        larger of the control's two readings on every element, to 1e-10 of
#        the largest
#   S5   the mass at time 0 is the control's, by bits
#   S6   the glue refuses a wrong count of values, a value outside its bounds,
#        a value that is not a number, and values that are not a vector of
#        numbers; the refusals move nothing. A table whose bounds do not hold
#        its default, or that names a parameter twice, is refused
#   S7   both ends of every bound are accepted: the sets `low` and `high`
#   S8   a reset with no values after one with values gives the default
#        pulse and leaves no key in the inputs; a reset with the defaults
#        given does the same to the solution
#   S9   after a reset with the `hat` set and one interval, a refine of the
#        element with the largest true error leaves the global true error
#        where it was, to 1e-5 relative: the adapt rebuilds the initial
#        condition from the same six numbers and the transferred solution
#        overwrites it
#   S13  the `negative` set gives the default set's indicators at time 0 and
#        its accumulated indicators and true error over an interval, by bits
#
# Checks: 66 in steps mode. A host's own count is in `b71_adapter.py`.
#
# Lines, tab-separated: `check`, `record`, `reset` (label, set, the solution's
# digest, its mass), `interval` (label, set, the time, the steps, the end's
# digest), `true` (label, set, the global true error, its digest), `sign`
# (set, five digests), then `result reset` and `sequence_done`.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B71_G = JexpressoGlue
const B71_CASE = "advection2d_dg_bridge"
# Git's tree hash of the case directory and git's blob hash of each mesh
# file. Written here and not read from the glue.
const B71_TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
const B71_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
)
# The case's table, as the item's beat 1 states it.
const B71_NAMES = ["xc", "yc", "sx", "sy", "A", "hat"]
const B71_LOW = [-5.0, 0.0, 0.5, 0.5, -2.0, 0.0]
const B71_HIGH = [5.0, 20.0, 2.0, 2.0, 2.0, 1.0]
const B71_DEFAULT = [0.0, 8.0, 1.0, 1.0, 1.0, 0.0]
# Base steps per interval, the deck's own, and a cadence past any interval's
# step count: two samples, the interval's ends.
const B71_FREQ = 20
const B71_ENDS_ONLY = 10^6
const B71_INDICATORS = ["modal", "face_jump"]
# Declared before the first run.
const B71_TRUE_BOUND = 1.0e-10
const B71_REFINE_BOUND = 1.0e-5
const B71_MODE = get(ENV, "B71_MODE", "steps")
const B71_MESH = get(ENV, "B71_MESH", "")
const B71_CASES = get(ENV, "B71_CASES", "")
const B71_CONTROL = get(ENV, "B71_CONTROL", "")
const B71_FAILED = Ref(0)

b71_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b71_record(key, values...) = b71_line("record", key, values...)
b71_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b71_digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]

function b71_check(signal, ok, detail...)
    ok || (B71_FAILED[] += 1)
    b71_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end

"What `f` threw, as one line of text, or the empty string if it returned."
function b71_thrown(f)
    try
        f()
        return ""
    catch err
        return b71_oneline(sprint(showerror, err))
    end
end

"Check that `f` throws a message that holds `fragment`."
function b71_refused(signal, what, f, fragment)
    message = b71_thrown(f)
    return b71_check(signal, occursin(fragment, message), what, message == "" ? "(returned)" : message)
end

"""
What the control printed on this mesh: the sets' names in its order, each
set's six numbers, its pulse's digest, its mass, the digest of the state its
interval ends on, and its true error on every element at the interval's two
ends.
"""
function b71_read_control(path)
    order = String[]
    numbers = Dict{String,Vector{Float64}}()
    pulse = Dict{String,String}()
    mass = Dict{String,Float64}()
    solve = Dict{String,String}()
    errors = Dict{Tuple{String,String},Vector{Float64}}()
    for text in eachline(path)
        fields = split(text, '\t')
        if fields[1] == "pulse" && length(fields) == 12
            name = String(fields[2])
            push!(order, name)
            numbers[name] = [parse(Float64, f) for f in fields[3:8]]
            pulse[name] = String(fields[9])
        elseif fields[1] == "mass" && length(fields) == 3
            mass[String(fields[2])] = parse(Float64, fields[3])
        elseif fields[1] == "solve" && length(fields) == 6
            solve[String(fields[2])] = String(fields[6])
        elseif fields[1] == "te" && length(fields) > 4
            errors[(String(fields[2]), String(fields[3]))] = [parse(Float64, f) for f in fields[5:end]]
        end
    end
    return (order=order, numbers=numbers, pulse=pulse, mass=mass, solve=solve, errors=errors)
end

const B71_PINS = Ref{Any}(nothing)

"The control's lines, read once."
function b71_pins()
    B71_PINS[] === nothing && (B71_PINS[] = b71_read_control(B71_CONTROL))
    return B71_PINS[]
end

"For a host: the sets' names, in the control's order, and one set's six numbers."
b71_sets() = copy(b71_pins().order)
b71_numbers(set) = copy(b71_pins().numbers[String(set)])

"The digest of the solution a run holds."
b71_solution(run) = b71_digest(run.u)

"""
    b71_reading(label, set, run, given)

A run just reset, judged as the pulse of `set` (three checks): its
solution's digest and its mass are the control's, and the inputs hold the
set's six numbers under the glue's key when `given`, or no such key when
not. Returns the solution's digest.
"""
function b71_reading(label, set, run, given)
    label, set = String(label), String(set)
    pins = b71_pins()
    found = b71_solution(run)
    mass = B71_G.solution_masses(run.u, B71_G.solver_mass_matrix(run.prob.p), 1)[1]
    b71_line("reset", label, set, found, repr(mass))
    b71_check("S3", found == pins.pulse[set] && run.time == 0.0, label, set, "the_solution_has_the_control's_digest",
              found, pins.pulse[set])
    b71_check("S5", mass === pins.mass[set], label, set, "the_mass_is_the_control's_by_bits", repr(mass),
              repr(pins.mass[set]))
    inputs = run.built.case.inputs
    if given
        held = haskey(inputs, B71_G.IC_KEY) ? collect(Float64, values(inputs[B71_G.IC_KEY])) : Float64[]
        b71_check("S6", length(held) == 6 && all(held .=== pins.numbers[set]), label, set,
                  "the_inputs_hold_the_set's_six_numbers", repr(held))
    else
        b71_check("S8", !haskey(inputs, B71_G.IC_KEY), label, set, "the_inputs_hold_no_key")
    end
    return found
end

"""
    b71_interval(label, set, run, steps, time, true_error)

A run one interval after a reset with `set`, judged (two checks): it ended on
the control's digest in 20 steps at time 0.5, and `true_error`, one value per
element, accumulated over the interval's two ends, is the larger of the
control's two readings to `B71_TRUE_BOUND` of the largest. Returns the end's
digest.
"""
function b71_interval(label, set, run, steps, time, true_error)
    label, set = String(label), String(set)
    pins = b71_pins()
    found = b71_solution(run)
    got = Float64[Float64(v) for v in true_error]
    b71_line("interval", label, set, repr(Float64(time)), Int(steps), found)
    b71_line("true", label, set, repr(sqrt(sum(abs2, got))), b71_digest(got))
    b71_check("S4", found == pins.solve[set] && Int(steps) == 20 && Float64(time) === 0.5 && run.time === 0.5,
              label, set, "the_interval_ends_on_the_control's_digest", found, pins.solve[set], Int(steps),
              repr(Float64(time)))
    wanted = max.(pins.errors[(set, "t0")], pins.errors[(set, "t1")])
    distance = length(got) == length(wanted) ? maximum(abs.(got .- wanted)) : Inf
    b71_check("S4", distance <= B71_TRUE_BOUND * maximum(wanted), label, set,
              "the_true_error_is_the_larger_of_the_control's_two", repr(distance), repr(maximum(wanted)))
    return found
end

"""
    b71_sign(set, modal, face_jump, acc_modal, acc_face_jump, true_error)

The digests of what an agent is handed for `set`: the two indicators at time
0, then their maxima and the true error over one interval at cadence 1.
Prints them as a `sign` line and returns them as one text.
"""
function b71_sign(set, modal, face_jump, acc_modal, acc_face_jump, true_error)
    digests = join((b71_digest(a) for a in (modal, face_jump, acc_modal, acc_face_jump, true_error)), " ")
    b71_line("sign", String(set), digests)
    return digests
end

"For a host: the result line."
function b71_close()
    b71_line("result", "reset", B71_FAILED[] == 0 ? "OK" : "FAIL", B71_FAILED[])
    return B71_FAILED[]
end

"A reset with a set's six numbers, through the glue."
b71_reset(case, set) = B71_G.reset_run(case; amr_freq=B71_FREQ, ic=b71_numbers(set))

"Each element's true error of the state a run holds, at the run's time, by the glue's reader."
function b71_element_errors(run)
    reader = B71_G.prepare_aux_field("true_error", run)
    nodal = B71_G.solution_values(run.u, run.prob.p.mesh, 1)
    return reader(nodal, [1], run.time)[:, 1]
end

function b71_main()
    spec = B71_MESHES[B71_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B71_CASES, B71_CASE)
    case = B71_G.load_case(directory; equations="AdvDiff", expected_tree=B71_TREE, expected_mesh_blob=spec.blob)
    inputs = case.inputs
    b71_record("mesh_file", case.mesh_file)
    B71_G.start_run(B71_G.build_mesh(case))
    pins = b71_pins()
    b71_record("sets", pins.order...)

    # --- S1: the table ---
    table = B71_G.ic_table()
    b71_check("S1", table.names == B71_NAMES && table.low == B71_LOW && table.high == B71_HIGH &&
              table.default == B71_DEFAULT, "the_table_is_the_case's", repr(table.names))

    # --- The nine sets: a reset, then an interval with its true error ---
    for set in pins.order
        run = b71_reset(case, set)
        b71_reading("set", set, run, true)
        record = B71_G.step_interval(run, ["true_error"], "scalar", B71_ENDS_ONLY)
        b71_interval("set", set, run, record.n_substeps, record.time, record.acc[1][:, 1])
    end

    # --- S13: what the agent is handed does not read the sign ---
    seen = String[]
    for set in ("default", "negative")
        run = b71_reset(case, set)
        errors = B71_G.compute_error(run, B71_INDICATORS, "scalar")
        record = B71_G.step_interval(run, [B71_INDICATORS..., "true_error"], "scalar", 1)
        push!(seen, b71_sign(set, errors[1], errors[2], record.acc[1], record.acc[2], record.acc[3]))
    end
    b71_check("S13", seen[1] == seen[2], "the_negative_set_gives_the_default_set's_digests", seen[1], seen[2])

    # --- S6: refusals, which move nothing ---
    run = b71_reset(case, "center")
    before = b71_reading("refusals", "center", run, true)
    epoch = B71_G.mesh_epoch()
    good = b71_numbers("default")
    change(k, v) = (changed = copy(good); changed[k] = v; changed)
    b71_refused("S6", "two_values_for_six_parameters",
                () -> B71_G.reset_run(case; amr_freq=B71_FREQ, ic=[1.0, 2.0]), "2 initial-condition values")
    b71_refused("S6", "a_center_outside_its_bounds",
                () -> B71_G.reset_run(case; amr_freq=B71_FREQ, ic=change(1, 5.5)), "The parameter \"xc\" is 5.5")
    b71_refused("S6", "an_amplitude_that_is_not_a_number",
                () -> B71_G.reset_run(case; amr_freq=B71_FREQ, ic=change(5, NaN)), "The parameter \"A\" is NaN")
    b71_refused("S6", "values_given_as_one_text",
                () -> B71_G.reset_run(case; amr_freq=B71_FREQ, ic="default"), "takes a vector of numbers")
    b71_refused("S6", "values_given_as_booleans",
                () -> B71_G.reset_run(case; amr_freq=B71_FREQ, ic=fill(true, 6)), "takes a vector of numbers")
    held = collect(Float64, values(inputs[B71_G.IC_KEY]))
    b71_check("S6", B71_G.mesh_epoch() == epoch && b71_solution(run) == before && inputs[:amr_freq] == B71_FREQ &&
              all(held .=== b71_numbers("center")) && b71_thrown(() -> B71_G.mesh_state(run)) == "",
              "the_refusals_moved_nothing", B71_G.mesh_epoch(), epoch)

    # --- S8: no values after values, and the defaults given after values ---
    run = B71_G.reset_run(case; amr_freq=B71_FREQ)
    b71_reading("glue_no_ic", "default", run, false)
    b71_reset(case, "mixed")
    run = b71_reset(case, "default")
    b71_reading("defaults_again", "default", run, true)

    # --- S6: tables and values made by hand ---
    b71_refused("S6", "a_table_whose_bounds_do_not_hold_its_default",
                () -> B71_G.ic_rows_table(((name="a", low=0.0, high=1.0, default=2.0),)), "hold the default")
    b71_refused("S6", "a_table_that_names_a_parameter_twice",
                () -> B71_G.ic_rows_table(((name="a", low=0.0, high=1.0, default=0.5),
                                           (name="a", low=0.0, high=1.0, default=0.5))), "twice")
    one = B71_G.ic_rows_table(((name="a", low=0.0, high=1.0, default=0.5),))
    b71_check("S6", B71_G.ic_values(one, [1]) === (a = 1.0,), "a_value_at_its_bound_becomes_a_named_float",
              repr(B71_G.ic_values(one, [1])))

    # --- S9: a refine after an interval keeps the true error ---
    run = b71_reset(case, "hat")
    B71_G.step_interval(run)
    coarse_errors = b71_element_errors(run)
    worst = argmax(coarse_errors)
    marks = zeros(Int8, length(coarse_errors))
    marks[worst] = 1
    B71_G.apply_marks(run, marks)
    fine_errors = b71_element_errors(run)
    coarse, fine = sqrt(sum(abs2, coarse_errors)), sqrt(sum(abs2, fine_errors))
    b71_record("refine", "time", repr(run.time), "elements", length(fine_errors), "refined", worst, "its_error",
               repr(coarse_errors[worst]), "true_error", repr(coarse), repr(fine))
    b71_check("S9", run.time === 0.5 && length(fine_errors) > length(coarse_errors) &&
              abs(fine - coarse) <= B71_REFINE_BOUND * coarse, "a_refine_keeps_the_hat's_true_error",
              repr(abs(fine - coarse) / coarse))
    return nothing
end

b71_record("julia", VERSION)
b71_record("cwd", pwd())
b71_record("active_project", Base.active_project())
b71_record("mode", B71_MODE)
b71_record("mesh", B71_MESH)
b71_record("cases", B71_CASES)
b71_record("control", B71_CONTROL)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b71_record("env", variable, get(ENV, variable, "(unset)"))
end
B71_MODE in ("steps", "host") || error("B71_MODE must be steps or host; it is \"$B71_MODE\"")
haskey(B71_MESHES, B71_MESH) || error("B71_MESH must be periodic or walled; it is \"$B71_MESH\"")
isfile(B71_CONTROL) || error("B71_CONTROL is not a file: \"$B71_CONTROL\"")
if B71_MODE == "steps"
    isdir(joinpath(B71_CASES, B71_CASE)) || error("B71_CASES holds no $B71_CASE: \"$B71_CASES\"")
    b71_main()
    b71_close()
    b71_line("sequence_done")
end

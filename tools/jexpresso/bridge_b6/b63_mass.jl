# Bridge B6.3: the mass in the glue's `step_interval`, with `solution_masses`
# and `solver_mass_matrix` beneath it.
#
# Plain Julia runs this file as its script (B63_MODE=steps, the default), or a
# Python host includes it for its reporter and makes the calls itself
# (B63_MODE=host; `b63_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B63_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), and B63_CASES is the bank's
# `cases` directory. B63_CONTROL is the lines file of this item's control
# (`b63_controls.py`) on the same mesh, from which the pinned masses are read.
# B63_B62 and B63_B61 are the lines files of B6.2's and B6.1's controls on the
# same mesh, which pin `acc` and each interval's final state.
#
# It includes `b62_accumulate.jl` in that file's host mode, and through it
# B6.1's, B4.1's, B3.2's and B3.1's files, for their helpers. Every check here
# goes through `b31_check`, so one count of failures serves the files. Each
# interval is read by B6.1's reporter, `b61_after` (its A1, A2, A3 and A9: five
# checks on the periodic mesh and four on the walled), by B6.2's `b62_acc` for
# every array of `acc`, and by this file's `b63_mass_report`.
#
# Both hosts walk the same fourteen intervals, with the same labels. `P` is
# the element that holds B3.1's fixed point. Each line is one episode from a
# reset onto the base mesh:
#
#   the grid     at each of five states (L0; refine P, L1; refine P, an
#                interval, refine P, t1_L2; refine P twice, L2; refine P three
#                times, L3): one interval with no name (`_none`), and in an
#                episode of its own one with `modal` and `face_jump`
#                accumulated at cadence 7 (`_c7`)
#   L0_first, L0_again   two intervals with no round between
#   L0_bare      an interval by the glue's one-argument method (the host
#                makes the adapter's call with no name)
#   L0_aux       an interval with both indicators at cadence 7 (the host asks
#                for `modal` in `accumulate` and for both in `aux`)
#
# The signals judged here (the B6 explanation file, B6.3, beat 1, section 7):
#
#   M1   the record's `mass` has one entry, with the bits of `run_summary`'s
#        mass read after the interval, and with the bits the control read at
#        the same state
#   M2   on the periodic mesh the mass moves by at most 1e-12 relative across
#        the interval and since the episode's reset; on the walled mesh both
#        are records
#   M3   `solution_masses` on arrays made by hand with three variables, and
#        the refusals of it and of `solver_mass_matrix` (steps mode only)
#   M5   `acc` has B6.2's control digests (by `b62_acc`), and the solution has
#        B6.1's (B6.1's A2, by `b61_after`)
#   M9   the state after the interval (B6.1's A3, by `b61_after`)
#   M14  the time of a call with both indicators at cadence 1, recorded
#
# After every interval the reporters print B6.1's `interval` line, one `acc`
# line per indicator and one `mass` line, alike in both hosts: the label, the
# number of entries and the first entry.
#
# Checks declared, steps mode: 144 on the periodic mesh and 102 on the walled.
# In host mode this file judges 138 and 96, and the host adds its own.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using JexpressoGlue

const B63_MODE = get(ENV, "B63_MODE", "steps")
const B63_MESH = get(ENV, "B63_MESH", "")
const B63_CASES = get(ENV, "B63_CASES", "")
const B63_CONTROL = get(ENV, "B63_CONTROL", "")
const B63_B62 = get(ENV, "B63_B62", "")
const B63_B61 = get(ENV, "B63_B61", "")
B63_MODE in ("steps", "host") || error("B63_MODE must be steps or host; it is \"$B63_MODE\"")
B63_MESH in ("periodic", "walled") || error("B63_MESH must be periodic or walled; it is \"$B63_MESH\"")
isfile(B63_CONTROL) || error("B63_CONTROL names no file: \"$B63_CONTROL\"")
isfile(B63_B62) || error("B63_B62 names no file: \"$B63_B62\"")
isfile(B63_B61) || error("B63_B61 names no file: \"$B63_B61\"")

# B6.2's file, and through it B6.1's, B4.1's, B3.2's and B3.1's: in host mode
# none of the five runs anything.
ENV["B62_MODE"] = "host"
ENV["B62_MESH"] = B63_MESH
ENV["B62_CASES"] = B63_CASES
ENV["B62_CONTROL"] = B63_B62
ENV["B62_B61"] = B63_B61
include(joinpath(@__DIR__, "b62_accumulate.jl"))

# Declared before the first run: the mass across an interval and since the
# reset on the periodic mesh, relative, and the cadence of the accumulated
# intervals, one of B6.2's.
const B63_BOUND = 1.0e-12
const B63_CADENCE = 7
# For each state an interval starts from, B6.1's name for it, the control's
# reading after that interval: its sequence and its label.
const B63_ENDS = Dict("L0" => ("base", "L0_end"), "t1_L0" => ("base", "L0_again_end"),
                      "L1" => ("level1", "L1_end"), "t1_L2" => ("level1", "t1_L2_end"),
                      "L2" => ("level2", "L2_end"), "L3" => ("level3", "L3_end"))

# --- The control's pins ------------------------------------------------------------------

"The control's own reading of the mass, as it printed it, by (sequence, label)."
function b63_read_pins(path)
    pins = Dict{Tuple{String,String},String}()
    for text in eachline(path)
        fields = String.(split(text, '\t'))
        if fields[1] == "mass" && length(fields) >= 5
            at = findfirst(==("own"), fields)
            at === nothing || (pins[(fields[2], fields[3])] = fields[at + 1])
        end
    end
    for key in values(B63_ENDS)
        haskey(pins, key) || error("The control's lines file holds no mass for $key.")
    end
    return pins
end
const B63_PINS = b63_read_pins(B63_CONTROL)

# --- The reading of the mass, for both hosts -----------------------------------------------

"The mass `run_summary` prints for the run's state now, as text."
b63_summary(run) = String(Dict(B31_G.run_summary(run))["mass"])

"""
    b63_mass_report(label, run, count, value, kept, origin, state_name)

The reading of an interval's mass, for both hosts. `count` and `value` are the
number of entries the verb returned and the first of them, `kept` is
`b61_before`'s reading of the run before the interval, `origin` the mass
`b63_summary` read at the episode's reset, and `state_name` B6.1's name for
the state the interval started from. Prints the `mass` line, judges M1 twice
and, on the periodic mesh, M2 twice, and returns the value as text.
"""
function b63_mass_report(label, run, count, value, kept, origin, state_name)
    label, state_name = String(label), String(state_name)
    count, value = Int(count), Float64(value)
    summary = b63_summary(run)
    b31_line("mass", label, count, repr(value))
    b31_check("M1", count == 1 && summary != "not computed" && parse(Float64, summary) === value, label,
              "the_mass_has_the_bits_of_run_summary's", repr(value), summary)
    pin = get(B63_PINS, get(B63_ENDS, state_name, ("", "")), "no pin")
    b31_check("M1", repr(value) == pin, label, "the_mass_has_the_control's_bits", repr(value), pin)
    start, first_mass = parse(Float64, String(kept.mass)), parse(Float64, String(origin))
    across = abs(value - start) / abs(start)
    since = abs(value - first_mass) / abs(first_mass)
    if B63_MESH == "periodic"
        b31_check("M2", across <= B63_BOUND, label, "mass_across_the_interval", repr(across))
        b31_check("M2", since <= B63_BOUND, label, "mass_since_the_reset", repr(since))
    else
        b31_record("mass_across_the_interval", label, repr(across))
        b31_record("mass_since_the_reset", label, repr(since))
    end
    return repr(value)
end

"For a host: the result line."
function b63_close()
    b31_line("result", "mass", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
    return B31_FAILED[]
end

# --- The sequence, in steps mode ---------------------------------------------------------------

"""
A reset onto the base mesh, the mass read at it, `rounds` refines of the
element at B3.1's fixed point and, with `later`, an interval and one more
refine. Returns the run and the mass at the reset.
"""
function b63_fresh(case, freq, rounds, later)
    run = B31_G.reset_run(case; amr_freq=freq)
    origin = b63_summary(run)
    for _ in 1:rounds
        b61_refine!(run)
    end
    if later
        B31_G.step_interval(run)
        b61_refine!(run)
    end
    return run, origin
end

"""
One interval in steps mode: the reading before, the verb with `names` at
`cadence` (or its one-argument method), B6.1's reading after, B6.2's `acc`
lines and the mass. Returns the record.
"""
function b63_interval(label, run, origin, level, sequence, state_name, names, cadence; one_argument=false)
    kept = b61_before(run)
    seconds = @elapsed record = one_argument ? B31_G.step_interval(run) :
                                               B31_G.step_interval(run, names, "scalar", cadence)
    b31_record("seconds", label, round(seconds; digits=4))
    b61_after(label, run, kept, record.time, record.n_substeps, level, sequence, state_name)
    for (name, matrix) in zip(names, record.acc)
        b62_acc(label, sequence, state_name, cadence, name, matrix, "M5")
    end
    b63_mass_report(label, run, length(record.mass), record.mass[1], kept, origin, state_name)
    return record
end

"M3: the arithmetic on arrays made by hand, the two functions' refusals, and the live matrix."
function b63_kernel(run)
    got = B31_G.solution_masses([1.0, 1.0, 2.0, 0.0, 0.0, 5.0], [1.0, 3.0], 3)
    b31_check("M3", got isa Vector{Float64} && got == [4.0, 2.0, 15.0], "three_variables_on_arrays_made_by_hand",
              string(got))
    b31_refused("M3", "a_vector_of_another_length_is_refused",
                () -> B31_G.solution_masses(ones(5), [1.0, 3.0], 3), "The solution vector has")
    b31_refused("M3", "a_mass_matrix_that_is_a_matrix_is_refused",
                () -> B31_G.solver_mass_matrix((M=zeros(2, 2), mesh=(npoin=2,))), "The mass matrix is a")
    b31_refused("M3", "a_mass_matrix_of_float32_is_refused",
                () -> B31_G.solver_mass_matrix((M=Float32[1, 2], mesh=(npoin=2,))), "The mass matrix is a")
    b31_refused("M3", "a_mass_matrix_of_another_length_is_refused",
                () -> B31_G.solver_mass_matrix((M=[1.0, 2.0, 3.0], mesh=(npoin=2,))), "The mass matrix has")
    params = run.prob.p
    M = B31_G.solver_mass_matrix(params)
    a, b = B31_G.solution_masses(run.u, M, 1), B31_G.solution_masses(run.u, M, 1)
    b31_check("M3", M === params.M && a !== b && a == b,
              "the_live_matrix_is_the_parameters'_and_each_reading_is_a_fresh_vector", length(M))
    return nothing
end

function b63_main()
    spec = B31_MESHES[B63_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B63_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)
    built = B31_G.build_mesh(case)
    B31_G.start_run(built)

    # --- The grid: five states, with no name and with both indicators ---
    for (sequence, state_name, level, rounds, later) in B62_STATES
        run, origin = b63_fresh(case, freq, rounds, later)
        b63_interval(string(state_name, "_none"), run, origin, level, sequence, state_name, String[], 1)
        run, origin = b63_fresh(case, freq, rounds, later)
        b63_interval(string(state_name, "_c", B63_CADENCE), run, origin, level, sequence, state_name, B62_NAMES,
                     B63_CADENCE)
    end

    # --- Two intervals with no round between ---
    run, origin = b63_fresh(case, freq, 0, false)
    b63_interval("L0_first", run, origin, 0, "base", "L0", String[], 1)
    b63_interval("L0_again", run, origin, 0, "base", "t1_L0", String[], 1)

    # --- The one-argument method, and both indicators once more ---
    run, origin = b63_fresh(case, freq, 0, false)
    b63_interval("L0_bare", run, origin, 0, "base", "L0", String[], 1; one_argument=true)
    run, origin = b63_fresh(case, freq, 0, false)
    b63_interval("L0_aux", run, origin, 0, "base", "L0", B62_NAMES, B63_CADENCE)

    # --- M3: the arithmetic and the refusals ---
    b63_kernel(run)

    # --- M14: the time of a call, recorded. Take nothing from visit 1. ---
    run, origin = b63_fresh(case, freq, 0, false)
    for visit in 1:3
        seconds = @elapsed B31_G.step_interval(run, B62_NAMES, "scalar", 1)
        b31_record("time", "both_at_cadence_1", "visit", visit, repr(seconds))
    end
    return nothing
end

b31_record("b63_mode", B63_MODE)
b31_record("b63_mesh", B63_MESH)
b31_record("control", B63_CONTROL)
b31_record("b62_control", B63_B62)
b31_record("b61_control", B63_B61)
if B63_MODE == "steps"
    isdir(joinpath(B63_CASES, B31_CASE)) || error("B63_CASES holds no $B31_CASE: \"$B63_CASES\"")
    b63_main()
    b63_close()
    b31_line("sequence_done")
end

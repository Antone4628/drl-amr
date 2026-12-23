# Bridge B7.2: a reset that starts an episode at a uniform level.
#
# Plain Julia runs this file as its script (B72_MODE=steps, the default), or a
# Python host includes it for its reporters and makes the calls itself
# (B72_MODE=host; `b72_adapter.py`). Jexpresso's project is the active project
# and `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in
# and with OPENBLAS_NUM_THREADS=1.
#
# B72_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (periodic, walled), B72_CASES is the bank's `cases`
# directory, and B72_CONTROL is the lines file of `b72_controls.py` on the
# same mesh. Everything a reset is judged against is read from that file: the
# sets of six numbers, the thirteen walks, and for each walk the digest of the
# field sampled on the refined mesh, the digest of the transferred field, the
# sampled field's mass and global true error, and the digest of the state one
# interval from it ends on. This file holds no copy of the pulse.
#
# The signals judged here (the B7 explanation file, B7.2, beat 1):
#
#   L1   a reset to level L gives 16 * 4^L elements, every one at level L, at
#        time 0, with the stable step halved per level
#   L2   `mesh_epoch` rises by exactly one at the reset, and the run reads L
#        adapts and no segment
#   L3   the solution has the digest of the control's sampled field, which is
#        not the transferred field's
#   L4   a reset at level 0 followed by L rounds of all REFINE gives the
#        control's transferred digest
#   L5   the global true error at time 0, read through the glue with no
#        advance, is the control's sampled value to 1e-8 relative
#   L7   the mass at time 0 is the control's by bits, and one interval ends
#        at time 0.5 in 20 * 2^L steps on the control's digest
#   L8   the glue refuses a level of -1, a level of 4 and a `Bool`, and the
#        refusals move nothing
#   L9   after a reset to level L every element can coarsen, and every
#        element can refine below level 3 and none at it. A round of all
#        COARSEN after a reset to level 1 returns the base mesh
#   L10  a reset at level 0 after resets at a level gives the control's first
#        reset
#   L13  `reset_run` refuses a deck with `:linitial_refine` on
#   L14  the two checks pass and refuse values made by hand, each by its
#        message
#
# Checks: 110 in steps mode. A host's own count is in `b72_adapter.py`.
#
# Lines, tab-separated: `check`, `record`, `level` (label, set, level, the
# element count, the solution's digest, its mass, its global true error),
# `interval` (label, set, level, the time, the steps, the end's digest),
# `transfer` (label, set, level, the element count, the solution's digest),
# `base` (label, the element count, the solution's digest), then
# `result level` and `sequence_done`.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B72_G = JexpressoGlue
const B72_CASE = "advection2d_dg_bridge"
# Git's tree hash of the case directory and git's blob hash of each mesh
# file. Written here and not read from the glue.
const B72_TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
const B72_MESHES = Dict(
    "periodic" => (file="gate2d_4x4_periodic_native.msh", blob="79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled" => (file="gate2d_4x4_walled.msh", blob="0d1ec56bcb456496855d1855a6d19374e0e898af"),
)
# The base mesh's element count, the deck's maximum level, its base step and
# its base steps per interval.
const B72_BASE_N = 16
const B72_MAX_LEVEL = 3
const B72_DT = 0.025
const B72_FREQ = 20
# Declared before the first run.
const B72_TRUE_BOUND = 1.0e-8
const B72_MODE = get(ENV, "B72_MODE", "steps")
const B72_MESH = get(ENV, "B72_MESH", "")
const B72_CASES = get(ENV, "B72_CASES", "")
const B72_CONTROL = get(ENV, "B72_CONTROL", "")
const B72_FAILED = Ref(0)

b72_line(parts...) = (println(join(parts, '\t')); flush(stdout))
b72_record(key, values...) = b72_line("record", key, values...)
b72_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b72_digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]

function b72_check(signal, ok, detail...)
    ok || (B72_FAILED[] += 1)
    b72_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end

"What `f` threw, as one line of text, or the empty string if it returned."
function b72_thrown(f)
    try
        f()
        return ""
    catch err
        return b72_oneline(sprint(showerror, err))
    end
end

"Check that `f` throws a message that holds `fragment`."
function b72_refused(signal, what, f, fragment)
    message = b72_thrown(f)
    return b72_check(signal, occursin(fragment, message), what, message == "" ? "(returned)" : message)
end

"""
What the control printed on this mesh: each set's six numbers, the walks in
its order as (set, level), and for each walk the sampled field's digest, the
transferred field's, the sampled field's mass, the digest of the state its
interval ends on and its global true error. With them, the digest of the
control's first reset, at level 0 with the default set.
"""
function b72_read_control(path)
    numbers = Dict{String,Vector{Float64}}()
    walks = Tuple{String,Int}[]
    sampled = Dict{Tuple{String,Int},String}()
    transferred = Dict{Tuple{String,Int},String}()
    mass = Dict{Tuple{String,Int},Float64}()
    ends = Dict{Tuple{String,Int},String}()
    errors = Dict{Tuple{String,Int},Float64}()
    base = ""
    for text in eachline(path)
        fields = split(text, '\t')
        kind = fields[1]
        if kind == "base" && length(fields) == 9
            numbers[String(fields[2])] = [parse(Float64, f) for f in fields[3:8]]
        elseif kind == "field" && length(fields) == 9
            key = (String(fields[2]), parse(Int, fields[3]))
            push!(walks, key)
            sampled[key] = String(fields[4])
            transferred[key] = String(fields[5])
        elseif kind == "mass" && length(fields) == 4
            mass[(String(fields[2]), parse(Int, fields[3]))] = parse(Float64, fields[4])
        elseif kind == "solve" && length(fields) == 7
            ends[(String(fields[2]), parse(Int, fields[3]))] = String(fields[7])
        elseif kind == "te" && length(fields) == 5
            errors[(String(fields[2]), parse(Int, fields[3]))] = parse(Float64, fields[4])
        elseif kind == "record" && length(fields) >= 3 && fields[2] == "first_digest"
            base = String(fields[3])
        end
    end
    return (numbers=numbers, walks=walks, sampled=sampled, transferred=transferred, mass=mass, ends=ends,
            errors=errors, base=base)
end

const B72_PINS = Ref{Any}(nothing)

"The control's lines, read once."
function b72_pins()
    B72_PINS[] === nothing && (B72_PINS[] = b72_read_control(B72_CONTROL))
    return B72_PINS[]
end

"For a host: the walks in the control's order, each as a set's name, a tab and a level."
b72_walks() = [string(set, '\t', level) for (set, level) in b72_pins().walks]
"For a host: one set's six numbers."
b72_numbers(set) = copy(b72_pins().numbers[String(set)])

"The digest of the solution a run holds."
b72_solution(run) = b72_digest(run.u)

"The global true error of the state a run holds, at the run's time, by the glue's reader, with no advance."
function b72_true_error(run)
    reader = B72_G.prepare_aux_field("true_error", run)
    nodal = B72_G.solution_values(run.u, run.prob.p.mesh, 1)
    return sqrt(sum(abs2, reader(nodal, [1], run.time)[:, 1]))
end

"""
    b72_reading(label, set, level, run, epoch_before)

A run just reset to `level` with `set`, judged (six checks): the mesh, the
counters, the solution's digest, its mass, its global true error and the two
masks. `epoch_before` is `mesh_epoch` before the reset. Returns the
solution's digest.
"""
function b72_reading(label, set, level, run, epoch_before)
    label, set, level = String(label), String(set), Int(level)
    pins = b72_pins()
    key = (set, level)
    state = B72_G.mesh_state(run)
    found = b72_solution(run)
    mass = B72_G.solution_masses(run.u, B72_G.solver_mass_matrix(run.prob.p), 1)[1]
    global_error = b72_true_error(run)
    b72_line("level", label, set, level, state.n_active, found, repr(mass), repr(global_error))
    b72_check("L1", state.n_active == B72_BASE_N * 4^level && all(==(level), state.level) && state.time == 0.0 &&
              isapprox(state.dt_stable, B72_DT / 2^level; rtol=1.0e-6), label, set, level,
              "a_uniform_mesh_at_the_level", state.n_active, repr(state.dt_stable))
    b72_check("L2", B72_G.mesh_epoch() == Int(epoch_before) + 1 && state.mesh_epoch == B72_G.mesh_epoch() &&
              run.adapts == level && run.segments == 0, label, set, level, "one_epoch_and_as_many_adapts_as_levels",
              B72_G.mesh_epoch(), run.adapts, run.segments)
    b72_check("L3", found == pins.sampled[key] && found != pins.transferred[key], label, set, level,
              "the_solution_is_the_control's_sampled_field", found, pins.sampled[key])
    b72_check("L7", mass === pins.mass[key], label, set, level, "the_mass_is_the_control's_by_bits", repr(mass),
              repr(pins.mass[key]))
    b72_check("L5", abs(global_error - pins.errors[key]) <= B72_TRUE_BOUND * pins.errors[key], label, set, level,
              "the_true_error_is_the_control's_sampled_value", repr(global_error), repr(pins.errors[key]))
    refinable = level < B72_MAX_LEVEL ? all(state.can_refine) : !any(state.can_refine)
    b72_check("L9", all(state.can_coarsen) && refinable, label, set, level,
              "every_element_can_coarsen_and_the_refine_mask_follows_the_level")
    return found
end

"""
    b72_interval(label, set, level, run, steps, time)

A run one interval after a reset to `level` with `set`, judged (one check):
it ended on the control's digest in 20 * 2^level steps at time 0.5. Returns
the end's digest.
"""
function b72_interval(label, set, level, run, steps, time)
    label, set, level = String(label), String(set), Int(level)
    wanted = b72_pins().ends[(set, level)]
    found = b72_solution(run)
    b72_line("interval", label, set, level, repr(Float64(time)), Int(steps), found)
    b72_check("L7", found == wanted && Int(steps) == B72_FREQ * 2^level && Float64(time) === 0.5 &&
              run.time === 0.5, label, set, level, "the_interval_ends_on_the_control's_digest", found, wanted,
              Int(steps), repr(Float64(time)))
    return found
end

"""
    b72_transferred(label, set, level, run)

A run reset at level 0 with `set` and then refined `level` times by rounds
of all REFINE, judged (one check): its solution has the control's
transferred digest, which is not the sampled field's. Returns the digest.
"""
function b72_transferred(label, set, level, run)
    label, set, level = String(label), String(set), Int(level)
    pins = b72_pins()
    key = (set, level)
    count_now = B72_G.mesh_state(run).n_active
    found = b72_solution(run)
    b72_line("transfer", label, set, level, count_now, found)
    b72_check("L4", found == pins.transferred[key] && found != pins.sampled[key] &&
              count_now == B72_BASE_N * 4^level && run.adapts == level, label, set, level,
              "rounds_from_level_0_keep_the_transferred_field", found, pins.transferred[key])
    return found
end

"""
    b72_base(label, run)

A run just reset at level 0 with the default set, judged (one check): the
base mesh, no adapt, and the control's first reset by digest. Returns the
digest.
"""
function b72_base(label, run)
    state = B72_G.mesh_state(run)
    found = b72_solution(run)
    b72_line("base", String(label), state.n_active, found)
    b72_check("L10", found == b72_pins().base && state.n_active == B72_BASE_N && all(==(0), state.level) &&
              run.adapts == 0, String(label), "a_reset_at_level_0_is_the_control's_first_reset", found,
              b72_pins().base)
    return found
end

"For a host: the result line."
function b72_close()
    b72_line("result", "level", B72_FAILED[] == 0 ? "OK" : "FAIL", B72_FAILED[])
    return B72_FAILED[]
end

"A reset with a set's six numbers at a level, through the glue."
b72_reset(case, set, level) =
    B72_G.reset_run(case; amr_freq=B72_FREQ, ic=b72_numbers(set), initial_level=level)

function b72_main()
    spec = B72_MESHES[B72_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B72_CASES, B72_CASE)
    case = B72_G.load_case(directory; equations="AdvDiff", expected_tree=B72_TREE, expected_mesh_blob=spec.blob)
    inputs = case.inputs
    b72_record("mesh_file", case.mesh_file)
    B72_G.start_run(B72_G.build_mesh(case))
    pins = b72_pins()
    b72_record("walks", length(pins.walks))

    # --- L14: the two checks, on values made by hand ---
    b72_check("L14", B72_G.check_initial_level(0, 3) === 0 && B72_G.check_initial_level(3, 3) === 3 &&
              B72_G.check_initial_level(Int8(2), 3) === 2, "both_ends_and_a_small_integer_pass")
    for (what, value) in (("a_level_below_0", -1), ("a_level_above_the_maximum", 4), ("a_boolean", true),
                          ("a_float", 1.5))
        b72_refused("L14", what, () -> B72_G.check_initial_level(value, 3), "The initial level is")
    end
    b72_check("L14", b72_thrown(() -> B72_G.check_uniform_level(fill(1, 64), 1, 16)) == "",
              "a_uniform_vector_passes")
    b72_refused("L14", "an_element_off_the_level", () -> B72_G.check_uniform_level([1, 1, 0, 1], 1, 1),
                "are not at level 1")
    b72_refused("L14", "a_count_that_is_not_the_base's_refined", () -> B72_G.check_uniform_level(fill(1, 60), 1, 16),
                "refined uniformly give 64")

    # --- The thirteen walks: a reset at a level, then an interval ---
    for (set, level) in pins.walks
        epoch = B72_G.mesh_epoch()
        run = b72_reset(case, set, level)
        b72_reading("walk", set, level, run, epoch)
        record = B72_G.step_interval(run)
        b72_interval("walk", set, level, run, record.n_substeps, record.time)
    end

    # --- L10 and L4: level 0 again, then rounds of all REFINE ---
    run = b72_reset(case, "default", 0)
    b72_base("after_the_walks", run)
    for level in 1:B72_MAX_LEVEL
        B72_G.apply_marks(run, ones(Int8, B72_G.mesh_state(run).n_active))
        b72_transferred("rounds", "default", level, run)
    end

    # --- L8 and L13: refusals, which move nothing ---
    run = b72_reset(case, "default", 1)
    before, epoch = b72_solution(run), B72_G.mesh_epoch()
    for (what, value) in (("a_level_below_0", -1), ("a_level_above_the_maximum", 4), ("a_boolean", true))
        b72_refused("L8", what, () -> b72_reset(case, "default", value), "The initial level is")
    end
    inputs[:linitial_refine] = true
    b72_refused("L13", "a_deck_with_linitial_refine_on", () -> b72_reset(case, "default", 1),
                "The deck sets :linitial_refine")
    inputs[:linitial_refine] = false
    held = collect(Float64, values(inputs[B72_G.IC_KEY]))
    b72_check("L8", B72_G.mesh_epoch() == epoch && b72_solution(run) == before && inputs[:amr_freq] == B72_FREQ &&
              all(held .=== b72_numbers("default")) && b72_thrown(() -> B72_G.mesh_state(run)) == "",
              "the_refusals_moved_nothing", B72_G.mesh_epoch(), epoch)

    # --- L9: a round of all COARSEN returns the base mesh ---
    fine = B72_G.mesh_state(run)
    B72_G.apply_marks(run, fill(Int8(-1), fine.n_active))
    coarse = B72_G.mesh_state(run)
    report = B72_G.adapt_report(fine, coarse)
    b72_check("L9", coarse.n_active == B72_BASE_N && all(==(0), coarse.level) && all(==(-1), report.realized) &&
              all(==(2), report.new_kind), "a_round_of_all_coarsen_returns_the_base_mesh", coarse.n_active)

    # --- L10: level 0 after a level ---
    run = b72_reset(case, "default", 0)
    b72_base("after_a_level", run)
    return nothing
end

b72_record("julia", VERSION)
b72_record("cwd", pwd())
b72_record("active_project", Base.active_project())
b72_record("mode", B72_MODE)
b72_record("mesh", B72_MESH)
b72_record("cases", B72_CASES)
b72_record("control", B72_CONTROL)
for variable in ("BRIDGE_MESH", "OPENBLAS_NUM_THREADS", "JEXPRESSO_GLUE_UNVERIFIED")
    b72_record("env", variable, get(ENV, variable, "(unset)"))
end
B72_MODE in ("steps", "host") || error("B72_MODE must be steps or host; it is \"$B72_MODE\"")
haskey(B72_MESHES, B72_MESH) || error("B72_MESH must be periodic or walled; it is \"$B72_MESH\"")
isfile(B72_CONTROL) || error("B72_CONTROL is not a file: \"$B72_CONTROL\"")
if B72_MODE == "steps"
    isdir(joinpath(B72_CASES, B72_CASE)) || error("B72_CASES holds no $B72_CASE: \"$B72_CASES\"")
    b72_main()
    b72_close()
    b72_line("sequence_done")
end

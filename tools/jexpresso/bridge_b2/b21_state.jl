# Bridge B2.1: the sequence both hosts run against the glue's `mesh_state`.
#
# Plain Julia runs this file as its script; `b21_state.py` includes it into
# Main through juliacall. Jexpresso's project is the active project and
# `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in,
# with OPENBLAS_NUM_THREADS=1 and, for the declared signals, INSOLVE_TEND=2.0.
#
# It loads the case in B21_CASE_DIR, builds its mesh, starts a run and takes
# it to the deck's end time. The state is read at the start, after every
# adapt and after the last segment, and each reading is judged against the
# signals of beat 1 that live on the Julia side (T1, L1, Q1, B1, P1, G1, F1,
# N1), one `check` line each. R1 and the synthetic half of P1 are judged once,
# on corners and edges made here. H1 is judged at the end. Each reading is
# also printed as `state` lines, which are compared between the two hosts
# outside the process (A1).
#
# B21_MODE says who composes the run:
#   steps   this file: the load, the build, the start and every call
#   host    nobody here: the file defines its reporters and judges the pure
#           checks, and the host (`b21_state.py`) makes every call itself and
#           hands each state to a reporter
#
# With INSOLVE_TEND other than 2.0 the signals that depend on the run's length
# are printed as `undeclared` lines and not judged.
#
# The reporters read the solver's mesh directly where a signal needs a second
# route to a number: this is a probe. Nothing here writes `Jexpresso.rank`,
# `isdefined(Jexpresso, :rank)` or `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue

const B21_G = JexpressoGlue
const B21_TREE = "4d878ee8d4880433418f6ca7766aec9f7b77d04a"
const B21_BLOB = "79072abf9e7a58d37833bc038737ba9ddb9bf53e"
const B21_MODE = get(ENV, "B21_MODE", "")
const B21_DIR = get(ENV, "B21_CASE_DIR", "")
const B21_DECLARED = get(ENV, "INSOLVE_TEND", "") == "2.0"
const B21_FAILED = Ref(0)
# B1.3's final hashes for a run to t = 2 (recipes section 8.23).
const B21_FINAL = ("3b93e6c3bccd7b14", "2c46e6ddcf21bc6a", "648b02f6f694041f")
# The step at level 1, widened: Float64(0.0125f0).
const B21_STEP = 0.012500000186264515
const B21_LAST_DT = Ref(NaN)
const B21_KEPT = Ref{Any}(nothing)

b21_line(parts...) = (println(join(parts, '\t')); flush(stdout))
function b21_check(signal, ok::Bool, detail...)
    ok || (B21_FAILED[] += 1)
    b21_line("check", signal, ok ? "OK" : "FAIL", detail...)
    return ok
end
"A check that is judged only on the declared run length."
b21_judge(signal, ok::Bool, detail...) =
    B21_DECLARED ? b21_check(signal, ok, detail...) : (b21_line("undeclared", signal, ok, detail...); ok)
b21_record(key, values...) = b21_line("record", key, values...)
b21_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")
b21_hex(x) = string(hash(x); base=16)

"What `f` threw, as text, or the empty string if it returned."
function b21_thrown(f)
    try
        f()
        return ""
    catch err
        return sprint(showerror, err)
    end
end

"The element counts a reading must show on the declared run: all, level 0, level 1."
b21_counts(label) = label == "start" ? (22, 14, 8) : (28, 12, 16)

"The time a reading must show on the declared run."
b21_time(label) = label == "start" ? 0.0 : label == "end" ? 2.0 : 0.5 * parse(Int, split(label)[2])

# R1 and the synthetic half of P1: pure, on corners and edges made here.
function b21_pure()
    extent = (1.0, 1.0)
    square_x = [0.0 1.0 0.0 1.0]
    square_y = [0.0 0.0 1.0 1.0]
    text = b21_thrown(() -> B21_G.check_rectangles(square_x, square_y, extent))
    b21_check("R1", isempty(text), "a_unit_square_passes", b21_oneline(text))
    for (name, xs, ys) in (
            ("sheared", [0.0 1.0 0.1 1.1], square_y),
            ("swapped_lattice", [0.0 0.0 1.0 1.0], [0.0 1.0 0.0 1.0]),
            ("mirrored_lattice", [1.0 0.0 1.0 0.0], square_y))
        text = b21_thrown(() -> B21_G.check_rectangles(xs, ys, extent))
        b21_check("R1", occursin("Element 1 is not an axis-aligned rectangle", text), string(name, "_throws"))
        b21_record("R1_message", name, b21_oneline(text))
    end
    text = b21_thrown(() -> B21_G.check_rectangles(zeros(2, 3), zeros(2, 3), extent))
    b21_check("R1", occursin("(nelem, 4)", text), "three_columns_throw")

    # A domain 2 wide and 4 tall, edges of three nodes.
    lo = [0.0, 0.0]
    hi = [2.0, 4.0]
    xmin = ([0.0 0.0 0.0], [0.0 1.0 2.0])
    xmax = ([2.0 2.0 2.0], [2.0 3.0 4.0])
    ymax = ([0.0 1.0 2.0], [4.0 4.0 4.0])
    walls(edges...) = B21_G.walled_axes(fill("wall", length(edges)),
        vcat((e[1] for e in edges)...), vcat((e[2] for e in edges)...), lo, hi)
    got = B21_G.walled_axes(String[], zeros(0, 3), zeros(0, 3), lo, hi)
    b21_check("P1", got isa Vector{Bool} && got == [false, false], "no_edge_gives_no_wall", got)
    b21_check("P1", walls(xmin) == [true, false], "an_x_min_edge_walls_x", walls(xmin))
    b21_check("P1", walls(xmax) == [true, false], "an_x_max_edge_walls_x", walls(xmax))
    b21_check("P1", walls(ymax) == [false, true], "a_y_max_edge_walls_y", walls(ymax))
    b21_check("P1", walls(xmin, ymax) == [true, true], "both_wall_both", walls(xmin, ymax))
    text = b21_thrown(() -> B21_G.walled_axes(["periodicx"], xmin[1], xmin[2], lo, hi))
    b21_check("P1", occursin("periodicx", text), "a_periodic_tag_throws_naming_it")
    b21_record("P1_message", "periodic_tag", b21_oneline(text))
    text = b21_thrown(() -> B21_G.walled_axes(["wall"], [1.0 1.0 1.0], [0.0 1.0 2.0], lo, hi))
    b21_check("P1", occursin("not a side of the domain's rectangle", text), "an_edge_off_the_rim_throws")
    b21_record("P1_message", "off_the_rim", b21_oneline(text))
    return nothing
end

# --- The reporters: used by this file and by the Python host ---------------------

"One reading of the state, judged and printed. `state` is what `mesh_state(run)` just returned."
function b21_report_state(label, run, state)
    label = string(label)
    mesh = B21_G.run_mesh(run)
    n = Int(mesh.nelem)

    # T1: types and shapes.
    ok = state isa B21_G.MeshState &&
        state.level isa Vector{Int32} && size(state.level) == (n,) &&
        state.centroid isa Matrix{Float64} && size(state.centroid) == (n, 2) &&
        state.h isa Matrix{Float64} && size(state.h) == (n, 2) &&
        state.attributes isa Matrix{Float64} && size(state.attributes) == (n, 0) &&
        state.domain_lo isa Vector{Float64} && length(state.domain_lo) == 2 &&
        state.domain_hi isa Vector{Float64} && length(state.domain_hi) == 2 &&
        state.periodic isa Vector{Bool} && length(state.periodic) == 2
    b21_check("T1", ok, label, "types_and_shapes")

    # L1: the levels.
    b21_check("L1", state.level == mesh.ad_lvl, label, "level_equals_ad_lvl")
    counts = (n, count(==(0), state.level), count(==(1), state.level))
    b21_judge("L1", counts == b21_counts(label), label, "nelem_level0_level1", join(counts, ","))

    # Q1: the geometry against all the nodes of each element, read from x and y.
    extent = state.domain_hi .- state.domain_lo
    worst = 0.0
    for e in 1:n
        ips = vec(mesh.connijk[e, :, :, 1])
        xlo, xhi = extrema(mesh.x[ips])
        ylo, yhi = extrema(mesh.y[ips])
        worst = max(worst,
            abs(state.h[e, 1] - (xhi - xlo)) / extent[1], abs(state.h[e, 2] - (yhi - ylo)) / extent[2],
            abs(state.centroid[e, 1] - (xlo + xhi) / 2) / extent[1],
            abs(state.centroid[e, 2] - (ylo + yhi) / 2) / extent[2])
    end
    b21_check("Q1", worst <= 1.0e-12, label, "worst_against_all_nodes_over_extent", worst)
    hx = (repr(minimum(view(state.h, :, 1))), repr(maximum(view(state.h, :, 1))))
    b21_judge("Q1", hx == ("1.2499999999981224", "2.5000000000091904"), label, "hx_extrema", hx...)
    b21_record("hy_extrema", label, repr(minimum(view(state.h, :, 2))), repr(maximum(view(state.h, :, 2))))

    # B1 and P1: the domain and the axes.
    b21_check("B1", state.domain_lo == [-5.0, 0.0] && state.domain_hi == [5.0, 20.0], label,
              "domain", repr(state.domain_lo), repr(state.domain_hi))
    b21_check("P1", state.periodic == [true, true], label, "periodic", state.periodic)

    # G1: the globals.
    b21_check("G1", (state.n_active, state.ndim, state.nvar, state.max_level) == (n, 2, 1, 1), label,
              "n_active_ndim_nvar_max_level", state.n_active, state.ndim, state.nvar, state.max_level)
    b21_check("G1", (state.interval_T, state.dt_base, state.amr_freq) == (0.5, 0.025, 20), label,
              "interval_T_dt_base_amr_freq", state.interval_T, state.dt_base, state.amr_freq)
    b21_check("G1", state.time == run.time, label, "time_is_the_run's", state.time)
    b21_judge("G1", state.time == b21_time(label), label, "time", state.time)
    b21_judge("G1", state.dt_stable == B21_STEP, label, "dt_stable", repr(state.dt_stable))
    B21_LAST_DT[] = state.dt_stable

    # N1 and F1: a second call changes nothing and returns new arrays.
    before = B21_G.run_summary(run)
    began = time()
    second = B21_G.mesh_state(run)
    seconds = time() - began
    b21_check("N1", B21_G.run_summary(run) == before, label, "run_summary_unchanged_by_a_call")
    b21_record("mesh_state_s", label, seconds)
    names = (:level, :centroid, :h, :attributes, :domain_lo, :domain_hi, :periodic)
    b21_check("F1", all(getfield(second, f) == getfield(state, f) for f in names), label, "two_calls_equal")
    b21_check("F1", all(getfield(second, f) !== getfield(state, f) for f in names), label, "two_calls_distinct_arrays")
    if label == "start"
        B21_KEPT[] = (state, copy(state.level), copy(state.centroid), copy(state.h))
    elseif label == "end" && B21_KEPT[] !== nothing
        kept, level, centroid, h = B21_KEPT[]
        b21_check("F1", kept.level == level && kept.centroid == centroid && kept.h == h, label,
                  "the_start's_state_is_unchanged")
        b21_judge("F1", length(kept.level) == 22 && kept.n_active == 22, label,
                  "the_start's_state_still_holds", length(kept.level))
    end

    # A1: the reading, as lines both hosts print alike.
    for f in (:n_active, :ndim, :nvar, :max_level, :amr_freq)
        b21_line("state", label, f, getfield(state, f))
    end
    for f in (:time, :interval_T, :dt_base, :dt_stable, :domain_lo, :domain_hi, :periodic)
        b21_line("state", label, f, repr(getfield(state, f)))
    end
    for f in (:level, :centroid, :h)
        b21_line("state", label, string("hash of ", f), b21_hex(getfield(state, f)))
    end
    b21_line("state", label, "size of attributes", join(size(state.attributes), "x"))
    return nothing
end

"After a segment: the step the solve was handed is the `dt_stable` last read."
function b21_report_segment(run)
    k = run.segments
    b21_check("G1", Float64(run.steps[k]) == B21_LAST_DT[], "segment $k", "dt_stable_was_the_step_handed", repr(Float64(run.steps[k])))
    return nothing
end

"After the last reading: the run's counts and its final hashes."
function b21_close(run)
    b21_judge("H1", run.segments == 4 && run.adapts == 3, "segments_and_adapts", run.segments, run.adapts)
    final = Dict(B21_G.run_summary(run))
    got = (final["hash of solution"], final["hash of coords"], final["hash of ad_lvl"])
    b21_judge("H1", got == B21_FINAL, "final_hashes", got...)
    b21_line("result", "state", B21_FAILED[] == 0 ? "OK" : "FAIL", B21_FAILED[])
    b21_line("sequence_done")
    return nothing
end

# --- The composition, for mode `steps` --------------------------------------------

function b21_run_all()
    case = B21_G.load_case(B21_DIR; equations="AdvDiff", expected_tree=B21_TREE, expected_mesh_blob=B21_BLOB)
    built = B21_G.build_mesh(case)
    run = B21_G.start_run(built)
    b21_report_state("start", run, B21_G.mesh_state(run))
    while true
        B21_G.advance!(run)
        b21_report_segment(run)
        B21_G.finished(run) && break
        B21_G.adapt!(run, B21_G.case_flags(run))
        b21_report_state("adapt $(run.adapts)", run, B21_G.mesh_state(run))
    end
    b21_report_state("end", run, B21_G.mesh_state(run))
    b21_close(run)
    return run
end

b21_record("julia", VERSION)
b21_record("cwd", pwd())
b21_record("active_project", Base.active_project())
b21_record("mode", B21_MODE)
b21_record("case_dir", B21_DIR)
b21_record("INSOLVE_TEND", get(ENV, "INSOLVE_TEND", "(unset)"))
b21_record("declared_run_length", B21_DECLARED)
b21_record("openblas_env", get(ENV, "OPENBLAS_NUM_THREADS", "unset"))
b21_record("glue_dir", pkgdir(JexpressoGlue))
B21_MODE in ("steps", "host") || error("B21_MODE must be steps or host; it is \"$B21_MODE\"")
isdir(B21_DIR) || error("B21_CASE_DIR is not a directory: \"$B21_DIR\"")

b21_pure()
B21_MODE == "steps" && b21_run_all()
B21_MODE == "host" && b21_record("host", "the reporters are defined; the host makes the calls")

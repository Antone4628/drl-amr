# Speed rung for SWE_Hierarchy_1 and its DG sibling (lane L1, rung 2).
#
# Usage (from any directory; the script changes to the Jexpresso clone):
#   julia --project=<Jexpresso> swe_h1_speed.jl <mode> <case> <scale> <outdir>
#   mode "oracle": the oracle's own checks. <case> and <outdir> are unused.
#   mode "exact":  the exact linear field, with sqrt(g h0) multiplied by
#                  <scale>, at the case's nodes at t = 45, 46, ..., 90 s,
#                  through both probes.
#   mode "run":    the case integrated to its :tend, both probes on sol(t) at
#                  the same times. <scale> is unused.
#   case: a directory under problems/ShallowWater/ of the Jexpresso clone,
#         which supplies its own :gmsh_filename.
#   outdir: the run's :output_dir (nothing is written with :outformat "none").
#
# The case set-up mirrors swe_h1_driver.jl, which mirrors the steps of
# test/test_swe_hierarchy1_wave_speed.jl (mk/playground c8f9112de).
# Every result line starts with "P12_".

using Jexpresso, MPI, PartitionedArrays, SciMLBase

const MODE    = ARGS[1]
const CASE    = ARGS[2]
const SCALE   = parse(Float64, ARGS[3])
const OUTDIR  = ARGS[4]
const ROOT    = "/Users/antonechacartegui/projects/drl-amr-agent/Jexpresso"
const CASEDIR = joinpath(ROOT, "problems", "ShallowWater", CASE)

include(joinpath(@__DIR__, "wave_speed_analysis.jl"))
include(joinpath(@__DIR__, "swe_h1_exact.jl"))
include(joinpath(@__DIR__, "swe_h1_line_probe.jl"))
using .SWE_H1WaveSpeedAnalysis: cross_section_peak, fit_wave_speed
using .SWE_H1Exact: eta, crest
using .SWE_H1LineProbe: prepare_line, line_probe

# The test's constants (his test, lines 27-32).
const H0           = 1000.0
const C0           = sqrt(9.81 * H0)
const SAMPLE_TIMES = collect(45.0:1.0:90.0)
const SECTION_Y    = 20000.0
const XWIN         = (0.0, 20000.0)
# The exact linear crest speed, as the starting handoff and the ladder give it.
const EXACT_CREST_SPEED = 102.3696

p12(name, vals...) = println("P12_", name, " ", join(string.(vals), " "))

function run_oracle()
    σ = SWE_H1Exact.SIGMA
    A = SWE_H1Exact.AMP
    d0 = 0.0
    for r in 0.0:250.0:20000.0
        d0 = max(d0, abs(eta(r, 0.0) - A * exp(-r^2 / (2σ^2))))
    end
    p12("ORACLE_T0_MAXDIFF", d0)
    for s in (1.0, 1.1)
        xs = Float64[]
        for t in SAMPLE_TIMES
            c = crest(t; scale = s)
            x = SWE_H1Exact.XC - c.r
            push!(xs, x)
            p12("ORACLE_CREST", "scale=", s, "t=", t, "r=", c.r, "x=", x,
                "height=", c.height, "curv=", c.curv)
        end
        f = fit_wave_speed(SAMPLE_TIMES, xs)
        p12("ORACLE_FIT", "scale=", s, "speed=", f.speed, "slope=", f.slope,
            "r2=", f.r_squared, "x45=", xs[1], "x90=", xs[end])
    end
end

if MODE == "oracle"
    t_or = @elapsed run_oracle()
    p12("ORACLE_SECONDS", t_or)
    println("P12_END speed oracle")
    exit(0)
end

@eval Jexpresso begin
    ENERGY_EQUATION_THETA = Ref(false)
    parsed_equations = "ShallowWater"
    parsed_equations_case_name = $CASE
    user_input_file = $(joinpath(CASEDIR, "user_inputs.jl"))
end

for file in ("user_inputs.jl", "user_flux.jl", "user_source.jl", "user_bc.jl",
             "user_primitives.jl", "initialize.jl")
    Base.include(Jexpresso, joinpath(CASEDIR, file))
end

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const MYRANK = MPI.Comm_rank(COMM)
MPI.Comm_size(COMM) == 1 || error("swe_h1_speed: single process only")

# Every node of the elements whose y-range holds the line and whose x-range
# meets the window: the nodes either probe can read.
function band_nodes(mesh; tol = 1e-6)
    ngl = mesh.ngl
    nodes = Int[]
    for e in 1:mesh.nelem
        ips = [mesh.connijk[e, i, j] for i in 1:ngl, j in 1:ngl]
        ymin, ymax = extrema(mesh.coords[2, ip] for ip in ips)
        xmin, xmax = extrema(mesh.coords[1, ip] for ip in ips)
        (ymin - tol <= SECTION_Y <= ymax + tol) || continue
        (xmin <= XWIN[2] + tol && xmax >= XWIN[1] - tol) || continue
        append!(nodes, vec(ips))
    end
    return unique!(nodes)
end

# h0 at every node, h0 + eta at the band nodes.
function exact_h(mesh, nodes, t, scale)
    h = fill(H0, mesh.npoin)
    cache = Dict{Tuple{Float64,Float64},Float64}()
    for ip in nodes
        x = mesh.coords[1, ip]; y = mesh.coords[2, ip]
        h[ip] = get!(cache, (x, y)) do
            H0 + eta(hypot(x - SWE_H1Exact.XC, y - SWE_H1Exact.YC), t; scale = scale)
        end
    end
    return h
end

function analyse(states, params, line)
    hx = Float64[]; ax = Float64[]; bx = Float64[]
    for (k, t) in enumerate(SAMPLE_TIMES)
        st = states[k]
        pk = cross_section_peak(st, params, COMM; section_y = SECTION_Y,
                                x_min = XWIN[1], x_max = XWIN[2], h_reference = H0)
        lp = line_probe(st, line; h_reference = H0)
        push!(hx, pk.x); push!(ax, lp.above.x); push!(bx, lp.below.x)
        p12("SAMPLE", "t=", t, "his_x=", pk.x, "his_height=", pk.height,
            "line_x=", lp.above.x, "line_height=", lp.above.height,
            "below_x=", lp.below.x, "below_height=", lp.below.height,
            "trace_diff=", lp.trace_diff)
    end
    for (name, xs) in (("his", hx), ("line", ax), ("line_below", bx))
        f = fit_wave_speed(SAMPLE_TIMES, xs)
        p12("FIT", name, "speed=", f.speed, "slope=", f.slope, "r2=", f.r_squared,
            "rel_c0=", (f.speed - C0) / C0,
            "rel_exact=", (f.speed - EXACT_CREST_SPEED) / EXACT_CREST_SPEED)
    end
end

cd(ROOT)
with_mpi() do distribute
    inputs = Jexpresso.user_inputs()
    merge!(inputs, Dict(
        :output_dir         => OUTDIR,
        :outformat          => "none",
        :lwrite_initial     => false,
        :lprecompile_warmup => false,
    ))
    Jexpresso.mod_inputs_user_inputs!(inputs, MYRANK)
    inputs[:output_dir] = OUTDIR
    @eval Jexpresso inputs = $inputs

    p12("CASE", CASE, "mode=", MODE, "scale=", SCALE, "AD=", inputs[:AD],
        "flux=", get(inputs, :numerical_flux, "none"), "lvisc=", inputs[:lvisc],
        "nop=", inputs[:nop], "dt=", inputs[:Δt], "tend=", inputs[:tend],
        "mesh=", inputs[:gmsh_filename])

    sem, model = Jexpresso.sem_setup(inputs, MPI.Comm_size(COMM), distribute)
    q = Jexpresso.initialize(sem.mesh.SD, 0, sem.mesh, inputs, OUTDIR, Float64)
    params, u = Jexpresso.params_setup(sem, q, inputs, OUTDIR, Float64)

    mesh = params.mesh
    p12("MESH", "nelem=", mesh.nelem, "ngl=", mesh.ngl, "npoin=", mesh.npoin,
        "length(u)=", length(u))
    line = prepare_line(mesh; y = SECTION_Y, xmin = XWIN[1], xmax = XWIN[2])
    p12("LINE", "elements=", length(line.elems),
        "above=", count(le -> le.side == :above, line.elems),
        "below=", count(le -> le.side == :below, line.elems),
        "cross=", count(le -> le.side == :cross, line.elems),
        "xa_first=", line.elems[1].xa, "xb_last=", maximum(le.xb for le in line.elems))

    if MODE == "exact"
        nodes = band_nodes(mesh)
        p12("BAND_NODES", length(nodes))
        te = @elapsed states = [exact_h(mesh, nodes, t, SCALE) for t in SAMPLE_TIMES]
        p12("EXACT_SECONDS", te)
    elseif MODE == "run"
        tl = @elapsed sol = Jexpresso.time_loop!(inputs, params, u, model)
        p12("TIME_LOOP_SECONDS", tl)
        p12("RETCODE", sol.retcode, "successful=", Jexpresso.successful_retcode(sol))
        p12("T_END", sol.t[end], "nsaved=", length(sol.t))
        p12("SAMPLES_SAVED", count(t -> any(==(t), sol.t), SAMPLE_TIMES), "of", length(SAMPLE_TIMES))
        states = [sol(t) for t in SAMPLE_TIMES]
    else
        error("unknown mode $MODE")
    end
    analyse(states, params, line)
    return nothing
end

println("P12_END speed ", MODE, " ", CASE)

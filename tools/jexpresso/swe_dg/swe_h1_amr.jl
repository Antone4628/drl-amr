# In-solve adapts for the DG sibling of SWE_Hierarchy_1 (lane L1, rung 5).
#
# time_loop! (src/kernel/solvers/TimeIntegrators.jl) solves a first segment,
# then repeats amr_strategy! and a solve of the next segment until :tend
# (its lines 807-822). It keeps no state of a segment, and returns only the
# last segment's solution, on the last mesh. Mode "run" repeats that loop
# here: each segment by the same solve call (the case's solver, the step
# :Δt / 2^(largest level), the diagnostic times as tstops, a callback that
# fires at them), each adapt by Jexpresso's amr_strategy!, unchanged. The
# state is then held on both sides of every adapt, with the params of its
# own mesh, and the probes read it there. Every instrument reads the state
# vector: h is its first npoin entries, hu and hv the next two blocks.
#
# Usage (from any directory; the script changes to the Jexpresso clone):
#   julia --project=<Jexpresso> swe_h1_amr.jl <mode> <case> <dt> <amr_freq> <tend> <outdir> <statefile> [<plant>]
#   mode "control": the start mesh, its level census and leaves, and the
#        mass probe against its oracle; no run. <statefile> is unused.
#   mode "run":  the loop above to <tend>; the adapt log, the probes on both
#        sides of each adapt, the speed probes when <tend> reaches 90 s, the
#        mass over the run; the final depth written to <statefile> in the
#        order script's format (swe_h1_order.jl write_state).
#   mode "tl":   time_loop! itself, with :lamr and the first segment's span
#        from build_tspan, as problems/drivers.jl builds them; the final depth
#        from the solution's own params (sol.prob.p) written to <statefile>.
#   dt, amr_freq: "case" keeps the case's :Δt and :amr_freq, or a number.
#   plant (mode "run" only): "none" (default); "mass": after the first adapt,
#        every node's depth multiplied by 1 + 1e-10 before the probes read it;
#        "const": after the first adapt, the depth of node 1 multiplied by
#        1 + 1e-10 before the probes read it. The run goes on from the
#        perturbed state.
#   case: a directory under problems/ShallowWater/ of the Jexpresso clone.
#
# Every result line starts with "P15_". Single process only.

using Jexpresso, MPI, PartitionedArrays, SciMLBase

const MODE      = ARGS[1]
const CASE      = ARGS[2]
const DT_ARG    = ARGS[3]
const FREQ_ARG  = ARGS[4]
const TEND      = parse(Float64, ARGS[5])
const OUTDIR    = ARGS[6]
const STATEFILE = ARGS[7]
const PLANT     = length(ARGS) >= 8 ? ARGS[8] : "none"
const ROOT      = "/Users/antonechacartegui/projects/drl-amr-agent/Jexpresso"
const CASEDIR   = joinpath(ROOT, "problems", "ShallowWater", CASE)

MODE in ("control", "run", "tl") || error("unknown mode $MODE")
PLANT in ("none", "mass", "const") || error("unknown plant $PLANT")
(PLANT == "none" || MODE == "run") || error("a plant needs mode run")

# The case's constants, as his initialize.jl states them (lines 1-4).
const H0    = 1000.0
const SIGMA = 3000.0
const LDOM  = 40000.0
const PLANT_REL = 1e-10

# The speed rung's constants (rung 2; swe_h1_speed.jl).
const C0                = sqrt(9.81 * H0)
const SAMPLE_TIMES      = collect(45.0:1.0:90.0)
const SECTION_Y         = 20000.0
const XWIN              = (0.0, 20000.0)
const EXACT_CREST_SPEED = 102.3696

include(joinpath(@__DIR__, "swe_h1_probes.jl"))
include(joinpath(@__DIR__, "wave_speed_analysis.jl"))
include(joinpath(@__DIR__, "swe_h1_line_probe.jl"))
using .SWE_H1WaveSpeedAnalysis: cross_section_peak, fit_wave_speed
using .SWE_H1LineProbe: prepare_line, line_probe

@eval Jexpresso begin
    ENERGY_EQUATION_THETA = Ref(false)
    parsed_equations = "ShallowWater"
    parsed_equations_case_name = $CASE
    user_input_file = $(joinpath(CASEDIR, "user_inputs.jl"))
    OUTPUT_DIR = $OUTDIR
end

for file in ("user_inputs.jl", "user_flux.jl", "user_source.jl", "user_bc.jl",
             "user_primitives.jl", "initialize.jl")
    Base.include(Jexpresso, joinpath(CASEDIR, file))
end

const AMP = Jexpresso._SWE_H1_AMPLITUDE
Jexpresso._SWE_H1_H0 == H0 || error("case depth $(Jexpresso._SWE_H1_H0) is not $H0")

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const MYRANK = MPI.Comm_rank(COMM)
MPI.Comm_size(COMM) == 1 || error("swe_h1_amr: single process only")

p15(name, vals...) = println("P15_", name, " ", join(string.(vals), " "))

# ---------------------------------------------------------------------------
# State files, in the format of swe_h1_order.jl (write_state, MAGIC), so that
# its odd mode reads them.
# ---------------------------------------------------------------------------
const MAGIC = 13130013

function write_state(path, amp, q0, t, mesh, w, Je, q)
    nelem = mesh.nelem; ngl = mesh.ngl; npoin = mesh.npoin
    open(path, "w") do io
        write(io, Int64(MAGIC), Int64(1), Int64(nelem), Int64(ngl), Int64(npoin))
        write(io, Float64(amp), Float64(q0), Float64(t))
        write(io, Float64[mesh.coords[1, ip] for ip in 1:npoin])
        write(io, Float64[mesh.coords[2, ip] for ip in 1:npoin])
        write(io, Int64[mesh.connijk[e, i, j] for e in 1:nelem, i in 1:ngl, j in 1:ngl])
        write(io, Float64[w[i] for i in 1:ngl])
        write(io, Float64[Je[e, i, j] for e in 1:nelem, i in 1:ngl, j in 1:ngl])
        write(io, Float64[q[ip] for ip in 1:npoin])
    end
end

# ---------------------------------------------------------------------------
# Mesh census and probes
# ---------------------------------------------------------------------------
maxlevel(mesh) = maximum(mesh.ad_lvl; init = 0)

function census(mesh)
    n0 = count(==(0), mesh.ad_lvl[1:mesh.nelem])
    n1 = count(==(1), mesh.ad_lvl[1:mesh.nelem])
    return n0, n1, mesh.nelem - n0 - n1
end

# The leaves: each element's centroid to the metre and its level, sorted, and
# a hash of that list. Equal hashes mean the same leaves.
function leaves(mesh)
    c = element_centroids(mesh)
    v = sort([(round(Int, c[1, e]), round(Int, c[2, e]), Int(mesh.ad_lvl[e])) for e in 1:mesh.nelem])
    return string(hash(v), base = 16)
end

# The same quadrature as probe_mass (swe_h1_probes.jl), summed with
# Neumaier's compensated summation, so that the sum's rounding stays near one
# unit in the last place of the total and does not grow with the number of
# terms. f(ip) gives the integrand at node ip.
function quad_comp(f, params)
    ngl = params.mesh.ngl
    s = 0.0
    c = 0.0
    for e in 1:params.mesh.nelem, j in 1:ngl, i in 1:ngl
        x = params.ω[i] * params.ω[j] * params.metrics.Je[e, i, j] * f(params.mesh.connijk[e, i, j])
        tt = s + x
        if abs(s) >= abs(x)
            c += (s - tt) + x
        else
            c += (x - tt) + s
        end
        s = tt
    end
    return s + c
end

mass_comp(h, params) = quad_comp(ip -> h[ip], params)
area(params) = quad_comp(ip -> 1.0, params)

# Mass (compensated, and rung 1's probe_mass alongside), spread of the depth
# (largest minus smallest), mean offset from h0, largest |hu| and |hv|, read
# from the state vector u with its own params.
function state_probes(u, params)
    npoin = params.mesh.npoin
    h = u[1:npoin]
    m = mass_comp(h, params)
    return (mass = m, mass_naive = probe_mass(h, params), spread = maximum(h) - minimum(h),
            offset = m / area(params) - H0,
            hmin = minimum(h), hmax = maximum(h),
            hu = maximum(abs, u[npoin+1:2npoin]), hv = maximum(abs, u[2npoin+1:3npoin]))
end

function print_probes(tag, k, t, s)
    p15(tag, "k=", k, "t=", t, "mass=", s.mass, "mass_naive=", s.mass_naive, "spread_m=", s.spread,
        "spread_rel_h0=", s.spread / H0, "offset_m=", s.offset,
        "hmin=", s.hmin, "hmax=", s.hmax, "max_abs_hu=", s.hu, "max_abs_hv=", s.hv)
end

# The case's own flags on the state u, by the call do_adapt! makes
# (Projection.jl 3099-3113), on a separate array.
function case_flags(u, params, inputs)
    mesh = params.mesh
    npoin = mesh.npoin
    uaux = zeros(Float64, npoin, size(params.uaux, 2))
    Jexpresso.u2uaux!(uaux, u, params.neqs, npoin)
    fl = zeros(Int64, mesh.nelem)
    mp = params.mp
    Jexpresso.do_adapt!(fl, inputs, mesh, uaux, params.qp,
                        mp.Tabs, mp.qn, mp.qc, mp.qi, mp.qr,
                        mp.qs, mp.qg, mp.Pr, mp.Ps, mp.Pg,
                        mp.S_micro, mp.qsatt)
    return count(==(Jexpresso.refine_flag), fl), count(==(Jexpresso.coarsen_flag), fl),
           count(==(Jexpresso.nothing_flag), fl)
end

# ---------------------------------------------------------------------------
# The speed probes (rung 2's), on each sample's own mesh.
# ---------------------------------------------------------------------------
function analyse_speed(samples)
    lines = Dict{UInt,Any}()
    hx = Float64[]; ax = Float64[]; bx = Float64[]
    for t in SAMPLE_TIMES
        haskey(samples, t) || error("speed: no sample at t = $t")
        h, params = samples[t]
        line = get!(lines, objectid(params)) do
            prepare_line(params.mesh; y = SECTION_Y, xmin = XWIN[1], xmax = XWIN[2])
        end
        pk = cross_section_peak(h, params, COMM; section_y = SECTION_Y,
                                x_min = XWIN[1], x_max = XWIN[2], h_reference = H0)
        lp = line_probe(h, line; h_reference = H0)
        push!(hx, pk.x); push!(ax, lp.above.x); push!(bx, lp.below.x)
        p15("SAMPLE", "t=", t, "nelem=", params.mesh.nelem, "his_x=", pk.x,
            "his_height=", pk.height, "line_x=", lp.above.x, "line_height=", lp.above.height,
            "below_x=", lp.below.x, "below_height=", lp.below.height,
            "trace_diff=", lp.trace_diff)
    end
    for (name, xs) in (("his", hx), ("line", ax), ("line_below", bx))
        f = fit_wave_speed(SAMPLE_TIMES, xs)
        p15("FIT", name, "speed=", f.speed, "slope=", f.slope, "r2=", f.r_squared,
            "rel_c0=", (f.speed - C0) / C0,
            "rel_exact=", (f.speed - EXACT_CREST_SPEED) / EXACT_CREST_SPEED)
    end
end

# ---------------------------------------------------------------------------
# The loop of time_loop! lines 807-822, with the probes either side of each
# adapt.
# ---------------------------------------------------------------------------
function run_loop(inputs, params, u, model)
    s0 = state_probes(u, params)
    m_initial = s0.mass
    print_probes("INITIAL", 0, 0.0, s0)

    dosetimes = collect(Float64, inputs[:diagnostics_at_times])
    dset = Set(dosetimes)
    cbdiag = Jexpresso.DiscreteCallback((uu, t, integ) -> t in dset, integ -> nothing)
    callbacks = Jexpresso.CallbackSet(cbdiag)

    t1 = Jexpresso.build_tspan(inputs, Float64)[2]
    prob = Jexpresso.ODEProblem{true, SciMLBase.FullSpecialize}(Jexpresso.rhs!, u, [0.0, t1], params)

    samples = Dict{Float64,Tuple{Vector{Float64},Any}}()
    k = 0
    nref = 0; ncoa = 0
    jump_max = 0.0
    sol = nothing
    tl = 0.0
    while true
        p = prob.p
        t0s, t1s = prob.tspan[1], prob.tspan[end]
        dt = Float32(inputs[:Δt] / (2.0^maxlevel(p.mesh)))
        seg = [s for s in SAMPLE_TIMES if t0s < s <= t1s]
        tl += @elapsed sol = Jexpresso.solve(prob, inputs[:ode_solver], dt = dt,
                                             callback = callbacks, tstops = dosetimes,
                                             save_everystep = false,
                                             adaptive = inputs[:ode_adaptive_solver],
                                             saveat = seg)
        Jexpresso.successful_retcode(sol) || (p15("SEGMENT_FAILED", "k=", k, "retcode=", sol.retcode); break)
        p15("SEGMENT", "k=", k, "t0=", t0s, "t1=", sol.t[end], "dt=", dt,
            "steps=", round(Int, (sol.t[end] - t0s) / dt), "nelem=", p.mesh.nelem,
            "max_level=", maxlevel(p.mesh))
        for s in seg
            i = findfirst(==(s), sol.t)
            i === nothing && error("sample t = $s not saved")
            samples[s] = (copy(sol.u[i][1:p.mesh.npoin]), p)
        end
        t = sol.t[end]
        t < inputs[:tend] || break

        # The adapt, as time_loop! line 809 makes it.
        k += 1
        ub = sol.u[end]
        sb = state_probes(ub, p)
        print_probes("BEFORE", k, t, sb)
        rf, cf, nf = case_flags(ub, p, inputs)
        n0b, n1b, nob = census(p.mesh)
        prob, model = Jexpresso.amr_strategy!(inputs, p, ub[:], t, model)
        pa = prob.p
        if PLANT != "none" && k == 1
            np = pa.mesh.npoin
            if PLANT == "mass"
                for ip in 1:np
                    prob.u0[ip] *= (1 + PLANT_REL)
                end
            else
                prob.u0[1] *= (1 + PLANT_REL)
            end
            p15("PLANT", PLANT, "k=", k, "rel=", PLANT_REL, "nodes=", PLANT == "mass" ? np : 1)
        end
        sa = state_probes(prob.u0, pa)
        print_probes("AFTER", k, t, sa)
        n0a, n1a, noa = census(pa.mesh)
        r = rf
        c = n0a - n0b + r
        consistent = (n1a - n1b == 4 * (r - c)) && nob == 0 && noa == 0
        nref += r; ncoa += c
        jump = (sa.mass - sb.mass) / sb.mass
        jump_naive = (sa.mass_naive - sb.mass_naive) / sb.mass_naive
        jump_max = max(jump_max, abs(jump))
        p15("ADAPT", "k=", k, "t=", t, "nelem_before=", p.mesh.nelem, "nelem_after=", pa.mesh.nelem,
            "n0_before=", n0b, "n1_before=", n1b, "n0_after=", n0a, "n1_after=", n1a,
            "flags_refine=", rf, "flags_coarsen=", cf, "flags_nothing=", nf,
            "refined=", r, "coarsened=", c, "census_consistent=", consistent,
            "leaves=", leaves(pa.mesh))
        p15("ADAPT_MASS", "k=", k, "t=", t, "before=", sb.mass, "after=", sa.mass, "rel_jump=", jump,
            "rel_jump_naive=", jump_naive)
        p15("ADAPT_SPREAD", "k=", k, "t=", t, "before_rel_h0=", sb.spread / H0,
            "after_rel_h0=", sa.spread / H0, "after_offset_m=", sa.offset,
            "after_max_abs_hu=", sa.hu, "after_max_abs_hv=", sa.hv)
    end

    p = prob.p
    uf = sol.u[end]
    sf = state_probes(uf, p)
    p15("TIME_SOLVES_SECONDS", tl)
    p15("RETCODE", sol.retcode, "successful=", Jexpresso.successful_retcode(sol))
    p15("T_END", sol.t[end])
    p15("ADAPTS", k, "refined=", nref, "coarsened=", ncoa, "max_abs_rel_jump=", jump_max)
    print_probes("FINAL", k, sol.t[end], sf)
    p15("MASS_REL_CHANGE", (sf.mass - m_initial) / m_initial,
        "naive=", (sf.mass_naive - s0.mass_naive) / s0.mass_naive)
    p15("FINAL_MESH", "nelem=", p.mesh.nelem, "census=", census(p.mesh), "leaves=", leaves(p.mesh))
    if inputs[:tend] >= SAMPLE_TIMES[end]
        analyse_speed(samples)
    end
    write_state(STATEFILE, AMP, H0, sol.t[end], p.mesh, p.ω, p.metrics.Je, uf[1:p.mesh.npoin])
    p15("STATE", STATEFILE, "bytes=", filesize(STATEFILE))
end

cd(ROOT)
with_mpi() do distribute
    inputs = Jexpresso.user_inputs()
    over = Dict{Symbol,Any}(
        :tend               => TEND,
        :output_dir         => OUTDIR,
        :outformat          => "none",
        :lwrite_initial     => false,
        :lprecompile_warmup => false,
    )
    DT_ARG == "case" || (over[:Δt] = parse(Float64, DT_ARG))
    FREQ_ARG == "case" || (over[:amr_freq] = parse(Int, FREQ_ARG))
    merge!(inputs, over)
    Jexpresso.mod_inputs_user_inputs!(inputs, MYRANK)
    inputs[:output_dir] = OUTDIR
    @eval Jexpresso inputs = $inputs

    p15("CASE", CASE, "mode=", MODE, "amp=", AMP, "AD=", inputs[:AD],
        "flux=", get(inputs, :numerical_flux, "none"), "nop=", inputs[:nop],
        "dt_key=", inputs[:Δt], "amr_freq=", inputs[:amr_freq],
        "lamr=", inputs[:lamr], "lpreadapt=", inputs[:lpreadapt],
        "amr_max_level=", inputs[:amr_max_level], "amr_start_time=", inputs[:amr_start_time],
        "tend=", inputs[:tend], "plant=", PLANT, "solver=", typeof(inputs[:ode_solver]),
        "mesh=", inputs[:gmsh_filename])

    sem, model = Jexpresso.sem_setup(inputs, MPI.Comm_size(COMM), distribute)
    q = Jexpresso.initialize(sem.mesh.SD, 0, sem.mesh, inputs, OUTDIR, Float64)
    if MODE == "tl"
        params, u = Jexpresso.params_setup(sem, q, inputs, OUTDIR, Float64,
                                           Jexpresso.build_tspan(inputs, Float64))
    else
        params, u = Jexpresso.params_setup(sem, q, inputs, OUTDIR, Float64)
    end
    mesh = params.mesh
    p15("START_MESH", "nelem=", mesh.nelem, "npoin=", mesh.npoin, "census=", census(mesh),
        "max_level=", maxlevel(mesh), "leaves=", leaves(mesh), "tspan=", params.tspan)

    if MODE == "control"
        h = u[1:mesh.npoin]
        m0 = probe_mass(h, params)
        mc = mass_comp(h, params)
        mo, mo_pert = oracle_mass(H0, AMP, SIGMA, LDOM)
        p15("CTRL_MASS_NAIVE", m0, "oracle=", mo, "rel=", abs(m0 - mo) / mo)
        p15("CTRL_MASS_COMP", mc, "oracle=", mo, "rel=", abs(mc - mo) / mo,
            "rel_naive_minus_comp=", (m0 - mc) / mc)
        p15("CTRL_MASS_COMP_PERT", mc - H0 * LDOM^2, "oracle=", mo_pert,
            "rel=", abs(mc - H0 * LDOM^2 - mo_pert) / mo_pert)
        an = 0.0
        for e in 1:mesh.nelem, j in 1:mesh.ngl, i in 1:mesh.ngl
            an += params.ω[i] * params.ω[j] * params.metrics.Je[e, i, j]
        end
        p15("CTRL_AREA_COMP", area(params), "exact=", LDOM^2, "rel=", abs(area(params) - LDOM^2) / LDOM^2)
        p15("CTRL_AREA_NAIVE", an, "exact=", LDOM^2, "rel=", abs(an - LDOM^2) / LDOM^2)
        print_probes("INITIAL", 0, 0.0, state_probes(u, params))
        rf, cf, nf = case_flags(u, params, inputs)
        p15("CTRL_FLAGS_T0", "refine=", rf, "coarsen=", cf, "nothing=", nf)
        return nothing
    elseif MODE == "tl"
        m0 = mass_comp(u[1:mesh.npoin], params)
        tl = @elapsed sol = Jexpresso.time_loop!(inputs, params, u, model)
        p = sol.prob.p
        uf = sol.u[end]
        sf = state_probes(uf, p)
        p15("TIME_LOOP_SECONDS", tl)
        p15("RETCODE", sol.retcode, "successful=", Jexpresso.successful_retcode(sol))
        p15("T_END", sol.t[end])
        print_probes("FINAL", -1, sol.t[end], sf)
        p15("MASS_REL_CHANGE", (sf.mass - m0) / m0)
        p15("FINAL_MESH", "nelem=", p.mesh.nelem, "census=", census(p.mesh), "leaves=", leaves(p.mesh))
        write_state(STATEFILE, AMP, H0, sol.t[end], p.mesh, p.ω, p.metrics.Je, uf[1:p.mesh.npoin])
        p15("STATE", STATEFILE, "bytes=", filesize(STATEFILE))
        return nothing
    end
    run_loop(inputs, params, u, model)
    return nothing
end

println("P15_END amr ", MODE, " ", CASE)

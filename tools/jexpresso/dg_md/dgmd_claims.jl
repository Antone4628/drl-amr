# dgmd_claims.jl -- one test per claim of Jexpresso's DG.md.
#
# Each test runs in its own Julia process and prints one line per check:
#
#   DGCHK PASS|FAIL <test> <check> | claim: ... | observed: ...
#   DGCHK INFO      <test> <name>  | observed: ...
#
# PASS means the solver did what DG.md says. FAIL means DG.md (or this
# script) is wrong, and the log has to be read. The last line of a finished
# test is "DGCHK END <test>"; a log without it is a test that died.
#
# Usage, from any directory:
#   julia dgmd_claims.jl list
#   julia --project=<Jexpresso tree> dgmd_claims.jl <test> <outdir>
#
# <outdir>/meshes holds the small gmsh files (see the block that makes them).
# The Jexpresso tree is the active project's directory. Nothing is written to
# it: caches are off, and output goes to <outdir>.
#
# DGMD_CASES  directory of the banked cases (default below)
# DGMD_REFS   directory of the reference matrices and frames (default below)

const MESHES_1 = ["wall_1x4", "wall_4x1", "tag_1x4", "tag_4x1", "nat_1x4", "nat_4x1"]
const MESHES_2 = ["wall_2x2", "tag_2x2", "nat_2x2", "nat_2x4", "nat_4x2", "nat_3x3"]
const FILTERS  = ["dg_total_conf", "dg_total_adapt", "dg_pert_adapt",
                  "cg_total_conf", "cg_total_adapt", "cg_pert_adapt"]
const OPCFGS   = ["gate", "amr_interior", "amr_xwrap", "amr_ywrap", "amr_corner",
                  "wall_ll", "wall_ur", "chan_ll"]
const TESTS = vcat(
    ["inventory", "keywords", "fluxes", "pert", "ncl", "exact", "fluxdiff",
     "visc_adv_av", "visc_sw_av", "visc_sw_dsgs", "visc_theta_dsgs", "gpu"],
    "mesh-" .* MESHES_1, "mesh-" .* MESHES_2,
    ["untagged", "refuse_contgal", "refuse_fd", "ids", "zslot"],
    "filter-" .* FILTERS,
    ["xscale", "ends1d", "op1d", "neumann", "ghost_sw", "ghost_adv",
     "conserve", "adaptinit", "insolve", "mpi2"],
    [string("op-", c, "-", l) for l in ("l1", "l2") for c in OPCFGS])

if isempty(ARGS) || ARGS[1] == "list"
    foreach(println, TESTS)
    exit(0)
end

const TEST = ARGS[1]
const OUT  = abspath(ARGS[2])
const ROOT = dirname(Base.active_project())
const HOME = homedir()
const BANK = get(ENV, "DGMD_CASES", joinpath(HOME, "projects/drl-amr/tools/jexpresso/cases"))
const REFS = get(ENV, "DGMD_REFS", joinpath(HOME, "projects/Jexpresso/output/AdvDiff"))
const MSH  = joinpath(OUT, "meshes")
const RUNDIR = joinpath(OUT, "run_" * TEST)
mkpath(RUNDIR)

(TEST in TESTS || TEST == "mpi2_child") || error("unknown test $TEST")

say(a...) = (println("DGCHK ", a...); flush(stdout))
info(name, obs) = say("INFO      ", TEST, " ", name, " | observed: ", obs)
check(name, ok::Bool, claim, obs) =
    say(ok ? "PASS " : "FAIL ", TEST, " ", name, " | claim: ", claim, " | observed: ", obs)

# --- two ranks: this process only launches, watches and reads --------------
if TEST == "mpi2"
    using MPI
end
if TEST == "mpi2"
    let log = joinpath(RUNDIR, "child.log")
        cmd = `$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=$ROOT $(abspath(@__FILE__)) mpi2_child $OUT`
        p = open(log, "w") do io
            q = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io); wait = false)
            t0 = time()
            while process_running(q) && time() - t0 < 600
                sleep(1)
            end
            if process_running(q)
                kill(q)
                info("timeout", "stopped after 600 s")
            end
            wait(q)
            q
        end
        info("exitcode", p.exitcode)
        for l in eachline(log)
            (occursin("DGCHK", l) || occursin("ERROR:", l) || occursin("census", l) ||
             occursin("claimed", l)) && println("  child: ", first(l, 400))
        end
    end
    say("END ", TEST)
    exit(0)
end

using Jexpresso, MPI, PartitionedArrays
const J = Jexpresso
MPI.Initialized() || MPI.Init()

# --- which case each test loads -------------------------------------------
bank(c)  = joinpath(BANK, c)
prob(c)  = joinpath(ROOT, "problems", c)
const WALLED = bank("advection2d_dg_insolve_walled")
const CASEDIR =
    TEST in ("inventory", "keywords")                       ? "" :
    TEST in ("ends1d", "op1d")                              ? prob("AdvDiff/advection1d_dg") :
    TEST in ("visc_sw_av", "visc_sw_dsgs", "ghost_sw")      ? prob("ShallowWater/SoliWaveIsland_dg") :
    TEST == "fluxes"                                        ? prob("ShallowWater/SoliWaveIsland_dg") :
    TEST == "visc_theta_dsgs"                               ? prob("CompEuler/theta") :
    TEST in ("conserve",) || startswith(TEST, "op-amr")     ? bank("advection2d_dg_amr_native") :
    startswith(TEST, "op-gate")                             ? bank("advection2d_dg_gate") :
    TEST in ("adaptinit", "insolve")                        ? bank("advection2d_dg_insolve_native") :
    WALLED

# The walled case reads its mesh and its adaptivity from the environment.
# These are its settings for a fixed, unrefined mesh.
ENV["WALL_LAMR"] = "0"; ENV["WALL_STATIC"] = "1"

if CASEDIR != ""
    Core.eval(J, quote
        isdefined(@__MODULE__, :ENERGY_EQUATION_THETA) || (global ENERGY_EQUATION_THETA = Ref{Bool}(false))
        ENERGY_EQUATION_THETA[] = $(TEST == "visc_theta_dsgs")
        global parsed_equations = $(basename(dirname(CASEDIR)))
        global parsed_equations_case_name = $(basename(CASEDIR))
        global user_input_file = $(joinpath(CASEDIR, "user_inputs.jl"))
    end)
    for f in ("user_inputs.jl", "user_flux.jl", "user_source.jl", "user_bc.jl",
              "user_primitives.jl", "initialize.jl")
        Base.include(J, joinpath(CASEDIR, f))
    end
end

# --- helpers --------------------------------------------------------------
gate(name) = "./meshes/gmsh_grids/" * name * ".msh"
own(name)  = joinpath(MSH, name * ".msh")
const DIST = Ref{Any}(nothing)

function make_inputs(over)
    inputs = J.user_inputs()
    base = Dict{Symbol,Any}(:outformat => "none", :lwrite_initial => false,
                            :lprecompile_warmup => false, :luse_mesh_cache => false,
                            :output_dir => RUNDIR, :loverwrite_output => true)
    inputs = merge(Dict{Symbol,Any}(inputs), base, Dict{Symbol,Any}(over))
    inputs[:_parsed_equations] = J.parsed_equations
    inputs[:_parsed_case_name] = J.parsed_equations_case_name
    inputs[:_user_input_file]  = J.user_input_file
    inputs[:_has_analytic]     = false
    inputs[:_has_user_plot]    = false
    J.mod_inputs_user_inputs!(inputs, MPI.Comm_rank(MPI.COMM_WORLD))
    inputs[:output_dir] = RUNDIR
    haskey(inputs, :lrestart) || (inputs[:lrestart] = false)
    haskey(inputs, :restart_output_file_path) || (inputs[:restart_output_file_path] = joinpath(RUNDIR, "restart"))
    Core.eval(J, :(global inputs = $inputs))
    return inputs
end

_mesh(over) = (i = make_inputs(over);
               s = J.sem_setup(i, MPI.Comm_size(MPI.COMM_WORLD), DIST[]); (i, s[1], s[2]))
function _full(over)
    i, sem, model = Base.invokelatest(_mesh, over)
    q = J.initialize(sem.mesh.SD, 0, sem.mesh, i, RUNDIR, Float64)
    params, u = J.params_setup(sem, q, i, RUNDIR, Float64, J.build_tspan(i, Float64))
    return (; inputs = i, sem, model, params, u)
end
function _rhs(params, u)
    du = zero(u)
    J.rhs!(du, u, params, 0.0)
    return du
end
mesh_only(over...) = Base.invokelatest(_mesh, Dict{Symbol,Any}(over...))
full(over...)      = Base.invokelatest(_full, Dict{Symbol,Any}(over...))
rhs(params, u)     = Base.invokelatest(_rhs, params, u)
loop(r)            = Base.invokelatest(J.time_loop!, r.inputs, r.params, r.u, r.model)

# a fixed, rough state: every interface has a jump
noise(n) = [2 * mod(sin(12.9898 * i) * 43758.5453, 1.0) - 1 for i = 1:n]

function unwrap(e)
    while true
        if e isa CapturedException; e = e.ex
        elseif e isa CompositeException; e = first(e.exceptions)
        elseif e isa TaskFailedException; e = e.task.result
        elseif e isa LoadError; e = e.error
        else return e end
    end
end
function describe(e)
    e isa MethodError && return string("MethodError in the call of ", nameof(e.f),
        any(a -> a isa J.DiscGal, e.args) ? ", with a DiscGal argument" : "")
    s = replace(sprint(showerror, e), '\n' => ' ')
    return string(nameof(typeof(e)), ": ", first(s, 330))
end
# Run f. Returns (error or nothing, value, names of the solver functions on the stack).
function attempt(f)
    try
        return nothing, f(), Symbol[]
    catch err
        st = stacktrace(catch_backtrace())
        fr = [s for s in st if occursin("/src/", string(s.file)) && occursin("Jexpresso", string(s.file))]
        for s in first(fr, 6)
            println("    at ", s.func, "  ", basename(string(s.file)), ":", s.line)
        end
        return unwrap(err), nothing, [s.func for s in fr]
    end
end
stops_with(e, words...) = e !== nothing && all(w -> occursin(w, sprint(showerror, e)), words)
missing_method(e, name) = e isa MethodError && nameof(e.f) == name && any(a -> a isa J.DiscGal, e.args)
obs(e) = e === nothing ? "no error" : describe(e)

side(ngl, lf, k) = lf == 1 ? (1, k) : lf == 2 ? (ngl, k) : lf == 3 ? (k, 1) : (k, ngl)
function side_length(m, e, lf)
    a = m.connijk[e, side(m.ngl, lf, 1)...]; b = m.connijk[e, side(m.ngl, lf, m.ngl)...]
    return hypot(m.coords[1, a] - m.coords[1, b], m.coords[2, a] - m.coords[2, b])
end
infilter(fr) = any(n -> occursin("filter!", string(n)), fr)

# --- tests ----------------------------------------------------------------
sigtypes(m) = (s = Base.unwrap_unionall(m.sig); s isa DataType ? collect(s.parameters)[2:end] : Any[])
hastype(m, T) = any(p -> p === T, sigtypes(m))

function t_inventory()
    found = Dict{Symbol,Vector{Method}}()
    for n in names(J; all = true)
        isdefined(J, n) || continue
        f = getfield(J, n)
        (f isa Function && !startswith(string(n), "#")) || continue
        parentmodule(f) === J || continue
        found[n] = collect(methods(f))
    end
    dg = sort([n for (n, ms) in found if any(m -> hastype(m, J.DiscGal), ms)])
    for n in dg
        ms = found[n]
        k  = [m for m in ms if hastype(m, J.DiscGal)]
        for m in k
            sd = [string(p) for p in sigtypes(m) if p in (J.NSD_1D, J.NSD_2D, J.NSD_3D)]
            q  = [string(p) for p in sigtypes(m) if p in (J.CL, J.NCL, J.Inexact, J.Exact)]
            info("method", string(n, " (", basename(string(m.file)), ") ", join(vcat(sd, q), " "),
                 "; methods without DiscGal: ", length(ms) - length(k)))
        end
        check("twin_" * string(n), length(ms) > length(k), "a DiscGal method sits beside another method",
              string(length(ms) - length(k), " other methods"))
    end
    dgm(n) = [m for m in get(found, n, Method[]) if hastype(m, J.DiscGal)]
    check("no_visc", haskey(found, :_expansion_visc!) && isempty(dgm(:_expansion_visc!)),
          "_expansion_visc! has no DiscGal method", length(dgm(:_expansion_visc!)))
    fd = :_expansion_inviscid_flux_differencing!
    check("no_fluxdiff", haskey(found, fd) && isempty(dgm(fd)),
          "the flux-differencing kernel has no DiscGal method", length(dgm(fd)))
    v = dgm(:_expansion_inviscid!)
    check("volume_kernels", length(v) == 2 && all(m -> hastype(m, J.CL) && hastype(m, J.Inexact), v) &&
          count(m -> hastype(m, J.NSD_1D), v) == 1 && count(m -> hastype(m, J.NSD_2D), v) == 1,
          "two DiscGal volume kernels, 1D and 2D, both CL and Inexact", length(v))
    s = get(found, :surface_rhs_el!, Method[])
    check("surface_methods", length(s) == 2 && !any(m -> hastype(m, J.NSD_3D), s),
          "surface_rhs_el! exists in 1D and 2D only", length(s))
    gpu = read(joinpath(ROOT, "src/kernel/operators/rhs_gpu.jl"), String)
    check("gpu_rhs", !occursin("surface_rhs_el", gpu), "the GPU right-hand side has no surface term",
          count("surface_rhs_el", gpu))
    ci = readdir(joinpath(ROOT, "test/CI-runs/AdvDiff"))
    check("ci", "advection1d_dg" in ci && "advection2d_dg" in ci, "both advection cases are in CI",
          join(filter(c -> occursin("dg", c), ci), " "))
end

kwA(x; a = 0) = "untyped"
kwA(x::Int)   = "typed"
kwB(x; a = 0) = "untyped"
kwB(x::Int; a = 0) = "typed"
function t_keywords()
    check("no_keyword_call", kwA(1) == "typed", "without a keyword the typed method runs", kwA(1))
    check("keyword_call", kwA(1; a = 1) == "untyped",
          "a call with a keyword skips a method that declares none, with no error", kwA(1; a = 1))
    check("declared", kwB(1; a = 1) == "typed", "declaring the keyword cures it", kwB(1; a = 1))
end

function t_fluxes()
    r = full()
    u = r.u .* (1 .+ 0.01 .* noise(length(r.u))) .+ 0.001 .* noise(length(r.u))
    r.params.inputs[:numerical_flux] = J.rusanov_flux(); a = rhs(r.params, u)
    r.params.inputs[:numerical_flux] = J.upwind_flux();  b = rhs(r.params, u)
    Core.eval(J, quote
        struct dgmd_central <: AbstractNumericalFlux end
        function numerical_flux!(Fs, FL, FR, qL, qR, l, neqs, ::dgmd_central)
            for i = 1:neqs; Fs[i] = 0.5 * (FL[i] + FR[i]); end
        end
    end)
    r.params.inputs[:numerical_flux] = Base.invokelatest(J.dgmd_central); c = rhs(r.params, u)
    check("same", a == b && all(isfinite, a), "upwind_flux and rusanov_flux give the same result",
          string("largest difference ", maximum(abs.(a .- b))))
    check("control", maximum(abs.(a .- c)) > 0, "control: a different flux is visible",
          string("largest difference from the central flux ", maximum(abs.(a .- c))))
end

function t_pert()
    r = full(:SOL_VARS_TYPE => J.PERT(), :gmsh_filename => gate("gate2d_4x4_walled"))
    e, _, _ = attempt(() -> rhs(r.params, r.u))
    check("needs_method", e isa MethodError && nameof(e.f) == :user_max_wave_speed,
          "PERT() without a ::PERT wave-speed method stops", obs(e))
    Core.eval(J, :(user_max_wave_speed(q, qe, SD::NSD_2D, ::PERT; nx = 1.0, ny = 0.0, neqs = 1) =
        user_max_wave_speed(q, qe, SD, TOTAL(); nx = nx, ny = ny, neqs = neqs)))
    e, d, _ = attempt(() -> rhs(r.params, r.u))
    check("with_method", e === nothing && all(isfinite, d), "with that method it runs", obs(e))
end

function t_ncl()
    e, _, _ = attempt(() -> (r = full(:CL => J.NCL(), :gmsh_filename => gate("gate2d_4x4_walled")); rhs(r.params, r.u)))
    check("ncl", missing_method(e, :_expansion_inviscid!), "DiscGal has no volume kernel for NCL()", obs(e))
end

function t_exact()
    for lump in (false, true)
        e, _, _ = attempt(() -> (r = full(:lexact_integration => true, :llump => lump,
                                          :gmsh_filename => gate("gate2d_4x4_walled")); rhs(r.params, r.u)))
        check("exact_llump_$lump", e !== nothing, ":lexact_integration => true stops under DiscGal", obs(e))
    end
end

function t_fluxdiff()
    # the advection case has no user_fluxaux!; a stub lets the run reach the kernel
    Core.eval(J, :(user_fluxaux!(args...; kw...) = nothing))
    e, _, _ = attempt(() -> (r = full(:flux_differencing => true, :gmsh_filename => gate("gate2d_4x4_walled")); rhs(r.params, r.u)))
    check("fluxdiff", missing_method(e, :_expansion_inviscid_flux_differencing!),
          ":flux_differencing has no DiscGal method", obs(e))
end

function visc(over...)
    e, r, _ = attempt(() -> full(:lvisc => false, :AD => J.DiscGal(), over...))
    e === nothing || return info("setup_inviscid", obs(e))
    e, d, _ = attempt(() -> rhs(r.params, r.u))
    check("control", e === nothing && all(isfinite, d), "control: the same setup runs with :lvisc => false", obs(e))
    e, _, _ = attempt(() -> (s = full(over..., :AD => J.DiscGal(), :lvisc => true); rhs(s.params, s.u)))
    check("stops", missing_method(e, :_expansion_visc!),
          ":lvisc => true stops with a MethodError for _expansion_visc!", obs(e))
end
t_visc_adv_av()  = visc(:visc_model => J.AV(), :μ => [0.1], :gmsh_filename => gate("gate2d_4x4_walled"))
t_visc_sw_av()   = visc(:visc_model => J.AV(), :μ => [0.05, 0.05, 0.05])
t_visc_sw_dsgs() = visc(:visc_model => J.DSGS_SW(), :μ => [1.0, 1.0, 1.0])
function t_visc_theta_dsgs()
    Core.eval(J, :(user_max_wave_speed(q, qe, SD::NSD_2D, ::TOTAL; nx = 1.0, ny = 0.0, neqs = 4) =
        hypot(q[2], q[3]) / q[1] + 350.0))
    visc(:visc_model => J.DSGS(), :SOL_VARS_TYPE => J.TOTAL())
end

struct FakeGPU <: J.KernelAbstractions.GPU end
function t_gpu()
    i, s, _ = mesh_only(:gmsh_filename => gate("gate2d_4x4_walled"))
    call(b) = J.matrix_wrapper(J.DiscGal(), s.mesh.SD, s.QT, s.basis, s.ω, s.mesh, s.metrics,
                               i[:nop], i[:nop], Float64; backend = b, interp = s.interp)
    e, _, _ = attempt(() -> call(J.CPU()))
    check("cpu_control", e === nothing, "control: the same call works on CPU()", obs(e))
    e, _, _ = attempt(() -> call(FakeGPU()))
    check("gpu_stop", stops_with(e, "CPU-only"), "matrix_wrapper(::DiscGal) stops on another backend", obs(e))
end

function t_mesh(name)
    wide1 = name in MESHES_1
    e, r, _ = attempt(() -> mesh_only(:gmsh_filename => own(name)))
    if wide1
        check(name, e !== nothing, "a mesh one element wide stops the build", obs(e))
    else
        check(name, e === nothing, "two or more elements in each direction build",
              e === nothing ? string(r[2].mesh.nelem, " elements") : obs(e))
    end
end

function t_untagged()
    e, _, _ = attempt(() -> mesh_only(:gmsh_filename => own("untagged_4x4")))
    check("untagged", stops_with(e, "census failed"),
          "a boundary curve without a tag: the census stops the build", obs(e))
end

function t_refuse(AD)
    e, _, _ = attempt(() -> mesh_only(:AD => AD, :gmsh_filename => gate("gate2d_4x4_periodic_native")))
    check("native", stops_with(e, "Periodic constraints", "only"),
          "stops in 2D on a mesh with gmsh Periodic constraints", obs(e))
    e, _, _ = attempt(() -> mesh_only(:AD => AD, :gmsh_filename => gate("gate2d_4x4_periodic")))
    info("tag_only_mesh", obs(e))
end

function t_ids()
    for (label, mesh, pre) in (("walled", "gate2d_4x4_walled", ""), ("walled_refined", "gate2d_4x4_walled", "corner_ll"),
                               ("periodic", "gate2d_4x4_periodic_native", ""), ("channel_refined", "gate2d_4x4_channel_native", "corner_ll"))
        pre == "" || (ENV["WALL_PREADAPT"] = pre)
        _, s, _ = mesh_only(:gmsh_filename => gate(mesh), :lpreadapt => pre != "")
        m = s.mesh
        g = [m.ip2gip[ip] for ip = 1:m.npoin]
        check(label * "_ip2gip", g == collect(1:m.npoin), "ip2gip is the identity on one rank",
              string(count(g .!= 1:m.npoin), " of ", m.npoin, " differ"))
        check(label * "_npoin", m.npoin == m.nelem * m.ngl^2, "every element owns its nodes",
              string(m.npoin, " points, ", m.nelem, " elements"))
        bad = 0; off = 0
        x0, x1 = extrema(m.coords[1, :]); y0, y1 = extrema(m.coords[2, :])
        for b = 1:m.nedges_bdy
            e = m.bdy_edge_in_elem[b]
            ids = Set(vec(m.connijk[e, :, :]))
            for k = 1:m.ngl
                ip = m.poin_in_bdy_edge[b, k]
                ip in ids || (bad += 1)
                x, y = m.coords[1, ip], m.coords[2, ip]
                minimum(abs.((x - x0, x - x1, y - y0, y - y1))) < 1e-6 || (off += 1)
            end
        end
        check(label * "_bdy_ids", bad == 0 && off == 0,
              "poin_in_bdy_edge holds the owning element's DG point ids",
              string(m.nedges_bdy, " boundary edges, ", bad, " foreign ids, ", off, " points off the boundary"))
    end
end

function t_zslot()
    e, r, _ = attempt(() -> mesh_only(:gmsh_filename => own("zslot_4x4")))
    info("conforming_build", e === nothing ? "builds; the periodic line of this log says what was read" : obs(e))
    ENV["WALL_PREADAPT"] = "interior"
    e, _, _ = attempt(() -> mesh_only(:gmsh_filename => own("zslot_4x4"), :lpreadapt => true))
    check("zslot_adaptive", stops_with(e, "boundary tags only"),
          "mesh size in the z slot: the periodic pairing is lost, so adaptivity is refused", obs(e))
    e, r, _ = attempt(() -> mesh_only(:gmsh_filename => gate("gate2d_4x4_periodic_native"), :lpreadapt => true))
    check("control", e === nothing, "control: with z = 0 the same mesh is accepted", obs(e))
end

function t_filter(name)
    ad, sv, st = split(name, "_")
    adapt = st == "adapt"
    if sv == "pert"
        Core.eval(J, :(user_max_wave_speed(q, qe, SD::NSD_2D, ::PERT; nx = 1.0, ny = 0.0, neqs = 1) =
            user_max_wave_speed(q, qe, SD, TOTAL(); nx = nx, ny = ny, neqs = neqs)))
    end
    ENV["WALL_PREADAPT"] = "interior"
    over = (:AD => (ad == "dg" ? J.DiscGal() : J.ContGal()),
            :SOL_VARS_TYPE => (sv == "pert" ? J.PERT() : J.TOTAL()),
            :lfilter => true, :mu_x => 0.05, :mu_y => 0.05, :lpreadapt => adapt,
            :gmsh_filename => gate("gate2d_4x4_walled"),
            :tend => 0.05, :diagnostics_at_times => [0.05])
    want = adapt && sv == "total"          # the call this test is about
    claim = want ? "the filter call stops with an error" : "the filter runs"
    r = full(over...)
    info("mesh", string(r.sem.mesh.nelem, " elements, non-conforming: ", r.params.lnc_facets))
    e, _, fr = attempt(() -> Base.invokelatest(J.filter_step!, copy(r.u), r.params, 0.0))
    check("filter_step", want ? (e !== nothing && infilter(fr)) : e === nothing, claim, obs(e))
    e, _, fr = attempt(() -> loop(full(over...)))
    check("time_loop", want ? (e !== nothing && infilter(fr)) : e === nothing,
          want ? "a run with that filter stops" : "a run with that filter finishes", obs(e))
end

function t_xscale()
    for (label, xs) in (("control", 1.0), ("scaled", 4.0))
        _, s, _ = mesh_only(:gmsh_filename => gate("gate2d_4x4_walled"), :xscale => xs)
        m = s.mesh
        d = maximum(abs(m.dg_face_Jf[f] - side_length(m, m.dg_face_eL[f], m.dg_face_lfL[f]) / 2) for f = 1:length(m.dg_face_eL))
        w = maximum(abs(m.dg_bfac_Jf[f] - side_length(m, m.dg_bfac_e[f], m.dg_bfac_lf[f]) / 2) for f = 1:length(m.dg_bfac_e))
        info(label, string("x from ", minimum(m.coords[1, :]), " to ", maximum(m.coords[1, :]),
             "; largest gap between a face Jacobian and half the face length: interior ", d, ", boundary ", w))
        r = full(:gmsh_filename => gate("gate2d_4x4_periodic"), :xscale => xs)
        u = noise(length(r.u)); du = rhs(r.params, u)
        info(label * "_integral", string("relative change of the integral, periodic mesh, rough state: ",
             abs(sum(r.params.M .* du)) / sum(abs.(r.params.M .* du))))
    end
end

function t_ends1d()
    # a wave speed above |U| makes the flux correction non-zero at both ends
    Core.eval(J, :(user_max_wave_speed(q, qe, SD::NSD_1D, ::TOTAL; neqs = 1) = 3.0))
    p = full(:lperiodic_1d => true); n = full(:lperiodic_1d => false)
    u = noise(length(p.u)); a = rhs(p.params, u); b = rhs(n.params, u)
    m = n.sem.mesh; ngl = m.ngl; ne = m.nelem
    iL = m.connijk[1, 1, 1]; iR = m.connijk[ne, ngl, 1]
    d = a .- b
    scale = maximum(abs.(a))
    others = maximum(abs(d[i]) for i in eachindex(d) if i != iL && i != iR)
    # the correction a periodic run adds at the two ends, with U = 2 and speed 3
    qm, qp = u[iR], u[iL]
    Fs = 0.5 * (2qm + 2qp) - 1.5 * (qp - qm)
    w = n.params.ω[1] * n.params.metrics.Je[1, 1, 1]
    cL = -(2qp - Fs) / w; cR = (2qm - Fs) / w
    check("only_ends", others <= 1e-12 * scale, "the two runs differ at the two end points only",
          string("largest difference elsewhere, relative ", others / scale))
    check("no_term", abs(d[iL] - cL) <= 1e-10 * abs(cL) && abs(d[iR] - cR) <= 1e-10 * abs(cR) && cL != 0 && cR != 0,
          "a non-periodic 1D run gets no flux term at its two ends",
          string("missing at the ends: ", d[iL], " and ", d[iR], "; the full correction: ", cL, " and ", cR))
end

function t_op1d()
    r = full(); m = r.sem.mesh; ngl = m.ngl; ne = m.nelem; n = length(r.u); U = 2.0
    L = zeros(n, n); e = zeros(n)
    for i = 1:n
        fill!(e, 0.0); e[i] = 1.0; L[:, i] .= rhs(r.params, e)
    end
    x = [-1.0, -sqrt(3 / 7), 0.0, sqrt(3 / 7), 1.0]; w = [1 / 10, 49 / 90, 32 / 45, 49 / 90, 1 / 10]
    ngl == 5 || return info("skipped", "polynomial order is not 4")
    c = [1 / prod(x[j] - x[k] for k = 1:5 if k != j) for j = 1:5]
    D = [i == j ? 0.0 : c[j] / c[i] / (x[i] - x[j]) for i = 1:5, j = 1:5]
    for i = 1:5; D[i, i] = -sum(D[i, :]); end
    Je = 2.0 / ne / 2; R = zeros(n, n); id(e, i) = m.connijk[e, i, 1]
    for k = 1:ne
        for i = 1:5, j = 1:5; R[id(k, i), id(k, j)] -= U / Je * D[i, j]; end
        up = k == 1 ? ne : k - 1                      # upwind neighbor
        R[id(k, 1), id(k, 1)] -= U / (w[1] * Je)
        R[id(k, 1), id(up, 5)] += U / (w[1] * Je)
    end
    d = maximum(abs.(L .- R))
    check("matrix", d <= 1e-10, "1D periodic matrix equals the one built from the formulas",
          string("largest difference ", d, "; largest entry ", maximum(abs.(R)), "; ", ne, " elements"))
end

function t_neumann()
    Core.eval(J, quote
        const DGMD_HITS = Ref(0)
        user_bc_neumann!(F, u, u1, qe, qe1, tag, coords, tau, wth, SVT, PC; kw...) = (DGMD_HITS[] += 1; F .= 0.0; nothing)
    end)
    hits() = Base.invokelatest(() -> J.DGMD_HITS[])
    for (label, AD) in (("control_contgal", J.ContGal()), ("discgal", J.DiscGal()))
        before = hits()
        e, _, _ = attempt(() -> (r = full(:AD => AD, :bdy_fluxes => true, :gmsh_filename => gate("gate2d_4x4_walled"));
                                 rhs(r.params, r.u)))
        n = hits() - before
        if label == "discgal"
            check(label, e === nothing && n == 0, "user_bc_neumann! is never called under DiscGal",
                  string(n, " calls; ", obs(e)))
        else
            check(label, n > 0, "control: ContGal calls it on the same deck", string(n, " calls; ", obs(e)))
        end
    end
end

function ghost(qL, tag, nx, ny)
    qR = zeros(length(qL))
    Base.invokelatest(J.dg_boundary_ghost!, qR, qL, zeros(length(qL) + 1), [1.0, 1.0], 0.0, tag, nx, ny, J.TOTAL(), length(qL))
    return qR
end
function t_ghost_sw()
    q = [0.3, 0.2, -0.1]; nx, ny = 0.6, 0.8
    g = ghost(q, "wall", nx, ny); qn = q[2] * nx + q[3] * ny
    want = [q[1], q[2] - 2qn * nx, q[3] - 2qn * ny]
    check("mirror", maximum(abs.(g .- want)) < 1e-14,
          "free-slip wall: the ghost is the mirror state, and the untouched depth is copied", string(g))
    check("mean", abs(((g[2] + q[2]) * nx + (g[3] + q[3]) * ny) / 2) < 1e-15,
          "the mean of the two traces has the prescribed normal momentum, zero",
          ((g[2] + q[2]) * nx + (g[3] + q[3]) * ny) / 2)
end
function t_ghost_adv()
    g = ghost([0.7], "wall", 1.0, 0.0)[1]; o = ghost([0.7], "other", 1.0, 0.0)[1]
    check("prescribed", abs((g + 0.7) / 2) < 1e-15, "q = 0 prescribed: the mean of the traces is 0", g)
    check("free", o == 0.7, "a component the case leaves alone is copied from the inside", o)
end

function t_conserve()
    ENV["AMR_NATIVE_PREADAPT"] = "corner"
    r = full(); u = noise(length(r.u)); du = rhs(r.params, u); M = r.params.M
    c = abs(sum(M .* du)) / sum(abs.(M .* du))
    check("rhs", c < 1e-13, "2:1 faces, two of them across the periodic boundaries: the integral is conserved",
          string("relative ", c))
    w = r.params.ω; P = r.params.project
    d = maximum(maximum(abs.(w' * P[:, :, h] .- w' ./ 2)) for h = 1:2)
    check("projection", d < 1e-13, "the projected flux has the integral of the two child fluxes", string("gap ", d))
end

function t_adaptinit()
    # initialize: the pulse on the first call, 1e6 on every later one; qe = x
    Core.eval(J, quote
        const DGMD_INIT = Ref(0)
        const DGMD_LOG = Any[]
        function initialize(SD::NSD_2D, PT, mesh::St_mesh, inputs, OUTPUT_DIR::String, TFloat)
            DGMD_INIT[] += 1
            q = define_q(SD, mesh.nelem, mesh.npoin, mesh.ngl, "q", TFloat, inputs[:backend]; neqs = 1)
            for ip = 1:mesh.npoin
                x, y = mesh.coords[1, ip], mesh.coords[2, ip]
                q.qn[ip, 1] = DGMD_INIT[] == 1 ? exp(-x^2 - (y - 8.0)^2) : 1.0e6
                q.qe[ip, 1] = x
            end
            return q
        end
        function user_get_adapt_flags!(adapt_flags, inputs, old_ad_lvl, q, qe, Tabs, qn, qc, qi, qr,
                                       qs, qg, Pr, Ps, Pg, S_micro, qsatt, connijk, nelem, ngl, coords, max_level)
            x = size(coords, 1) == 2 ? coords[1, :] : coords[:, 1]
            push!(DGMD_LOG, (DGMD_INIT[], nelem, maximum(abs.(q[:, 1])), maximum(abs.(qe[1:length(x), 1] .- x))))
            for iel = 1:nelem
                m = maximum(abs(q[connijk[iel, i, j], 1]) for i = 1:ngl, j = 1:ngl)
                adapt_flags[iel] = m > 0.05 && old_ad_lvl[iel] < max_level ? refine_flag :
                                   m < 0.01 && old_ad_lvl[iel] > 0 ? coarsen_flag : nothing_flag
            end
        end
    end)
    r = full(:tend => 3.0, :diagnostics_at_times => [3.0])
    s = loop(r)
    log = Base.invokelatest(() -> J.DGMD_LOG)
    for l in log; info("adapt", string("initialize calls so far ", l[1], ", elements ", l[2], ", max|q| ", l[3], ", max|qe - x| ", l[4])); end
    check("runs_again", length(log) >= 2 && log[end][1] > 1, "initialize runs again after an adapt",
          string(log[end][1], " calls before the last adapt"))
    check("keeps_solution", all(l -> l[3] < 2, log) && maximum(abs.(s.u[end])) < 2,
          "the run continues from the transferred solution, never from initialize's qn", string("largest |q| at the end ", maximum(abs.(s.u[end]))))
    check("qe", all(l -> l[4] < 1e-12, log), "qe comes from initialize on the new mesh",
          string("largest gap ", maximum(l[4] for l in log)))
    check("mesh_changed", length(unique(l[2] for l in log)) > 1, "control: the mesh did change",
          join([l[2] for l in log], " "))
end

const OPREF = Dict(
    "gate-l1" => "advection2d_dg_gate/output-31Aug2026-080302",
    "gate-l2" => "advection2d_dg_gate/output-31Aug2026-081046",
    "amr_interior-l1" => "advection2d_dg_amr_native/output-15Oct2026-102440",
    "amr_interior-l2" => "advection2d_dg_amr_native/output-15Oct2026-102528",
    "amr_xwrap-l1" => "advection2d_dg_amr_native/output-15Oct2026-133430",
    "amr_xwrap-l2" => "advection2d_dg_amr_native/output-15Oct2026-133653",
    "amr_ywrap-l1" => "advection2d_dg_amr_native/output-15Oct2026-133517",
    "amr_ywrap-l2" => "advection2d_dg_amr_native/output-15Oct2026-133741",
    "amr_corner-l1" => "advection2d_dg_amr_native/output-15Oct2026-133605",
    "amr_corner-l2" => "advection2d_dg_amr_native/output-15Oct2026-133829",
    "wall_ll-l1" => "advection2d_dg_insolve_walled/output-18Oct2026-081918",
    "wall_ll-l2" => "advection2d_dg_insolve_walled/output-18Oct2026-082141",
    "wall_ur-l1" => "advection2d_dg_insolve_walled/output-18Oct2026-082005",
    "wall_ur-l2" => "advection2d_dg_insolve_walled/output-18Oct2026-082229",
    "chan_ll-l1" => "advection2d_dg_insolve_walled/output-18Oct2026-082053",
    "chan_ll-l2" => "advection2d_dg_insolve_walled/output-18Oct2026-082317")

function t_op(spec)
    cfg, leg = split(spec, "-")
    if startswith(cfg, "amr_")
        ENV["AMR_NATIVE_PREADAPT"] = cfg[5:end]
    elseif cfg != "gate"
        ENV["WALL_STATIC"] = "0"
        ENV["WALL_MESH"] = gate(cfg == "chan_ll" ? "gate2d_4x4_channel_native" : "gate2d_4x4_walled")
        ENV["WALL_PREADAPT"] = cfg == "wall_ur" ? "corner_ur" : "corner_ll"
    end
    leg == "l2" && Core.eval(J, :(advection_velocity() = (0.7, 0.3)))
    r = full(); m = r.sem.mesh; n = length(r.u)
    L = zeros(n, n); e = zeros(n)
    for i = 1:n
        fill!(e, 0.0); e[i] = 1.0; L[:, i] .= rhs(r.params, e)
    end
    u = noise(n); info("linearity", maximum(abs.(L * u .- rhs(r.params, u))))
    tag = string("nop", m.nop, "_", m.nelem, "elem")
    open(joinpath(RUNDIR, "GATE2D_operator_$tag.txt"), "w") do io
        for a = 1:n
            for b = 1:n
                print(io, L[a, b]); b < n && print(io, " ")
            end
            println(io)
        end
    end
    open(io -> foreach(ip -> println(io, m.x[ip], " ", m.y[ip]), 1:m.npoin), joinpath(RUNDIR, "GATE2D_nodes_$tag.txt"), "w")
    open(io -> foreach(v -> println(io, v), r.params.M), joinpath(RUNDIR, "GATE2D_mass_$tag.txt"), "w")
    open(io -> foreach(v -> println(io, v), m.ad_lvl), joinpath(RUNDIR, "GATE2D_adlvl_$tag.txt"), "w")
    ref = joinpath(REFS, OPREF[spec])
    files = filter(f -> startswith(f, "GATE2D_"), readdir(ref))
    isempty(files) && check("reference", false, "the reference exists", ref)
    for f in files
        new = joinpath(RUNDIR, f)
        same = isfile(new) && read(new) == read(joinpath(ref, f))
        o = "identical"
        if !same
            o = !isfile(new) ? "missing" : try
                a = [parse(Float64, t) for t in split(read(new, String))]
                b = [parse(Float64, t) for t in split(read(joinpath(ref, f), String))]
                length(a) == length(b) ? string("largest difference ", maximum(abs.(a .- b))) : "different size"
            catch err; string("unreadable: ", err) end
        end
        check(f, same, "identical to the reference", o)
    end
end

function t_insolve()
    Base.include(J, joinpath(ROOT, "problems", "drivers.jl"))
    i = Base.invokelatest(make_inputs, Dict{Symbol,Any}(:outformat => "vtk", :lwrite_initial => true))
    Base.invokelatest(J.driver, 1, DIST[], i, RUNDIR, Float64)
    ref = joinpath(REFS, "advection2d_dg_insolve_native/output-27Nov2026-074444")
    nsame = 0; diff = String[]
    for (d, _, fs) in walkdir(ref), f in fs
        f == "user_inputs.jl" && continue
        rel = relpath(joinpath(d, f), ref); new = joinpath(RUNDIR, rel)
        isfile(new) && read(new) == read(joinpath(d, f)) ? (nsame += 1) : push!(diff, rel)
    end
    check("frames", isempty(diff) && nsame > 80, "the adaptive run to t = 20 is identical to the reference run",
          string(nsame, " files identical, ", length(diff), " different: ", join(first(diff, 6), " ")))
end

function t_mpi2_child()
    rk = MPI.Comm_rank(MPI.COMM_WORLD)
    e, r, _ = attempt(() -> full(:gmsh_filename => gate("gate2d_4x4_walled")))
    info("rank$(rk)_build", obs(e))
    if e === nothing
        m = r.sem.mesh
        info("rank$(rk)_mesh", string(m.nelem, " elements; ip2gip identity: ", [m.ip2gip[k] for k = 1:m.npoin] == 1:m.npoin))
        e, d, _ = attempt(() -> rhs(r.params, r.u))
        info("rank$(rk)_rhs", e === nothing ? string("max ", maximum(abs.(d))) : obs(e))
    else
        MPI.Abort(MPI.COMM_WORLD, 3)
    end
end

function dispatch()
    startswith(TEST, "mesh-")   && return t_mesh(TEST[6:end])
    startswith(TEST, "filter-") && return t_filter(TEST[8:end])
    startswith(TEST, "op-")     && return t_op(TEST[4:end])
    TEST == "refuse_contgal"    && return t_refuse(J.ContGal())
    TEST == "refuse_fd"         && return t_refuse(J.FD())
    return getfield(Main, Symbol("t_", TEST))()
end

cd(ROOT)
with_mpi() do distribute
    DIST[] = distribute
    e, _, _ = attempt(() -> Base.invokelatest(dispatch))
    e === nothing || check("script", false, "the test itself runs to its end", obs(e))
end
say("END ", TEST)

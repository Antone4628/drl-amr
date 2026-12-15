# Driver for SWE_Hierarchy_1 and its DG sibling (lane L1, rung 1).
# Mirrors the steps of test/test_swe_hierarchy1_wave_speed.jl (mk/playground
# c8f9112de): the case files included into Jexpresso, sem_setup, initialize,
# params_setup, time_loop!. Every result line starts with "P11_".
#
# Usage (from any directory; the driver changes to the Jexpresso clone):
#   julia --project=<Jexpresso> swe_h1_driver.jl <mode> <case> <tend> <outdir>
#   mode: "control" stops before time_loop! and runs the instruments' controls;
#         "run" integrates to tend and reports the rung's quantities.
#   case: a directory under problems/ShallowWater/ of the Jexpresso clone.
#   outdir: the run's :output_dir (nothing is written with :outformat "none").
# SWE_H1_ROOT, if set, names the Jexpresso tree to run in (default: the agent's clone).
#
# The case's own :gmsh_filename is used, relative to the clone.

using Jexpresso, MPI, PartitionedArrays, SciMLBase

const MODE    = ARGS[1]
const CASE    = ARGS[2]
const TEND    = parse(Float64, ARGS[3])
const OUTDIR  = ARGS[4]
const ROOT    = get(ENV, "SWE_H1_ROOT", "/Users/antonechacartegui/projects/drl-amr-agent/Jexpresso")
const CASEDIR = joinpath(ROOT, "problems", "ShallowWater", CASE)

# The case's constants, as his initialize.jl states them (lines 1-4).
const H0    = 1000.0
const AMP   = 1.0
const SIGMA = 3000.0
const LDOM  = 40000.0

include(joinpath(@__DIR__, "swe_h1_probes.jl"))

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
MPI.Comm_size(COMM) == 1 || error("swe_h1_driver: single process only")

p11(name, vals...) = println("P11_", name, " ", join(string.(vals), " "))

cd(ROOT)
with_mpi() do distribute
    inputs = Jexpresso.user_inputs()
    merge!(inputs, Dict(
        :tend               => TEND,
        :output_dir         => OUTDIR,
        :outformat          => "none",
        :lwrite_initial     => false,
        :lprecompile_warmup => false,
    ))
    Jexpresso.mod_inputs_user_inputs!(inputs, MYRANK)
    inputs[:output_dir] = OUTDIR
    @eval Jexpresso inputs = $inputs

    p11("CASE", CASE, "AD=", inputs[:AD], "flux=", inputs[:numerical_flux],
        "lvisc=", inputs[:lvisc], "nop=", inputs[:nop], "dt=", inputs[:Δt],
        "tend=", inputs[:tend], "mesh=", inputs[:gmsh_filename])

    sem, model = Jexpresso.sem_setup(inputs, MPI.Comm_size(COMM), distribute)
    q = Jexpresso.initialize(sem.mesh.SD, 0, sem.mesh, inputs, OUTDIR, Float64)
    params, u = Jexpresso.params_setup(sem, q, inputs, OUTDIR, Float64)

    mesh  = params.mesh
    npoin = mesh.npoin
    p11("MESH", "nelem=", mesh.nelem, "ngl=", mesh.ngl, "npoin=", npoin,
        "length(u)=", length(u))

    h0vec = u[1:npoin]
    m0 = probe_mass(h0vec, params)
    p11("MASS_INITIAL", m0)
    p11("MIN_DEPTH_INITIAL", minimum(h0vec))
    for (name, d, npairs, unpaired) in probe_symmetry(h0vec, mesh, LDOM)
        p11("SYM_INITIAL", name, d, "pairs=", npairs, "unpaired=", unpaired)
    end

    if MODE == "control"
        # Mass probe against the oracle built from the case's constants.
        mo, mo_pert = oracle_mass(H0, AMP, SIGMA, LDOM)
        p11("CTRL_MASS_ORACLE", mo, "pert=", mo_pert)
        p11("CTRL_MASS_REL_TOTAL", abs(m0 - mo) / mo)
        mpert = m0 - H0 * LDOM^2
        p11("CTRL_MASS_PERT_PROBE", mpert)
        p11("CTRL_MASS_REL_PERT", abs(mpert - mo_pert) / mo_pert)
        # Symmetry probe on a field known to be asymmetric in x only:
        # the pulse evaluated from coordinates, centred 1000 m right of centre.
        hsyn = similar(h0vec)
        for ip in 1:npoin
            x = mesh.coords[1, ip]; y = mesh.coords[2, ip]
            hsyn[ip] = H0 + AMP * exp(-((x - 0.5LDOM - 1000.0)^2 + (y - 0.5LDOM)^2) / (2SIGMA^2))
        end
        for (name, d, npairs, unpaired) in probe_symmetry(hsyn, mesh, LDOM)
            p11("CTRL_SYM_SHIFTED", name, d, "pairs=", npairs, "unpaired=", unpaired)
        end
        # Return-code instrument on known codes.
        p11("CTRL_RETCODE_SUCCESS", SciMLBase.successful_retcode(SciMLBase.ReturnCode.Success))
        p11("CTRL_RETCODE_UNSTABLE", SciMLBase.successful_retcode(SciMLBase.ReturnCode.Unstable))
        p11("CTRL_RETCODE_SAME_FUNCTION", Jexpresso.successful_retcode === SciMLBase.successful_retcode)
        return nothing
    end

    t = @elapsed sol = Jexpresso.time_loop!(inputs, params, u, model)
    p11("TIME_LOOP_SECONDS", t)
    p11("RETCODE", sol.retcode, "successful=", Jexpresso.successful_retcode(sol))
    p11("T_END", sol.t[end], "nsaved=", length(sol.t))

    uf = sol.u[end]
    hf = uf[1:npoin]
    m1 = probe_mass(hf, params)
    p11("MASS_FINAL", m1)
    p11("MASS_REL_CHANGE", (m1 - m0) / m0)
    p11("MIN_DEPTH_FINAL", minimum(hf))
    p11("MAX_DEPTH_FINAL", maximum(hf))
    p11("MAX_ABS_HU_FINAL", maximum(abs, uf[npoin+1:2npoin]),
        "MAX_ABS_HV_FINAL", maximum(abs, uf[2npoin+1:3npoin]))
    for (name, d, npairs, unpaired) in probe_symmetry(hf, mesh, LDOM)
        p11("SYM_FINAL", name, d, "pairs=", npairs, "unpaired=", unpaired)
    end
    return nothing
end

println("P11_END driver ", MODE, " ", CASE)

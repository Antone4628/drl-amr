# Probe for the auxiliary field of the SWE DG lane (item 2.1, rung 2.1: S4, S5, S6).
# The bed is the rung's starting bed, evaluated here by the same expression the
# scratch case's user_aux_fields! uses, so S4 compares like with like.
#
# Usage (the Jexpresso tree is named by SWE_H1_ROOT and by --project):
#   julia --project=<tree> swe_aux_probe.jl control
#   julia --project=<tree> swe_aux_probe.jl mesh <n> <msh path>
#   julia --project=<tree> swe_aux_probe.jl fields <case> <msh path>
# control: the analytic gradient against a centered difference at ten points,
#          and the order arithmetic on the values computed before the build.
# mesh:    an n x n mesh of the 40 km basin, from SWE_Hierarchy_1_dg's .geo.
# fields:  the case set up on the mesh (no time integration). One RHS
#          evaluation is measured for its allocations, and with the key off that
#          is all. With the key on, S4 and S5 read params.aux and params.aux_grad,
#          then a recording user_source! replaces the case's and one more RHS
#          evaluation gives S6 at three nodes inside elements.
# Results are lines starting "P21_". Single process only.

const MODE = ARGS[1]
const ROOT = get(ENV, "SWE_H1_ROOT", "")
isempty(ROOT) && error("swe_aux_probe: set SWE_H1_ROOT to the Jexpresso tree")

# The rung's bed: b = b1 (1 + tanh((x - xs)/w))/2 (1 + 0.1 cos(2 pi y / L)).
const B1 = 300.0
const XS = 30000.0
const WS = 3000.0
const LD = 40000.0
bed(x, y)     = B1 * 0.5 * (1.0 + tanh((x - XS) / WS)) * (1.0 + 0.1 * cos(2π * y / LD))
bed_alt(x, y) = (1.0 + 0.1 * cos(2π * y / LD)) * (150.0 + 150.0 * tanh((x - XS) / WS))
bed_x(x, y)   = B1 * 0.5 * (1.0 - tanh((x - XS) / WS)^2) / WS * (1.0 + 0.1 * cos(2π * y / LD))
bed_y(x, y)   = B1 * 0.5 * (1.0 + tanh((x - XS) / WS)) * (-0.1 * 2π / LD * sin(2π * y / LD))

p21(name, vals...) = println("P21_", name, " ", join(string.(vals), " "))

function run_control()
    pts = [(1000.0 + 3800.0 * k, 37000.0 - 3500.0 * k) for k in 0:9]
    hfd = 0.1
    worst = 0.0
    for (x, y) in pts
        gx = (bed(x + hfd, y) - bed(x - hfd, y)) / (2hfd)
        gy = (bed(x, y + hfd) - bed(x, y - hfd)) / (2hfd)
        ax = bed_x(x, y)
        ay = bed_y(x, y)
        scale = max(abs(ax), abs(ay), 1e-12)
        r = max(abs(gx - ax), abs(gy - ay)) / scale
        worst = max(worst, r)
        p21("CTRL_FD", x, y, ax, ay, "rel=", r)
    end
    p21("CTRL_FD_WORST", worst)
    e = (4.586e-5, 5.359e-6, 3.859e-7, 2.497e-8)
    p21("CTRL_ORDERS", log2(e[1] / e[2]), log2(e[2] / e[3]), log2(e[3] / e[4]))
    return nothing
end

if MODE == "control"
    run_control()
    println("P21_END control")
    exit(0)
end

if MODE == "mesh"
    using GridapGmsh: gmsh
    n   = parse(Int, ARGS[2])
    msh = ARGS[3]
    geo_in = joinpath(ROOT, "problems", "ShallowWater", "SWE_Hierarchy_1_dg", "SWE_Hierarchy_1.geo")
    txt = read(geo_in, String)
    count("n = 40;", txt) == 1 || error("swe_aux_probe: expected one 'n = 40;' in $geo_in")
    geo = joinpath(dirname(msh), "aux_n$(n).geo")
    write(geo, replace(txt, "n = 40;" => "n = $(n);"))
    gmsh.initialize()
    gmsh.clear()
    gmsh.open(geo)
    gmsh.model.mesh.generate(2)
    gmsh.write(msh)
    gmsh.finalize()
    p21("MESH", n, msh, "bytes=", filesize(msh))
    println("P21_END mesh")
    exit(0)
end

MODE == "fields" || error("swe_aux_probe: unknown mode $MODE")

using Jexpresso, MPI, PartitionedArrays

const CASE    = ARGS[2]
const MSH     = ARGS[3]
const CASEDIR = joinpath(ROOT, "problems", "ShallowWater", CASE)

# What the recording user_source! below receives, keyed by node coordinates.
const S6REC = Dict{Tuple{Float64,Float64},Vector{Tuple{Vector{Float64},Matrix{Float64}}}}()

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
MPI.Comm_size(COMM) == 1 || error("swe_aux_probe: single process only")

cd(ROOT)
with_mpi() do distribute
    inputs = Jexpresso.user_inputs()
    merge!(inputs, Dict(
        :gmsh_filename      => MSH,
        :outformat          => "none",
        :lwrite_initial     => false,
        :lprecompile_warmup => false,
    ))
    Jexpresso.mod_inputs_user_inputs!(inputs, MYRANK)
    @eval Jexpresso inputs = $inputs

    sem, model = Jexpresso.sem_setup(inputs, MPI.Comm_size(COMM), distribute)
    q = Jexpresso.initialize(sem.mesh.SD, 0, sem.mesh, inputs, "none", Float64)
    params, u = Jexpresso.params_setup(sem, q, inputs, "none", Float64)

    mesh  = params.mesh
    npoin = mesh.npoin
    aux   = params.aux
    ag    = params.aux_grad
    p21("CASE", CASE, "mesh=", MSH, "nelem=", mesh.nelem, "ngl=", mesh.ngl, "npoin=", npoin,
        "naux=", size(aux, 2), "aux_size=", size(aux), "aux_grad_size=", size(ag))

    # Allocations of one whole RHS evaluation (recorded, not gated), with the
    # key on or off; with the key off nothing else is read.
    du = similar(u)
    Base.invokelatest(Jexpresso.rhs!, du, u, params, 0.0)
    a = @allocated Base.invokelatest(Jexpresso.rhs!, du, u, params, 0.0)
    p21("ALLOC_RHS", a, "naux=", size(aux, 2))
    size(aux, 2) == 0 && return nothing
    size(aux, 2) == 1 || error("swe_aux_probe: expected :naux_fields => 1")

    # S4: b at the nodes, and its floor (the formula in another order).
    e4 = 0.0; f4 = 0.0
    for ip in 1:npoin
        x = mesh.coords[1, ip]; y = mesh.coords[2, ip]
        e4 = max(e4, abs(aux[ip, 1] - bed(x, y)))
        f4 = max(f4, abs(bed(x, y) - bed_alt(x, y)))
    end
    p21("S4", e4, "floor=", f4)

    # S5: the gradient, L-infinity over all nodes and both components.
    e5 = 0.0; gmax = 0.0; ipw = 0
    for ip in 1:npoin
        x = mesh.coords[1, ip]; y = mesh.coords[2, ip]
        gx = bed_x(x, y); gy = bed_y(x, y)
        gmax = max(gmax, abs(gx), abs(gy))
        d = max(abs(ag[ip, 1, 1] - gx), abs(ag[ip, 1, 2] - gy))
        if d > e5
            e5 = d; ipw = ip
        end
    end
    p21("S5", e5, "rel_to_gmax=", e5 / gmax, "gmax=", gmax,
        "at=", mesh.coords[1, ipw], mesh.coords[2, ipw])

    # S6: a recording user_source! in place of the case's, then one RHS evaluation.
    @eval Jexpresso function user_source!(S, q, qe, npoin::TInt, ::CL, ::TOTAL;
                                          neqs=3, x=0.0, y=0.0, aux=nothing,
                                          aux_grad=nothing, kwargs...)
        if aux !== nothing
            push!(get!(Main.S6REC, (x, y), Tuple{Vector{Float64},Matrix{Float64}}[]),
                  (collect(aux), collect(aux_grad)))
        end
        for i in 1:neqs
            S[i] = 0.0
        end
        return nothing
    end
    Base.invokelatest(Jexpresso.rhs!, du, u, params, 0.0)
    p21("S6_RECORDED_POSITIONS", length(S6REC))
    mid = (mesh.ngl + 1) ÷ 2
    for e in (1, mesh.nelem ÷ 2, mesh.nelem)
        ip = mesh.connijk[e, mid, mid]
        x = mesh.coords[1, ip]; y = mesh.coords[2, ip]
        recs = get(S6REC, (x, y), Tuple{Vector{Float64},Matrix{Float64}}[])
        same_aux  = length(recs) == 1 && recs[1][1] == aux[ip, :]
        same_grad = length(recs) == 1 && recs[1][2] == ag[ip, :, :]
        p21("S6", "elem=", e, "ip=", ip, "x=", x, "y=", y, "records=", length(recs),
            "aux_equal=", same_aux, "aux_grad_equal=", same_grad)
    end
    return nothing
end

println("P21_END fields ", CASE)

"""Bridge B7.2, the control: a uniform level by all-refine rounds, and the field it should start from.

Run before any production change, and written so that it reads the same
after B7.2 is built. It builds one ``JexpressoBackend`` on the bridge's own
case. Every reset is at level 0, and a level is reached by rounds of all
REFINE through the public ``apply_marks``, which B7.2 does not change.

It reads four things.

The mesh. From a reset at level 0, L rounds that refine everything give a
uniform mesh at level L, for L of 1, 2 and 3.

The field a reset to level L should start from. After the last round the run
holds the transferred solution: the base mesh's polynomial carried onto the
children. The parameters the run holds carry something else. The solver's
rebuild calls the case's ``initialize`` on the new mesh and ``params_setup``
packs its ``qp.qn`` into the solution vector, before the glue's adapt writes
the transferred solution over that vector
(``~/projects/jx/reads/0d48a80d1/b72_params_setup_240_330.txt``, lines 262 to
300). So ``qp.qn`` of the held parameters should be the initial condition
sampled on the refined mesh. The control compares it, by bits, with a fresh
call of the case's ``initialize`` on the run's mesh and with the control's own
pulse at the mesh's nodes, and by a tolerance with numpy's pulse. Between
``initialize`` and the packing, ``params_setup`` passes ``qp.qn`` through
``conformity4ncf_q!``. Equal bits here show that call leaves a uniform mesh's
field as it was.

What tells the two fields apart. The true error at time 0, by this file's
own exact solution, 16-point Gauss rule and norm (bridge B7.1's control). A
refine leaves the transferred field's true error where the base mesh's was.
The sampled field's falls with the level.

A uniform ``:linitial_refine`` build. The spec's M3 holds as inferred that
such a build is not counted in the solver's levels. The control builds the
deck once with the key on, last, and reads the count, the levels and one
element's width, or what the build throws. On the first run, 2026-12-23, the
build threw in the mesh reader on both meshes (``mesh.jl`` line 2072 at the
pin: the uniformly refined model has no field ``non_conforming_glue``), so
on this deck the key gives no mesh at all. C10 was restated to that before
the second run.

For every walk the control also solves one remesh interval from the sampled
field, on a copy, by the glue's one form of ``solve`` written out here
(bridge roadmap B6.1). The run is never written.

The sets are bridge B7.1's nine, as (xc, yc, sx, sy, A, hat). All nine are
walked at level 1, and ``default`` and ``hat`` at levels 2 and 3 too:
thirteen walks.

The expectations, written before the first run:

    C1   L rounds of all REFINE from a level-0 reset give the base count
         times 4 to the L, every element at level L, at time 0, with no
         topology finding
    C2   after the last round the held parameters' ``qp.qn`` is, bit for
         bit, a fresh ``initialize`` on the run's mesh and the control's
         pulse at the mesh's nodes
    C3   numpy's pulse is within 4e-15 * max(1, |A|) of it at every node
    C4   the run's solution is not that field: the two differ by more than
         1e-6 at some node
    C5   the problem the run holds starts from the run's own vector
    C6   for ``default`` and ``hat`` the transferred field's global true
         error at time 0 is the base mesh's, to 1e-5 relative, at every level
    C7   for ``default`` and ``hat`` the sampled field's global true error
         falls at every level, from the base mesh's
    C8   every control solve from the sampled field returns Success on the
         span's end by bits, in 20 * 2^L steps, with a finite state, and
         leaves the run's vector as it was
    C9   the first reset has bridge B7.1's digest of the default pulse, and
         a last reset at level 0, after every walk, has it too
    C10  a build with ``:linitial_refine`` on and ``:init_refine_lvl`` 1 does
         not complete on this deck: the mesh reader throws, naming
         ``non_conforming_glue``, and the two keys are afterward what they
         were (restated 2026-12-23 after the first run, which had expected
         four times the base count with every solver level 0)

Lines, tab-separated:

    fact     label, the element count, the levels, the time, the epoch
    base     set, the six numbers, the base mesh's global true error
    field    set, level, the sampled field's digest, the transferred
             field's, their largest difference, numpy's distance, the
             sampled field's least and largest value
    same     set, level, whether the held field is the fresh one, whether it
             is the control's pulse, whether the problem holds the run's
             vector
    mass     set, level, the mass of the sampled field
    solve    set, level, the return code, the steps, the end time, the
             end's digest
    te       set, level, the sampled field's global true error, the
             transferred field's
    m3       what the uniform build read, or what it threw, and whether the
             two keys are what they were
    expect   the ten expectations
    record   everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b72_controls.py --mesh periodic --cases /path/to/cases
"""

import argparse
import math
import os
import sys
import time

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file and git's blob hash of it.
TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# Base steps per interval: the deck's own.
FREQ = 20
# The digest of the default pulse on the base mesh, from bridge B7.1's
# control (JEXPRESSO_RUN_RECIPES.md section 8.44, the reference values).
PULSE_PINS = {"periodic": "e9596af8e9ae9b95", "walled": "0423fbff3cc31be2"}

# The control's copy of the case: bridge B7.1's nine sets of the pulse's six
# numbers, and the velocity of user_flux.jl.
NAMES = ("xc", "yc", "sx", "sy", "A", "hat")
SETS = {
    "default": (0.0, 8.0, 1.0, 1.0, 1.0, 0.0),
    "center": (-2.5, 13.0, 1.0, 1.0, 1.0, 0.0),
    "widths": (0.0, 8.0, 0.75, 1.5, 1.0, 0.0),
    "double": (0.0, 8.0, 1.0, 1.0, 2.0, 0.0),
    "negative": (0.0, 8.0, 1.0, 1.0, -1.0, 0.0),
    "hat": (0.0, 8.0, 1.0, 1.0, 1.0, 1.0),
    "mixed": (1.25, 4.0, 1.5, 0.75, 0.5, 0.5),
    "low": (-5.0, 0.0, 0.5, 0.5, -2.0, 0.0),
    "high": (5.0, 20.0, 2.0, 2.0, 2.0, 1.0),
}
LEVELS = (1, 2, 3)
# The sets walked at every level. The others are walked at level 1 alone.
EVERY_LEVEL = ("default", "hat")
WALKS = len(SETS) + len(EVERY_LEVEL) * (len(LEVELS) - 1)
# How many widths from its center a term of the pulse is summed to, on a
# periodic axis (bridge B7.1's control).
IMAGE_REACH = 8.6
# The Gauss points a side of the true error's rule: the glue's.
GAUSS_POINTS = 16
# The level of the uniform build.
UNIFORM_LEVEL = 1

# Declared before the first run.
NUMPY_BOUND = 4.0e-15
APART_BOUND = 1.0e-6
TRANSFER_BOUND = 1.0e-5
# What the uniform build's error names (restated after the first run).
UNIFORM_THROWS = "non_conforming_glue"

# The control's own Julia lines, evaluated once in Julia's Main. They name the
# solver through the glue's binding of it. Of the glue they call reads that
# take arrays, a build or the parameters (`solution_values`,
# `solution_masses`, `solver_nodes`, `solver_mass_matrix`), the reach
# `solver_initialize` and `build_mesh`, none of which B7.2 changes. Every
# solve here works on the parameters the run holds and on a vector of the
# control's own.
JULIA = r'''
module B72Control
using JexpressoGlue
using SHA
const G = JexpressoGlue
const J = JexpressoGlue.Jexpresso

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
mesh_of(run) = run.prob.p.mesh
node_count(run) = Int(mesh_of(run).npoin)

"The pulse of six numbers at one point, in the case's own order of operations."
function pulse(p, x, y, lo, hi, wraps)
    ex, rx = axis_sums(x, p.xc, p.sx, lo[1], hi[1], wraps[1])
    ey, ry = axis_sums(y, p.yc, p.sy, lo[2], hi[2], wraps[2])
    return p.A*ex*ey - p.A*p.hat*(rx*ey + ex*ry)
end

"""
One coordinate's two factors of the initial condition at `s`: exp(-X^2) and
X^2 * exp(-X^2), X the distance from `center` in widths. On an axis that
wraps each is summed over the pulse's images, in the order the case sums
them (bridge B7.4). On a walled axis each is the pulse's alone.
"""
function axis_sums(s, center, width, lo, hi, wraps)
    if !wraps
        X2 = ((s - center)/width)^2
        return exp(-X2), X2*exp(-X2)
    end
    extent = hi - lo
    moved = lo + mod(center - lo, extent) - center
    count = max(1, ceil(Int, width*8.6/extent))
    bell = 0.0
    ring = 0.0
    for k in -count:count
        X2 = ((s - moved - k*extent - center)/width)^2
        bell += exp(-X2)
        ring += X2*exp(-X2)
    end
    return bell, ring
end

"The pulse at every node of the run's mesh, as a solution vector, read as the case's initialize reads the nodes."
function pulse_vector(run, xc, yc, sx, sy, A, hat)
    p = (xc = Float64(xc), yc = Float64(yc), sx = Float64(sx), sy = Float64(sy), A = Float64(A),
         hat = Float64(hat))
    mesh = mesh_of(run)
    u = zeros(Float64, node_count(run))
    state = G.mesh_state(run)
    lo, hi, wraps = state.domain_lo, state.domain_hi, state.periodic
    for e in 1:Int(mesh.nelem), j in 1:Int(mesh.ngl), i in 1:Int(mesh.ngl)
        ip = mesh.connijk[e, i, j]
        u[ip] = pulse(p, mesh.x[ip], mesh.y[ip], lo, hi, wraps)
    end
    return u
end

"What the held parameters carry as the initial condition: the first variable's column of `qp.qn`."
function held_ic(run)
    q = run.prob.p.qp.qn
    return Float64[q[ip, 1] for ip in 1:node_count(run)]
end

"The case's `initialize`, called again on the run's mesh: the first variable's column of its `qn`."
function fresh_ic(run)
    case = run.built.case
    qp = G.solver_initialize(mesh_of(run), case.inputs, case.output_dir)
    return Float64[qp.qn[ip, 1] for ip in 1:node_count(run)]
end

run_digest(run) = digest(run.u)
is_run_state(run, u) = same_bits(u, run.u)
"The largest difference between a vector and the run's solution."
apart(run, u) = maximum(abs.(u .- run.u))
holds_run_vector(run) = run.prob.u0 === run.u

"The x and the y of every node, element by element, the second index along x."
function nodes(run)
    mesh = mesh_of(run)
    n, g = Int(mesh.nelem), Int(mesh.ngl)
    xs = Array{Float64}(undef, n, g, g)
    ys = Array{Float64}(undef, n, g, g)
    for e in 1:n, j in 1:g, i in 1:g
        ip = mesh.connijk[e, i, j]
        xs[e, i, j] = mesh.x[ip]
        ys[e, i, j] = mesh.y[ip]
    end
    return xs, ys
end

"A solution vector element by element, the second index along x."
values_of(run, u) = G.solution_values(u, mesh_of(run), 1)[:, :, :, 1]
run_values(run) = values_of(run, run.u)

lgl_nodes(run) = copy(G.solver_nodes(run.built.sem))
mass_of(run, u) = G.solution_masses(u, G.solver_mass_matrix(run.prob.p), 1)[1]

"One remesh interval from `u0` on the run's parameters, by the glue's one form of `solve`, written out here."
function interval_from(run, u0)
    inp = run.built.case.inputs
    span = [run.time, run.time + inp[:amr_freq] * inp[:Δt]]
    prob = Base.invokelatest(J.ODEProblem, J.rhs!, copy(u0), span, run.prob.p)
    dt = Float32(inp[:Δt] / (2.0^Int(maximum(mesh_of(run).ad_lvl; init=0))))
    finite(dt_, u_, p_, t_) = !all(isfinite, u_)
    sol = Base.invokelatest(J.solve, prob, inp[:ode_solver]; dt=dt, callback=nothing,
        tstops=inp[:diagnostics_at_times], save_everystep=false, adaptive=inp[:ode_adaptive_solver],
        unstable_check=finite, saveat=[])
    u = sol.u[end]
    return (retcode = string(sol.retcode), steps = Int(sol.stats.naccept),
            t_end = repr(Float64(sol.t[end])), on_end = Float64(sol.t[end]) === Float64(span[2]),
            finite = all(isfinite, u), digest = all(isfinite, u) ? digest(u) : "-")
end

"The two keys of a uniform initial refinement, as text."
refine_keys(case) = repr((get(case.inputs, :linitial_refine, false), get(case.inputs, :init_refine_lvl, 0)))

"""
Build the loaded case's mesh once with `:linitial_refine` on, and read the
element count, how many of the solver's levels are 0 and the first element's
width on x. The two keys are put back whatever happens.
"""
function uniform_build(case, level)
    inp = case.inputs
    kept = (get(inp, :linitial_refine, false), get(inp, :init_refine_lvl, 0))
    inp[:linitial_refine] = true
    inp[:init_refine_lvl] = Int(level)
    try
        mesh = G.build_mesh(case).sem.mesh
        g = Int(mesh.ngl)
        width = abs(mesh.x[mesh.connijk[1, g, 1]] - mesh.x[mesh.connijk[1, 1, 1]])
        return (n = Int(mesh.nelem), levels = length(mesh.ad_lvl), at_zero = count(==(0), mesh.ad_lvl),
                width = Float64(width))
    finally
        inp[:linitial_refine] = kept[1]
        inp[:init_refine_lvl] = kept[2]
    end
end
end
'''
HELPERS = ("pulse_vector", "held_ic", "fresh_ic", "run_digest", "is_run_state", "apart", "holds_run_vector",
           "digest", "same_bits", "nodes", "values_of", "run_values", "lgl_nodes", "mass_of", "interval_from",
           "uniform_build", "refine_keys")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def image_count(width, extent):
    """Images summed on each side of the nearest one, and at least 1."""
    return max(1, math.ceil(width * IMAGE_REACH / extent))


def axis_factors(np, s, center, width, lo, hi, wraps):
    """One coordinate's two factors of the exact solution at time 0, at the points s.

    The first is exp(-X^2) and the second X^2 * exp(-X^2), X the distance
    from the center in widths. On an axis that wraps each is summed over the
    images of the pulse, its center wrapped into the domain. On a walled
    axis each is the pulse's alone.
    """
    if not wraps:
        squares = [((s - center) / width) ** 2]
    else:
        extent = hi - lo
        moved = lo + math.fmod(math.fmod(center - lo, extent) + extent, extent) - center
        count = image_count(width, extent)
        squares = [(((s - moved - k * extent) - center) / width) ** 2 for k in range(-count, count + 1)]
    return sum(np.exp(-q) for q in squares), sum(q * np.exp(-q) for q in squares)


def pulse_values(np, numbers, xs, ys, lo, hi, periodic):
    """The initial condition of six numbers at the points (xs, ys).

    On a mesh with no periodic axis it is the pulse alone, in the form this
    control has computed it since it was written. Otherwise each factor is
    summed over the pulse's images on the axes that wrap (bridge B7.4).
    """
    xc, yc, sx, sy, amplitude, hat = numbers
    if not (periodic[0] or periodic[1]):
        qx, qy = ((xs - xc) / sx) ** 2, ((ys - yc) / sy) ** 2
        return amplitude * (1.0 - hat * (qx + qy)) * np.exp(-qx) * np.exp(-qy)
    gx, hat_x = axis_factors(np, xs, xc, sx, lo[0], hi[0], periodic[0])
    gy, hat_y = axis_factors(np, ys, yc, sy, lo[1], hi[1], periodic[1])
    return amplitude * gx * gy - amplitude * hat * (hat_x * gy + gx * hat_y)


def lagrange_lift(np, nodes, points):
    """Row g holds every Lagrange polynomial of the nodes at points[g]."""
    out = np.ones((len(points), len(nodes)))
    for a, xa in enumerate(nodes):
        for b, xb in enumerate(nodes):
            if a != b:
                out[:, a] *= (points - xb) / (xa - xb)
    return out


def global_true_error(np, values, numbers, geometry):
    """The L2 norm over the mesh of the elements' polynomials less the exact solution at time 0."""
    xc, yc, sx, sy, amplitude, hat = numbers
    xlo, hx, ylo, hy, lo, hi, periodic, lift, points, weights = geometry
    total = 0.0
    for e in range(len(hx)):
        px = xlo[e] + (points + 1.0) / 2.0 * hx[e]
        py = ylo[e] + (points + 1.0) / 2.0 * hy[e]
        gx, hat_x = axis_factors(np, px, xc, sx, lo[0], hi[0], periodic[0])
        gy, hat_y = axis_factors(np, py, yc, sy, lo[1], hi[1], periodic[1])
        exact = amplitude * (np.outer(gx, gy) - hat * (np.outer(hat_x, gy) + np.outer(gx, hat_y)))
        difference = lift @ values[e] @ lift.T - exact
        total += hx[e] * hy[e] / 4.0 * float(weights @ (difference**2) @ weights)
    return math.sqrt(total)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    pin = PULSE_PINS[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2

    # The deck reads this from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "unset"))

    # Julia first, before numpy: the session module imports neither.
    from backends.jexpresso import session

    start = time.perf_counter()
    try:
        jl = session.start_julia()
    except RuntimeError as error:
        line("refused", "start_julia", error)
        return 2
    line("record", "juliacall_up_s", round(time.perf_counter() - start, 2))

    import numpy as np

    from backends.jexpresso.backend import JexpressoBackend
    from contract.checks import topology_violations

    line("record", "numpy", np.__version__)

    read = {"base": {}, "walks": {}}  # what the expectations are judged from

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B72Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        published = tuple(adapter.describe().ic_params)
        line("record", "published", *published)

        def ic_of(numbers):
            return {name: value for name, value in zip(NAMES, numbers, strict=True) if name in published}

        def fact(label, state):
            line("fact", label, "n", state.n_active, "levels", np.bincount(state.level, minlength=4).tolist(),
                 "time", repr(state.time), "epoch", state.mesh_epoch)

        # --- The first reset: the base mesh and the default pulse -------------
        state = adapter.reset(ic_of(SETS["default"]), FREQ, 0)
        fact("first", state)
        run = adapter._run
        read["base_n"] = int(state.n_active)
        read["base_width"] = float(state.h[0, 0])
        read["first_digest"] = str(j["run_digest"](run))
        line("record", "first_digest", read["first_digest"], "base_width", repr(read["base_width"]))
        points, weights = np.polynomial.legendre.leggauss(GAUSS_POINTS)
        lift = lagrange_lift(np, np.array(j["lgl_nodes"](run)), points)

        def geometry_of(run, state):
            xs, ys = (np.array(a) for a in j["nodes"](run))
            return xs, ys, (xs[:, 0, 0], xs[:, -1, 0] - xs[:, 0, 0], ys[:, 0, 0], ys[:, 0, -1] - ys[:, 0, 0],
                            np.array(state.domain_lo), np.array(state.domain_hi), np.array(state.periodic),
                            lift, points, weights)

        # --- The thirteen walks -------------------------------------------------
        for level in LEVELS:
            for name, numbers in SETS.items():
                if level > 1 and name not in EVERY_LEVEL:
                    continue
                state = adapter.reset(ic_of(numbers), FREQ, 0)
                run = adapter._run
                if name not in read["base"]:
                    _, _, geometry = geometry_of(run, state)
                    read["base"][name] = global_true_error(np, np.array(j["run_values"](run)), numbers, geometry)
                    line("base", name, *(repr(v) for v in numbers), repr(read["base"][name]))
                for _ in range(level):
                    state, _ = adapter.apply_marks(np.ones(state.n_active, dtype=np.int8))
                fact(f"{name}_{level}", state)
                found = {
                    "n": int(state.n_active),
                    "at_level": bool((np.asarray(state.level) == level).all()),
                    "time": float(state.time),
                    "findings": list(topology_violations(state)),
                }

                # The three readings of the sampled field, before anything is solved.
                held = j["held_ic"](run)
                fresh = j["fresh_ic"](run)
                pulse = j["pulse_vector"](run, *numbers)
                found["held_is_fresh"] = bool(j["same_bits"](held, fresh))
                found["held_is_pulse"] = bool(j["same_bits"](held, pulse))
                found["holds_vector"] = bool(j["holds_run_vector"](run))
                found["apart"] = float(j["apart"](run, held))
                line("same", name, level, found["held_is_fresh"], found["held_is_pulse"], found["holds_vector"])

                xs, ys, geometry = geometry_of(run, state)
                held_values = np.array(j["values_of"](run, held))
                found["distance"] = float(np.abs(pulse_values(np, numbers, xs, ys, *geometry[4:7]) - held_values).max())
                found["bound"] = NUMPY_BOUND * max(1.0, abs(numbers[4]))
                before = str(j["run_digest"](run))
                line("field", name, level, str(j["digest"](held)), before, repr(found["apart"]),
                     repr(found["distance"]), repr(float(held_values.min())), repr(float(held_values.max())))
                line("mass", name, level, repr(float(j["mass_of"](run, held))))

                found["sampled"] = global_true_error(np, held_values, numbers, geometry)
                found["transferred"] = global_true_error(np, np.array(j["run_values"](run)), numbers, geometry)
                line("te", name, level, repr(found["sampled"]), repr(found["transferred"]))

                end = j["interval_from"](run, held)
                found["solve"] = {"retcode": str(end.retcode), "steps": int(end.steps), "t_end": str(end.t_end),
                                  "on_end": bool(end.on_end), "finite": bool(end.finite), "digest": str(end.digest)}
                found["run_kept"] = str(j["run_digest"](run)) == before
                line("solve", name, level, found["solve"]["retcode"], found["solve"]["steps"],
                     found["solve"]["t_end"], found["solve"]["digest"])
                read["walks"][(name, level)] = found

        # --- A last reset at level 0 ----------------------------------------------
        state = adapter.reset(ic_of(SETS["default"]), FREQ, 0)
        fact("last", state)
        read["last_digest"] = str(j["run_digest"](adapter._run))
        line("record", "last_digest", read["last_digest"])

        # --- The uniform build, last: nothing follows it ---------------------------
        keys_before = str(j["refine_keys"](adapter._case))
        try:
            built = j["uniform_build"](adapter._case, UNIFORM_LEVEL)
            read["m3"] = {"n": int(built.n), "levels": int(built.levels), "at_zero": int(built.at_zero),
                          "width": float(built.width)}
            line("m3", "built", "n", read["m3"]["n"], "levels", read["m3"]["levels"],
                 "at_zero", read["m3"]["at_zero"], "width", repr(read["m3"]["width"]))
        except Exception as error:  # a Julia error arrives as juliacall.JuliaError
            read["m3_error"] = " | ".join(str(error).splitlines()[:2])
            line("m3", "threw", read["m3_error"])
        read["m3_keys_kept"] = str(j["refine_keys"](adapter._case)) == keys_before
        line("m3", "keys", keys_before, "kept", read["m3_keys_kept"])

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The ten expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    walks, base = read["walks"], read["base"]
    whole = len(walks) == WALKS
    base_n = read.get("base_n", 0)

    def failing(test):
        """The walks that do not pass a test, as set_level names."""
        return [f"{name}_{level}" for (name, level), found in walks.items() if not test(level, found)]

    wrong = failing(lambda level, f: f["n"] == base_n * 4**level and f["at_level"] and f["time"] == 0.0
                    and f["findings"] == [])
    expect("C1_all_refine_rounds_give_a_uniform_mesh_at_the_level", whole and not wrong, "walks", len(walks),
           "wrong", wrong, "counts", sorted({f["n"] for f in walks.values()}))

    wrong = failing(lambda level, f: f["held_is_fresh"] and f["held_is_pulse"])
    expect("C2_the_held_parameters_carry_the_initial_condition_sampled_on_the_refined_mesh", whole and not wrong,
           "wrong", wrong)

    wrong = failing(lambda level, f: f["distance"] <= f["bound"])
    expect("C3_numpy_agrees_with_the_sampled_field", whole and not wrong, "wrong", wrong,
           "largest", repr(max((f["distance"] for f in walks.values()), default=None)))

    wrong = failing(lambda level, f: f["apart"] > APART_BOUND)
    expect("C4_the_runs_solution_is_the_transferred_field_and_not_the_sampled_one", whole and not wrong,
           "wrong", wrong, "least", repr(min((f["apart"] for f in walks.values()), default=None)))

    wrong = failing(lambda level, f: f["holds_vector"])
    expect("C5_the_problem_starts_from_the_runs_own_vector", whole and not wrong, "wrong", wrong)

    wrong, moves = [], []
    for name in EVERY_LEVEL:
        for level in LEVELS:
            found = walks.get((name, level))
            if found is None or name not in base:
                wrong.append(f"{name}_{level}")
                continue
            move = abs(found["transferred"] - base[name]) / base[name]
            moves.append(move)
            if not move <= TRANSFER_BOUND:
                wrong.append(f"{name}_{level}")
    expect("C6_a_refine_leaves_the_transferred_fields_true_error_where_it_was", not wrong, "wrong", wrong,
           "largest_move", repr(max(moves, default=None)))

    wrong, chains = [], {}
    for name in EVERY_LEVEL:
        chain = [base.get(name)] + [walks.get((name, level), {}).get("sampled") for level in LEVELS]
        chains[name] = [repr(v) for v in chain]
        if None in chain or not all(chain[k + 1] < chain[k] for k in range(len(chain) - 1)):
            wrong.append(name)
    expect("C7_the_sampled_fields_true_error_falls_at_every_level", not wrong, "wrong", wrong, "chains", chains)

    wrong = failing(lambda level, f: f["solve"]["retcode"] == "Success" and f["solve"]["on_end"]
                    and f["solve"]["finite"] and f["solve"]["steps"] == FREQ * 2**level and f["run_kept"])
    expect("C8_every_control_solve_from_the_sampled_field_runs_whole", whole and not wrong, "wrong", wrong)

    ok = read.get("first_digest") == pin and read.get("last_digest") == pin
    expect("C9_the_first_and_the_last_reset_have_b71s_default_pulse", ok, "first", read.get("first_digest"),
           "last", read.get("last_digest"), "pin", pin)

    ok = ("m3" not in read and UNIFORM_THROWS in read.get("m3_error", "") and read.get("m3_keys_kept") is True)
    expect("C10_a_uniform_initial_refine_does_not_build_on_this_deck", ok, "read", read.get("m3"),
           "threw", read.get("m3_error"), "keys_kept", read.get("m3_keys_kept"))

    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

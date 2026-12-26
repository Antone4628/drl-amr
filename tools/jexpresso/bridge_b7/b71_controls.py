"""Bridge B7.1, the control: the pulse as six numbers, and a key the solver does not know.

Run before any production change, and written so that it reads the same
after B7.1 is built. It builds one ``JexpressoBackend`` on the bridge's own
case. Every reset hands the adapter this file's copy of the present pulse for
each name ``describe()`` publishes: none today, six once B7.1 is built.

It reads three things.

The pulse. The case's initial condition is the Gaussian
``A * exp(-X^2) * exp(-Y^2)``, with ``X = (x - xc)/sx`` and ``Y = (y - yc)/sy``.
B7.1 gives it a sixth number, ``hat``, and makes it
``A * (1 - hat * (X^2 + Y^2)) * exp(-X^2) * exp(-Y^2)``: the Gaussian at 0 and
the 2D Mexican hat at 1, which is below zero outside the ellipse
``X^2 + Y^2 = 1`` and has no mass on the plane. It is written as three terms
that are each a product of one function of x and one of y, so that the exact
solution on a periodic domain is still made of sums over images along each
axis. The control's Julia lines compute it from six numbers at the mesh's own
nodes, for nine sets of them, and its numpy lines compute it again. For each set the control also
solves one remesh interval from its pulse, on a copy, by the glue's one form
of ``solve`` written out here (bridge roadmap B6.1), and reads the true error
of the start and of the end in numpy: the exact solution, the 16-point Gauss
rule and the norm are this file's. No function of the glue computes any of
it, and the run is never written.

A key. A key of the control's own is written to the inputs, and a reset, an
interval, a round and another reset follow. The key is one no code reads,
before B7.1 or after it.

The solver's module. The case's files are included into the solver's module,
where ``inputs`` is a global. A function of the control's, included there the
same way, reads the control's key from that global.

Read 2026-12-22 at the pin ``0d48a80d1``: no line under the solver's ``src``
matches ``keys(inputs)``, ``pairs(inputs)`` or ``in inputs``
(``~/projects/jx/reads/0d48a80d1/b71_inputs_walks.txt``, empty).

The sets, as (xc, yc, sx, sy, A, hat):

    default  the present pulse
    center   the center moved
    widths   the two widths moved, apart
    double   the amplitude doubled
    negative the amplitude negated: the present pulse below zero everywhere
    hat      the Mexican hat on the present pulse's center and widths
    mixed    all six moved
    low      every parameter at the low end of B7.1's starting bounds, the
             amplitude at -2
    high     every parameter at the high end, which needs two images a side on x

The expectations, written before the first run:

    K1   after a reset the solution vector is the control's pulse of the
         default set, whose hat is 0, bit for bit at every node, and the middle of the domain
         on x is 0.0 by bits
    K2   numpy's pulse is within 4e-15 * max(1, |A|) of the control's Julia
         pulse at every node, for every set
    K3   the public interval from the base state ends on bridge B6.1's digest,
         and so does the control's own solve from the default pulse
    K4   numpy's true error is the glue's: for the default set the larger of
         the start's and the end's, element by element, is within 1e-10 of
         the largest of what the public verb returns as ``true_error`` at a
         cadence past the step count
    K5   every control solve returns Success on the span's end by bits, in 20
         steps, with a finite state
    K6   the amplitude doubled doubles the pulse at every node and its mass,
         by bits
    K7   the ``inputs`` of the solver's module is the loaded case's own, and
         a function included into that module reads a key written through
         the case
    K8   with the control's key in the inputs, a reset gives the state arrays
         and the solution it gave without, and the interval ends on the same
         digest
    K9   the key is held, with its value, after the reset, after the
         interval, after a round and after another reset; after the reset
         and the interval no other input has moved; after the round the
         inputs that moved are among lrestart and lrestart_amr, which the
         glue's adapt writes
    K10  with the key taken out, a last reset gives the first reset's
         solution, and the inputs are as they were but for those two
    K11  the hat set's pulse is below zero at some nodes and above it at
         others, and no lower than -exp(-2) of its amplitude
    K12  the amplitude negated negates the pulse at every node, its mass and
         the state its interval ends on, by bits: nothing in the solve reads
         the solution's sign

Lines, tab-separated:

    fact     label, the element count, the levels, the time, the epoch
    pulse    set, the six numbers, the pulse's digest, its least and its
             largest value, numpy's distance from it
    solve    set, the return code, the steps, the end time, the end's digest
    te       set, t0 or t1, the global true error, then every element's
    mass     set, the mass of the pulse
    key      stage, whether the key is held with its value
    moved    stage, the inputs that moved since the first reset
    expect   the twelve expectations
    record   everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b71_controls.py --mesh periodic --cases /path/to/cases
"""

import argparse
import hashlib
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
# The digest of the state one interval from the base mesh ends on, from bridge
# B6.1's control (the B6 explanation file, B6.1, beat 1, section 5).
PINS = {"periodic": "c9b3c231c9fb66b0", "walled": "1547b6a21487faf0"}

# The control's copy of the case: the pulse of initialize.jl, with xc the
# middle of the domain on x written as a number and the hat's weight 0, and
# the velocity of user_flux.jl.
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
PULSE = dict(zip(NAMES, SETS["default"], strict=True))
VELOCITY = (0.5, 1.0)
# How many widths from its center a term of the pulse is summed to, on a
# periodic axis: past 8.6 widths both exp(-X^2) and X^2 * exp(-X^2) are below
# 1e-30. The case's own count today comes from 8.31 widths, for the first of
# the two alone; on the present pulse both give one image a side.
IMAGE_REACH = 8.6
# The Gauss points a side of the true error's rule: the glue's.
GAUSS_POINTS = 16
# A cadence past any interval's step count: two samples, the interval's ends.
ENDS_ONLY = 10**6

# Declared before the first run.
NUMPY_BOUND = 4.0e-15
TRUE_ERROR_BOUND = 1.0e-10
ADAPT_WRITES = {"lrestart", "lrestart_amr"}

# The control's own Julia lines, evaluated once in Julia's Main. They name the
# solver through the glue's binding of it. Of the glue they call three reads
# that take arrays or a build (`solution_values`, `solution_masses`,
# `solver_nodes`), one read of the parameters (`solver_mass_matrix`) and
# `solver_value`, none of which B7.1 changes. Every solve here works on the
# parameters the run holds and on a vector of the control's own.
JULIA = r'''
module B71Control
using JexpressoGlue
using SHA
const G = JexpressoGlue
const J = JexpressoGlue.Jexpresso
const KEY = :b71_control_key
const VALUE = (a = 1.5, b = -2.0)

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
mesh_of(run) = run.prob.p.mesh

"""
The pulse of six numbers at one point. Its first term is the case's own
Gaussian in the case's own order of operations, and with `hat` at 0 the
second is a zero taken from it, which leaves its bits.
"""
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
    u = zeros(Float64, length(run.u))
    state = G.mesh_state(run)
    lo, hi, wraps = state.domain_lo, state.domain_hi, state.periodic
    for e in 1:Int(mesh.nelem), j in 1:Int(mesh.ngl), i in 1:Int(mesh.ngl)
        ip = mesh.connijk[e, i, j]
        u[ip] = pulse(p, mesh.x[ip], mesh.y[ip], lo, hi, wraps)
    end
    return u
end

"The middle of the domain on x, as the case's initialize computes it today."
middle_x(run) = (maximum(mesh_of(run).x) + minimum(mesh_of(run).x))/2

is_run_state(run, u) = same_bits(u, run.u)
run_digest(run) = digest(run.u)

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

lgl_nodes(run) = copy(G.solver_nodes(run.built.sem))
mass_of(run, u) = G.solution_masses(u, G.solver_mass_matrix(run.prob.p), 1)[1]
doubled(a, b) = same_bits(a, 2.0 .* b)
negated(a, b) = same_bits(a, -b)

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
    return (u = u, retcode = string(sol.retcode), steps = Int(sol.stats.naccept),
            t_end = repr(Float64(sol.t[end])), on_end = Float64(sol.t[end]) === Float64(span[2]),
            finite = all(isfinite, u), digest = all(isfinite, u) ? digest(u) : "-")
end

"A copy of the inputs, value by value, to compare with later."
function keep_inputs(case)
    kept = Dict{Any,Any}()
    for (k, v) in case.inputs
        kept[k] = try deepcopy(v) catch; v end
    end
    return kept
end

"The inputs that are not what `kept` holds, by name, the control's key left out."
function moved_inputs(case, kept)
    moved = String[]
    for k in union(collect(keys(case.inputs)), collect(keys(kept)))
        k === KEY && continue
        if !(haskey(case.inputs, k) && haskey(kept, k))
            push!(moved, string(k))
            continue
        end
        a, b = case.inputs[k], kept[k]
        (a === b || isequal(a, b) || repr(a) == repr(b)) || push!(moved, string(k))
    end
    return join(sort(moved), " ")
end

count_inputs(case) = length(case.inputs)
plant_key(case) = (case.inputs[KEY] = VALUE; nothing)
drop_key(case) = (delete!(case.inputs, KEY); nothing)
key_held(case) = haskey(case.inputs, KEY) && case.inputs[KEY] === VALUE

"Whether the solver's module holds the loaded case's inputs as its global `inputs`."
global_is_case(case) = G.solver_value(:inputs) === case.inputs

"Include into the solver's module, as a case's file is, a function that reads the control's key from that global."
define_peek() = (Base.include_string(J, "b71_control_peek() = get(inputs, :b71_control_key, nothing)"); nothing)
peek_reads_key() = Base.invokelatest(G.solver_value(:b71_control_peek)) === VALUE
end
'''
HELPERS = ("pulse_vector", "middle_x", "is_run_state", "run_digest", "digest", "nodes", "values_of", "lgl_nodes",
           "mass_of", "doubled", "negated", "interval_from", "keep_inputs", "moved_inputs", "count_inputs", "plant_key",
           "drop_key", "key_held", "global_is_case", "define_peek", "peek_reads_key")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def image_count(width, extent):
    """Images summed on each side of the nearest one, and at least 1."""
    return max(1, math.ceil(width * IMAGE_REACH / extent))


def axis_factors(np, s, center, width, shift, lo, hi, wraps):
    """One coordinate's two factors of the exact solution at the points s.

    The first is exp(-X^2) and the second X^2 * exp(-X^2), X the distance
    from the carried center in widths. On an axis that wraps each is summed
    over the images of the pulse, its carried center wrapped into the domain.
    On a walled axis each is the carried pulse's alone.
    """
    if not wraps:
        squares = [(((s - shift) - center) / width) ** 2]
    else:
        extent = hi - lo
        moved = lo + math.fmod(math.fmod(center + shift - lo, extent) + extent, extent) - center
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
    gx, hat_x = axis_factors(np, xs, xc, sx, 0.0, lo[0], hi[0], periodic[0])
    gy, hat_y = axis_factors(np, ys, yc, sy, 0.0, lo[1], hi[1], periodic[1])
    return amplitude * gx * gy - amplitude * hat * (hat_x * gy + gx * hat_y)


def lagrange_lift(np, nodes, points):
    """Row g holds every Lagrange polynomial of the nodes at points[g]."""
    out = np.ones((len(points), len(nodes)))
    for a, xa in enumerate(nodes):
        for b, xb in enumerate(nodes):
            if a != b:
                out[:, a] *= (points - xb) / (xa - xb)
    return out


def true_error(np, values, numbers, t, geometry):
    """Each element's L2 norm of its polynomial less the exact solution at time t."""
    xc, yc, sx, sy, amplitude, hat = numbers
    xlo, hx, ylo, hy, lo, hi, periodic, lift, points, weights = geometry
    out = np.empty(len(hx))
    for e in range(len(hx)):
        px = xlo[e] + (points + 1.0) / 2.0 * hx[e]
        py = ylo[e] + (points + 1.0) / 2.0 * hy[e]
        gx, hat_x = axis_factors(np, px, xc, sx, VELOCITY[0] * t, lo[0], hi[0], periodic[0])
        gy, hat_y = axis_factors(np, py, yc, sy, VELOCITY[1] * t, lo[1], hi[1], periodic[1])
        exact = amplitude * (np.outer(gx, gy) - hat * (np.outer(hat_x, gy) + np.outer(gx, hat_y)))
        difference = lift @ values[e] @ lift.T - exact
        out[e] = math.sqrt(hx[e] * hy[e] / 4.0 * float(weights @ (difference**2) @ weights))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    pin = PINS[args.mesh]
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

    line("record", "numpy", np.__version__)

    read = {}  # what the expectations are judged from

    def signature(state):
        """One digest of the arrays of a state."""
        whole = hashlib.sha256()
        for name in ("level", "neighbors", "neighbor_wrap", "family", "can_refine", "can_coarsen", "centroid", "h"):
            whole.update(np.ascontiguousarray(getattr(state, name)).tobytes())
        return whole.hexdigest()[:16]

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B71Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        case = adapter._case
        published = tuple(adapter.describe().ic_params)
        line("record", "published", *published)
        ic = {name: PULSE[name] for name in published}

        def fact(label, state):
            line("fact", label, "n", state.n_active, "levels", np.bincount(state.level, minlength=4).tolist(),
                 "time", repr(state.time), "epoch", state.mesh_epoch)

        # --- The pulse: the first reset, and the public interval -------------
        state = adapter.reset(ic, FREQ, 0)
        fact("first", state)
        run = adapter._run
        read["first_signature"] = signature(state)
        read["first_digest"] = str(j["run_digest"](run))
        default = j["pulse_vector"](run, *SETS["default"])
        read["ic_is_pulse"] = bool(j["is_run_state"](run, default))
        read["middle_x"] = float(j["middle_x"](run))
        line("record", "middle_x", repr(read["middle_x"]))
        kept = j["keep_inputs"](case)
        read["inputs"] = int(j["count_inputs"](case))
        line("record", "inputs", read["inputs"])

        report = adapter.step_interval((), "scalar", ENDS_ONLY, aux=("true_error",))
        fact("first_interval", adapter.get_state())
        read["public_digest"] = str(j["run_digest"](adapter._run))
        read["public_steps"] = int(report.n_substeps)
        glue_error = np.array(report.aux.fields["true_error"][:, 0])
        line("record", "public_interval", "steps", report.n_substeps, "time", repr(report.time),
             "digest", read["public_digest"], "true_error_largest", repr(float(glue_error.max())))

        # --- The nine sets, each solved once from a reset state ---------------
        state = adapter.reset(ic, FREQ, 0)
        fact("sets", state)
        run = adapter._run
        xs, ys = (np.array(a) for a in j["nodes"](run))
        points, weights = np.polynomial.legendre.leggauss(GAUSS_POINTS)
        lift = lagrange_lift(np, np.array(j["lgl_nodes"](run)), points)
        geometry = (xs[:, 0, 0], xs[:, -1, 0] - xs[:, 0, 0], ys[:, 0, 0], ys[:, 0, -1] - ys[:, 0, 0],
                    np.array(state.domain_lo), np.array(state.domain_hi), np.array(state.periodic),
                    lift, points, weights)
        read["sets"] = {}
        vectors, ends = {}, {}
        for name, numbers in SETS.items():
            amplitude = numbers[4]
            u0 = j["pulse_vector"](run, *numbers)
            vectors[name] = u0
            julia_values = np.array(j["values_of"](run, u0))
            numpy_values = pulse_values(np, numbers, xs, ys, *geometry[4:7])
            distance = float(np.abs(numpy_values - julia_values).max())
            least, most = float(julia_values.min()), float(julia_values.max())
            line("pulse", name, *(repr(v) for v in numbers), str(j["digest"](u0)), repr(least), repr(most),
                 repr(distance))
            mass = float(j["mass_of"](run, u0))
            line("mass", name, repr(mass))
            end = j["interval_from"](run, u0)
            ends[name] = end.u
            solved = {"retcode": str(end.retcode), "steps": int(end.steps), "t_end": str(end.t_end),
                      "on_end": bool(end.on_end), "finite": bool(end.finite), "digest": str(end.digest)}
            line("solve", name, solved["retcode"], solved["steps"], solved["t_end"], solved["digest"])
            errors = {}
            if solved["finite"]:
                for label, values, t in (("t0", julia_values, 0.0),
                                         ("t1", np.array(j["values_of"](run, end.u)), float(solved["t_end"]))):
                    errors[label] = true_error(np, values, numbers, t, geometry)
                    line("te", name, label, repr(float(math.sqrt((errors[label] ** 2).sum()))),
                         *(repr(float(v)) for v in errors[label]))
            read["sets"][name] = {"distance": distance, "bound": NUMPY_BOUND * max(1.0, abs(amplitude)), "mass": mass,
                                  "solve": solved, "errors": errors, "least": least, "most": most}
        read["doubled_pulse"] = bool(j["doubled"](vectors["double"], vectors["default"]))
        read["negated_pulse"] = bool(j["negated"](vectors["negative"], vectors["default"]))
        read["negated_end"] = bool(j["negated"](ends["negative"], ends["default"]))
        read["sets_kept"] = bool(j["is_run_state"](run, default))
        both = read["sets"]["default"]["errors"]
        if both:
            read["true_error_distance"] = float(np.abs(np.maximum(both["t0"], both["t1"]) - glue_error).max())
            read["true_error_largest"] = float(glue_error.max())
            line("record", "true_error_distance", repr(read["true_error_distance"]))

        # --- The solver's module ----------------------------------------------
        read["global_is_case"] = bool(j["global_is_case"](case))
        j["define_peek"]()

        # --- A key the solver does not know -----------------------------------
        held, moved = {}, {}

        def stage(label):
            held[label] = bool(j["key_held"](case))
            moved[label] = str(j["moved_inputs"](case, kept)).split()
            line("key", label, held[label])
            line("moved", label, *moved[label])

        j["plant_key"](case)
        read["peek"] = bool(j["peek_reads_key"]())
        state = adapter.reset(ic, FREQ, 0)
        fact("key", state)
        read["key_signature"] = signature(state)
        read["key_digest"] = str(j["run_digest"](adapter._run))
        stage("reset")
        adapter.step_interval((), "scalar", 1)
        read["key_interval_digest"] = str(j["run_digest"](adapter._run))
        stage("interval")
        marks = np.zeros(adapter.get_state().n_active, dtype=np.int8)
        marks[0] = 1
        state, _ = adapter.apply_marks(marks)
        fact("key_round", state)
        stage("round")
        state = adapter.reset(ic, FREQ, 0)
        fact("key_again", state)
        read["key_again_digest"] = str(j["run_digest"](adapter._run))
        stage("again")
        read["held"], read["moved"] = held, moved

        # --- The key taken out --------------------------------------------------
        j["drop_key"](case)
        state = adapter.reset(ic, FREQ, 0)
        fact("last", state)
        read["last_digest"] = str(j["run_digest"](adapter._run))
        read["last_moved"] = str(j["moved_inputs"](case, kept)).split()
        read["last_inputs"] = int(j["count_inputs"](case))
        line("moved", "last", *read["last_moved"])
        line("record", "inputs_last", read["last_inputs"])

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The twelve expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    sets = read.get("sets", {})
    solves = {name: found["solve"] for name, found in sets.items()}

    ok = read.get("ic_is_pulse") is True and read.get("middle_x") == 0.0 and math.copysign(1.0, read["middle_x"]) > 0
    expect("K1_the_initial_condition_is_the_pulse_of_six_numbers_with_no_hat", ok, "bits", read.get("ic_is_pulse"),
           "middle_x", repr(read.get("middle_x")))

    wrong = [name for name, found in sets.items() if not found["distance"] <= found["bound"]]
    expect("K2_numpy_agrees_with_the_julia_pulse", len(sets) == len(SETS) and not wrong, "sets", len(sets),
           "wrong", wrong, "largest", repr(max((found["distance"] for found in sets.values()), default=None)))

    ok = (read.get("public_digest") == pin and read.get("public_steps") == FREQ
          and solves.get("default", {}).get("digest") == pin)
    expect("K3_an_interval_from_the_default_pulse_ends_on_b61s_digest", ok, "public", read.get("public_digest"),
           "control", solves.get("default", {}).get("digest"), "pin", pin)

    distance, largest = read.get("true_error_distance"), read.get("true_error_largest")
    ok = distance is not None and distance <= TRUE_ERROR_BOUND * largest
    expect("K4_numpys_true_error_is_the_glues", ok, "distance", repr(distance), "largest", repr(largest))

    wrong = [name for name, s in solves.items()
             if not (s["retcode"] == "Success" and s["on_end"] and s["finite"] and s["steps"] == FREQ)]
    ok = len(solves) == len(SETS) and not wrong and read.get("sets_kept") is True
    expect("K5_every_control_solve_runs_whole", ok, "solves", len(solves), "wrong", wrong,
           "run_kept", read.get("sets_kept"))

    one, two = (sets.get(name, {}).get("mass") for name in ("default", "double"))
    ok = read.get("doubled_pulse") is True and one is not None and two == 2.0 * one
    expect("K6_the_amplitude_doubled_doubles_the_pulse_and_its_mass", ok, "pulse", read.get("doubled_pulse"),
           "mass", repr(one), "doubled", repr(two))

    ok = read.get("global_is_case") is True and read.get("peek") is True
    expect("K7_the_solvers_module_holds_the_cases_inputs", ok, "global_is_case", read.get("global_is_case"),
           "peek", read.get("peek"))

    ok = (read.get("key_signature") is not None and read.get("key_signature") == read.get("first_signature")
          and read.get("key_digest") == read.get("first_digest") and read.get("key_interval_digest") == pin)
    expect("K8_a_key_the_solver_does_not_know_moves_nothing", ok, "arrays", read.get("key_signature"),
           read.get("first_signature"), "solution", read.get("key_digest"), read.get("first_digest"),
           "interval", read.get("key_interval_digest"))

    held, moved = read.get("held", {}), read.get("moved", {})
    ok = (len(held) == 4 and all(held.values()) and moved.get("reset") == [] and moved.get("interval") == []
          and set(moved.get("round", ["?"])) <= ADAPT_WRITES and set(moved.get("again", ["?"])) <= ADAPT_WRITES)
    expect("K9_the_key_is_held_and_no_other_input_moves", ok, "held", held, "moved", moved)

    ok = (read.get("last_digest") is not None and read.get("last_digest") == read.get("first_digest")
          and set(read.get("last_moved", ["?"])) <= ADAPT_WRITES
          and read.get("last_inputs") in (read.get("inputs"), read.get("inputs", 0) + 1))
    expect("K10_with_the_key_taken_out_the_first_reset_again", ok, "digest", read.get("last_digest"),
           read.get("first_digest"), "moved", read.get("last_moved"), "inputs", read.get("inputs"),
           read.get("last_inputs"))

    hat = sets.get("hat", {})
    floor = -math.exp(-2.0) * SETS["hat"][4]
    ok = bool(hat) and floor - 1.0e-12 <= hat["least"] < 0.0 < hat["most"]
    expect("K11_the_hat_is_below_zero_at_some_nodes", ok, "least", repr(hat.get("least")),
           "most", repr(hat.get("most")), "floor", repr(floor), "mass", repr(hat.get("mass")))

    one, minus = (sets.get(name, {}).get("mass") for name in ("default", "negative"))
    ok = (read.get("negated_pulse") is True and read.get("negated_end") is True and one is not None
          and minus == -one)
    expect("K12_the_amplitude_negated_negates_the_pulse_its_mass_and_its_interval", ok,
           "pulse", read.get("negated_pulse"), "end", read.get("negated_end"), "mass", repr(one), repr(minus))

    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

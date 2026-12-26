"""Bridge B6.4, the control: the true error of a run's solution, by the control's own arithmetic.

Run before any production change. It builds one ``JexpressoBackend`` on the
bridge's own case and brings the run to a state by the public ``apply_marks``
and ``step_interval``. At each state its Julia lines hand over the nodal
values, the node coordinates and each element's box, and everything else is
computed here in numpy: the exact solution, the quadrature and the norm. No
function of the glue computes any of it, and the case is not changed.

The exact solution is the case's Gaussian carried at the case's velocity. Its
parameters are written here, a copy of what ``initialize.jl`` and
``user_flux.jl`` hold, and E1 judges the copy by bits. On a periodic axis it
is the sum over the nearest images of the pulse, with its center wrapped into
the domain. On a walled axis it is the free-space pulse with no image, which
is what ``tools/bracket_2d.py --walls`` scores against.

The true error of an element is the L2 norm over it of the solution less the
exact solution, divided by nothing. It is read by two rules:

    nodal   at the solver's own LGL nodes with their weights, which is the
            rule of tools/bracket_2d.py
    gauss   the element's polynomial and the exact solution both evaluated at
            m Gauss points a side

The readings, each sequence from a reset onto the base mesh (``P`` is the
element that holds B3.1's fixed point):

    base     L0, an interval, L0_end
    level1   start, refine P, L1, an interval, L1_end, refine P, t1_L2
    level2   start, refine P, mid1, refine P, L2
    level3   start, refine P three times (mid1, mid2, L3)

Thirteen readings, seven rounds and two intervals of the run's own. At the
five states B6.2's control solved from (L0, L1, t1_L2, L2, L3) the control
solves the next interval on a copy of the solution with every step saved,
and folds the true error over the samples of cadences 1, 7, n and n + 1.

The expectations, written before the first run:

    E1   on the base mesh at time 0 the solution vector is the exact solution
         of this file's parameters, bit for bit at every node: the Gaussian
         alone on a walled axis and its sum over images on a periodic one
         (from bridge B7.4; before it, the Gaussian alone on every axis)
    E2   numpy's exact solution at time 0 agrees with it to 1e-15, and on a
         periodic mesh the image sum is above the Gaussian with no image at
         the nodes by more than 0 and by at most 1.5e-11
    E3   one image a side and two give the same bits, at every Gauss point
         and every node, at each reading's time
    E4   paper values through this file's kernel: a constant 2 on a 2 by 2
         element reads 4, the field xi on a 4 by 2 element reads sqrt(8/3),
         and a polynomial of degree 4 against itself reads 0, to 1e-12
    E5   the Gauss rule converges: at every reading some m of at most 32 is
         within 1e-4 of the rule at 48, relative to its largest value
    E6   on the base mesh at time 0 the nodal rule reads at most 1e-10 on
         every element where the Gauss rule's largest value is at least 1e-2
    E7   after each of the run's own two intervals the nodal rule's global
         value equals the L2 that tools/bracket_2d.py's own lines give for
         the frame the interval wrote, to 1e-9 relative
    E8   in a control solve the saved times ascend, begin on the run's time
         and end on the span's end by bits, a callback is handed those times
         by bits, and the run's own interval ends on the control's last state
    E9   a refine leaves the global true error where it was, to 1e-8
         relative: the children hold the parent's polynomial
    E10  on a walled mesh the exact solution on the inflow walls at time 0 is
         at most 1.5e-11, the tail the wall's condition cuts off
    E11  a reading and a control solve leave the run

Lines, tab-separated:

    fact     sequence, label, the element count, the time, the finest level
    ic       sequence, label, the initial condition against this file's copy
    image    sequence, label, the image sum less the free-space pulse
    quad     sequence, label, m, the rule's distance from the rule at 48
    nodal    sequence, label, the nodal rule's and the Gauss rule's figures
    bracket  sequence, label, the two global values and their distance
    series   sequence, state, the control solve's pairs
    acc      sequence, state, m, cadence, the fold's figures
    te       sequence, state, m, cadence, the fold's value on every element
    round    sequence, label, the counts and the global value before and after
    tail     sequence, label, the exact solution on the inflow walls
    kept     sequence, label: whether the run was left as it was
    hand     the paper values
    time     seconds a sample in numpy, recorded
    expect   the eleven expectations
    record   everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b64_controls.py --mesh periodic --cases /path/to/cases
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
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
# Base steps per interval, and the deck's stop times: one every half unit of time from 0.
FREQ = 20
STOP_EVERY = 0.5
# The base grid and the polynomial order, for tools/bracket_2d.py's mesh.
NEX, NEY, NOP = 4, 4, 4

# The control's copy of the case's pulse: initialize.jl (A, the two widths, yc,
# with xc the middle of the domain on x) and user_flux.jl (the velocity).
AMPLITUDE = 1.0
SIGMA = 1.0
CENTER_Y = 8.0
VELOCITY = (0.5, 1.0)

# The Gauss rules read: the table's, the reference, and the ones the interval's fold is made at.
M_TABLE = (6, 8, 10, 12, 16, 20, 24, 32)
M_REFERENCE = 48
M_SERIES = (12, 16, 20, 24)
# The states a control solve starts from, by B6.2's names for them.
STATES = (("base", "L0"), ("level1", "L1"), ("level1", "t1_L2"), ("level2", "L2"), ("level3", "L3"))

# Declared before the first run.
NUMPY_BOUND = 1.0e-15
IMAGE_BOUND = 1.5e-11
HAND_BOUND = 1.0e-12
QUAD_BOUND = 1.0e-4
QUAD_M_MOST = 32
NODAL_MOST = 1.0e-10
GAUSS_LEAST = 1.0e-2
BRACKET_BOUND = 1.0e-9
ROUND_BOUND = 1.0e-8
TAIL_BOUND = 1.5e-11
READINGS = 13
ROUNDS = 7
INTERVALS = 2

# numpy, bound in main() once Julia has started: juliacall is imported first.
np = None

# The control's own Julia lines, evaluated once in Julia's Main. They read the
# mesh and the solution the run holds. A solve here works on the parameters
# the run holds and on a copy of its solution, with no output callback.
JULIA = r'''
module B64Control
using JexpressoGlue
using SHA
const G = JexpressoGlue
const J = JexpressoGlue.Jexpresso
const KEPT = Ref{Any}(nothing)

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
inputs(run) = run.built.case.inputs
finest(run) = Int(maximum(run.prob.p.mesh.ad_lvl; init=0))
step(run) = Float32(inputs(run)[:Δt] / (2.0^finest(run)))
span(run) = [run.time, run.time + inputs(run)[:amr_freq] * inputs(run)[:Δt]]
held_span(run) = string(repr(Float64(run.prob.tspan[1])), " ", repr(Float64(run.prob.tspan[2])))
counters(run) = string(run.adapts, " ", run.segments, " ", G.mesh_epoch())
text(parts...) = join(map(string, parts), "\t")
output_dir(run) = String(inputs(run)[:output_dir])

"Each element's box from its corner nodes: x at (1,1) and (ngl,1), y at (1,1) and (1,ngl)."
function box(run)
    mesh = run.prob.p.mesh
    nelem, ngl = Int(mesh.nelem), Int(mesh.ngl)
    out = Matrix{Float64}(undef, nelem, 4)
    for e in 1:nelem
        a, b, c = mesh.connijk[e, 1, 1], mesh.connijk[e, ngl, 1], mesh.connijk[e, 1, ngl]
        out[e, 1] = mesh.coords[1, a]
        out[e, 2] = mesh.coords[1, b]
        out[e, 3] = mesh.coords[2, a]
        out[e, 4] = mesh.coords[2, c]
    end
    return out
end

"Every node's coordinates element by element, (nelem, ngl, ngl, 2), i along x."
function node_xy(run)
    mesh = run.prob.p.mesh
    nelem, ngl = Int(mesh.nelem), Int(mesh.ngl)
    out = Array{Float64,4}(undef, nelem, ngl, ngl, 2)
    for j in 1:ngl, i in 1:ngl, e in 1:nelem
        ip = mesh.connijk[e, i, j]
        out[e, i, j, 1] = mesh.coords[1, ip]
        out[e, i, j, 2] = mesh.coords[2, ip]
    end
    return out
end

"Variable 1's nodal values element by element, (nelem, ngl, ngl), by the glue's B5 instrument."
nodal(run) = G.solution_values(run.u, run.prob.p.mesh, Int(run.prob.p.neqs))[:, :, :, 1]

lgl_nodes(run) = collect(Float64, G.solver_nodes(run.built.sem))
lgl_weights(run) = collect(Float64, G.solver_weights(run.prob.p))

"""
One axis of the case's initial condition at `s`: the Gaussian alone on a
walled axis, and on an axis that wraps its sum over images, in the order the
case sums them (bridge B7.4).
"""
function ic_axis(s, center, width, lo, hi, wraps)
    wraps || return exp(-((s - center) / width)^2)
    extent = hi - lo
    moved = lo + mod(center - lo, extent) - center
    count = max(1, ceil(Int, width * 8.6 / extent))
    bell = 0.0
    for k in -count:count
        bell += exp(-((s - moved - k * extent - center) / width)^2)
    end
    return bell
end

"The solution vector against the case's own expression for the initial condition, node by node."
function ic(run, A, sx, sy, yc)
    mesh = run.prob.p.mesh
    npoin = Int(mesh.npoin)
    xc = (maximum(mesh.x) + minimum(mesh.x)) / 2
    state = G.mesh_state(run)
    lo, hi, wraps = state.domain_lo, state.domain_hi, state.periodic
    differ = 0
    worst = 0.0
    for ip in 1:npoin
        x, y = mesh.x[ip], mesh.y[ip]
        value = Float64(A * ic_axis(x, xc, sx, lo[1], hi[1], wraps[1]) * ic_axis(y, yc, sy, lo[2], hi[2], wraps[2]))
        held = Float64(run.u[ip])
        differ += value === held ? 0 : 1
        worst = max(worst, abs(value - held))
    end
    return text("nodes", npoin, "differ", differ, "worst", repr(worst), "xc", repr(Float64(xc)),
        "u_length", length(run.u), "x_type", string(eltype(mesh.x)))
end

"A later-style problem over the run's next interval, on the run's parameters and a copy of its solution."
posed(run) = Base.invokelatest(J.ODEProblem, J.rhs!, copy(run.u), span(run), run.prob.p)

"The glue's one form of solve (internals.jl, solver_solve), with every step saved or not."
function solve_one(prob, inp, dt, callback, everystep)
    finite(dt_, u_, p_, t_) = !all(isfinite, u_)
    return Base.invokelatest(J.solve, prob, inp[:ode_solver]; dt=Float32(dt), callback=callback,
        tstops=inp[:diagnostics_at_times], save_everystep=everystep, adaptive=inp[:ode_adaptive_solver],
        unstable_check=finite, saveat=[])
end

"""
The next interval solved twice on copies: once with every step saved, once
with a callback that keeps the time it is handed at each step and samples
nothing. Keeps the saved times and every saved state's nodal values for
`series_times` and `series_values`, and returns pairs of text.
"""
function series(run)
    inp, dt = inputs(run), step(run)
    mesh, nvar = run.prob.p.mesh, Int(run.prob.p.neqs)
    prob = posed(run)
    every = solve_one(prob, inp, dt, J.CallbackSet(), true)
    n = length(every.u) - 1
    times = Float64[Float64(t) for t in every.t]
    first_values = G.solution_values(every.u[1], mesh, nvar)
    values = Array{Float64,4}(undef, n + 1, size(first_values, 1), size(first_values, 2), size(first_values, 3))
    for k in 0:n
        values[k + 1, :, :, :] = G.solution_values(every.u[k + 1], mesh, nvar)[:, :, :, 1]
    end
    seen = Float64[]
    condition(u, t, integrator) = (push!(seen, Float64(t)); false)
    affect!(integrator) = nothing
    callback = J.DiscreteCallback(condition, affect!; save_positions=(false, false))
    prob2 = posed(run)
    sol2 = solve_one(prob2, inp, dt, J.CallbackSet(callback), false)
    KEPT[] = (times=times, values=values)
    nominal = Float64(inp[:Δt]) / 2.0^finest(run)
    off = maximum(abs(times[k + 1] - (run.time + k * nominal)) for k in 0:n)
    return text("n", n, "ascending", all(diff(times) .> 0), "start_exact", times[1] === Float64(run.time),
        "end_exact", times[end] === Float64(prob.tspan[2]), "calls", length(seen),
        "calls_as_saved", length(seen) == n && all(seen[k] === times[k + 1] for k in 1:n),
        "final", digest(every.u[end]), "final_with_callback", digest(sol2.u[end]),
        "retcode", every.retcode, "off_nominal", repr(off), "dt", repr(Float64(dt)))
end
series_times() = KEPT[].times
series_values() = KEPT[].values

same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
keep(run) = (u=copy(run.u), time=run.time, span=held_span(run), counters=counters(run))
kept(run, k) = string(same_bits(run.u, k.u), " ", run.time === k.time, " ", held_span(run) == k.span, " ",
    counters(run) == k.counters)
end
'''
HELPERS = ("box", "node_xy", "nodal", "lgl_nodes", "lgl_weights", "ic", "series", "series_times", "series_values",
           "keep", "kept", "finest", "output_dir")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def pairs(fields):
    return dict(zip(fields[0::2], fields[1::2], strict=False))


# --- The control's arithmetic, in numpy. Nothing here reads a run. -----------------------------

def axis_factor(x, start, speed, t, lo, hi, wraps, images):
    """One axis of the pulse at time t: the image sum on an axis that wraps, the free-space pulse otherwise."""
    center = start + speed * t
    if not wraps:
        return np.exp(-(((x - center) / SIGMA) ** 2))
    length = hi - lo
    wrapped = lo + (center - lo) % length
    return sum(np.exp(-(((x - wrapped - k * length) / SIGMA) ** 2)) for k in range(-images, images + 1))


def exact(x, y, t, lo, hi, periodic, images=1):
    """The exact solution at time t: the case's Gaussian carried at the case's velocity."""
    gx = axis_factor(x, (lo[0] + hi[0]) / 2, VELOCITY[0], t, lo[0], hi[0], periodic[0], images)
    gy = axis_factor(y, CENTER_Y, VELOCITY[1], t, lo[1], hi[1], periodic[1], images)
    return AMPLITUDE * gx * gy


def free_space(x, y, t, lo, hi):
    """The pulse with no image on either axis."""
    return exact(x, y, t, lo, hi, (False, False))


def lagrange_matrix(nodes, points):
    """Row g holds every Lagrange polynomial of `nodes` at points[g]."""
    out = np.ones((len(points), len(nodes)))
    for i, xi in enumerate(nodes):
        for k, xk in enumerate(nodes):
            if k != i:
                out[:, i] *= (points - xk) / (xi - xk)
    return out


def gauss_points(box, points):
    """Each element's quadrature points on x and on y, (nelem, m) each, from its box."""
    hx, hy = box[:, 1] - box[:, 0], box[:, 3] - box[:, 2]
    xg = box[:, 0][:, None] + (points[None, :] + 1) / 2 * hx[:, None]
    yg = box[:, 2][:, None] + (points[None, :] + 1) / 2 * hy[:, None]
    return xg, yg


def gauss_error(values, box, nodes, m, field):
    """Each element's L2 norm of its polynomial less `field`, by m Gauss points a side.

    values is (nelem, ngl, ngl) with the second index along x. field takes
    x of (nelem, m, 1) and y of (nelem, 1, m).
    """
    points, weights = np.polynomial.legendre.leggauss(m)
    lift = lagrange_matrix(nodes, points)
    held = np.einsum("gi,eij,hj->egh", lift, values, lift)
    xg, yg = gauss_points(box, points)
    off = held - field(xg[:, :, None], yg[:, None, :])
    area = (box[:, 1] - box[:, 0]) * (box[:, 3] - box[:, 2])
    return np.sqrt(area / 4 * np.einsum("g,h,egh->e", weights, weights, off**2))


def nodal_error(values, box, xy, weights, field):
    """Each element's L2 norm of its nodal values less `field` at its own nodes, by the LGL weights."""
    off = values - field(xy[:, :, :, 0], xy[:, :, :, 1])
    area = (box[:, 1] - box[:, 0]) * (box[:, 3] - box[:, 2])
    return np.sqrt(area / 4 * np.einsum("i,j,eij->e", weights, weights, off**2))


def global_value(per_element):
    """The global L2 value the elements' values add up to."""
    return float(np.sqrt(np.sum(per_element**2)))


def sample_index(n, cadence):
    """The samples of an interval of n steps: the start, every cadence-th step, and always the last."""
    return sorted({0, n, *range(cadence, n + 1, cadence)})


def hand_values():
    """The three paper values of E4, by the Gauss rule at 6 and by the nodal rule."""
    nodes = np.array([-1.0, -math.sqrt(3 / 7), 0.0, math.sqrt(3 / 7), 1.0])
    weights = np.array([0.1, 49 / 90, 32 / 45, 49 / 90, 0.1])
    out = {}
    cases = (
        ("constant", np.array([[0.0, 2.0, 0.0, 2.0]]), lambda x, y: 2.0 + 0 * x * y, lambda x, y: 0 * x * y, 4.0),
        ("xi", np.array([[0.0, 4.0, 0.0, 2.0]]), lambda x, y: (x / 2 - 1) + 0 * y, lambda x, y: 0 * x * y,
         math.sqrt(8 / 3)),
        ("itself", np.array([[0.0, 4.0, 0.0, 2.0]]), lambda x, y: (x / 2 - 1) ** 4 * (y - 1) ** 3,
         lambda x, y: (x / 2 - 1) ** 4 * (y - 1) ** 3, 0.0),
    )
    for name, box, made, against, wanted in cases:
        x = box[0, 0] + (nodes + 1) / 2 * (box[0, 1] - box[0, 0])
        y = box[0, 2] + (nodes + 1) / 2 * (box[0, 3] - box[0, 2])
        xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)[None]
        values = made(xy[:, :, :, 0], xy[:, :, :, 1])
        out[name] = (float(gauss_error(values, box, nodes, 6, against)[0]),
                     float(nodal_error(values, box, xy, weights, against)[0]), wanted)
    return out


def bracket_l2(path, t, lo, hi, periodic):
    """The L2 of one frame against the exact solution, by tools/bracket_2d.py's own lines."""
    from tools.analytic_operator_2d import wall_axes
    from tools.analytic_operator_2d_mortar import geometric_mass
    from tools.bracket_2d import gaussian_exact, read_vtu
    from tools.gate_2d_mortar import Mesh2

    frame = read_vtu(path)
    points = frame["Points"]
    x, y = points[:, 0].copy(), points[:, 1].copy()
    q = np.asarray(frame["q"], dtype=float)
    domain = ((lo[0], hi[0]), (lo[1], hi[1]))
    walls = "".join(axis for axis, wraps in zip("xy", periodic, strict=True) if not wraps)
    axes = wall_axes(walls if walls else ())
    mesh = Mesh2(x, y, NOP, domain, NEX, NEY, walls=axes)
    off = q - gaussian_exact(x, y, t, domain=domain, walls=axes)
    stamp = float(frame["TimeValue"][0]) if "TimeValue" in frame else float("nan")
    return float(np.sqrt(geometric_mass(mesh) @ off**2)), stamp, len(q)


def main():
    global np
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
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

    import numpy

    np = numpy

    from backends.jexpresso.backend import JexpressoBackend
    from contract.solver_contract import REFINE
    from tools.scripted_harness import fractions

    line("record", "numpy", np.__version__)

    reads = {}  # (sequence, label) -> what the reading found
    ics = {}  # (sequence, label) -> the initial condition's pairs, with numpy's figures
    series_all = {}  # (sequence, state) -> the control solve's pairs
    rounds = []  # (sequence, before, after)
    brackets = []  # (sequence, label, relative distance, error text)
    ends = {}  # (sequence, state) -> whether the run's own interval ended on the control's last state
    kept_all = []
    geometry = {}
    hand = {}

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the control expects one")
        return int(found[0])

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B64Control." + name) for name in HELPERS}

        def array(value):
            """A Julia array as a numpy array of this process's own."""
            return np.array(np.asarray(value), dtype=np.float64)

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        out_dir = str(j["output_dir"](adapter._run))
        line("record", "output_dir", out_dir)

        hand.update(hand_values())
        for name, (by_gauss, by_nodes, wanted) in hand.items():
            line("hand", name, "gauss", repr(by_gauss), "nodal", repr(by_nodes), "wanted", repr(wanted))

        def guarded(sequence, label, work):
            """Do the control's work with the run checked before and after."""
            before = j["keep"](adapter._run)
            got = work()
            verdict = str(j["kept"](adapter._run, before))
            kept_all.append(verdict == "true true true true")
            line("kept", sequence, label, verdict)
            return got

        def shape(state):
            lo, hi = state.domain_lo.astype(np.float64), state.domain_hi.astype(np.float64)
            periodic = tuple(bool(p) for p in state.periodic.tolist())
            geometry.update(lo=lo.tolist(), hi=hi.tolist(), periodic=periodic)
            return lo, hi, periodic

        def read(sequence, label, state, base_start=False):
            """The true error at the state the run is on, by both rules, with the table in m."""
            key = (sequence, label)
            lo, hi, periodic = shape(state)

            def work():
                run = adapter._run
                box, xy, values = array(j["box"](run)), array(j["node_xy"](run)), array(j["nodal"](run))
                nodes, weights = array(j["lgl_nodes"](run)), array(j["lgl_weights"](run))
                t = float(state.time)

                def field(x, y, images=1):
                    return exact(x, y, t, lo, hi, periodic, images)

                by_nodes = nodal_error(values, box, xy, weights, field)
                reference = gauss_error(values, box, nodes, M_REFERENCE, field)
                top = float(reference.max())
                table = {}
                for m in M_TABLE:
                    off = float(np.abs(gauss_error(values, box, nodes, m, field) - reference).max())
                    table[m] = off / top if top > 0 else float("inf")
                    line("quad", sequence, label, "m", m, "off", repr(table[m]))

                # One image a side against two, by bits, at the nodes and at the reference rule's points.
                points, _weights = np.polynomial.legendre.leggauss(M_REFERENCE)
                xg, yg = gauss_points(box, points)
                same = (np.array_equal(field(xy[:, :, :, 0], xy[:, :, :, 1]), field(xy[:, :, :, 0], xy[:, :, :, 1], 2))
                        and np.array_equal(field(xg[:, :, None], yg[:, None, :]),
                                           field(xg[:, :, None], yg[:, None, :], 2)))

                line("fact", sequence, label, "n", state.n_active, "time", repr(t),
                     "finest", int(j["finest"](run)), "epoch", state.mesh_epoch)
                line("nodal", sequence, label, "nodal_max", repr(float(by_nodes.max())),
                     "nodal_global", repr(global_value(by_nodes)), "gauss_max", repr(top),
                     "gauss_at", int(reference.argmax()), "gauss_global", repr(global_value(reference)),
                     "u_max", repr(float(np.abs(values).max())), "images_same_bits", same)
                reads[key] = dict(nodal=by_nodes, gauss=reference, table=table, same=same, time=t,
                                  n=state.n_active, values=values)

                if base_start:
                    got = pairs(str(j["ic"](run, AMPLITUDE, SIGMA, SIGMA, CENTER_Y)).split("\t"))
                    x, y = xy[:, :, :, 0], xy[:, :, :, 1]
                    free = free_space(x, y, 0.0, lo, hi)
                    above = field(x, y) - free
                    got["numpy_off"] = repr(float(np.abs(field(x, y) - values).max()))
                    got["image_least"] = repr(float(above.min()))
                    got["image_most"] = repr(float(above.max()))
                    where = np.unravel_index(int(above.argmax()), above.shape)
                    got["image_at"] = f"{x[where]!r} {y[where]!r}"
                    ics[key] = got
                    line("ic", sequence, label, *(part for item in got.items() for part in item))
                    line("image", sequence, label, "least", got["image_least"], "most", got["image_most"],
                         "at", got["image_at"])
                    # The exact solution on the inflow walls: the sides the velocity enters through.
                    span_x, span_y = hi[0] - lo[0], hi[1] - lo[1]
                    on_x = np.abs(x - lo[0]) < 1e-9 * span_x
                    on_y = np.abs(y - lo[1]) < 1e-9 * span_y
                    tails = [float(free[mask].max()) if mask.any() else float("nan") for mask in (on_x, on_y)]
                    ics[key]["tail_x"], ics[key]["tail_y"] = repr(tails[0]), repr(tails[1])
                    line("tail", sequence, label, "x_inflow", repr(tails[0]), "y_inflow", repr(tails[1]),
                         "nodes", int(on_x.sum()), int(on_y.sum()))

            guarded(sequence, label, work)
            return label

        def series(sequence, label, state):
            """The next interval by a control solve, and the true error folded over its samples."""
            key = (sequence, label)
            lo, hi, periodic = shape(state)

            def work():
                run = adapter._run
                got = pairs(str(j["series"](run)).split("\t"))
                series_all[key] = got
                line("series", sequence, label, *(part for item in got.items() for part in item))
                times, saved = array(j["series_times"]()), array(j["series_values"]())
                box, nodes = array(j["box"](run)), array(j["lgl_nodes"](run))
                n = len(times) - 1
                for m in M_SERIES:
                    begin = time.perf_counter()
                    every = np.stack([
                        gauss_error(saved[k], box, nodes, m,
                                    lambda x, y, t=float(times[k]): exact(x, y, t, lo, hi, periodic))
                        for k in range(n + 1)])
                    each = (time.perf_counter() - begin) / (n + 1)
                    line("time", sequence, label, "m", m, "numpy_seconds_a_sample", repr(each), "samples", n + 1)
                    totals = np.sqrt((every**2).sum(axis=1))
                    line("record", "global_over_the_interval", sequence, label, "m", m,
                         "start", repr(float(totals[0])), "end", repr(float(totals[-1])),
                         "most", repr(float(totals.max())), "at_step", int(totals.argmax()))
                    for cadence in (1, 7, n, n + 1):
                        index = sample_index(n, cadence)
                        folded = every[index].max(axis=0)
                        line("acc", sequence, label, "m", m, "cadence", cadence, "samples", len(index),
                             "count", len(folded), "least", repr(float(folded.min())),
                             "most", repr(float(folded.max())), "at", int(folded.argmax()),
                             "global", repr(global_value(folded)))
                        line("te", sequence, label, m, cadence, *(repr(float(v)) for v in folded))
                series_all[key]["last"] = saved[-1]

            guarded(sequence, label, work)

        def refine(sequence, before, after):
            """A refine of P between the reading `before`, already taken, and the reading `after`."""
            state = adapter.get_state()
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            new, _report = adapter.apply_marks(marks)
            read(sequence, after, new)
            first = global_value(reads[(sequence, before)]["gauss"])
            last = global_value(reads[(sequence, after)]["gauss"])
            line("round", sequence, before, after, "n", state.n_active, new.n_active, "epoch", state.mesh_epoch,
                 new.mesh_epoch, "global_before", repr(first), "global_after", repr(last))
            rounds.append((sequence, before, after))
            return new

        def interval(sequence, before, after):
            """One interval of the run's own, by the public verb, then the frame it wrote against bracket_2d."""
            report = adapter.step_interval([], "scalar", 1)
            state = adapter.get_state()
            line("record", "interval", sequence, before, after, repr(report.time), report.n_substeps)
            read(sequence, after, state)
            last = series_all.get((sequence, before), {}).get("last")
            ends[(sequence, before)] = last is not None and np.array_equal(last, reads[(sequence, after)]["values"])
            lo, hi, periodic = shape(state)
            number = 1 + round(report.time / STOP_EVERY)
            path = os.path.join(out_dir, f"iter_{number}", f"iter_{number}_1.vtu")
            ours = global_value(reads[(sequence, after)]["nodal"])
            try:
                theirs, stamp, count = bracket_l2(path, report.time, lo, hi, periodic)
                apart = abs(ours - theirs) / theirs
                line("bracket", sequence, after, "ours", repr(ours), "bracket_2d", repr(theirs), "apart", repr(apart),
                     "frame", path, "frame_time", repr(stamp), "points", count)
                brackets.append((sequence, after, apart, ""))
            except Exception as error:  # the cross-check's failure is a finding, and the control goes on
                text = " | ".join(f"{type(error).__name__}: {error}".splitlines()[:3])
                line("bracket", sequence, after, "ours", repr(ours), "error", text, "frame", path)
                brackets.append((sequence, after, float("inf"), text))
            return state

        read("base", "L0", adapter.reset(DEFAULT_IC, FREQ, 0), base_start=True)
        series("base", "L0", adapter.get_state())
        interval("base", "L0", "L0_end")

        read("level1", "start", adapter.reset(DEFAULT_IC, FREQ, 0), base_start=True)
        state = refine("level1", "start", "L1")
        series("level1", "L1", state)
        interval("level1", "L1", "L1_end")
        state = refine("level1", "L1_end", "t1_L2")
        series("level1", "t1_L2", state)

        read("level2", "start", adapter.reset(DEFAULT_IC, FREQ, 0), base_start=True)
        refine("level2", "start", "mid1")
        state = refine("level2", "mid1", "L2")
        series("level2", "L2", state)

        read("level3", "start", adapter.reset(DEFAULT_IC, FREQ, 0), base_start=True)
        refine("level3", "start", "mid1")
        refine("level3", "mid1", "mid2")
        state = refine("level3", "mid2", "L3")
        series("level3", "L3", state)

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    def number(table, name):
        try:
            return float(table[name])
        except (KeyError, ValueError):
            return float("nan")

    walled = geometry.get("periodic") != (True, True)

    wrong = [key for key, got in ics.items() if got.get("differ") != "0"]
    name = ("E1_the_initial_condition_is_the_free_space_gaussian_by_bits" if walled
            else "E1_the_initial_condition_is_the_image_sum_by_bits")
    expect(name, len(ics) == 4 and not wrong,
           "readings", len(ics), "wrong", wrong, "worst", sorted({got.get("worst") for got in ics.values()}))

    off = [number(got, "numpy_off") for got in ics.values()]
    least = [number(got, "image_least") for got in ics.values()]
    most = [number(got, "image_most") for got in ics.values()]
    if walled:
        ok = len(ics) == 4 and all(v <= NUMPY_BOUND for v in off) and all(v == 0.0 for v in least + most)
        expect("E2_numpy_agrees_and_the_image_sum_is_above_the_initial_condition", ok,
               "walled: no image on a walled axis", "numpy_off", max(off, default="none"),
               "periodic", geometry.get("periodic"))
    else:
        ok = (len(ics) == 4 and all(v <= NUMPY_BOUND for v in off) and all(v >= 0.0 for v in least)
              and all(0.0 < v <= IMAGE_BOUND for v in most))
        expect("E2_numpy_agrees_and_the_image_sum_is_above_the_pulse_with_no_image", ok,
               "numpy_bound", NUMPY_BOUND, "numpy_off", max(off, default="none"), "image_bound", IMAGE_BOUND,
               "image_most", sorted(set(most)), "at", sorted({got.get("image_at") for got in ics.values()}))

    wrong = [key for key, got in reads.items() if not got["same"]]
    expect("E3_one_image_a_side_and_two_give_the_same_bits", len(reads) == READINGS and not wrong,
           "readings", len(reads), "wrong", wrong)

    worst = max((abs(value - wanted) for by_gauss, by_nodes, wanted in hand.values() for value in (by_gauss, by_nodes)),
                default=float("inf"))
    expect("E4_paper_values_through_the_kernel", len(hand) == 3 and worst <= HAND_BOUND,
           "bound", HAND_BOUND, "worst", repr(worst))

    def least_m(table, bound):
        fit = [m for m in M_TABLE if table[m] <= bound]
        return min(fit) if fit else None

    chosen = {key: least_m(got["table"], QUAD_BOUND) for key, got in reads.items()}
    wrong = [key for key, m in chosen.items() if m is None or m > QUAD_M_MOST]
    for bound in (QUAD_BOUND, 1.0e-6, 1.0e-8):
        fits = [least_m(got["table"], bound) for got in reads.values()]
        line("record", "least_m_within", bound, "over_the_readings",
             "none" if None in fits or not fits else max(fits), "by_reading", fits)
    expect("E5_the_gauss_rule_converges", len(reads) == READINGS and not wrong,
           "bound", QUAD_BOUND, "against_m", M_REFERENCE,
           "the_most_any_reading_needs", max((m for m in chosen.values() if m is not None), default="none"),
           "wrong", wrong)

    starts = [reads[key] for key in ics if key in reads]
    ok = (len(starts) == 4 and all(float(got["nodal"].max()) <= NODAL_MOST for got in starts)
          and all(float(got["gauss"].max()) >= GAUSS_LEAST for got in starts))
    expect("E6_the_nodal_rule_reads_nothing_at_time_0", ok,
           "nodal_most", NODAL_MOST, "nodal", sorted({repr(float(got["nodal"].max())) for got in starts}),
           "gauss_least", GAUSS_LEAST, "gauss", sorted({repr(float(got["gauss"].max())) for got in starts}))

    worst = max((apart for _s, _l, apart, _e in brackets), default=float("inf"))
    expect("E7_the_nodal_rule_is_bracket_2ds_l2", len(brackets) == INTERVALS and worst <= BRACKET_BOUND,
           "bound", BRACKET_BOUND, "worst", repr(worst), "errors", [text for _s, _l, _a, text in brackets if text])

    flags = ("ascending", "start_exact", "end_exact", "calls_as_saved")
    wrong = [key for key, got in series_all.items()
             if not (all(got.get(name) == "true" for name in flags) and got.get("retcode") == "Success"
                     and got.get("final") == got.get("final_with_callback"))]
    expect("E8_a_callback_is_handed_the_saved_times_by_bits",
           set(series_all) == set(STATES) and not wrong and len(ends) == INTERVALS and all(ends.values()),
           "states", len(series_all), "wrong", wrong,
           "the_runs_interval_ends_on_the_controls_state", sorted(ends.items()),
           "off_nominal", sorted({got.get("off_nominal") for got in series_all.values()}))

    moves = []
    for sequence, before, after in rounds:
        first = global_value(reads[(sequence, before)]["gauss"])
        last = global_value(reads[(sequence, after)]["gauss"])
        moves.append(abs(last - first) / first if first > 0 else float("inf"))
    expect("E9_a_refine_leaves_the_global_true_error",
           len(rounds) == ROUNDS and max(moves, default=float("inf")) <= ROUND_BOUND,
           "bound", ROUND_BOUND, "moves", [repr(m) for m in moves])

    tails = [number(got, name) for got in ics.values() for name in ("tail_x", "tail_y")]
    if walled:
        expect("E10_the_exact_solution_on_the_inflow_walls", len(tails) == 8 and all(v <= TAIL_BOUND for v in tails),
               "bound", TAIL_BOUND, "most", max(tails, default="none"))
    else:
        expect("E10_the_exact_solution_on_the_inflow_walls", len(tails) == 8,
               "periodic: recorded, not judged", "most", max(tails, default="none"))

    expect("E11_a_reading_and_a_control_solve_leave_the_run", len(kept_all) == READINGS + len(STATES) and all(kept_all),
           "guards", len(kept_all), "not_kept", kept_all.count(False))

    line("record", "geometry", geometry)
    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

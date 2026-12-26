"""Bridge B7.4, the control: the field a reset starts from, beside the exact solution at time 0.

The case's exact solution on a periodic axis is a sum over the pulse's
images. Before B7.4 its initial condition is the pulse alone, so a pulse near
a periodic edge is cut at the wrap and the field jumps across the periodic
face. B7.4 makes the initial condition the exact solution at time 0.

The control runs twice, with ``--stage before`` on the case as it is and with
``--stage after`` once B7.4 is built. Each stage has its own expectations, so
both runs end ``OK``: the first records the cut field and the second shows it
gone. It builds one ``JexpressoBackend`` on the bridge's own case and resets
it through the adapter, at a level, for 22 walks: bridge B7.1's nine sets at
levels 0 and 1, and ``default`` and ``hat`` at levels 2 and 3 too.

For every walk it reads the solution the reset leaves and sets it beside
four things.

The glue's exact solution at time 0, at the mesh's own nodes, with the
corners and the periodic axes of the state. This is the function
``true_error`` is measured against. Equal bits here mean the case's initial
condition and its exact solution are one field, and that the case and the
glue agree on which axes wrap.

The pulse with no image, computed by this file's Julia lines in the case's
order of operations.

The image sum computed by numpy, with the state's corners and periodic axes.
No function of the case or the glue computes it.

The traces on the two sides of every periodic face. On a uniform mesh the
two sides hold the same nodes, so a field that is periodic has equal traces
there, up to the rounding of the mesh's coordinates.

It also reads the global true error at time 0 by this file's own exact
solution, 16-point Gauss rule and norm (bridge B7.1's control), and compares
it with the walled mesh's readings in the banked lines of bridge B7.2's
control. On the walled mesh the two are the same number. On the periodic
mesh a pulse centered on the domain's corner is four quarter pulses in four
corner elements, where the walled mesh holds one, so its true error is twice
the walled reading when the quarters do not overlap.

The expectations, written before the first run. "Wraps" is a mesh with a
periodic axis.

    X1   every walk's mesh is uniform at its level, at time 0, with no
         topology finding
    X2   no wrap, or after: the reset's solution is the glue's exact
         solution at time 0, bit for bit, on every walk
         wraps, before: it is not, and for ``low`` and ``high`` the two
         differ by more than 0.1 at some node
    X3   no wrap, or before: the solution is the pulse with no image, bit
         for bit, on every walk
         wraps, after: the ``default`` set at level 0 differs from it by
         more than 0 and at most 1.1e-11, and ``low`` and ``high`` by more
         than 0.1
    X4   no wrap, or after: numpy's image sum is within
         1e-14 * max(1, |A|) of the solution at every node of every walk
         wraps, before: for ``low`` and ``high`` it is more than 0.1 away
    X5   no wrap: every walk's global true error at time 0 is the banked
         walled reading, to 1e-9 relative
         wraps, after: for ``low`` at levels 0 and 1 it is twice the walled
         reading to 1e-6 relative, and for ``high`` to 1e-4, since its wider
         quarters overlap a little
         wraps, before: ``low`` reads more than 1.0 and ``high`` more than
         3.0 on the base mesh
    X6   no wrap: no face is periodic
         wraps: 16 * 2^level sides are, and after the build the two traces
         on each differ by at most 1e-9 * max(1, |A|)
         wraps, before: for ``low`` and ``high`` on the base mesh they
         differ by more than 0.1

Lines, tab-separated:

    fact     label, the element count, the levels, the time, the epoch
    walk     set, level, the solution's digest, its distance from the exact
             solution and whether the bits are equal, its distance from the
             pulse with no image and whether the bits are equal, numpy's
             distance from it, the global true error, the count of periodic
             sides, the largest trace difference on them, the mass
    expect   the six expectations
    record   everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b74_controls.py --mesh periodic --stage before \
        --cases /path/to/cases --b72-walled /path/to/21_ctl_walled_lines.txt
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

# The control's copy of the case: bridge B7.1's nine sets of the pulse's six
# numbers.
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
# The sets walked at levels 2 and 3. All nine are walked at levels 0 and 1.
EVERY_LEVEL = ("default", "hat")
WALKS = [(name, level) for level in (0, 1) for name in SETS]
WALKS += [(name, level) for level in (2, 3) for name in EVERY_LEVEL]
# The two sets centered on a corner of the domain.
CORNER = ("low", "high")
# How many widths from its center a term of the pulse is summed to, on a
# periodic axis (bridge B7.1's control).
IMAGE_REACH = 8.6
# The Gauss points a side of the true error's rule: the glue's.
GAUSS_POINTS = 16

# Declared before the first run.
NUMPY_BOUND = 1.0e-14  # times max(1, |A|): numpy's image sum against the solution
CUT_BOUND = 0.1  # a difference past this is a pulse cut at the wrap
DEFAULT_IMAGE_BOUND = 1.1e-11  # the default set's image sum less its pulse: 1.08e-11 at the x edges (bridge B6.4)
WALLED_BOUND = 1.0e-9  # relative: a true error on the walled mesh against its banked reading
# Relative: a corner set's true error against twice the walled reading. On a
# 4 by 4 mesh with exact coordinates numpy reads a ratio of 2 to 5e-15 for
# `low` and of 2.000015 for `high`, whose wider quarters overlap.
TWICE_BOUNDS = {"low": 1.0e-6, "high": 1.0e-4}
CUT_ERRORS = {"low": 1.0, "high": 3.0}  # a corner set's base true error before the build is above this
# Times max(1, |A|). The mesh's coordinates carry rounding near 1e-11, and
# the steepest pulse here has a slope of about 7, so the two sides of a
# periodic face can differ by 1e-10 with nothing wrong.
TRACE_BOUND = 1.0e-9

# The control's own Julia lines, evaluated once in Julia's Main. They name the
# solver through the glue's binding of it. Of the glue they call reads that
# take arrays, a build or the parameters (`solution_values`,
# `solution_masses`, `solver_nodes`, `solver_mass_matrix`), `mesh_state`, and
# the two functions that fetch and call the case's exact solution, none of
# which B7.4 changes.
JULIA = r'''
module B74Control
using JexpressoGlue
using SHA
const G = JexpressoGlue

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
mesh_of(run) = run.prob.p.mesh
node_count(run) = Int(mesh_of(run).npoin)

"The pulse of six numbers at one point, with no image, in the order of operations the case had before B7.4."
function pulse(p, x, y)
    X2 = ((x - p.xc)/p.sx)^2
    Y2 = ((y - p.yc)/p.sy)^2
    ex = exp(-((x - p.xc)/p.sx)^2)
    ey = exp(-((y - p.yc)/p.sy)^2)
    return p.A*ex*ey - p.A*p.hat*((X2*ex)*ey + ex*(Y2*ey))
end

"The pulse with no image at every node of the run's mesh, as a solution vector, at the nodes initialize reads."
function pulse_vector(run, xc, yc, sx, sy, A, hat)
    p = (xc = Float64(xc), yc = Float64(yc), sx = Float64(sx), sy = Float64(sy), A = Float64(A),
         hat = Float64(hat))
    mesh = mesh_of(run)
    u = zeros(Float64, node_count(run))
    for e in 1:Int(mesh.nelem), j in 1:Int(mesh.ngl), i in 1:Int(mesh.ngl)
        ip = mesh.connijk[e, i, j]
        u[ip] = pulse(p, mesh.x[ip], mesh.y[ip])
    end
    return u
end

"""
The case's exact solution at time 0 at every node of the run's mesh, as a
solution vector: the glue's own call, with the corners and the periodic axes
of the state the glue reads from the mesh.
"""
function exact_at_nodes(run)
    state = G.mesh_state(run)
    mesh = mesh_of(run)
    n = node_count(run)
    x = Float64[mesh.x[ip] for ip in 1:n]
    y = Float64[mesh.y[ip] for ip in 1:n]
    out = Matrix{Float64}(undef, n, 1)
    G.solver_exact_solution!(G.solver_exact_function(), out, x, y, 0.0,
                             state.domain_lo, state.domain_hi, state.periodic)
    return out[:, 1]
end

run_digest(run) = digest(run.u)
is_run_state(run, u) = same_bits(u, run.u)
"The largest difference between a vector and the run's solution."
apart(run, u) = maximum(abs.(u .- run.u))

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

"The run's solution element by element, the second index along x."
run_values(run) = G.solution_values(run.u, mesh_of(run), 1)[:, :, :, 1]

lgl_nodes(run) = copy(G.solver_nodes(run.built.sem))
run_mass(run) = G.solution_masses(run.u, G.solver_mass_matrix(run.prob.p), 1)[1]
end
'''
HELPERS = ("pulse_vector", "exact_at_nodes", "run_digest", "is_run_state", "apart", "nodes", "run_values",
           "lgl_nodes", "run_mass")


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


def image_field(np, numbers, xs, ys, lo, hi, periodic):
    """The exact solution at time 0 at the points (xs, ys): the pulse summed over its images on an axis that wraps."""
    xc, yc, sx, sy, amplitude, hat = numbers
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


def wrap_traces(np, values, state):
    """The count of element sides on a periodic face, and the largest difference between the two traces on one.

    ``values`` is the solution element by element, the second index along x.
    The faces are the contract's: 0 is x-min, 1 x-max, 2 y-min and 3 y-max,
    and the neighbor's side of a face is ``face ^ 1``. The mesh is uniform,
    so each side has one neighbor, in slot 0, and both traces ascend along
    the face.
    """
    neighbors, wrap = np.asarray(state.neighbors), np.asarray(state.neighbor_wrap)

    def trace(e, face):
        return (values[e, 0, :], values[e, -1, :], values[e, :, 0], values[e, :, -1])[face]

    sides, worst = 0, 0.0
    for e in range(values.shape[0]):
        for face in range(4):
            if wrap[e, face]:
                sides += 1
                other = int(neighbors[e, face, 0])
                worst = max(worst, float(np.abs(trace(e, face) - trace(other, face ^ 1)).max()))
    return sides, worst


def walled_readings(path):
    """Each walk's global true error at time 0 on the walled mesh, from the lines of bridge B7.2's control."""
    found = {}
    with open(path) as handle:
        for text in handle:
            parts = text.rstrip("\n").split("\t")
            if parts[0] == "base":
                found[(parts[1], 0)] = float(parts[-1])
            elif parts[0] == "te":
                found[(parts[1], int(parts[2]))] = float(parts[3])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--stage", required=True, choices=("before", "after"), help="before or after B7.4 is built")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--b72-walled", required=True, help="the walled lines file of bridge B7.2's control")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    after = args.stage == "after"
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2
    if not os.path.isfile(args.b72_walled):
        line("refused", "no_b72_walled", args.b72_walled)
        return 2
    walled = walled_readings(args.b72_walled)
    absent = [f"{name}_{level}" for name, level in WALKS if (name, level) not in walled]
    if absent:
        line("refused", "b72_walled_lacks", *absent)
        return 2

    # The deck reads this from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "stage", args.stage)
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

    read = {"walks": {}}  # what the expectations are judged from

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B74Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        published = tuple(adapter.describe().ic_params)
        line("record", "published", *published)
        points, weights = np.polynomial.legendre.leggauss(GAUSS_POINTS)
        lift = None

        for name, level in WALKS:
            numbers = SETS[name]
            state = adapter.reset({key: value for key, value in zip(NAMES, numbers, strict=True)}, FREQ, level)
            run = adapter._run
            line("fact", f"{name}_{level}", "n", state.n_active, "levels",
                 np.bincount(state.level, minlength=4).tolist(), "time", repr(state.time), "epoch", state.mesh_epoch)
            if lift is None:
                read["base_n"] = int(state.n_active)
                read["wraps"] = bool(np.asarray(state.periodic).any())
                line("record", "periodic", np.asarray(state.periodic).tolist(),
                     "lo", np.asarray(state.domain_lo).tolist(), "hi", np.asarray(state.domain_hi).tolist())
                lift = lagrange_lift(np, np.array(j["lgl_nodes"](run)), points)
            lo, hi, periodic = (np.array(a) for a in (state.domain_lo, state.domain_hi, state.periodic))
            xs, ys = (np.array(a) for a in j["nodes"](run))
            geometry = (xs[:, 0, 0], xs[:, -1, 0] - xs[:, 0, 0], ys[:, 0, 0], ys[:, 0, -1] - ys[:, 0, 0],
                        lo, hi, periodic, lift, points, weights)
            values = np.array(j["run_values"](run))

            exact = j["exact_at_nodes"](run)
            free = j["pulse_vector"](run, *numbers)
            sides, jump = wrap_traces(np, values, state)
            found = {
                "n": int(state.n_active),
                "at_level": bool((np.asarray(state.level) == level).all()),
                "time": float(state.time),
                "findings": list(topology_violations(state)),
                "scale": max(1.0, abs(numbers[4])),
                "off_exact": float(j["apart"](run, exact)),
                "is_exact": bool(j["is_run_state"](run, exact)),
                "off_free": float(j["apart"](run, free)),
                "is_free": bool(j["is_run_state"](run, free)),
                "off_numpy": float(np.abs(image_field(np, numbers, xs, ys, lo, hi, periodic) - values).max()),
                "error": global_true_error(np, values, numbers, geometry),
                "sides": sides,
                "jump": jump,
            }
            line("walk", name, level, str(j["run_digest"](run)), repr(found["off_exact"]), found["is_exact"],
                 repr(found["off_free"]), found["is_free"], repr(found["off_numpy"]), repr(found["error"]),
                 sides, repr(jump), repr(float(j["run_mass"](run))))
            read["walks"][(name, level)] = found

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The six expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    walks = read["walks"]
    whole = len(walks) == len(WALKS)
    wraps = read.get("wraps", False)
    base_n = read.get("base_n", 0)
    summed = (not wraps) or after  # the solution should be the image sum
    form = f"{'wraps' if wraps else 'no_wrap'}_{args.stage}"

    def failing(test, only=None):
        """The walks that do not pass a test, as set_level names."""
        return [f"{name}_{level}" for (name, level), found in walks.items()
                if (only is None or name in only) and not test(name, level, found)]

    def largest(key, only=None):
        return repr(max((f[key] for (name, _), f in walks.items() if only is None or name in only), default=None))

    def least(key, only=None):
        return repr(min((f[key] for (name, _), f in walks.items() if only is None or name in only), default=None))

    wrong = failing(lambda name, level, f: f["n"] == base_n * 4**level and f["at_level"] and f["time"] == 0.0
                    and f["findings"] == [])
    expect("X1_every_walk_is_on_a_uniform_mesh_at_its_level", whole and not wrong, "walks", len(walks),
           "wrong", wrong)

    if summed:
        wrong = failing(lambda name, level, f: f["is_exact"])
        expect("X2_the_reset_field_is_the_exact_solution_at_time_0_by_bits", whole and not wrong, form,
               "wrong", wrong, "largest", largest("off_exact"))
    else:
        wrong = failing(lambda name, level, f: not f["is_exact"])
        wrong += failing(lambda name, level, f: f["off_exact"] > CUT_BOUND, only=CORNER)
        expect("X2_the_reset_field_is_not_the_exact_solution_and_a_corner_pulse_is_cut", whole and not wrong, form,
               "wrong", wrong, "least_corner", least("off_exact", CORNER), "largest", largest("off_exact"))

    if not wraps or not after:
        wrong = failing(lambda name, level, f: f["is_free"])
        expect("X3_the_reset_field_is_the_pulse_with_no_image_by_bits", whole and not wrong, form, "wrong", wrong,
               "largest", largest("off_free"))
    else:
        default = walks.get(("default", 0), {}).get("off_free")
        wrong = failing(lambda name, level, f: f["off_free"] > CUT_BOUND, only=CORNER)
        ok = whole and not wrong and default is not None and 0.0 < default <= DEFAULT_IMAGE_BOUND
        expect("X3_the_reset_field_holds_the_images", ok, form, "default_0", repr(default), "wrong", wrong,
               "least_corner", least("off_free", CORNER))

    if summed:
        wrong = failing(lambda name, level, f: f["off_numpy"] <= NUMPY_BOUND * f["scale"])
        expect("X4_numpys_image_sum_is_the_reset_field", whole and not wrong, form, "wrong", wrong,
               "largest", largest("off_numpy"))
    else:
        wrong = failing(lambda name, level, f: f["off_numpy"] > CUT_BOUND, only=CORNER)
        expect("X4_numpys_image_sum_is_far_from_a_corner_pulses_field", whole and not wrong, form, "wrong", wrong,
               "least_corner", least("off_numpy", CORNER))

    def ratio(name, level, f):
        return f["error"] / walled[(name, level)]

    ratios = {f"{name}_{level}": repr(ratio(name, level, f)) for (name, level), f in walks.items() if name in CORNER}
    if not wraps:
        wrong = failing(lambda name, level, f: abs(ratio(name, level, f) - 1.0) <= WALLED_BOUND)
        expect("X5_the_true_error_is_the_banked_walled_reading", whole and not wrong, form, "wrong", wrong)
    elif after:
        wrong = failing(lambda name, level, f: abs(ratio(name, level, f) - 2.0) <= 2.0 * TWICE_BOUNDS[name],
                        only=CORNER)
        expect("X5_a_corner_pulses_true_error_is_twice_the_walled_reading", whole and not wrong, form,
               "wrong", wrong, "ratios", ratios)
    else:
        wrong = [f"{name}_0" for name in CORNER
                 if not walks.get((name, 0), {}).get("error", 0.0) > CUT_ERRORS[name]]
        expect("X5_a_corner_pulses_true_error_is_the_cut_fields", whole and not wrong, form, "wrong", wrong,
               "ratios", ratios)

    if not wraps:
        wrong = failing(lambda name, level, f: f["sides"] == 0)
        expect("X6_no_face_is_periodic", whole and not wrong, form, "wrong", wrong)
    else:
        wrong = failing(lambda name, level, f: f["sides"] == 16 * 2**level)
        if after:
            wrong += failing(lambda name, level, f: f["jump"] <= TRACE_BOUND * f["scale"])
            expect("X6_the_traces_on_a_periodic_face_agree", whole and not wrong, form, "wrong", wrong,
                   "largest", largest("jump"))
        else:
            wrong += [f"{name}_0" for name in CORNER if not walks.get((name, 0), {}).get("jump", 0.0) > CUT_BOUND]
            expect("X6_a_corner_pulse_jumps_across_the_periodic_face", whole and not wrong, form, "wrong", wrong,
                   "least_corner", least("jump", CORNER), "largest", largest("jump"))

    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

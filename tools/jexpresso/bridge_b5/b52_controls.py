"""Bridge B5.2, the control: a modal indicator and a face-jump indicator, read two ways.

Run before the item's indicators are written in the glue. It builds one
``JexpressoBackend`` on the bridge's own case and reads the run the adapter
holds with lines of its own, evaluated in Julia's Main: no function of the
glue is called for a value. It judges nothing of its own: every line is a
record, and the ``check N3`` lines are B4.1's reporter's, printed by
``b41_unmoved`` around every reading.

The two indicators, each one number per element, on one variable's nodal
values ``(nelem, ngl, ngl)``:

  modal      the L2 norm over the element of the part of the solution in the
             Legendre modes with max(k, l) = N, N = ngl - 1: the solution less
             its projection onto degree N - 1 in each direction
  face_jump  the mean absolute jump over the element's interior boundary, by
             LGL quadrature; on a 2:1 face the jump is taken at each child
             half's nodes against ``interp[:, :, half]`` times the parent's
             trace; a wall adds nothing and is left out of the length

Each is computed in Julia by the control's own lines, the face jump from the
solver's own face lists as the flux pairs them, and again in numpy: the modal
indicator with numpy's Legendre matrix and a numerical inverse, the face jump
from the contract state's ``neighbors``, which the glue derives from
coordinates.

Three fields are read at every state:

  solution   the run's solution
  steps      one constant per element, (e mod 7) / 8 for the solver's element
             e: every jump is a difference of two constants, so the face jump
             has a closed form that needs no quadrature and no ``interp``
  wave       sin(6 pi x' + 0.3) cos(4 pi y' + 0.2) sampled at the mesh's own
             nodes, with x' and y' fractions of the domain: continuous and
             periodic, so it jumps on 2:1 faces only, and its zero lines lie
             on no element side

The states, at time 0: the base mesh and each round of a walk (B3.1's fixed
point refined three times, then one round of all HOLD).

Expectations, written before the first run. Three were revised after it
(2026-12-14, files 20_ and 21_ of the session), and this file is the second
version. The bounds of 8, 9 and 10 were 1e-13, 1e-12 and 1e-12 and did not
allow for the mesh file's node round-off, about 1e-12 of an extent, which
the two routes meet through different corner nodes: they read 7.5e-13,
1.5e-12 and 1.4e-12. The first wave had no phase, so it was zero along the
side x' = 0.5 and an element whose only 2:1 face is there had no jump: 7
elements above the floor where 8 are of a 2:1 face.

   1. The nodes and the weights are ``Vector{Float64}`` of length 5, the
      five-point LGL set to 1e-15. ``interp`` is an ``Array{Float64,3}`` of
      (5, 5, 2). The solver's TFloat is Float64. No conforming face is
      reversed.
   2. ``interp[:, :, 1]`` sends the nodes to (xi + 1) / 2 and
      ``interp[:, :, 2]`` to (xi - 1) / 2, to 1e-15, and every row sums to 1.
   3. The control's Legendre recurrence equals the solver's
      ``LegendreAndDerivativeAndQ!`` at the nodes to 1e-14, and the
      closed-form inverse times the matrix is the identity to 1e-14.
   4. Each of the 25 single modes gives a unit coefficient to 1e-13. Data of
      degree N - 1 give a modal value below 1e-14. P_N(xi) on the reference
      square gives 2/3 to 1e-14.
   5. At every state twice the conforming faces, plus the child halves, the
      parent faces and the wall sides, is four times the element count. Base
      mesh: 32 conforming faces and no wall side (periodic), 24 and 16
      (walled). After the first refine: 32, 8 halves and 4 parents
      (periodic); 24, 8, 4 and 16 wall sides (walled).
   6. ``modal`` on the solution is finite and not negative everywhere and
      above zero on the element holding the solution's largest value. On
      ``steps`` it is below 1e-14. The Julia and the numpy readings agree to
      1e-10 relative on the solution and on ``wave``.
   7. ``face_jump`` on the solution is below 1e-9 of the solution's largest
      absolute value at all five states: an adapt at time 0 transfers
      polynomials exactly, so no state here holds a real jump.
   8. ``face_jump`` on ``steps`` equals the closed form from ``neighbors`` to
      1e-11 relative on every element at every state.
   9. ``face_jump`` on ``wave`` agrees between the two routes to 1e-11
      relative, and the elements above 1e-9 are exactly the elements of a 2:1
      face.
  10. The interior boundary length from the face lists equals the one from
      ``neighbors``, and with the wall length it is the perimeter, to 1e-11.
  11. No N3 check fails, and neither ``mesh_epoch`` nor the parameters'
      ``uaux`` moves across a reading.
  12. The counts are 16, 19, 31, 43, 43. The round of all HOLD leaves both
      indicators on the solution bit for bit. The 15, 15 and 27 elements a
      refining round leaves unchanged keep ``modal`` bit for bit. How many
      keep ``face_jump`` is recorded.

Lines, tab-separated:

    fact     label, name=value pairs of sizes and types
    basis    name=value pairs of the nodes, the weights, ``interp`` and the
             Legendre matrix, once
    solver   the recurrence against the solver's function, once
    census   label, conforming faces, child halves, parent faces, wall sides,
             their weighted sum, four times the element count, reversed faces
    value    label, field, indicator, shape, least, most, sum, zeros,
             negatives, non-finite, a digest of the bytes
    numpy    label, field, indicator, elements equal bit for bit, of how many,
             the largest absolute difference, the largest relative difference
             where the numpy value is above 1e-12
    closed   label, the same four numbers for ``face_jump`` on ``steps``
             against the closed form
    noise    label, the solution's largest absolute value, the largest face
             jump on it, their ratio
    peak     label, ``modal`` on the element of the solution's largest value
    touch    label, elements of ``wave`` above 1e-9, elements of a 2:1 face,
             whether the two sets are equal, how many are in one set only,
             the least value among the elements of a 2:1 face
    lengths  label, the largest relative difference of the two interior
             lengths, and of length plus walls against the perimeter
    round    label, the counts before and after, the epoch
    kept     label, indicator, unchanged elements, how many kept their value
    hold     label, indicator, whether the round of all HOLD left equal bits
    time     label, indicator, visit, least, middle and most in microseconds,
             the number of calls
    record   everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b52_controls.py --mesh periodic \
        --julia-file /path/to/b41_dry_run.jl --cases /path/to/cases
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
# directory, and per mesh the file, git's blob hash of it and whether each
# axis is periodic.
TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", (True, True)),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", (False, False)),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
FIELDS = ("solution", "steps", "wave")
INDICATORS = ("modal", "face_jump")
# Above this a face jump on the sampled wave is a real jump, not node noise.
FLOOR = 1e-9
# Calls in one timed block.
K = 200

# The control's own reading of the run, evaluated once in Julia's Main. It
# calls no function of the glue. The one solver function it calls is
# LegendreAndDerivativeAndQ!, on a struct of its own.
JULIA = r'''
module B52Ctl
import Jexpresso

mesh_of(run) = run.prob.p.mesh
counts(run) = (Int(mesh_of(run).nelem), Int(mesh_of(run).ngl), Int(mesh_of(run).npoin))

"The LGL nodes, from the first build's named tuple: the parameters do not carry them."
nodes(run) = Float64[x for x in run.built.sem.ξ]
"The LGL weights, from the parameters."
weights(run) = Float64[x for x in run.prob.p.ω]
"The mortar's interpolation, (ngl, ngl, 2): half 1 is the upper half of the parent's side."
halves(run) = Array{Float64,3}(run.prob.p.interp)

function facts(run)
    params = run.prob.p
    mesh = params.mesh
    nelem, ngl, npoin = counts(run)
    return String[
        "nelem=$nelem", "ngl=$ngl", "npoin=$npoin", "nvar=$(Int(params.neqs))",
        "xi_type=$(typeof(run.built.sem.ξ))", "omega_type=$(typeof(params.ω))",
        "interp_type=$(typeof(params.interp))", "interp_size=$(size(params.interp))",
        "tfloat=$(Jexpresso.TFloat)", "u_type=$(typeof(run.u))", "coords_type=$(typeof(mesh.coords))",
    ]
end

"Conforming faces, child halves, parent faces, wall sides, their weighted sum, 4 nelem, reversed faces."
function census(run)
    mesh = mesh_of(run)
    conforming, child = length(mesh.dg_face_eL), length(mesh.dg_ncf_c)
    parent, wall = length(mesh.dg_ncfp_p), length(mesh.dg_bfac_e)
    return Int[conforming, child, parent, wall, 2 * conforming + child + parent + wall, 4 * Int(mesh.nelem),
               count(mesh.dg_face_revR)]
end

"The elements of a 2:1 face, children and parents, as the solver's 1-based ids."
touching(run) = sort(unique(Int[e for list in (mesh_of(run).dg_ncf_c, mesh_of(run).dg_ncf_p) for e in list]))

"Each element's extent on x and on y, from two corner nodes each."
function spans(run)
    mesh = mesh_of(run)
    nelem, ngl, _ = counts(run)
    connijk, coords = mesh.connijk, mesh.coords
    hx = Float64[coords[1, connijk[e, ngl, 1, 1]] - coords[1, connijk[e, 1, 1, 1]] for e in 1:nelem]
    hy = Float64[coords[2, connijk[e, 1, ngl, 1]] - coords[2, connijk[e, 1, 1, 1]] for e in 1:nelem]
    return hx, hy
end

"The one variable's solution, element by element, (nelem, ngl, ngl)."
function solution(run)
    mesh = mesh_of(run)
    nelem, ngl, npoin = counts(run)
    Int(run.prob.p.neqs) == 1 || error("The control reads one variable; the case has $(run.prob.p.neqs).")
    length(run.u) == npoin || error("The solution has $(length(run.u)) entries for $npoin nodes.")
    u, connijk = run.u, mesh.connijk
    values = Array{Float64,3}(undef, nelem, ngl, ngl)
    for j in 1:ngl, i in 1:ngl, e in 1:nelem
        values[e, i, j] = u[connijk[e, i, j, 1]]
    end
    return values
end

"One constant per element: (e mod 7) / 8."
function steps(run)
    nelem, ngl, _ = counts(run)
    values = Array{Float64,3}(undef, nelem, ngl, ngl)
    for e in 1:nelem
        values[e, :, :] .= (e % 7) * 0.125
    end
    return values
end

"sin(6 pi x' + 0.3) cos(4 pi y' + 0.2) at the mesh's own nodes, x' and y' fractions of the domain."
function wave(run)
    mesh = mesh_of(run)
    nelem, ngl, npoin = counts(run)
    connijk, coords = mesh.connijk, mesh.coords
    xlo, xhi = extrema(view(coords, 1, 1:npoin))
    ylo, yhi = extrema(view(coords, 2, 1:npoin))
    values = Array{Float64,3}(undef, nelem, ngl, ngl)
    for j in 1:ngl, i in 1:ngl, e in 1:nelem
        ip = connijk[e, i, j, 1]
        x = (coords[1, ip] - xlo) / (xhi - xlo)
        y = (coords[2, ip] - ylo) / (yhi - ylo)
        values[e, i, j] = sin(6pi * x + 0.3) * cos(4pi * y + 0.2)
    end
    return values
end

"P_0 to P_N at x, by the three-term recurrence."
function legendre(N, x)
    p = zeros(Float64, N + 1)
    p[1] = 1.0
    N >= 1 && (p[2] = x)
    for k in 2:N
        p[k + 1] = ((2k - 1) * x * p[k] - (k - 1) * p[k - 1]) / k
    end
    return p
end

"V[i, k + 1] = P_k(xi_i): modal coefficients to nodal values."
function vandermonde(ξ)
    N = length(ξ) - 1
    V = Matrix{Float64}(undef, N + 1, N + 1)
    for i in 1:N + 1
        V[i, :] = legendre(N, ξ[i])
    end
    return V
end

"""
The inverse of `vandermonde`, in closed form: LGL quadrature is exact for the
products P_k P_l with k + l < 2N, and for k = l = N the discrete norm is 2/N.
"""
function inverse(ξ, ω)
    N = length(ξ) - 1
    V = vandermonde(ξ)
    Vi = Matrix{Float64}(undef, N + 1, N + 1)
    for k in 0:N, i in 1:N + 1
        γ = k < N ? 2 / (2k + 1) : 2 / N
        Vi[k + 1, i] = V[i, k + 1] * ω[i] / γ
    end
    return Vi
end

"The modal indicator: the L2 norm over each element of the modes with max(k, l) = N."
function modal(values, ξ, ω, hx, hy)
    N = length(ξ) - 1
    Vi = inverse(ξ, ω)
    γ = Float64[2 / (2k + 1) for k in 0:N]
    out = Vector{Float64}(undef, size(values, 1))
    for e in axes(values, 1)
        A = Vi * values[e, :, :] * transpose(Vi)
        s = 0.0
        for l in 0:N, k in 0:N
            max(k, l) == N && (s += A[k + 1, l + 1]^2 * γ[k + 1] * γ[l + 1])
        end
        out[e] = sqrt(hx[e] * hy[e] / 4 * s)
    end
    return out
end

"An element's trace on a slice, ascending: 1 x-min, 2 x-max, 3 y-min, 4 y-max."
function trace(values, e, lf)
    n = size(values, 2)
    return lf == 1 ? Float64[values[e, 1, k] for k in 1:n] :
           lf == 2 ? Float64[values[e, n, k] for k in 1:n] :
           lf == 3 ? Float64[values[e, k, 1] for k in 1:n] :
           lf == 4 ? Float64[values[e, k, n] for k in 1:n] :
           error("A slice is 1 to 4; this one is $lf.")
end

"The length of an element's side on a slice."
side(hx, hy, e, lf) = lf <= 2 ? hy[e] : hx[e]

"The integral of |a - b| over a side of length s, by LGL quadrature."
function segment(a, b, ω, s)
    total = 0.0
    for k in eachindex(ω)
        total += ω[k] * abs(a[k] - b[k])
    end
    return s / 2 * total
end

"""
The face-jump indicator from the solver's face lists, paired as the flux pairs
them: each element's mean absolute jump over its interior boundary, and that
boundary's length.
"""
function jump_lists(values, mesh, I, ω, hx, hy)
    nelem = size(values, 1)
    num = zeros(Float64, nelem)
    len = zeros(Float64, nelem)
    for f in eachindex(mesh.dg_face_eL)
        eL, eR = Int(mesh.dg_face_eL[f]), Int(mesh.dg_face_eR[f])
        lfL, lfR = Int(mesh.dg_face_lfL[f]), Int(mesh.dg_face_lfR[f])
        a = trace(values, eL, lfL)
        b = trace(values, eR, lfR)
        mesh.dg_face_revR[f] && reverse!(b)
        s = side(hx, hy, eL, lfL)
        part = segment(a, b, ω, s)
        num[eL] += part
        num[eR] += part
        len[eL] += s
        len[eR] += s
    end
    for idx in eachindex(mesh.dg_ncf_c)
        c, p, h = Int(mesh.dg_ncf_c[idx]), Int(mesh.dg_ncf_p[idx]), Int(mesh.dg_ncf_half[idx])
        lfc, lfp = Int(mesh.dg_ncf_lfc[idx]), Int(mesh.dg_ncf_lfp[idx])
        a = trace(values, c, lfc)
        b = I[:, :, h] * trace(values, p, lfp)
        s = side(hx, hy, c, lfc)
        part = segment(a, b, ω, s)
        num[c] += part
        num[p] += part
        len[c] += s
        len[p] += s
    end
    jump = Float64[len[e] > 0 ? num[e] / len[e] : 0.0 for e in 1:nelem]
    return jump, len
end

"Each element's wall length, from the tagged boundary faces."
function walls(run, hx, hy)
    mesh = mesh_of(run)
    out = zeros(Float64, Int(mesh.nelem))
    for f in eachindex(mesh.dg_bfac_e)
        out[Int(mesh.dg_bfac_e[f])] += side(hx, hy, Int(mesh.dg_bfac_e[f]), Int(mesh.dg_bfac_lf[f]))
    end
    return out
end

"A field, both indicators on it, the interior boundary length and the wall length."
function read(run, kind)
    values = kind == "solution" ? solution(run) :
             kind == "steps" ? steps(run) :
             kind == "wave" ? wave(run) : error("The field is $kind.")
    ξ, ω, I = nodes(run), weights(run), halves(run)
    hx, hy = spans(run)
    jump, len = jump_lists(values, mesh_of(run), I, ω, hx, hy)
    return (values, modal(values, ξ, ω, hx, hy), jump, len, walls(run, hx, hy))
end

"What the nodes, the weights, interp and the Legendre matrix are, as name=value texts."
function basis_facts(run)
    ξ, ω, I = nodes(run), weights(run), halves(run)
    N = length(ξ) - 1
    V = vandermonde(ξ)
    Vi = inverse(ξ, ω)
    product = V * Vi
    for i in 1:N + 1
        product[i, i] -= 1.0
    end
    unit = 0.0
    for b in 0:N, a in 0:N
        U = Float64[V[i, a + 1] * V[j, b + 1] for i in 1:N + 1, j in 1:N + 1]
        A = Vi * U * transpose(Vi)
        A[a + 1, b + 1] -= 1.0
        unit = max(unit, maximum(abs, A))
    end
    square = Float64[2.0]
    lower = reshape(Float64[(V[i, N] + 1.0) * (V[j, N] - 0.5 * ξ[j]) for i in 1:N + 1, j in 1:N + 1], 1, N + 1, N + 1)
    top = reshape(Float64[V[i, N + 1] for i in 1:N + 1, j in 1:N + 1], 1, N + 1, N + 1)
    rows = maximum(abs(sum(I[b, :, h]) - 1.0) for b in 1:N + 1, h in 1:2)
    return String[
        "nodes=$(repr(ξ))", "weights=$(repr(ω))",
        "upper_half=$(repr(maximum(abs, I[:, :, 1] * ξ .- (ξ .+ 1) ./ 2)))",
        "lower_half=$(repr(maximum(abs, I[:, :, 2] * ξ .- (ξ .- 1) ./ 2)))",
        "row_sums=$(repr(rows))",
        "identity=$(repr(maximum(abs, product)))",
        "unit_coefficient=$(repr(unit))",
        "degree_below_N=$(repr(modal(lower, ξ, ω, square, square)[1]))",
        "top_mode=$(repr(modal(top, ξ, ω, square, square)[1]))",
    ]
end

"The control's recurrence against the solver's own function, at the nodes."
function solver_legendre(run)
    ξ = nodes(run)
    N = length(ξ) - 1
    V = vandermonde(ξ)
    L = Jexpresso.St_Legendre{Jexpresso.TFloat}(0.0, 0.0, 0.0, 0.0)
    worst, same = 0.0, 0
    for k in 0:N, i in 1:N + 1
        Base.invokelatest(Jexpresso.LegendreAndDerivativeAndQ!, L, k, ξ[i])
        theirs = Float64(L.legendre)
        worst = max(worst, abs(theirs - V[i, k + 1]))
        same += theirs === V[i, k + 1]
    end
    return String["largest_difference=$(repr(worst))", "equal_bits=$same", "of=$((N + 1)^2)"]
end

"A hash of the parameters' uaux, which B4.1's snapshot does not hold."
uaux_hash(run) = string(hash(run.prob.p.uaux); base=16)

"Nanoseconds of each of k calls of one indicator on the solution, after one call."
function kernel_ns(run, which, k)
    values = solution(run)
    ξ, ω, I = nodes(run), weights(run), halves(run)
    hx, hy = spans(run)
    mesh = mesh_of(run)
    once() = which == "modal" ? modal(values, ξ, ω, hx, hy) : jump_lists(values, mesh, I, ω, hx, hy)
    once()
    out = Vector{Int64}(undef, k)
    for i in 1:k
        t0 = time_ns()
        once()
        out[i] = Int64(time_ns() - t0)
    end
    return out
end
end
'''


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b41_dry_run.jl")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob, _ = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2

    # The deck and the Julia file read these from the environment.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B41_MODE"] = "host"
    os.environ["B41_MESH"] = args.mesh
    os.environ["B41_CASES"] = os.path.abspath(args.cases)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "calls_per_block", K)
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
    from contract.solver_contract import REFINE
    from tools.scripted_harness import fractions

    line("record", "numpy", np.__version__)

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]

    def spread(values):
        """Least, middle and most of a block, in microseconds."""
        ordered = sorted(float(v) for v in values)
        return round(ordered[0], 2), round(ordered[len(ordered) // 2], 2), round(ordered[-1], 2)

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the control expects one")
        return int(found[0])

    def agree(got, want):
        """Equal bits, of how many, the largest absolute difference, the largest relative one above 1e-12."""
        diff = np.abs(got - want)
        big = np.abs(want) > 1e-12
        relative = float((diff[big] / np.abs(want[big])).max()) if big.any() else 0.0
        return int((got == want).sum()), got.size, repr(float(diff.max())), repr(relative)

    def copied(array):
        return np.array(np.asarray(array), dtype=np.float64, copy=True)

    # --- The numpy readings: they share no line with the Julia ones ---

    def modal_by_numpy(values, xi, h):
        """The modal indicator with numpy's Legendre matrix and a numerical inverse."""
        n = xi.size - 1
        inverse = np.linalg.inv(np.polynomial.legendre.legvander(xi, n))
        modes = np.einsum("ki,eij,lj->ekl", inverse, values, inverse)
        gamma = 2.0 / (2.0 * np.arange(n + 1) + 1.0)
        k, m = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        top = np.maximum(k, m) == n
        energy = (modes**2 * gamma[:, None] * gamma[None, :] * top).sum(axis=(1, 2))
        return np.sqrt(h[:, 0] * h[:, 1] / 4.0 * energy)

    def trace(values, p, face):
        """An element's trace on a contract face, ascending: 0 x-min, 1 x-max, 2 y-min, 3 y-max."""
        if face == 0:
            return values[p, 0, :]
        if face == 1:
            return values[p, -1, :]
        if face == 2:
            return values[p, :, 0]
        return values[p, :, -1]

    def segments(state):
        """Every piece of every element's interior boundary, from the state's neighbors.

        Yields (p, face, q, length, which): which is 'same' for a neighbor at
        the element's level, 'child' with the half when p is the finer side,
        and 'parent' with the half when p is the coarser side. The half is
        numpy's index into interp's third axis: 0 the upper half, 1 the lower.
        """
        for p in range(state.n_active):
            for face in range(4):
                tangent = 1 if face < 2 else 0
                first, second = (int(q) for q in state.neighbors[p, face])
                if first < 0:
                    continue
                if second >= 0:
                    # Slots ascend along the tangential axis: the first is the lower half.
                    yield p, face, first, float(state.h[first, tangent]), ("parent", 1)
                    yield p, face, second, float(state.h[second, tangent]), ("parent", 0)
                elif state.level[first] < state.level[p]:
                    half = 0 if state.centroid[p, tangent] > state.centroid[first, tangent] else 1
                    yield p, face, first, float(state.h[p, tangent]), ("child", half)
                else:
                    yield p, face, first, float(state.h[p, tangent]), ("same", -1)

    def jump_by_neighbors(values, state, weights, interp):
        """The face-jump indicator and the interior length, from the state's neighbors."""
        num = np.zeros(state.n_active)
        length = np.zeros(state.n_active)
        for p, face, q, extent, (kind, half) in segments(state):
            mine, theirs = trace(values, p, face), trace(values, q, face ^ 1)
            if kind == "parent":
                difference = theirs - interp[:, :, half] @ mine
            elif kind == "child":
                difference = mine - interp[:, :, half] @ theirs
            else:
                difference = mine - theirs
            num[p] += extent / 2.0 * float(np.sum(weights * np.abs(difference)))
            length[p] += extent
        return np.where(length > 0, num / np.where(length > 0, length, 1.0), 0.0), length

    def steps_closed_form(state):
        """The face jump of one constant per element: no quadrature and no interp."""
        constant = ((np.arange(state.n_active) + 1) % 7) * 0.125
        num = np.zeros(state.n_active)
        length = np.zeros(state.n_active)
        for p, _, q, extent, _ in segments(state):
            num[p] += extent * abs(constant[p] - constant[q])
            length[p] += extent
        return np.where(length > 0, num / np.where(length > 0, length, 1.0), 0.0)

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        snap = jl.seval("Main.b41_snap")
        unmoved = jl.seval("Main.b41_unmoved")
        close = jl.seval("Main.b41_close")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")
        jl.seval(JULIA)
        facts = jl.seval("B52Ctl.facts")
        census = jl.seval("B52Ctl.census")
        touching = jl.seval("B52Ctl.touching")
        read = jl.seval("B52Ctl.read")
        nodes = jl.seval("B52Ctl.nodes")
        weights_of = jl.seval("B52Ctl.weights")
        halves = jl.seval("B52Ctl.halves")
        basis_facts = jl.seval("B52Ctl.basis_facts")
        solver_legendre = jl.seval("B52Ctl.solver_legendre")
        uaux_hash = jl.seval("B52Ctl.uaux_hash")
        kernel_ns = jl.seval("B52Ctl.kernel_ns")

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        info = adapter.describe()
        line("record", "the_adapter_lists", "indicators", list(info.indicators), "reductions", list(info.reductions))

        state = adapter.reset(DEFAULT_IC, 1, 0)

        # --- The basis and interp, once ---
        run = adapter._run
        xi, weights, interp = copied(nodes(run)), copied(weights_of(run)), copied(halves(run))
        line("basis", *list(basis_facts(run)))
        if xi.size == 5:
            root = math.sqrt(3.0 / 7.0)
            line("basis", "nodes_from_the_five_point_set",
                 repr(float(np.abs(xi - np.array([-1.0, -root, 0.0, root, 1.0])).max())),
                 "weights_from_the_five_point_set",
                 repr(float(np.abs(weights - np.array([0.1, 49.0 / 90.0, 32.0 / 45.0, 49.0 / 90.0, 0.1])).max())))
        line("basis", "interp_in_numpy", f"dtype={interp.dtype} shape={interp.shape}",
             "upper_half", repr(float(np.abs(interp[:, :, 0] @ xi - (xi + 1) / 2).max())),
             "lower_half", repr(float(np.abs(interp[:, :, 1] @ xi - (xi - 1) / 2).max())))
        try:
            line("solver", *list(solver_legendre(run)))
        except Exception as error:  # the solver's function may not be reachable by this name
            line("solver", "not_read", f"{type(error).__name__}: {str(error).splitlines()[0][:160]}")

        readings = [0]

        def call(kind, label):
            """One field and both indicators through the control's lines, with B4.1's snapshot around it."""
            run = adapter._run
            before = snap(run)
            epoch, aux = int(epoch_now()), str(uaux_hash(run))
            values, modal, jump, length, wall = (copied(x) for x in read(run, kind))
            unmoved(label, before, run)
            if int(epoch_now()) != epoch:
                line("record", "epoch_moved_across_a_reading", label, epoch, int(epoch_now()))
            if str(uaux_hash(run)) != aux:
                line("record", "uaux_moved_across_a_reading", label)
            readings[0] += 1
            return values, {"modal": modal, "face_jump": jump}, length, wall

        def reading(label):
            """Everything read at one state. Returns both indicators on the solution, by name."""
            run = adapter._run
            current = adapter.get_state()
            n = current.n_active
            line("fact", label, *list(facts(run)))
            line("census", label, *[int(c) for c in census(run)])
            kept = {}
            for kind in FIELDS:
                values, got, length, wall = call(kind, f"{label} {kind}")
                for name in INDICATORS:
                    a = got[name]
                    line("value", label, kind, name, a.shape, repr(float(a.min())), repr(float(a.max())),
                         repr(float(a.sum())), int((a == 0).sum()), int((a < 0).sum()),
                         int((~np.isfinite(a)).sum()), digest(a))
                line("numpy", label, kind, "modal", *agree(got["modal"], modal_by_numpy(values, xi, current.h)))
                by_state, length_by_state = jump_by_neighbors(values, current, weights, interp)
                line("numpy", label, kind, "face_jump", *agree(got["face_jump"], by_state))
                if kind == "solution":
                    kept = got
                    largest = float(np.abs(values).max())
                    worst = float(got["face_jump"].max())
                    line("noise", label, repr(largest), repr(worst), repr(worst / largest if largest > 0 else 0.0))
                    at = int(np.unravel_index(np.argmax(values), values.shape)[0])
                    line("peak", label, "element", at, "modal", repr(float(got["modal"][at])))
                    perimeter = 2.0 * (current.h[:, 0] + current.h[:, 1])
                    line("lengths", label,
                         repr(float((np.abs(length - length_by_state) / perimeter).max())),
                         repr(float((np.abs(length + wall - perimeter) / perimeter).max())),
                         "elements_with_a_wall", int((wall > 0).sum()))
                elif kind == "steps":
                    line("closed", label, *agree(got["face_jump"], steps_closed_form(current)))
                else:
                    above = set(int(e) for e in np.flatnonzero(got["face_jump"] > FLOOR))
                    listed = set(int(e) - 1 for e in touching(run))
                    least = min((float(got["face_jump"][e]) for e in listed), default=0.0)
                    line("touch", label, "above_the_floor", len(above), "of_a_2:1_face", len(listed),
                         "equal_sets", above == listed, "of", n, "above_only", len(above - listed),
                         "listed_only", len(listed - above), "least_listed", repr(least))
            return kept

        def timed(label):
            run = adapter._run
            for visit in (1, 2):
                for name in INDICATORS:
                    line("time", label, name, visit, *spread(np.asarray(kernel_ns(run, name, K)) / 1e3), K)

        # --- The walk: the base mesh, three refines of one point, one round of all HOLD ---
        kept = reading("base16")
        timed("base16")
        for number in (1, 2, 3):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            old_count = state.n_active
            state, report = adapter.apply_marks(marks)
            print(flush=True)
            label = f"refine{number}"
            line("round", label, old_count, state.n_active, "epoch", state.mesh_epoch)
            new = reading(label)
            unchanged = np.flatnonzero(report.new_kind == 0)
            source = report.new_to_old[unchanged, 0]
            for name in INDICATORS:
                same = int((new[name][unchanged] == kept[name][source]).sum())
                line("kept", label, name, "unchanged", unchanged.size, "kept_their_value", same)
            kept = new
        old_count = state.n_active
        state, report = adapter.apply_marks(np.zeros(state.n_active, dtype=np.int8))
        print(flush=True)
        line("round", "hold", old_count, state.n_active, "epoch", state.mesh_epoch)
        new = reading("hold")
        for name in INDICATORS:
            line("hold", "hold", name, "equal_bits", bool(np.array_equal(new[name], kept[name])))
        timed("hold43")

        line("record", "readings_between_snapshots", readings[0])
        line("record", "epoch_at_the_end", int(epoch_now()))
        line("record", "julia_failed_checks", int(close()))

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

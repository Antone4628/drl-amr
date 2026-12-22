"""Bridge B6.3, the control: the mass of a run's solution, read by the control's own lines.

Run before any production change. It builds one ``JexpressoBackend`` on the
bridge's own case and brings the run to a state by the public ``apply_marks``
and by the adapter's existing ``_advance``. At each state its own Julia lines
read the mass four ways, and nothing here advances or adapts a run by itself:

    summary     the glue's ``run_summary``, the reading every probe since
                B1.3 has printed: ``dot(M, view(u, 1:npoin))``, as text
    own         the same call, made here on the parameters' ``M`` and the
                run's solution vector
    products    the sum of ``M .* u``, the arithmetic B6.1's control used
    quadrature  LGL quadrature of the solution element by element, from the
                weights and the state's element sizes, with no ``M`` in it

``own`` is the reading the item leans to build, per variable, by the layout
of the solution vector: variable v is entries (v - 1) * npoin + 1 to
v * npoin. ``quadrature`` says what ``M`` holds. Two fields made by hand say
it again: the constant 1 must read the domain's area, and a coordinate must
read the area times the domain's mean of it.

The readings, each sequence from a reset onto the base mesh (``P`` is the
element that holds B3.1's fixed point):

    base     L0, an interval, L0_end, an interval, L0_again_end
    level1   start, refine P, L1, an interval, L1_end, refine P, t1_L2, an
             interval, t1_L2_end
    level2   start, refine P, mid1, refine P, L2, an interval, L2_end
    level3   start, refine P three times (mid1, mid2, L3), an interval, L3_end

Seventeen readings, six intervals and seven rounds, one of them after an
advance.

The expectations, written before the first run:

    K1   M is a Vector{Float64} with one entry per node, every entry
         positive, and the solution vector has npoin entries for one variable
    K2   the sum of M is the domain's area, to 1e-11 relative
    K3   the control's own dot has the bits of run_summary's mass, and so has
         the first entry of the per-variable reading, which has one entry
    K4   the quadrature with no M in it agrees with the dot to 1e-11 of the
         area times the solution's largest absolute value
    K5   the sum of products agrees with the dot to 1e-13 of the same scale
         (how many readings differ by bits is recorded)
    K6   the constant 1 reads the area, and x and y read the area times the
         domain's mean x and mean y, to 1e-11 of the area times the domain's
         largest absolute coordinate
    K7   on arrays made by hand with three variables, M = [1, 3] and
         u = [1, 1, 2, 0, 0, 5], the reading is [4, 2, 15] exactly
    K8   across an interval the mass moves by at most 1e-12 relative on the
         periodic mesh; on the walled mesh it is a record
    K9   across a round the mass moves by at most 1e-14 relative, at time 0
         and after an advance, on both meshes
    K10  a reading leaves the run: the solution, the parameters' uaux, the
         time, the counters and the held problem

Lines, tab-separated:

    fact    sequence, label, the element count, the time, then what M and the
            solution vector are, as name and value pairs
    mass    sequence, label, then the four readings as name and value pairs
    field   sequence, label, the readings of 1, x and y, the area and the
            two means
    drift   interval or round, sequence, the two labels, the relative move
    hand    the three-variable reading
    kept    sequence, label: whether the reading left the run
    round   sequence, label, the counts before and after, the epoch
    time    the per-variable reading, seconds a call, by visit
    expect  the ten expectations
    record  everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b63_controls.py --mesh periodic --cases /path/to/cases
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
TREE = "38a9026bf28d938aa8fc8e21bc37455afe695dfd"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e"),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
# Base steps per interval: the deck's own.
FREQ = 20
# Declared before the first run.
AREA_BOUND = 1.0e-11
QUADRATURE_BOUND = 1.0e-11
PRODUCTS_BOUND = 1.0e-13
FIELD_BOUND = 1.0e-11
INTERVAL_BOUND = 1.0e-12
ROUND_BOUND = 1.0e-14
HAND = "4.0 2.0 15.0"
READINGS = 17
INTERVALS = 6
ROUNDS = 7

# The control's own Julia lines, evaluated once in Julia's Main. They read the
# parameters and the solution the run holds and write nothing.
JULIA = r'''
module B63Control
using JexpressoGlue
using LinearAlgebra
using SHA
const G = JexpressoGlue

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
counters(run) = string(run.adapts, " ", run.segments, " ", G.mesh_epoch())
finest(run) = Int(maximum(run.prob.p.mesh.ad_lvl; init=0))
text(parts...) = join(map(string, parts), "\t")

"The control's own reading of the layout: variable v is entries (v - 1) * n + 1 to v * n of the vector."
function masses(u, M, nvar)
    n = length(M)
    return [dot(M, view(u, ((v - 1) * n + 1):(v * n))) for v in 1:nvar]
end

"LGL quadrature of variable 1 from the weights and the elements' sizes, with no mass matrix in it."
function quadrature(run)
    params = run.prob.p
    values = G.solution_values(run.u, params.mesh, Int(params.neqs))
    w = G.solver_weights(params)
    h = G.mesh_state(run).h
    total = 0.0
    for e in axes(values, 1)
        part = 0.0
        for j in axes(values, 3), i in axes(values, 2)
            part += w[i] * w[j] * values[e, i, j, 1]
        end
        total += part * h[e, 1] * h[e, 2] / 4
    end
    return total
end

"What the mass matrix and the solution vector are, as name and value pairs."
function facts(run)
    params = run.prob.p
    M, u = params.M, run.u
    return text("type", string(typeof(M)), "length", length(M), "npoin", Int(params.mesh.npoin),
        "neqs", Int(params.neqs), "u_type", string(typeof(u)), "u_length", length(u),
        "positive", all(>(0), M), "least", repr(Float64(minimum(M))), "sum", repr(Float64(sum(M))),
        "m_digest", digest(M), "m_id", string(objectid(M); base=16))
end

"The four readings of the mass at the run's state, as name and value pairs."
function reading(run)
    params = run.prob.p
    M, u = params.M, run.u
    npoin = Int(params.mesh.npoin)
    summary = Dict(G.run_summary(run))["mass"]
    own = dot(M, view(u, 1:npoin))
    listed = masses(u, M, Int(params.neqs))
    products = length(M) == length(u) ? sum(Float64.(vec(M)) .* u) : NaN
    return text("summary", summary, "own", repr(own),
        "bits", summary != "not computed" && parse(Float64, summary) === own,
        "listed", repr(listed[1]), "listed_bits", listed[1] === own, "count", length(listed),
        "products", repr(products), "quadrature", repr(quadrature(run)),
        "u_max", repr(Float64(maximum(abs, u))))
end

"The mass matrix against three fields made by hand: the constant 1 and the two coordinates."
function fields(run)
    params = run.prob.p
    M = params.M
    npoin = Int(params.mesh.npoin)
    x = [Float64(params.mesh.coords[1, ip]) for ip in 1:npoin]
    y = [Float64(params.mesh.coords[2, ip]) for ip in 1:npoin]
    return text("one", repr(dot(M, ones(npoin))), "x", repr(dot(M, x)), "y", repr(dot(M, y)))
end

"The layout on arrays made by hand: two nodes, three variables."
hand() = join(map(string, masses([1.0, 1.0, 2.0, 0.0, 0.0, 5.0], [1.0, 3.0], 3)), " ")

"Seconds a call of the per-variable reading, over a thousand calls after one."
function timing(run)
    params = run.prob.p
    M, u, nvar = params.M, run.u, Int(params.neqs)
    masses(u, M, nvar)
    began = time_ns()
    for _ in 1:1000
        masses(u, M, nvar)
    end
    return repr((time_ns() - began) / 1.0e12)
end

same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
keep(run) = (u=copy(run.u), aux=hash(run.prob.p.uaux), time=run.time, counters=counters(run),
    prob=objectid(run.prob))
kept(run, k) = string(same_bits(run.u, k.u), " ", hash(run.prob.p.uaux) == k.aux, " ", run.time === k.time, " ",
    counters(run) == k.counters, " ", objectid(run.prob) == k.prob)
end
'''
HELPERS = ("facts", "reading", "fields", "hand", "timing", "keep", "kept", "finest")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def pairs(fields):
    return dict(zip(fields[0::2], fields[1::2], strict=False))


def main():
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

    import numpy as np

    from backends.jexpresso.backend import JexpressoBackend
    from contract.solver_contract import REFINE
    from tools.scripted_harness import fractions

    line("record", "numpy", np.__version__)

    facts = {}  # (sequence, label) -> what M and the solution vector are
    reads = {}  # (sequence, label) -> the four readings
    hands = {}  # (sequence, label) -> the hand fields' readings
    geometry = {}  # (sequence, label) -> (area, lo, hi)
    intervals = []  # (sequence, label before, label after)
    rounds = []
    kept_all = []
    periodic = []
    hand = []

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
        j = {name: jl.seval("B63Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        hand.append(str(j["hand"]()))
        line("hand", hand[0])

        def read(sequence, label, state):
            """The control's readings at the state the run is on, with the run checked before and after."""
            key = (sequence, label)
            before = j["keep"](adapter._run)
            fact = str(j["facts"](adapter._run)).split("\t")
            got = str(j["reading"](adapter._run)).split("\t")
            made = str(j["fields"](adapter._run)).split("\t")
            verdict = str(j["kept"](adapter._run, before))
            lo, hi = state.domain_lo.astype(np.float64), state.domain_hi.astype(np.float64)
            area = float(np.prod(hi - lo))
            facts[key], reads[key], hands[key] = pairs(fact), pairs(got), pairs(made)
            geometry[key] = (area, lo.tolist(), hi.tolist())
            if not periodic:
                periodic.append(tuple(bool(p) for p in state.periodic.tolist()))
            line("fact", sequence, label, "n", state.n_active, "time", repr(state.time),
                 "finest", int(j["finest"](adapter._run)), *fact)
            line("mass", sequence, label, *got)
            line("field", sequence, label, *made, "area", repr(area),
                 "mean_x", repr((lo[0] + hi[0]) / 2), "mean_y", repr((lo[1] + hi[1]) / 2))
            kept_all.append(verdict == "true true true true true")
            line("kept", sequence, label, verdict)
            return label

        def refine(sequence, state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            new, _report = adapter.apply_marks(marks)
            line("round", sequence, "refine_at_point", "n", state.n_active, new.n_active,
                 "epoch", state.mesh_epoch, new.mesh_epoch)
            return new

        def advance(sequence):
            when, steps = adapter._advance()
            line("record", "advance", sequence, repr(when), steps)
            return adapter.get_state()

        def refined(sequence, before, after):
            """A refine of P between the reading `before`, already taken, and the reading `after`."""
            read(sequence, after, refine(sequence, adapter.get_state()))
            rounds.append((sequence, before, after))

        def interval(sequence, before, after):
            """An interval between the reading `before`, already taken, and the reading `after`."""
            read(sequence, after, advance(sequence))
            intervals.append((sequence, before, after))

        read("base", "L0", adapter.reset(DEFAULT_IC, FREQ, 0))
        line("time", "per_variable_reading", "L0", "visit", 1, str(j["timing"](adapter._run)))
        interval("base", "L0", "L0_end")
        interval("base", "L0_end", "L0_again_end")

        read("level1", "start", adapter.reset(DEFAULT_IC, FREQ, 0))
        refined("level1", "start", "L1")
        interval("level1", "L1", "L1_end")
        refined("level1", "L1_end", "t1_L2")
        interval("level1", "t1_L2", "t1_L2_end")

        read("level2", "start", adapter.reset(DEFAULT_IC, FREQ, 0))
        refined("level2", "start", "mid1")
        refined("level2", "mid1", "L2")
        interval("level2", "L2", "L2_end")

        read("level3", "start", adapter.reset(DEFAULT_IC, FREQ, 0))
        refined("level3", "start", "mid1")
        refined("level3", "mid1", "mid2")
        refined("level3", "mid2", "L3")
        interval("level3", "L3", "L3_end")
        line("time", "per_variable_reading", "L3_end", "visit", 1, str(j["timing"](adapter._run)))
        line("time", "per_variable_reading", "L3_end", "visit", 2, str(j["timing"](adapter._run)))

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

    def number(table, key, name):
        try:
            return float(table[key][name])
        except (KeyError, ValueError):
            return float("nan")

    def worst_of(values):
        """The largest of some values; infinite when there is none or one is not a number."""
        values = list(values)
        return float("inf") if not values or any(math.isnan(v) for v in values) else max(values)

    def scale(key):
        """The area times the solution's largest absolute value: a bound on the mass's size."""
        return geometry[key][0] * number(reads, key, "u_max")

    wrong = [key for key, f in facts.items()
             if not (f.get("type") == "Vector{Float64}" and f.get("length") == f.get("npoin")
                     and f.get("neqs") == "1" and f.get("u_type") == "Vector{Float64}"
                     and f.get("u_length") == f.get("npoin") and f.get("positive") == "true")]
    types = sorted({(f.get("type"), f.get("u_type"), f.get("neqs")) for f in facts.values()})
    expect("K1_M_is_a_vector_of_float64_with_one_positive_entry_a_node", len(facts) == READINGS and not wrong,
           "readings", len(facts), "types", types, "wrong", wrong)

    worst = worst_of(abs(number(facts, key, "sum") - geometry[key][0]) / geometry[key][0] for key in facts)
    areas = sorted({geometry[key][0] for key in facts})
    expect("K2_the_sum_of_M_is_the_domains_area", len(facts) == READINGS and worst <= AREA_BOUND,
           "bound", AREA_BOUND, "worst", repr(worst), "areas", areas)

    wrong = [key for key, r in reads.items()
             if not (r.get("bits") == "true" and r.get("listed_bits") == "true" and r.get("count") == "1")]
    expect("K3_the_controls_dot_has_the_bits_of_run_summarys_mass", len(reads) == READINGS and not wrong,
           "readings", len(reads), "wrong", wrong)

    def apart(key, name):
        return abs(number(reads, key, name) - number(reads, key, "own")) / scale(key)

    worst = worst_of(apart(key, "quadrature") for key in reads)
    expect("K4_a_quadrature_with_no_M_in_it_agrees_with_the_dot", len(reads) == READINGS and worst <= QUADRATURE_BOUND,
           "bound", QUADRATURE_BOUND, "worst", repr(worst))

    worst = worst_of(apart(key, "products") for key in reads)
    differ = sum(1 for r in reads.values() if r.get("products") != r.get("own"))
    expect("K5_the_sum_of_products_agrees_with_the_dot_to_rounding", len(reads) == READINGS and worst <= PRODUCTS_BOUND,
           "bound", PRODUCTS_BOUND, "worst", repr(worst), "readings_that_differ_by_bits", differ)

    worst = float("inf") if not hands else 0.0
    for key in hands:
        area, lo, hi = geometry[key]
        size = area * max(1.0, *(abs(v) for v in lo + hi))
        wanted = {"one": area, "x": area * (lo[0] + hi[0]) / 2, "y": area * (lo[1] + hi[1]) / 2}
        for name, value in wanted.items():
            off = abs(number(hands, key, name) - value) / size
            worst = float("inf") if math.isnan(off) else max(worst, off)
    expect("K6_the_constant_and_the_coordinates_read_the_area_and_its_means",
           len(hands) == READINGS and worst <= FIELD_BOUND, "bound", FIELD_BOUND, "worst", repr(worst))

    expect("K7_three_variables_on_arrays_made_by_hand", hand == [HAND], "read", hand, "expected", HAND)

    def drift(kind, moves):
        worst = float("inf") if not moves else 0.0
        for sequence, before, after in moves:
            first, last = number(reads, (sequence, before), "own"), number(reads, (sequence, after), "own")
            move = abs(last - first) / abs(first)
            line("drift", kind, sequence, before, after, repr(move), repr(first), repr(last))
            worst = float("inf") if math.isnan(move) else max(worst, move)
        return worst

    worst = drift("interval", intervals)
    if periodic == [(True, True)]:
        expect("K8_mass_across_an_interval", len(intervals) == INTERVALS and worst <= INTERVAL_BOUND,
               "bound", INTERVAL_BOUND, "worst", repr(worst))
    else:
        expect("K8_mass_across_an_interval", len(intervals) == INTERVALS and worst < float("inf"),
               "walled: recorded, not judged", "worst", repr(worst))

    worst = drift("round", rounds)
    expect("K9_mass_across_a_round", len(rounds) == ROUNDS and worst <= ROUND_BOUND,
           "bound", ROUND_BOUND, "worst", repr(worst))

    expect("K10_a_reading_leaves_the_run", len(kept_all) == READINGS and all(kept_all),
           "guards", len(kept_all), "not_kept", kept_all.count(False))

    same_m = [(s, a, b) for s, a, b in intervals
              if facts.get((s, a), {}).get("m_digest") == facts.get((s, b), {}).get("m_digest")]
    line("record", "intervals_across_which_M_keeps_its_digest", len(same_m), "of", len(intervals))
    line("record", "periodic", periodic)
    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

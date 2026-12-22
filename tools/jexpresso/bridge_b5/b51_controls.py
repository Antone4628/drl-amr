"""Bridge B5.1, the control: the solution read element by element, and what crosses.

Run before the item's registry is designed in code and before ``backend.py``
builds ``compute_error``. It builds one ``JexpressoBackend`` on the bridge's
own case and reads the run the adapter holds with lines of its own, evaluated
in Julia's Main: no function of the glue is called for a value. It judges
nothing of its own: every line is a record, and the ``check N3`` lines are
B4.1's reporter's, printed by ``b41_unmoved`` around every reading.

What it settles, at time 0, on the base mesh and after each round of a walk
(B3.1's fixed point refined three times, then one round of all HOLD):

  the layout   the solution vector gathered through ``connijk`` by the
               control's own arithmetic, against the same gather through the
               solver's ``u2uaux!`` into a fresh array
  the names    how a Python list and a Python tuple of ``str`` arrive in
               Julia, and whether ``String(name)`` converts each
  the return   how a ``Vector{Matrix{Float64}}`` and a tuple of matrices
               arrive in Python, and what ``numpy.asarray`` makes of one
  two stand-ins  ``standin_range`` (an element's largest nodal value less its
               smallest) and ``standin_absmean`` (the mean of the absolute
               nodal values), under ``scalar`` and ``per_variable``: twice,
               in both orders, alone, and against a reading made in numpy
  a round      whether an element a round leaves unchanged keeps its two
               values bit for bit, and whether a round of all HOLD does
  the consumer ``agent.round_cache.read_round`` on a stand-in backend whose
               ``compute_error`` is the control's function, and on the mock
  the cost     recorded, in two visits, never a signal

A reading that moves ``mesh_epoch`` or the parameters' ``uaux``, which B4.1's
snapshot does not hold, prints a ``record`` line saying so; none is expected.

Lines, tab-separated:

    fact     label, name=value pairs of the run's sizes and types
    layout   label, n_active, whether the two gathers are equal bit for bit
    arrive   what was passed, the type Julia saw, its element types, the
             reduction's type, whether String() converted every name
    crossed  what was returned, Python's type of it and of one item, and the
             array numpy made: dtype, shape, owndata, writeable, F and C order
    value    label, reduction, name, shape, least, most, sum, zeros,
             negatives, non-finite, a digest of the bytes
    again    label, whether a second call gave equal bits in other memory
    order    label, whether [a, b], [b, a], [a] and [b] gave equal bits
    reduce   label, whether per_variable equals scalar bit for bit, the shape
    numpy    label, name, how many elements equal numpy's reading bit for
             bit, the largest relative difference
    round    label, the counts before and after, the epoch
    kept     label, name, unchanged elements, how many kept their value
    hold     label, name, whether the round of all HOLD left equal bits
    cache    backend, reduction, n_active, n_comp, the arrays' flags
    refuse   what was asked, what was raised
    time     label, layer, visit, least, middle and most in microseconds,
             the number of calls
    record   everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b51_controls.py --mesh periodic \
        --julia-file /path/to/b41_dry_run.jl --cases /path/to/cases
"""

import argparse
import dataclasses
import hashlib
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
NAMES = ("standin_range", "standin_absmean")
REDUCTIONS = ("scalar", "per_variable")
# Calls in one timed block.
K = 200

# The control's own reading of the run, evaluated once in Julia's Main. It
# calls no function of the glue. The one solver function it calls is
# u2uaux!, into an array of its own.
JULIA = r'''
module B51Ctl
import Jexpresso

sizes(run) = (Int(run.prob.p.mesh.npoin), Int(run.prob.p.mesh.nelem), Int(run.prob.p.mesh.ngl), Int(run.prob.p.neqs))

function facts(run)
    params = run.prob.p
    mesh = params.mesh
    npoin, nelem, ngl, nvar = sizes(run)
    return String[
        "npoin=$npoin", "nelem=$nelem", "ngl=$ngl", "nvar=$nvar",
        "u_length=$(length(run.u))", "u_type=$(typeof(run.u))",
        "connijk_size=$(size(mesh.connijk))", "connijk_eltype=$(eltype(mesh.connijk))",
        "uaux_size=$(size(params.uaux))",
        "least_node=$(minimum(mesh.connijk))", "most_node=$(maximum(mesh.connijk))",
        "distinct_nodes=$(length(unique(mesh.connijk)))",
    ]
end

"The solution element by element, (nelem, ngl, ngl, nvar), by the control's own arithmetic."
function gather(run)
    mesh = run.prob.p.mesh
    npoin, nelem, ngl, nvar = sizes(run)
    u = run.u
    length(u) == npoin * nvar || error("The solution has $(length(u)) entries for $npoin nodes and $nvar variables.")
    values = Array{Float64,4}(undef, nelem, ngl, ngl, nvar)
    for v in 1:nvar, j in 1:ngl, i in 1:ngl, e in 1:nelem
        values[e, i, j, v] = u[(v - 1) * npoin + mesh.connijk[e, i, j, 1]]
    end
    return values
end

"The same array through the solver's own u2uaux!, into a fresh node-by-variable matrix."
function gather_solver(run)
    mesh = run.prob.p.mesh
    npoin, nelem, ngl, nvar = sizes(run)
    nodes = Matrix{Float64}(undef, npoin, nvar)
    Base.invokelatest(Jexpresso.u2uaux!, nodes, run.u, nvar, npoin)
    values = Array{Float64,4}(undef, nelem, ngl, ngl, nvar)
    for v in 1:nvar, j in 1:ngl, i in 1:ngl, e in 1:nelem
        values[e, i, j, v] = nodes[mesh.connijk[e, i, j, 1], v]
    end
    return values
end

layout_equal(run) = isequal(gather(run), gather_solver(run))

"A hash of the parameters' uaux, which B4.1's snapshot does not hold."
uaux_hash(run) = string(hash(run.prob.p.uaux); base=16)

standin_range(values) =
    Float64[maximum(view(values, e, :, :)) - minimum(view(values, e, :, :)) for e in axes(values, 1)]
standin_absmean(values) =
    Float64[sum(abs, view(values, e, :, :)) / (size(values, 2) * size(values, 3)) for e in axes(values, 1)]
const STANDINS = Dict{String,Any}("standin_range" => standin_range, "standin_absmean" => standin_absmean)

"One (nelem, n_comp) matrix per name, in the order asked, each made for this call."
function errors(run, names, reduction)
    wanted = String[String(name) for name in names]
    kind = String(reduction)
    all = gather(run)
    nvar = size(all, 4)
    columns = kind == "per_variable" ? collect(1:nvar) :
              kind == "scalar" ? (nvar == 1 ? [1] : error("scalar: $nvar variables and none declared.")) :
              error("reduction: $kind")
    out = Matrix{Float64}[]
    for name in wanted
        indicator = STANDINS[name]
        matrix = Matrix{Float64}(undef, size(all, 1), length(columns))
        for (c, v) in enumerate(columns)
            matrix[:, c] = indicator(all[:, :, :, v])
        end
        push!(out, matrix)
    end
    return out
end

errors_tuple(run, names, reduction) = Tuple(errors(run, names, reduction))

"What Julia was handed: the container's type, its elements' types, the reduction's type."
function arrival(names, reduction)
    converted = try
        String[String(name) for name in names]
        true
    catch
        false
    end
    return String[string(typeof(names)), join(unique(string.(typeof.(collect(names)))), ","),
                  string(typeof(reduction)), string(converted)]
end

function errors_ns(run, names, reduction, k)
    wanted = String[String(name) for name in names]
    kind = String(reduction)
    out = Vector{Int64}(undef, k)
    for i in 1:k
        t0 = time_ns()
        errors(run, wanted, kind)
        out[i] = Int64(time_ns() - t0)
    end
    return out
end

function gather_ns(run, k)
    out = Vector{Int64}(undef, k)
    for i in 1:k
        t0 = time_ns()
        gather(run)
        out[i] = Int64(time_ns() - t0)
    end
    return out
end
end
'''


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


class WithErrors:
    """A backend whose describe() lists the stand-ins and whose compute_error is the control's.

    Every other verb is the adapter's. The checks and their messages are the
    mock's, so a caller meets the same refusals.
    """

    def __init__(self, inner, errors):
        self.inner = inner
        self.errors = errors
        self.crossings = 0

    def describe(self):
        return dataclasses.replace(self.inner.describe(), indicators=NAMES, reductions=REDUCTIONS)

    def compute_error(self, indicators, reduction):
        import numpy as np

        unknown = [name for name in indicators if name not in NAMES]
        if unknown:
            raise ValueError(f"indicators: unknown names {unknown}, expected names from {list(NAMES)}")
        if reduction not in REDUCTIONS:
            raise ValueError(f"reduction: {reduction!r}, expected one of {list(REDUCTIONS)}")
        names = list(dict.fromkeys(indicators))
        if not names:
            return {}
        self.crossings += 1
        out = {}
        for name, matrix in zip(names, self.errors(self.inner._run, names, reduction), strict=True):
            view = np.asarray(matrix)
            view.flags.writeable = False
            out[name] = view
        return out

    def __getattr__(self, name):
        return getattr(self.inner, name)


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

    from agent.round_cache import read_round
    from backends.jexpresso.backend import JexpressoBackend
    from backends.mock_quad.backend import MockQuadBackend
    from contract.solver_contract import REFINE
    from tools.scripted_harness import fractions

    line("record", "numpy", np.__version__)

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]

    def flags(array):
        f = array.flags
        return (f"dtype={array.dtype} shape={array.shape} owndata={f.owndata} writeable={f.writeable} "
                f"f_order={f.f_contiguous} c_order={f.c_contiguous}")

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

    # --- The consumer on the mock first, with no Julia call ---
    mock = MockQuadBackend(nx=4, ny=4, max_level=3)
    middle = {name: (low + high) / 2 for name, (low, high) in mock.describe().ic_params.items()}
    mock_state = mock.reset(middle, 1, 0)
    for reduction in REDUCTIONS:
        cache = read_round(mock, mock_state, mock.describe().indicators, reduction)
        first = cache.errors[cache.indicators[0]]
        line("cache", "mock", reduction, cache.n_active, cache.n_comp, flags(first))

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        snap = jl.seval("Main.b41_snap")
        unmoved = jl.seval("Main.b41_unmoved")
        close = jl.seval("Main.b41_close")
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")
        jl.seval(JULIA)
        facts = jl.seval("B51Ctl.facts")
        layout_equal = jl.seval("B51Ctl.layout_equal")
        uaux_hash = jl.seval("B51Ctl.uaux_hash")
        errors = jl.seval("B51Ctl.errors")
        errors_tuple = jl.seval("B51Ctl.errors_tuple")
        arrival = jl.seval("B51Ctl.arrival")
        errors_ns = jl.seval("B51Ctl.errors_ns")
        gather_ns = jl.seval("B51Ctl.gather_ns")
        u_of = jl.seval("run -> run.u")
        connijk_of = jl.seval("run -> run.prob.p.mesh.connijk")
        nvar_of = jl.seval("run -> Int(run.prob.p.neqs)")

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        info = adapter.describe()
        line("record", "the_adapter_lists", "indicators", list(info.indicators), "reductions", list(info.reductions))

        def asked(call):
            try:
                call()
            except Exception as error:
                return f"{type(error).__name__}: {str(error).splitlines()[0][:120]}"
            return "returned"

        state = adapter.reset(DEFAULT_IC, 1, 0)
        line("refuse", "the_adapter's_compute_error", asked(lambda: adapter.compute_error(list(NAMES), "scalar")))

        # --- How the arguments arrive and how the return crosses ---
        line("arrive", "list", *list(arrival(list(NAMES), "scalar")))
        line("arrive", "tuple", *list(arrival(NAMES, "scalar")))
        line("arrive", "empty_list", *list(arrival([], "scalar")))
        returned = errors(adapter._run, list(NAMES), "scalar")
        items = list(returned)
        line("crossed", "vector", type(returned).__name__, len(items), type(items[0]).__name__,
             flags(np.asarray(items[0])))
        returned = errors_tuple(adapter._run, list(NAMES), "scalar")
        items = list(returned)
        line("crossed", "tuple", type(returned).__name__, len(items), type(items[0]).__name__,
             flags(np.asarray(items[0])))
        frozen = np.asarray(items[0])
        frozen.flags.writeable = False
        line("crossed", "frozen", flags(frozen))
        line("crossed", "empty", type(errors(adapter._run, [], "scalar")).__name__,
             len(list(errors(adapter._run, [], "scalar"))))

        readings = [0]

        def call(names, reduction, label):
            """One reading through the control's function, with B4.1's snapshot around it, copied."""
            run = adapter._run
            before = snap(run)
            epoch, aux = int(epoch_now()), str(uaux_hash(run))
            out = [np.array(np.asarray(m), copy=True) for m in errors(run, list(names), reduction)]
            unmoved(label, before, run)
            if int(epoch_now()) != epoch:
                line("record", "epoch_moved_across_a_reading", label, epoch, int(epoch_now()))
            if str(uaux_hash(run)) != aux:
                line("record", "uaux_moved_across_a_reading", label)
            readings[0] += 1
            return dict(zip(names, out, strict=True))

        def by_numpy():
            """The two stand-ins from the solution vector and connijk, in numpy."""
            run = adapter._run
            nvar = int(nvar_of(run))
            u = np.array(np.asarray(u_of(run)), dtype=np.float64, copy=True)
            connijk = np.asarray(connijk_of(run))
            values = u.reshape(nvar, u.size // nvar)[0][connijk[:, :, :, 0] - 1]
            return {
                "standin_range": values.max(axis=(1, 2)) - values.min(axis=(1, 2)),
                "standin_absmean": np.abs(values).mean(axis=(1, 2)),
            }

        def reading(label):
            """Everything read at one state. Returns the scalar arrays, by name."""
            run = adapter._run
            current = adapter.get_state()
            line("fact", label, *list(facts(run)))
            line("layout", label, current.n_active, "own_equals_solver", bool(layout_equal(run)))
            scalar = call(NAMES, "scalar", f"{label} scalar")
            for name in NAMES:
                a = scalar[name]
                line("value", label, "scalar", name, a.shape, repr(float(a.min())), repr(float(a.max())),
                     repr(float(a.sum())), int((a == 0).sum()), int((a < 0).sum()),
                     int((~np.isfinite(a)).sum()), digest(a))
            again = call(NAMES, "scalar", f"{label} again")
            line("again", label, "equal_bits", all(np.array_equal(scalar[n], again[n]) for n in NAMES),
                 "other_memory", all(not np.shares_memory(scalar[n], again[n]) for n in NAMES))
            turned = call(NAMES[::-1], "scalar", f"{label} turned")
            alone = {name: call((name,), "scalar", f"{label} alone {name}")[name] for name in NAMES}
            line("order", label, "turned", all(np.array_equal(scalar[n], turned[n]) for n in NAMES),
                 "alone", all(np.array_equal(scalar[n], alone[n]) for n in NAMES))
            each = call(NAMES, "per_variable", f"{label} per_variable")
            after = call(NAMES, "scalar", f"{label} scalar_after")
            line("reduce", label, "per_variable_equals_scalar",
                 all(np.array_equal(scalar[n], each[n]) for n in NAMES), each[NAMES[0]].shape,
                 "scalar_after_equals_scalar", all(np.array_equal(scalar[n], after[n]) for n in NAMES))
            mine = by_numpy()
            for name in NAMES:
                got, want = scalar[name][:, 0], mine[name]
                scale = np.maximum(np.abs(want), np.finfo(np.float64).tiny)
                line("numpy", label, name, "equal_bits", int((got == want).sum()), "of", got.size,
                     "largest_relative", repr(float((np.abs(got - want) / scale).max())))
            return scalar

        def timed(label):
            run = adapter._run
            for visit in (1, 2):
                seconds = []
                for _ in range(K):
                    begin = time.perf_counter()
                    errors(run, list(NAMES), "scalar")
                    seconds.append(time.perf_counter() - begin)
                line("time", label, "from_python", visit, *spread(np.asarray(seconds) * 1e6), K)
                line("time", label, "in_julia", visit,
                     *spread(np.asarray(errors_ns(run, list(NAMES), "scalar", K)) / 1e3), K)
                line("time", label, "gather", visit, *spread(np.asarray(gather_ns(run, K)) / 1e3), K)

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
            for name in NAMES:
                same = int((new[name][unchanged, 0] == kept[name][source, 0]).sum())
                line("kept", label, name, "unchanged", unchanged.size, "kept_their_value", same)
            kept = new
        old_count = state.n_active
        state, report = adapter.apply_marks(np.zeros(state.n_active, dtype=np.int8))
        print(flush=True)
        line("round", "hold", old_count, state.n_active, "epoch", state.mesh_epoch)
        new = reading("hold")
        for name in NAMES:
            line("hold", "hold", name, "equal_bits", bool(np.array_equal(new[name], kept[name])))
        timed("hold43")

        # --- The consumer, on a stand-in backend over the adapter ---
        wrapped = WithErrors(adapter, errors)
        line("record", "the_stand_in_lists", list(wrapped.describe().indicators), list(wrapped.describe().reductions))
        for reduction in REDUCTIONS:
            before = wrapped.crossings
            cache = read_round(wrapped, state, NAMES, reduction)
            first = cache.errors[cache.indicators[0]]
            line("cache", "adapter", reduction, cache.n_active, cache.n_comp, flags(first),
                 "crossings", wrapped.crossings - before, "names", list(cache.indicators),
                 "equals_the_reading", all(np.array_equal(cache.errors[n], new[n]) for n in NAMES))
        line("refuse", "an_unknown_name", asked(lambda: wrapped.compute_error(["standin_range", "nope"], "scalar")))
        line("refuse", "an_unknown_reduction", asked(lambda: wrapped.compute_error(list(NAMES), "mean")))
        line("refuse", "no_name", asked(lambda: wrapped.compute_error([], "scalar")),
             wrapped.compute_error([], "scalar"))
        repeated = wrapped.compute_error(["standin_range", "standin_absmean", "standin_range"], "scalar")
        line("record", "a_repeated_name_gives", list(repeated))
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

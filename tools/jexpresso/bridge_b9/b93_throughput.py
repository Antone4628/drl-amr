"""Bridge B9.3: what a remesh interval costs through the contract, verb by verb, beside B0's model.

One command runs the whole measurement and writes one table.

    python b93_throughput.py --all --out DIR

It starts three children of this file one after the other, each a process of
its own on the bridge's case and the periodic 4 by 4, with the adapter built
with ``output=False``, and then reads their outputs. The forms can also be
run one at a time, which is how the regression's runner runs them.

    python b93_throughput.py --form ladder
    python b93_throughput.py --form visit
    python b93_throughput.py --form episodes
    python b93_throughput.py --form table --ladder F --visit F --episodes F

``ladder`` times warm rounds of all HOLD and warm intervals on the uniform
meshes of levels 0 to 3 (16, 64, 256 and 1,024 elements), each level in two
visits with the other levels between them. ``visit`` resets at level 1 and
visits a few meshes for the first and the second time, to say what a first
visit costs, whether the cost is compilation, whether it follows the mesh or
its counts, and whether a round between two counts the process has met is
itself a first visit. ``episodes`` runs six whole episodes of B9.2's arm a through
``RoundDriver.run_interval`` with B9.2's threshold policy: the default pulse
twice, two moved pulses, then the two moved pulses again. ``table`` prints
the costs with a label for the layer each belongs to.

Every form reaches the solver through the adapter's verbs. Two instruments
sit beside them. The glue's functions are handed to the adapter wrapped in a
timer, so the time a verb spends inside the glue is known apart from the
adapter's own. Julia's counters of garbage collection and of compilation are
read before and after a verb, through one function of ``Base`` calls that
this file defines in Julia. One read is private: a digest of the type of the
problem the glue's run holds, printed as ``na`` when it cannot be read.

A cost is labeled ``any`` when it does not depend on the mesh layer (the
Python side, the adapter's share, the advance, a first visit, the rounds
that realize nothing) and ``gridap`` when it is the cost of the mesh layer at
the pin (the rebuild inside ``apply_marks``, its forced collection, the dry
run). A whole verb that rebuilds the mesh is labeled ``mixed``. With
``--model b0`` the table judges the ``gridap`` costs against the model of
bridge B0.6: 0.2 s of collection, 6.5 ms and 0.19 ms an element for a
rebuild. With ``--model none`` it prints them and judges nothing, which is the
form to use on another mesh layer.

  I1   every form: one explicit collection raises the full-sweep count by one
  I2   every form: a function's first call adds compile time and its second
       adds less than a tenth of that
  G1   ladder: every timed round of all HOLD leaves the element count and the
       levels as they were and raises mesh_epoch by one
  G2   ladder: every timed interval advances the time by the state's interval
  G3   ladder: both visits of the four levels gave every timed round and
       interval
  W1   visit: a second visit of a mesh has the first's levels and count
  W2   visit: each visited mesh has the element count its marks give
  W3   visit: each visited mesh has the number of 2:1 faces its marks give
  P1   episodes: each of the six episodes is 26 intervals and ends at 19.5
  P2   episodes: the mass moves by at most 1e-12 relative over each episode
  P3   episodes: the second episode's intervals equal the first's
  P4   episodes: each moved pulse's second episode equals its first
  P5   episodes: each moved pulse's first episode meets a mesh the process
       had not met
  L1   ladder, visit, episodes: the sequence ran with no error
  T1   table: each of the three outputs ends in a result line that says OK
  T2   table, model b0: a warm round of all HOLD is within 20 % of the model
       at each level
  T3   table, model b0: the collection of a round is within 20 % of 0.2 s at
       each level
  T4   table, model b0: every timed round had exactly one full sweep

The check counts are 6 for the ladder, 6 for the visits, 8 for the episodes
and 4 for the table (1 with ``--model none``). Times are printed in seconds
unless a name says otherwise. The exit code is 0 when no check failed, 1 when
one did and 2 when the command was refused.
"""

import argparse
import hashlib
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
TOOLS = HERE.parents[1]
REPO = HERE.parents[3]

# Base steps in a remesh interval of the ladder and the visits: 0.75 of time on the bridge's deck.
AMR_FREQ = 30
# Timed rounds and timed intervals in one visit of one level, and calls in a block of a cheap verb.
ROUNDS = 8
STEPS = 4
MICRO = 50
VISITS_A_LEVEL = 2
# The level the visits reset at, and its cells along one axis on the 4 by 4 base.
VISIT_LEVEL = 1
VISIT_CELLS = 8
# Each visit: its name, the level-1 cells its first round refines, and a second round or None. A second
# round refines one more level-1 cell or merges one refined cell's children, and is then the round measured.
VISITS = (
    ("U1", (), None),
    ("U2", (), None),
    ("A1", ((2, 2),), None),
    ("A2", ((2, 2),), None),
    ("B1", ((4, 2),), None),
    ("B2", ((4, 2),), None),
    ("D1", ((2, 2), (3, 2)), None),
    ("D2", ((2, 2), (3, 2)), None),
    ("F1", ((4, 2), (5, 2)), None),
    ("E1", ((2, 2), (6, 6)), None),
    ("E2", ((2, 2), (6, 6)), None),
    ("M1", ((2, 2),), ("merge", (2, 2))),
    ("M2", ((2, 2),), ("merge", (2, 2))),
    ("R1", ((2, 2),), ("refine", (6, 6))),
    ("R2", ((2, 2),), ("refine", (6, 6))),
    ("C1", ((2, 2), (6, 6)), ("merge", (2, 2))),
    ("C2", ((2, 2), (6, 6)), ("merge", (2, 2))),
)
# The element count and the number of 2:1 faces each visit's mesh has, by the visit's letter. R and C
# end on counts the visits before them have met, by a round between two counts that no visit has made:
# 67 to 70 by a refine and 70 to 67 by a merge.
VISIT_COUNT = {"U": 64, "A": 67, "B": 67, "D": 70, "F": 70, "E": 70, "M": 64, "R": 70, "C": 67}
VISIT_FACES = {"U": 0, "A": 4, "B": 4, "D": 6, "F": 6, "E": 8, "M": 0, "R": 8, "C": 4}
# A first and a second visit of one mesh.
VISIT_PAIRS = (
    ("U1", "U2"), ("A1", "A2"), ("B1", "B2"), ("D1", "D2"), ("E1", "E2"), ("M1", "M2"), ("R1", "R2"), ("C1", "C2"),
)
# A visit set beside another mesh's first and second visits: the same counts moved, or one count shared.
VISIT_TRANSFERS = (
    ("B1", "A1", "A2", "the_same_counts_moved"),
    ("F1", "D1", "D2", "the_same_counts_moved"),
    ("E1", "D1", "D2", "the_same_element_count_and_other_faces"),
)
# A difference of two visits below this many seconds is too small to take a ratio of.
SMALL_S = 0.02
# The episodes, in order, by the pulse each starts from.
EPISODES = ("default", "default", "moved1", "moved2", "moved1", "moved2")
# A moved pulse's center, as fractions of the bounds describe() publishes for xc and yc.
MOVED = {"moved1": (0.37, 0.29), "moved2": (0.71, 0.63)}
# Bridge B0.6's model of a round: seconds of collection, of rebuild, and of rebuild an element.
B0_COLLECTION_S = 0.2
B0_REBUILD_S = 0.0065
B0_REBUILD_ELEMENT_S = 0.00019
# Bridge B0.6's advance: microseconds an element a substep.
B0_SUBSTEP_ELEMENT_US = 1.51
MODEL_TOL = 0.20
KEPT = r"^(check|record|control|round|step|micro|visit|verdict|episode|interval|cost|census|result)\t"

# Julia's own counters, read through functions of this file's module. Nothing here names the glue or
# the solver but type_digest, which reads the type of the problem the glue's run holds.
JULIA = """
module B93
Base.cumulative_compile_timing(true)
function counters()
    g = Base.gc_num()
    c = Base.cumulative_compile_time_ns()
    compile, recompile = c isa Tuple ? (c[1], c[2]) : (c, zero(c))
    return Float64[g.total_time * 1e-9, g.pause, g.full_sweep, compile * 1e-9, recompile * 1e-9]
end
collect_now() = (GC.gc(); nothing)
const KEPT = Ref{Any}(nothing)
make_kept(k) = (KEPT[] = Core.eval(B93, :(x -> sum(abs2, x) + $k)); nothing)
call_kept() = Float64(Base.invokelatest(KEPT[], [1.0, 2.0]))
digest(x) = string(hash(string(typeof(x))); base=16)
type_digest(run) = digest(run.prob) * "/" * digest(run.prob.p)
end
"""


def reach():
    """Put drl-amr, the runner's folder, B3.3's probe folder and this folder on the import path."""
    for folder in (REPO, TOOLS, TOOLS / "bridge_b3", HERE.parent):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def sec(value):
    """A time in seconds, to the microsecond."""
    return f"{value:.6f}"


class Checks:
    """Prints one line a check and counts the failed ones."""

    def __init__(self):
        self.failed = 0

    def __call__(self, signal, ok, *detail):
        self.failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    def finish(self, mode):
        line("result", mode, "OK" if self.failed == 0 else "FAIL", self.failed)
        line("mode_done", mode)
        return 0 if self.failed == 0 else 1


def middle(values):
    """The median of a list of numbers, or NaN for an empty one."""
    ordered = sorted(values)
    if not ordered:
        return math.nan
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else 0.5 * (ordered[half - 1] + ordered[half])


class GlueLog:
    """The glue's functions, each wrapped so that its calls and its seconds are counted."""

    def __init__(self, glue):
        self.calls = {}
        self.seconds = {}
        self.handles = {name: self._wrap(name, function) for name, function in dict(glue).items()}

    def _wrap(self, name, function):
        def call(*args, **kwargs):
            begin = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.calls[name] = self.calls.get(name, 0) + 1
                self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - begin

        return call

    def snapshot(self):
        return dict(self.calls), dict(self.seconds)

    def since(self, snapshot):
        """The calls and the seconds of each function since a snapshot, for the functions that were called."""
        calls, seconds = snapshot
        new_calls = {name: count - calls.get(name, 0) for name, count in self.calls.items()}
        new_seconds = {name: self.seconds[name] - seconds.get(name, 0.0) for name in new_calls if new_calls[name]}
        return {name: count for name, count in new_calls.items() if count}, new_seconds


class Counters:
    """Julia's counters of collection and compilation, and the two controls of them."""

    def __init__(self, jl):
        jl.seval(JULIA)
        self._read = jl.seval("B93.counters")
        self._collect = jl.seval("B93.collect_now")
        self._make = jl.seval("B93.make_kept")
        self._call = jl.seval("B93.call_kept")
        self._digest = jl.seval("B93.type_digest")

    def read(self):
        """Seconds in collection, pauses, full sweeps, seconds of compilation and of recompilation, so far."""
        return [float(value) for value in self._read()]

    def type_digest(self, backend):
        """A digest of the type of the problem the adapter's run holds, or na. A private read."""
        try:
            return str(self._digest(backend._run))
        except Exception:  # the field is the glue's own and may not be there
            return "na"

    def control(self, check):
        """I1 and I2: the counters move as an explicit collection and a first call must move them."""
        self.read()
        self._collect()
        before = self.read()
        self._collect()
        after = self.read()
        sweeps, pauses, spent = after[2] - before[2], after[1] - before[1], after[0] - before[0]
        line("control", "one_collection", int(sweeps), int(pauses), sec(spent))
        check("I1", sweeps == 1 and pauses >= 1 and spent > 0, "one_explicit_collection_is_one_full_sweep")
        # A first function is made and called so that the calls themselves are compiled before the control.
        self._make(1)
        self._call()
        self._make(2)
        start = self.read()
        self._call()
        once = self.read()
        self._call()
        twice = self.read()
        first, second = once[3] - start[3], twice[3] - once[3]
        line("control", "compile_first_and_second", sec(first), sec(second))
        check("I2", first > 0 and second <= 0.1 * first, "a_first_call_compiles_and_a_second_does_not")


def level_digest(state):
    """A digest of a state's levels in element order, which names its mesh on one forest."""
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(state.level, dtype=np.int32).tobytes()).hexdigest()[:16]


class Meter:
    """The adapter's verbs with their costs kept: the four the driver calls, measured.

    A round's record holds its seconds, the seconds its glue calls took, Julia's seconds of collection
    and of compilation during it, and what its marks were: all HOLD as given, all HOLD once the marks
    no element can take are cleared, and whether anything was realized.
    """

    def __init__(self, backend, log, counters):
        self.backend = backend
        self.log = log
        self.counters = counters
        self.calls = {}
        self.seconds = {}
        self.rounds = []
        self.last = {}
        self.state = None

    def clear(self):
        self.calls.clear()
        self.seconds.clear()
        self.rounds.clear()

    def _count(self, name, wall):
        self.calls[name] = self.calls.get(name, 0) + 1
        self.seconds[name] = self.seconds.get(name, 0.0) + wall

    def _measured(self, name, *args):
        """Call a verb, with the counters read outside the timed call."""
        snapshot = self.log.snapshot()
        before = self.counters.read()
        begin = time.perf_counter()
        value = getattr(self.backend, name)(*args)
        wall = time.perf_counter() - begin
        after = self.counters.read()
        self._count(name, wall)
        _, glue = self.log.since(snapshot)
        cost = {
            "wall": wall,
            "gc": after[0] - before[0],
            "sweeps": int(after[2] - before[2]),
            "compile": after[3] - before[3],
            "glue": glue,
            "glue_total": sum(glue.values()),
        }
        self.last[name] = cost
        return value, cost

    def reset(self, ic, amr_freq, initial_level):
        self.state, _ = self._measured("reset", ic, amr_freq, initial_level)
        return self.state

    def compute_error(self, names, reduction):
        begin = time.perf_counter()
        try:
            return self.backend.compute_error(names, reduction)
        finally:
            self._count("compute_error", time.perf_counter() - begin)

    def apply_marks(self, marks):
        import numpy as np

        state = self.state
        given = np.asarray(marks)
        eligible = given.copy()
        eligible[(given == 1) & ~np.asarray(state.can_refine)] = 0
        eligible[(given == -1) & ~np.asarray(state.can_coarsen)] = 0
        (new_state, report), cost = self._measured("apply_marks", marks)
        self.state = new_state
        self.rounds.append(
            {
                **cost,
                "glue_apply": cost["glue"].get("apply_marks", 0.0),
                "n_before": int(state.n_active),
                "n_after": int(new_state.n_active),
                "all_hold": not given.any(),
                "eligible_hold": not eligible.any(),
                "coarsen_only": bool((eligible == -1).any()) and not (eligible == 1).any(),
                "realized_none": not np.asarray(report.realized).any(),
                "digest": level_digest(new_state),
            }
        )
        return new_state, report

    def step_interval(self, accumulate, reduction, cadence):
        report, _ = self._measured("step_interval", accumulate, reduction, cadence)
        return report


def open_metered(args):
    """Start Julia, then build the one adapter of this process on the periodic mesh, with output off.

    Returns the adapter, the log of its glue calls and Julia's counters.
    """
    reach()
    import bridge_regression as runner
    from b33_harness import CASE, EQUATIONS, MESHES, TREE

    mesh_file, blob, _ = MESHES["periodic"]
    cases = Path(args.cases).resolve() if args.cases else runner.K
    # The deck reads the mesh's path from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    line("record", "cwd", os.getcwd())

    # Julia starts before numpy is imported: the session module imports neither.
    from backends.jexpresso import session

    begin = time.perf_counter()
    jl = session.start_julia()
    line("record", "juliacall_up_s", round(time.perf_counter() - begin, 2))

    from backends.jexpresso.backend import JexpressoBackend

    log = GlueLog(session.glue_handles(jl))
    counters = Counters(jl)
    begin = time.perf_counter()
    backend = JexpressoBackend(
        log.handles, str(cases / CASE), equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob, output=False
    )
    # The solver's output before this ends without a newline, so the line is started here.
    print(flush=True)
    line("record", "backend_built_s", round(time.perf_counter() - begin, 2))
    return backend, log, counters


def block_us(call):
    """The middle of MICRO calls of a cheap verb, in microseconds, after one call that is not timed."""
    call()
    times = []
    for _ in range(MICRO):
        begin = time.perf_counter()
        call()
        times.append(time.perf_counter() - begin)
    return round(1.0e6 * middle(times), 1)


def run_ladder(args):
    check = Checks()
    line("record", "form", "ladder")
    error_text = ""
    try:
        backend, log, counters = open_metered(args)
        import numpy as np
        from b92_deploy import DEFAULT_IC, INDICATOR, MAX_LEVEL

        counters.control(check)
        meter = Meter(backend, log, counters)
        held, stepped, timed = True, True, 0
        for visit in range(1, VISITS_A_LEVEL + 1):
            for level in range(MAX_LEVEL + 1):
                state = meter.reset(DEFAULT_IC, AMR_FREQ, level)
                n = int(state.n_active)
                zeros = np.zeros(n, dtype=np.int8)
                # One round and, below, one interval before the timed ones: a first visit is not timed here.
                meter.apply_marks(zeros)
                print(flush=True)
                for k in range(1, ROUNDS + 1):
                    before = meter.state
                    after, _ = meter.apply_marks(zeros)
                    cost = meter.rounds[-1]
                    same = int(after.n_active) == n and level_digest(after) == level_digest(before)
                    held = held and same and int(after.mesh_epoch) == int(before.mesh_epoch) + 1
                    timed += 1
                    line("round", visit, level, n, k, sec(cost["wall"]), sec(cost["glue_apply"]), sec(cost["gc"]),
                         cost["sweeps"], sec(cost["compile"]), sec(cost["wall"] - cost["glue_total"]))
                line("micro", visit, level, n, "dry_run", block_us(lambda zeros=zeros: backend.dry_run(zeros)))
                line("micro", visit, level, n, "compute_error",
                     block_us(lambda: backend.compute_error([INDICATOR], "scalar")))
                line("micro", visit, level, n, "get_state", block_us(backend.get_state))
                clock = float(meter.step_interval((), "scalar", 1).time)
                for k in range(1, STEPS + 1):
                    report = meter.step_interval((), "scalar", 1)
                    cost = meter.last["step_interval"]
                    stepped = stepped and abs(float(report.time) - clock - float(state.interval_T)) < 1.0e-9
                    clock = float(report.time)
                    timed += 1
                    line("step", visit, level, n, k, sec(cost["wall"]), sec(cost["glue"].get("step_interval", 0.0)),
                         sec(cost["gc"]), sec(cost["compile"]), int(report.n_substeps))
        wanted = VISITS_A_LEVEL * (MAX_LEVEL + 1) * (ROUNDS + STEPS)
        check("G1", held, "a_round_of_all_hold_keeps_the_mesh_and_raises_the_epoch")
        check("G2", stepped, "an_interval_advances_the_time_by_the_state's_interval")
        check("G3", timed == wanted, "every_timed_round_and_interval_was_made", timed, wanted)
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text, "the_sequence_ran")
    return check.finish("b93_ladder")


def fractions(state):
    """Each element's centroid as fractions of the domain, as two arrays."""
    import numpy as np

    lo, hi = np.asarray(state.domain_lo), np.asarray(state.domain_hi)
    scaled = (np.asarray(state.centroid) - lo) / (hi - lo)
    return scaled[:, 0], scaled[:, 1]


def cell_members(state, cell, level):
    """The positions of the elements at a level that lie in a level-1 cell of the visits' grid."""
    import numpy as np

    fx, fy = fractions(state)
    inside = (np.floor(fx * VISIT_CELLS) == cell[0]) & (np.floor(fy * VISIT_CELLS) == cell[1])
    return np.flatnonzero(inside & (np.asarray(state.level) == level))


def fine_faces(state):
    """How many element faces have two finer neighbors: the 2:1 faces, counted from the coarse side."""
    import numpy as np

    return int((np.asarray(state.neighbors)[:, :, 1] >= 0).sum())


def spent(visit):
    """A visit's seconds outside collection: its round and its interval."""
    return visit["round"] - visit["round_gc"] + visit["step"] - visit["step_gc"]


def compiled(visit):
    return visit["round_compile"] + visit["step_compile"]


def run_visit(args):
    check = Checks()
    line("record", "form", "visit")
    error_text = ""
    try:
        backend, log, counters = open_metered(args)
        import numpy as np
        from b92_deploy import DEFAULT_IC

        counters.control(check)
        meter = Meter(backend, log, counters)
        seen = {}
        for name, cells, then in VISITS:
            state = meter.reset(DEFAULT_IC, AMR_FREQ, VISIT_LEVEL)
            marks = np.zeros(int(state.n_active), dtype=np.int8)
            for cell in cells:
                marks[cell_members(state, cell, VISIT_LEVEL)] = 1
            state, _ = meter.apply_marks(marks)
            if then is not None:
                # The round this visit measures: one more cell refined, or one cell's four children merged.
                marks = np.zeros(int(state.n_active), dtype=np.int8)
                if then[0] == "merge":
                    marks[cell_members(state, then[1], VISIT_LEVEL + 1)] = -1
                else:
                    marks[cell_members(state, then[1], VISIT_LEVEL)] = 1
                state, _ = meter.apply_marks(marks)
            cost = meter.rounds[-1]
            print(flush=True)
            meter.step_interval((), "scalar", 1)
            step = meter.last["step_interval"]
            seen[name] = {
                "n": int(state.n_active),
                "faces": fine_faces(state),
                "digest": level_digest(state),
                "round": cost["wall"],
                "round_gc": cost["gc"],
                "round_compile": cost["compile"],
                "step": step["wall"],
                "step_gc": step["gc"],
                "step_compile": step["compile"],
            }
            got = seen[name]
            line("visit", name, got["n"], got["faces"], sec(got["round"]), sec(got["round_gc"]),
                 sec(got["round_compile"]), cost["sweeps"], sec(got["step"]), sec(got["step_gc"]),
                 sec(got["step_compile"]), got["digest"], counters.type_digest(backend))

        for first, second in VISIT_PAIRS:
            extra = spent(seen[first]) - spent(seen[second])
            built = compiled(seen[first]) - compiled(seen[second])
            share = round(built / extra, 3) if extra > SMALL_S else "na"
            line("verdict", "first_less_second", first[0], sec(extra), sec(built), share)
        for name, first, second, what in VISIT_TRANSFERS:
            whole = spent(seen[first]) - spent(seen[second])
            ratio = round((spent(seen[name]) - spent(seen[second])) / whole, 3) if whole > SMALL_S else "na"
            line("verdict", "like_a_first_visit", f"{name}_beside_{first[0]}", what, ratio)

        again = [seen[a]["digest"] == seen[b]["digest"] and seen[a]["n"] == seen[b]["n"] for a, b in VISIT_PAIRS]
        check("W1", all(again), "a_second_visit_is_the_first's_mesh", again)
        counts = {name: seen[name]["n"] for name in seen if seen[name]["n"] != VISIT_COUNT[name[0]]}
        check("W2", not counts, "each_mesh_has_its_element_count", counts)
        faces = {name: seen[name]["faces"] for name in seen if seen[name]["faces"] != VISIT_FACES[name[0]]}
        check("W3", not faces, "each_mesh_has_its_2:1_faces", faces)
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text, "the_sequence_ran")
    return check.finish("b93_visit")


def moved_pulse(default, bounds, where):
    """The default pulse with its center moved to fractions of the published bounds of xc and yc."""
    pulse = dict(default)
    for name, fraction in zip(("xc", "yc"), where, strict=True):
        low, high = bounds[name]
        pulse[name] = low + fraction * (high - low)
    return pulse


def one_episode(index, pulse, ic, driver, meter, policy, known):
    """One episode of arm a through the driver. Returns its intervals and its totals.

    known holds the meshes the process has met, the element counts its rounds have ended on and the
    element counts it has advanced on, and is added to. A count's first round and its first advance
    are compiled apart, and a count met in a round between two others has had no advance.
    """
    import numpy as np
    from b92_deploy import ARMS, MAX_LEVEL

    amr_freq, _, intervals = ARMS["a"]
    meshes, counts, solved = known
    meter.clear()
    snapshot = meter.log.snapshot()
    start = meter.counters.read()
    begin = time.perf_counter()
    driver.reset(ic, amr_freq, MAX_LEVEL)
    reset_s = time.perf_counter() - begin
    seconds = reset_s
    meshes.add(level_digest(driver.state))
    counts.add(int(driver.state.n_active))
    rows, per_interval, visited = [], [], set()
    for k in range(1, intervals + 1):
        first_round = len(meter.rounds)
        before = meter.counters.read()
        begin = time.perf_counter()
        _, report = driver.run_interval(policy)
        if k < intervals:
            driver.begin_interval()
        took = time.perf_counter() - begin
        after = meter.counters.read()
        seconds += took
        state = driver.state
        mass = float(np.asarray(report.mass)[0])
        rows.append((float(report.time), int(state.n_active), level_digest(state), mass.hex()))
        new_meshes = new_counts = 0
        for made in meter.rounds[first_round:]:
            visited.add(made["digest"])
            new_meshes += made["digest"] not in meshes
            new_counts += made["n_after"] not in counts
            meshes.add(made["digest"])
            counts.add(made["n_after"])
        # The advance ran on the mesh the interval's last round left.
        new_solve = int(int(state.n_active) not in solved)
        solved.add(int(state.n_active))
        gc, compile_s = after[0] - before[0], after[3] - before[3]
        per_interval.append(
            {"seconds": took, "gc": gc, "compile": compile_s, "meshes": new_meshes, "counts": new_counts,
             "solve": new_solve}
        )
        line("interval", index, k, f"{float(report.time):.2f}", state.n_active, sec(took), sec(gc), sec(compile_s),
             new_meshes, new_counts, new_solve)
    end = meter.counters.read()
    glue_calls, glue = meter.log.since(snapshot)
    verbs = sum(meter.seconds.values())
    line("episode", index, pulse, sec(seconds), sec(reset_s), sec(end[0] - start[0]), sec(end[3] - start[3]),
         len(meter.rounds), len(visited), sum(i["meshes"] for i in per_interval),
         sum(i["counts"] for i in per_interval), sum(i["solve"] for i in per_interval))
    for name in sorted(meter.seconds):
        line("cost", index, "verb", name, meter.calls[name], sec(meter.seconds[name]))
    for name in sorted(glue):
        line("cost", index, "glue", name, glue_calls[name], sec(glue[name]))
    line("cost", index, "side", "python_above_the_verbs", 0, sec(seconds - verbs))
    line("cost", index, "side", "adapter_above_the_glue", 0, sec(verbs - sum(glue.values())))
    made = meter.rounds
    line("census", index, len(made), sec(sum(r["wall"] for r in made)),
         sum(r["all_hold"] for r in made), sec(sum(r["wall"] for r in made if r["all_hold"])),
         sum(r["eligible_hold"] for r in made), sec(sum(r["wall"] for r in made if r["eligible_hold"])),
         sum(r["realized_none"] for r in made), sec(sum(r["wall"] for r in made if r["realized_none"])),
         sum(r["realized_none"] and r["coarsen_only"] for r in made))
    return {"rows": rows, "intervals": per_interval, "seconds": seconds, "compile": end[3] - start[3]}


def mass_drift(rows):
    """The largest relative move of the mass from the first interval's, over an episode."""
    masses = [float.fromhex(row[3]) for row in rows]
    return max(abs(m - masses[0]) for m in masses) / abs(masses[0])


def run_episodes(args):
    check = Checks()
    line("record", "form", "episodes")
    line("record", "alpha_beta", args.alpha, args.beta)
    error_text = ""
    try:
        backend, log, counters = open_metered(args)

        from b92_deploy import ARMS, DEFAULT_IC, MASS_TOL, T_END, Threshold, make_driver

        counters.control(check)
        bounds = backend.describe().ic_params
        pulses = {"default": dict(DEFAULT_IC)}
        for name, where in MOVED.items():
            pulses[name] = moved_pulse(DEFAULT_IC, bounds, where)
            line("record", "pulse", name, pulses[name]["xc"], pulses[name]["yc"])
        _, rounds, intervals = ARMS["a"]
        meter = Meter(backend, log, counters)
        driver = make_driver(meter, rounds, args)
        known = (set(), set(), set())
        ran = []
        for index, pulse in enumerate(EPISODES, start=1):
            ran.append(one_episode(index, pulse, pulses[pulse], driver, meter, Threshold(driver), known))

        whole = [len(e["rows"]) == intervals and abs(e["rows"][-1][0] - T_END) < 1.0e-12 for e in ran]
        check("P1", all(whole), "each_episode_ends_at_19.5", whole)
        drifts = [mass_drift(e["rows"]) for e in ran]
        check("P2", max(drifts) <= MASS_TOL, "the_mass_is_kept", *(f"{d:.3e}" for d in drifts))
        check("P3", ran[1]["rows"] == ran[0]["rows"], "the_second_episode_equals_the_first")
        repeats = [ran[4]["rows"] == ran[2]["rows"], ran[5]["rows"] == ran[3]["rows"]]
        check("P4", all(repeats), "a_moved_pulse's_second_episode_equals_its_first", repeats)
        fresh = [sum(i["meshes"] for i in ran[k]["intervals"]) for k in (2, 3)]
        check("P5", min(fresh) > 0, "a_moved_pulse_meets_meshes_new_to_the_process", fresh)

        # What an episode costs above the same episode run again, and how much of that is compilation.
        for label, first, again in (("default", 0, 1), ("moved1", 2, 4), ("moved2", 3, 5)):
            line("verdict", "first_episode_less_its_repeat", label,
                 sec(ran[first]["seconds"] - ran[again]["seconds"]), sec(ran[first]["compile"] - ran[again]["compile"]))
        # The same, interval by interval, by what the interval met that the process had not.
        kinds = {
            "a_count_new_to_the_advance": [],
            "a_count_new_to_a_round_alone": [],
            "a_new_mesh_of_known_counts": [],
            "nothing_new": [],
        }
        for first, again in ((2, 4), (3, 5)):
            for one, two in zip(ran[first]["intervals"], ran[again]["intervals"], strict=True):
                kind = "a_new_mesh_of_known_counts" if one["meshes"] else "nothing_new"
                kind = "a_count_new_to_a_round_alone" if one["counts"] else kind
                kind = "a_count_new_to_the_advance" if one["solve"] else kind
                kinds[kind].append((one["seconds"] - two["seconds"], one["compile"] - two["compile"]))
        for kind, pairs in kinds.items():
            extra = sec(sum(p[0] for p in pairs) / len(pairs)) if pairs else "na"
            built = sec(sum(p[1] for p in pairs) / len(pairs)) if pairs else "na"
            line("verdict", "an_interval_that_met", kind, len(pairs), extra, built)
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text, "the_sequence_ran")
    return check.finish("b93_episodes")


def read_lines(path):
    """A form's output as lists of cells, by the line's first cell, and whether its result says OK."""
    text = Path(path).read_text(errors="replace").splitlines() if path and Path(path).is_file() else []
    by_kind = {}
    for row in text:
        cells = row.split("\t")
        by_kind.setdefault(cells[0], []).append(cells)
    ok = any(len(cells) > 2 and cells[2] == "OK" for cells in by_kind.get("result", []))
    return by_kind, ok


def fit_line(xs, ys):
    """The least-squares line through points: its value at zero and its slope."""
    count = len(xs)
    if count < 2:
        return math.nan, math.nan
    mean_x, mean_y = sum(xs) / count, sum(ys) / count
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return math.nan, math.nan
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / spread
    return mean_y - slope * mean_x, slope


def run_table(args):
    if not (args.ladder and args.visit and args.episodes):
        line("refused", "the_table_needs_--ladder_--visit_and_--episodes")
        return 2
    check = Checks()
    line("record", "form", "table")
    line("record", "model", args.model)
    ladder, ok_ladder = read_lines(args.ladder)
    visit, ok_visit = read_lines(args.visit)
    episodes, ok_episodes = read_lines(args.episodes)
    check("T1", ok_ladder and ok_visit and ok_episodes, "each_output_ends_in_a_result_that_says_ok",
          [ok_ladder, ok_visit, ok_episodes])

    # The ladder: a warm round of all HOLD at each level, beside the model.
    levels = sorted({int(cells[2]) for cells in ladder.get("round", [])})
    counts, rebuilds, rounds_ok, collections_ok, one_sweep = [], [], [], [], True
    for level in levels:
        rows = [cells for cells in ladder["round"] if int(cells[2]) == level]
        n = int(rows[0][3])
        wall = middle([float(c[5]) for c in rows])
        collection = middle([float(c[7]) for c in rows])
        rebuild = middle([float(c[6]) - float(c[7]) for c in rows])
        adapter = middle([float(c[10]) for c in rows])
        one_sweep = one_sweep and all(int(c[8]) == 1 for c in rows)
        model = B0_COLLECTION_S + B0_REBUILD_S + B0_REBUILD_ELEMENT_S * n
        counts.append(n)
        rebuilds.append(rebuild)
        rounds_ok.append(abs(wall / model - 1.0) <= MODEL_TOL)
        collections_ok.append(abs(collection / B0_COLLECTION_S - 1.0) <= MODEL_TOL)
        line("table", "gridap", "round_of_all_hold_s", level, n, sec(wall), "b0_model", sec(model),
             round(wall / model, 3))
        line("table", "gridap", "collection_of_a_round_s", level, n, sec(collection), "b0_model", B0_COLLECTION_S)
        line("table", "gridap", "rebuild_of_a_round_s", level, n, sec(rebuild), "b0_model",
             sec(B0_REBUILD_S + B0_REBUILD_ELEMENT_S * n))
        line("table", "any", "adapter_above_the_glue_in_a_round_us", level, n, round(1.0e6 * adapter, 1))
        for name, layer in (("dry_run", "gridap"), ("compute_error", "any"), ("get_state", "any")):
            micro = [float(c[5]) for c in ladder.get("micro", []) if int(c[2]) == level and c[4] == name]
            line("table", layer, f"{name}_us", level, n, round(middle(micro), 1))
    fixed, slope = fit_line(counts, rebuilds)
    line("table", "gridap", "rebuild_fit_ms_and_ms_an_element", round(1.0e3 * fixed, 3), round(1.0e3 * slope, 4),
         "b0_model", 1.0e3 * B0_REBUILD_S, 1.0e3 * B0_REBUILD_ELEMENT_S)

    # The advance: an interval's seconds against its elements times its substeps.
    work, walls = [], []
    for level in sorted({int(cells[2]) for cells in ladder.get("step", [])}):
        rows = [cells for cells in ladder["step"] if int(cells[2]) == level]
        n, substeps = int(rows[0][3]), int(rows[0][9])
        wall = middle([float(c[5]) for c in rows])
        work.append(n * substeps)
        walls.append(wall)
        line("table", "any", "interval_s", level, n, substeps, sec(wall), "us_an_element_a_substep",
             round(1.0e6 * wall / (n * substeps), 3))
    fixed, slope = fit_line(work, walls)
    line("table", "any", "advance_fit_ms_and_us_an_element_a_substep", round(1.0e3 * fixed, 3),
         round(1.0e6 * slope, 3), "b0_model", B0_SUBSTEP_ELEMENT_US)

    # The episodes: where the time of each goes, and the rounds that realized nothing.
    for cells in episodes.get("episode", []):
        line("table", "any", "episode_s", *cells[1:])
    totals = {cells[1]: float(cells[3]) for cells in episodes.get("episode", [])}
    for cells in episodes.get("cost", []):
        index, kind, name, calls, seconds = cells[1], cells[2], cells[3], cells[4], float(cells[5])
        share = round(seconds / totals[index], 4) if totals.get(index) else "na"
        # A verb that rebuilds the mesh holds the mesh layer's cost and the adapter's share of it.
        layer = "any"
        if name in ("apply_marks", "reset", "reset_run", "dry_run"):
            layer = "gridap" if kind == "glue" else "mixed"
        line("table", layer, f"episode_{kind}_s", index, name, calls, sec(seconds), share)
    for cells in episodes.get("census", []):
        line("table", "any", "rounds_all_and_all_hold_and_eligible_hold_and_realized_none_and_coarsens_alone",
             *cells[1:])
    for source in (visit, episodes):
        for cells in source.get("verdict", []):
            line("table", "any", *cells[1:])
    for cells in visit.get("visit", []):
        line("table", "any", "visit", *cells[1:12])
        line("table", "private", "problem_type_digest", cells[1], cells[12] if len(cells) > 12 else "na")

    if args.model == "b0":
        check("T2", bool(rounds_ok) and all(rounds_ok), "a_warm_round_is_within_20_%_of_b0's_model", rounds_ok)
        check("T3", bool(collections_ok) and all(collections_ok), "a_round's_collection_is_within_20_%_of_0.2_s",
              collections_ok)
        check("T4", bool(levels) and one_sweep, "every_timed_round_had_one_full_sweep")
    return check.finish("b93_table")


def run_all(args):
    """The three forms as children, one at a time, then the table."""
    import re

    reach()
    import bridge_regression as runner

    if not args.out:
        line("refused", "--all_needs_--out")
        return 2
    out = Path(args.out).resolve()
    if out.exists():
        line("refused", "the_out_directory_exists", out)
        return 2
    if not runner.M.is_dir():
        line("refused", "no_meshes_directory", runner.M)
        return 2
    out.mkdir(parents=True)
    # The runner's environment for a Python process that hosts Julia, with its probe variables cleared.
    env = {**runner.base_env(), **dict(runner.JC)}
    worst = 0
    files = {}
    for form in ("ladder", "visit", "episodes"):
        cwd = out / "scratch" / form
        cwd.mkdir(parents=True)
        (cwd / "meshes").symlink_to(runner.M)
        files[form] = out / f"b93_{form}.txt"
        argv = [sys.executable, str(HERE), "--form", form, "--alpha", str(args.alpha), "--beta", str(args.beta)]
        if args.cases:
            argv += ["--cases", str(Path(args.cases).resolve())]
        begin = time.perf_counter()
        with files[form].open("w") as handle:
            done = subprocess.run(argv, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT)
        text = files[form].read_text(errors="replace").splitlines()
        kept = [row for row in text if re.search(KEPT, row)]
        (out / f"b93_{form}_lines.txt").write_text("".join(row + "\n" for row in kept))
        for row in kept:
            if row.startswith(("check\t", "result\t")):
                print(row, flush=True)
        line("record", "child", form, done.returncode, round(time.perf_counter() - begin, 1))
        worst = max(worst, done.returncode)
    argv = [sys.executable, str(HERE), "--form", "table", "--model", args.model]
    for form in ("ladder", "visit", "episodes"):
        argv += [f"--{form}", str(files[form])]
    done = subprocess.run(argv, capture_output=True, text=True)
    (out / "b93_table.txt").write_text(done.stdout + done.stderr)
    print(done.stdout + done.stderr, end="", flush=True)
    return max(worst, done.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--all", action="store_true", help="run the three forms and the table into --out")
    what.add_argument("--form", choices=("ladder", "visit", "episodes", "table"))
    parser.add_argument("--out", help="all: a directory that does not exist")
    parser.add_argument("--alpha", type=float, default=0.1, help="the threshold's fraction of the largest error")
    parser.add_argument("--beta", type=float, default=3.0, help="the hysteresis exponent, above 1")
    parser.add_argument("--cases", help="the bank's cases directory, the runner's by default")
    parser.add_argument("--model", choices=("b0", "none"), default="b0", help="table: the model that judges the costs")
    parser.add_argument("--ladder", help="table: the ladder form's output file")
    parser.add_argument("--visit", help="table: the visit form's output file")
    parser.add_argument("--episodes", help="table: the episodes form's output file")
    args = parser.parse_args()
    if args.all:
        return run_all(args)
    forms = {"ladder": run_ladder, "visit": run_visit, "episodes": run_episodes, "table": run_table}
    return forms[args.form](args)


if __name__ == "__main__":
    sys.exit(main())

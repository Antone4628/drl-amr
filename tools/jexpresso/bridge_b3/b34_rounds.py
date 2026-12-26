"""Bridge B3.4: consecutive adapts with no step between, on the Jexpresso backend.

Starts Julia through ``backends.jexpresso.session``, builds one
``JexpressoBackend`` on the bridge's own case and walks sequences of rounds
through the public ``apply_marks``. Every round is made at the episode's
initial time, with no ``advance!`` before or between. Around each round the
probe reads the run the adapter holds: the glue's own ``run_summary`` (the
mass and the solution's hash) and a copy of the solution vector, the node
coordinates and the mass matrix, compared bit for bit. Nothing is added to the
glue or to the adapter: the Julia helpers below are this probe's and only read.

The sequences, each from a reset onto the base mesh:

    <script>         each of this mesh's harness scripts, its marks placed by
                     the harness's own ``step_marks``, then one round of all
                     HOLD on the mesh the script leaves
    hold3            HOLD, HOLD, HOLD
    there_and_back   all REFINE, all COARSEN, all HOLD
    chain3           the element that holds B3.1's fixed point refined three
                     times in a row

A quiet round is one that must realize nothing: every round of all HOLD, and
step 2 of ``partial`` and of ``wrap_partial``, where three COARSEN marks in one
family reach p4est and merge nothing.

  T2   the bit comparison can fail: a copy of the solution with one value
       moved to the next float is not bit for bit the solution
  C2   every round's element count is the script's pin or the sequence's, and
       a script step has as many departures as the script lists
  M4   across every round the mass moves by at most 1e-14 relative, against
       the mass before the round and against the mass at the reset
  B1   a quiet round leaves the solution, the node coordinates and the mass
       matrix bit for bit, the mass's text, the solution's hash, the state's
       twelve arrays, its globals and the problem's time span as they were;
       its report says every element is unchanged
  B2   a round that is not quiet changes the mesh, and where it keeps the
       solution's length the solution is not bit for bit what it was
  R8   a refine followed by its matching coarsen (``merge`` after step 3,
       ``there_and_back`` after its second round) gives back the base mesh's
       coordinates and mass matrix bit for bit and the solution to within
       1e-13 of its largest value
  D2   every reading's mass and solution hash are the control's, read from the
       control's lines file
  D3   ``chain3``'s readings are B3.1's (``b31_marks.jl``)
  E4   ``mesh_epoch`` rises by one at every round, the report carries the two
       epochs, time stays 0.0, and each sequence ends with as many adapts as
       rounds and no segment
  W3   the caller's marks are not written
  V6   ``topology_violations`` and the harness's ``report_violations`` return
       nothing at every round
  C3   the process made the sequences, rounds, quiet rounds and round trips it
       was meant to, and ended at the epoch counted by hand

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. ``--control``
is the lines file ``b34_controls.py`` wrote for the same mesh. The process must
run in a directory of its own, outside the clone, with ``meshes`` linked in and
with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b34_rounds.py --mesh periodic \
        --cases /path/to/cases --control /path/to/20_ctl_periodic_lines.txt
"""

import argparse
import os
import sys
import threading
import time

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file, git's blob hash of it and whether each
# axis is periodic.
TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
# The parameters of the case at their defaults (bridge roadmap B7.1): the pulse it had before it took any.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", (True, True)),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", (False, False)),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
BASE = (4, 4)
# B3.1's fixed point, as fractions of the domain.
POINT = (0.26, 0.26)
# The state's fields that a quiet round must leave as they were.
GLOBALS = ("n_active", "ndim", "nvar", "max_level", "time", "interval_T", "dt_base", "amr_freq", "dt_stable")
# The largest relative change of the mass across a round, and since the reset.
MASS_RTOL = 1.0e-14
# The largest difference a round trip may leave, as a fraction of the solution's largest value.
TRIP_RTOL = 1.0e-13
# The element counts of the sequences made by hand.
HAND = {"hold3": (16, 16, 16), "there_and_back": (64, 16, 16), "chain3": (19, 31, 43)}
# Script steps that are quiet though their marks are not all HOLD.
QUIET_STEPS = {("partial", 2), ("wrap_partial", 2)}
# (sequence, round) after which the mesh is the base mesh again by a matching coarsen.
TRIPS = {("merge", 3), ("there_and_back", 2)}
# Counted by hand, per mesh: sequences, rounds, quiet rounds, round trips, and
# mesh_epoch at the end (one per reset and one per round).
EXPECTED = {
    "periodic": {"sequences": 11, "rounds": 37, "quiet": 15, "trips": 2, "epoch": 48},
    "walled": {"sequences": 5, "rounds": 15, "quiet": 6, "trips": 1, "epoch": 20},
}
# B3.1's readings of the chain from a fresh base mesh, as (hash of solution,
# mass), from b31_marks.jl: the base mesh, then one, two and three refines.
B31 = {
    "periodic": (("fdb1360e50f68aab", "3.1589211927670444"), ("72e67fe62d94429b", "3.1589211927670453"),
                 ("2470b61847653b3d", "3.1589211927670453"), ("308aca41206acc62", "3.1589211927670453")),
    "walled": (("52ca43e34c1e8797", "3.1589211927542484"), ("338ec60a09e1a60a", "3.15892119275425"),
               ("35b6fb2971e29354", "3.1589211927542498"), ("73dadba6dd813e9b", "3.15892119275425")),
}

# Read-only helpers, evaluated once in Julia's Main. They read the run the
# adapter holds and write nothing of it. `===` on two floats compares their bits.
JULIA = r'''
module B34Rounds
using JexpressoGlue
snap(run) = (u=copy(run.u), coords=copy(run.prob.p.mesh.coords), M=copy(run.prob.p.M))
same_bits(a, b) = size(a) == size(b) && all(i -> a[i] === b[i], eachindex(a))
u_sized(s, t) = size(s.u) == size(t.u)
u_bits(s, t) = same_bits(s.u, t.u)
coords_bits(s, t) = same_bits(s.coords, t.coords)
M_bits(s, t) = same_bits(s.M, t.M)
u_same(s, t) = count(i -> s.u[i] === t.u[i], eachindex(s.u))
u_length(s) = length(s.u)
u_max_diff(s, t) = Float64(maximum(abs, s.u .- t.u))
u_max_abs(s) = Float64(maximum(abs, s.u))
function nudged(s)
    moved = copy(s.u)
    moved[1] = nextfloat(moved[1])
    return (u=moved, coords=s.coords, M=s.M)
end
summary_text(run) = join((string(k, "=", v) for (k, v) in JexpressoGlue.run_summary(run)), "\n")
span_text(run) = string(repr(Float64(run.prob.tspan[1])), " ", repr(Float64(run.prob.tspan[2])))
adapts(run) = Int(run.adapts)
segments(run) = Int(run.segments)
end
'''
HELPERS = ("snap", "u_sized", "u_bits", "coords_bits", "M_bits", "u_same", "u_length", "u_max_diff", "u_max_abs",
           "nudged", "summary_text", "span_text", "adapts", "segments")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def control_readings(path, mesh):
    """The control's readings: (sequence, round) -> (element count, mass, hash of solution).

    Raises:
        RuntimeError: If the file is not the control's lines file for this mesh.
    """
    readings = {}
    meshes = []
    with open(path) as handle:
        for row in handle:
            parts = row.rstrip("\n").split("\t")
            if parts[:2] == ["record", "mesh"]:
                meshes.append(parts[2])
            if parts[0] != "round":
                continue
            count = int(parts[parts.index("n", 4) + 2])
            mass = parts[parts.index("mass", 4) + 1]
            found = parts[parts.index("hash", 4) + 1]
            readings[(parts[1], int(parts[2]))] = (count, mass, found)
    if meshes != [mesh]:
        raise RuntimeError(f"{path} is a control of {meshes}, not of the {mesh} mesh")
    return readings


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the control's lines file for this mesh")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2
    if not os.path.isfile(args.control):
        line("refused", "no_control_file", args.control)
        return 2
    try:
        control = control_readings(args.control, args.mesh)
    except (RuntimeError, ValueError, IndexError) as error:
        line("refused", "control_file", error)
        return 2
    expected = EXPECTED[args.mesh]

    # The deck reads this from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "control", os.path.abspath(args.control))
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "unset"))
    check("D2", len(control) == expected["sequences"] + expected["rounds"], "the_control_file_holds_every_reading",
          len(control))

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

    from backends.jexpresso.backend import ARRAYS, JexpressoBackend
    from contract.checks import topology_violations
    from contract.reports import KIND_UNCHANGED
    from contract.solver_contract import COARSEN, HOLD, REFINE
    from tools.scripted_harness import SCRIPTS, cells, fractions, report_violations, step_marks

    line("record", "numpy", np.__version__)

    def keys_of(state):
        """Each element's (level, ix, iy), by position, or None when a centroid is off its grid."""
        found = cells(state, BASE)
        return None if found is None else [tuple(int(x) for x in row) for row in found]

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the probe expects one")
        return int(found[0])

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B34Rounds." + name) for name in HELPERS}
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        def reading():
            """The glue's summary of the run the adapter holds now, as a dict of text."""
            text = str(j["summary_text"](adapter._run))
            return dict(row.split("=", 1) for row in text.split("\n"))

        tally = {"sequences": 0, "rounds": 0, "quiet": 0, "trips": 0}
        planted = False

        # A maker gives one round: its label, its marks, the count it must
        # leave (None: the count before it), how many departures it must
        # have (None: not judged), and whether it is quiet.
        def hold(state):
            return "hold", np.zeros(state.n_active, dtype=np.int8), None, 0, True

        def everywhere(label, mark, count):
            def make(state):
                return label, np.full(state.n_active, mark, dtype=np.int8), count, 0, False
            return make

        def at_point(count):
            def make(state):
                marks = np.zeros(state.n_active, dtype=np.int8)
                marks[holder(state, POINT)] = REFINE
                return "refine_at_point", marks, count, None, False
            return make

        def from_step(name, number, step):
            def make(state):
                marks, missing = step_marks(state, step)
                if marks is None:
                    raise RuntimeError(f"{name} step {number}: {missing}")
                quiet = (name, number) in QUIET_STEPS or bool((marks == HOLD).all())
                return f"step{number}", marks, step.n_active, len(step.departures), quiet
            return make

        def against_control(name, k, count, now):
            wanted = control.get((name, k))
            check("D2", wanted is not None and (count, now["mass"], now["hash of solution"]) == wanted, name, k,
                  "the_count_the_mass_and_the_hash_are_the_control's", count, now["mass"], now["hash of solution"])

        def walk(name, makers):
            """One sequence from a reset."""
            nonlocal planted
            tally["sequences"] += 1
            state = adapter.reset(DEFAULT_IC, 1, 0)
            keys = keys_of(state)
            origin = j["snap"](adapter._run)
            first = reading()
            print(flush=True)
            line("round", name, 0, "reset", state.n_active, first["mass"], first["hash of solution"])
            against_control(name, 0, state.n_active, first)
            check("E4", state.time == 0.0 and first["time"] == "0.0", name, 0, "time_is_0", repr(state.time))

            if not planted:
                planted = True
                moved = j["nudged"](origin)
                length = int(j["u_length"](origin))
                again = j["snap"](adapter._run)
                check("T2", bool(j["u_bits"](origin, again)), "a_second_copy_is_bit_for_bit_the_first")
                check("T2", not bool(j["u_bits"](moved, origin)), "one_value_moved_to_the_next_float_is_seen")
                check("T2", int(j["u_same"](moved, origin)) == length - 1, "and_every_other_value_is_the_same",
                      int(j["u_same"](moved, origin)), length)

            for k, make in enumerate(makers, start=1):
                tally["rounds"] += 1
                label, marks, count, departures, quiet = make(state)
                count = state.n_active if count is None else count
                kept = marks.copy()
                before_snap = j["snap"](adapter._run)
                before = reading()
                before_span = str(j["span_text"](adapter._run))
                begin = time.perf_counter()
                new, report = adapter.apply_marks(marks)
                seconds = round(time.perf_counter() - begin, 4)
                after_snap = j["snap"](adapter._run)
                after = reading()
                print(flush=True)
                step_change = (float(after["mass"]) - float(before["mass"])) / float(before["mass"])
                total_change = (float(after["mass"]) - float(first["mass"])) / float(first["mass"])
                line("round", name, k, label, new.n_active, after["mass"], after["hash of solution"],
                     "dm_step", repr(step_change), "dm_start", repr(total_change), "seconds", seconds)

                check("W3", np.array_equal(marks, kept), name, k, "the_marks_are_not_written")
                check("C2", new.n_active == count, name, k, "element_count", new.n_active, count)
                differ = int((report.realized != marks).sum())
                if departures is not None:
                    check("C2", differ == departures, name, k, "departures", differ, departures)
                check("E4", (new.mesh_epoch, report.epoch_old, report.epoch_new)
                      == (state.mesh_epoch + 1, state.mesh_epoch, state.mesh_epoch + 1), name, k,
                      "mesh_epoch_rises_by_one_and_the_report_carries_both", state.mesh_epoch, new.mesh_epoch)
                check("E4", new.time == 0.0 and after["time"] == "0.0", name, k, "time_is_0", repr(new.time))
                check("M4", abs(step_change) <= MASS_RTOL and abs(total_change) <= MASS_RTOL, name, k,
                      "mass_across_the_round_and_since_the_reset", repr(step_change), repr(total_change))
                check("M4", after["levels match sizes"] == "true", name, k, "levels_match_sizes")
                against_control(name, k, new.n_active, after)

                found = topology_violations(new)
                check("V6", found == [], name, k, "no_topology_finding", found)
                new_keys = keys_of(new)
                if keys is None or new_keys is None:
                    check("V6", False, name, k, "a_centroid_is_off_its_level's_grid")
                else:
                    found = report_violations(state, new, report, keys, new_keys)
                    check("V6", found == [], name, k, "no_report_finding", found)

                unchanged = new.n_active == state.n_active and bool((report.new_kind == KIND_UNCHANGED).all())
                sized = bool(j["u_sized"](after_snap, before_snap))
                if quiet:
                    tally["quiet"] += 1
                    check("B1", unchanged and bool((report.realized == HOLD).all()), name, k,
                          "the_report_says_every_element_is_unchanged")
                    check("B1", sized and bool(j["u_bits"](after_snap, before_snap)), name, k,
                          "the_solution_is_bit_for_bit_what_it_was")
                    check("B1", bool(j["coords_bits"](after_snap, before_snap)), name, k,
                          "the_node_coordinates_are_bit_for_bit_what_they_were")
                    check("B1", bool(j["M_bits"](after_snap, before_snap)), name, k,
                          "the_mass_matrix_is_bit_for_bit_what_it_was")
                    check("B1", after["mass"] == before["mass"]
                          and after["hash of solution"] == before["hash of solution"], name, k,
                          "the_mass's_text_and_the_solution's_hash_are_what_they_were")
                    equal = sum(np.array_equal(getattr(new, a), getattr(state, a)) for a in ARRAYS)
                    check("B1", equal == len(ARRAYS), name, k, "the_state's_arrays_are_what_they_were", equal)
                    check("B1", all(getattr(new, g) == getattr(state, g) for g in GLOBALS), name, k,
                          "the_state's_globals_are_what_they_were")
                    check("B1", str(j["span_text"](adapter._run)) == before_span, name, k,
                          "the_problem's_time_span_is_what_it_was", before_span)
                else:
                    check("B2", not unchanged, name, k, "the_round_changes_the_mesh")
                    if sized:
                        check("B2", not bool(j["u_bits"](after_snap, before_snap)), name, k,
                              "the_solution_keeps_its_length_and_is_not_bit_for_bit_what_it_was")

                if (name, k) in TRIPS:
                    tally["trips"] += 1
                    returned = bool(j["u_sized"](after_snap, origin))
                    check("R8", returned and bool(j["coords_bits"](after_snap, origin))
                          and bool(j["M_bits"](after_snap, origin)), name, k,
                          "the_base_mesh's_coordinates_and_mass_matrix_bit_for_bit")
                    if returned:
                        apart = float(j["u_max_diff"](after_snap, origin))
                        largest = float(j["u_max_abs"](origin))
                        check("R8", apart <= TRIP_RTOL * largest, name, k, "the_solution_to_rounding", repr(apart),
                              repr(largest))
                        line("record", "trip", name, k, "u_bits", bool(j["u_bits"](after_snap, origin)),
                             "u_same", int(j["u_same"](after_snap, origin)), "of", int(j["u_length"](origin)))

                state, keys = new, new_keys

            run = adapter._run
            check("E4", (int(j["adapts"](run)), int(j["segments"](run))) == (len(makers), 0), name,
                  "as_many_adapts_as_rounds_and_no_segment", int(j["adapts"](run)), int(j["segments"](run)))
            return state

        mine = [script for script in SCRIPTS if tuple(script.periodic) == periodic]
        line("record", "scripts", [script.name for script in mine])
        for script in mine:
            makers = [from_step(script.name, number, step) for number, step in enumerate(script.steps, start=1)]
            walk(script.name, [*makers, hold])
        walk("hold3", [hold, hold, hold])
        there, home, _ = HAND["there_and_back"]
        walk("there_and_back",
             [everywhere("all_refine", REFINE, there), everywhere("all_coarsen", COARSEN, home), hold])
        last = walk("chain3", [at_point(count) for count in HAND["chain3"]])

        # --- D3: the chain's readings are B3.1's ---
        for k, (found, mass) in enumerate(B31[args.mesh]):
            wanted = control.get(("chain3", k))
            check("D3", wanted is not None and wanted[1:] == (mass, found), "chain3", k,
                  "the_control's_reading_is_B3.1's", found, mass)

        # --- C3: the process did what it was meant to ---
        for what in ("sequences", "rounds", "quiet", "trips"):
            check("C3", tally[what] == expected[what], what, tally[what], expected[what])
        check("C3", int(epoch_now()) == expected["epoch"], "mesh_epoch_at_the_end", int(epoch_now()))
        state = adapter.get_state()
        check("C3", (state.mesh_epoch, state.n_active) == (expected["epoch"], last.n_active),
              "get_state_answers_at_the_last_epoch", state.mesh_epoch, state.n_active)

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text, "the_sequence_ran")
    check("L2", threading.current_thread() is threading.main_thread(), "main_thread")
    check("L2", "juliapkg" not in sys.modules, "juliapkg_never_imported")

    line("result", "rounds", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "rounds")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

"""Bridge B3.4, the control: mass and the solution across consecutive adapts.

Run before the item's probe is designed. It builds one ``JexpressoBackend`` on
the bridge's own case and walks sequences of rounds through the public
``apply_marks``, every round at the episode's initial time with no ``advance!``
before or between. Around each round it reads the run the adapter holds: the
glue's own ``run_summary`` (the mass and the solution's hash, as B3.1's
reporter read them) and a copy of the solution vector, the node coordinates
and the mass matrix, which it compares bit for bit. It judges nothing: every
line is a record.

The sequences, each from a reset onto the base mesh:

    <script>         each of this mesh's harness scripts, its marks placed by
                     the harness's own ``step_marks``, then one round of all
                     HOLD on the mesh the script leaves
    hold3            HOLD, HOLD, HOLD
    there_and_back   all REFINE, all COARSEN, all HOLD
    chain3           the element that holds B3.1's fixed point refined three
                     times in a row

Lines, tab-separated:

    round  sequence, round, label, then the counts before and after, the
           count at each level, the script's pinned count, how many marks of
           each kind, how many realized flags differ from their marks, the
           mass as text, its relative change over the round and since the
           reset, the solution's hash, the seconds, and whether the round is
           the process's first visit to its element count
    same   for a round that leaves the solution vector's length: whether the
           solution, the coordinates and the mass matrix are bit for bit what
           they were before the round, whether the mass's text is, how many of
           the state's twelve arrays are equal, whether its globals and the
           problem's time span are, and whether the report says every element
           is unchanged
    back   for a round after which the solution vector has the length it had
           at the reset: the same comparisons against the reset's copy, with
           the largest difference in the coordinates and in the solution and
           how many of the solution's values are bit for bit the reset's
    record everything else

Take no timing from a round whose ``first_visit`` is True.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b34_controls.py --mesh periodic --cases /path/to/cases
"""

import argparse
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
# B3.1's fixed point, as fractions of the domain. It lies on no element's side
# at any level through 5.
POINT = (0.26, 0.26)
# The state's fields that a round of all HOLD must leave as they were.
GLOBALS = ("n_active", "ndim", "nvar", "max_level", "time", "interval_T", "dt_base", "amr_freq", "dt_stable")

# Read-only helpers, evaluated once in Julia's Main. They read the run the
# adapter holds and write nothing. `===` on two floats compares their bits.
JULIA = r'''
module B34Control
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
coords_sized(s, t) = size(s.coords) == size(t.coords)
coords_max_diff(s, t) = Float64(maximum(abs, s.coords .- t.coords))
shape(a) = string(eltype(a), " ", size(a))
shapes(s) = string(shape(s.u), " ", shape(s.coords), " ", shape(s.M))
summary_text(run) = join((string(k, "=", v) for (k, v) in JexpressoGlue.run_summary(run)), "\n")
span_text(run) = string(repr(Float64(run.prob.tspan[1])), " ", repr(Float64(run.prob.tspan[2])))
counters(run) = string(run.adapts, " ", run.segments, " ", JexpressoGlue.mesh_epoch())
end
'''
HELPERS = ("snap", "u_sized", "u_bits", "coords_bits", "M_bits", "u_same", "u_length", "u_max_diff", "u_max_abs",
           "coords_sized", "coords_max_diff", "shapes", "summary_text", "span_text", "counters")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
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

    from backends.jexpresso.backend import ARRAYS, JexpressoBackend
    from contract.reports import KIND_UNCHANGED
    from contract.solver_contract import COARSEN, HOLD, REFINE
    from tools.scripted_harness import SCRIPTS, fractions, step_marks

    line("record", "numpy", np.__version__)

    def levels_of(state):
        return np.bincount(state.level, minlength=4).tolist()

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the control expects one")
        return int(found[0])

    def relative(now, then):
        """The relative change of a mass given as text, as text."""
        try:
            return repr((float(now) - float(then)) / float(then))
        except ValueError:
            return "not_a_number"

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B34Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        def reading():
            """The glue's summary of the run the adapter holds now, as a dict of text."""
            text = str(j["summary_text"](adapter._run))
            return dict(row.split("=", 1) for row in text.split("\n"))

        # The element counts this process has built a mesh for.
        seen = {16}
        shapes_printed = False

        def hold(state):
            return "hold", np.zeros(state.n_active, dtype=np.int8), None

        def everywhere(label, mark):
            def make(state):
                return label, np.full(state.n_active, mark, dtype=np.int8), None
            return make

        def at_point(state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            return "refine_at_point", marks, None

        def from_step(number, step):
            def make(state):
                marks, missing = step_marks(state, step)
                if marks is None:
                    raise RuntimeError(f"step {number}: {missing}")
                return f"step{number}", marks, step.n_active
            return make

        def walk(name, makers):
            """One sequence from a reset: each maker gives a label, the marks and a pinned count or None."""
            nonlocal shapes_printed
            rows = []
            state = adapter.reset(DEFAULT_IC, 1, 0)
            origin = j["snap"](adapter._run)
            first = reading()
            if not shapes_printed:
                rows.append(("record", "shapes", str(j["shapes"](origin))))
                shapes_printed = True
            rows.append(("round", name, 0, "reset", "n", state.n_active, state.n_active, "levels", levels_of(state),
                         "pinned", "-", "marks", 0, 0, "departures", 0, "mass", first["mass"],
                         "dm_step", "0.0", "dm_start", "0.0", "hash", first["hash of solution"],
                         "seconds", "-", "first_visit", False))
            rows.append(("record", "start", name, "epoch", state.mesh_epoch, "span", str(j["span_text"](adapter._run)),
                         "levels_match_sizes", first["levels match sizes"], "hash_of_coords", first["hash of coords"]))
            for k, make in enumerate(makers, start=1):
                label, marks, pinned = make(state)
                before_snap = j["snap"](adapter._run)
                before = reading()
                before_span = str(j["span_text"](adapter._run))
                begin = time.perf_counter()
                new, report = adapter.apply_marks(marks)
                seconds = round(time.perf_counter() - begin, 4)
                after_snap = j["snap"](adapter._run)
                after = reading()
                unchanged = new.n_active == state.n_active and bool((report.new_kind == KIND_UNCHANGED).all())
                first_visit = (not unchanged) and new.n_active not in seen
                seen.add(new.n_active)
                rows.append((
                    "round", name, k, label, "n", state.n_active, new.n_active, "levels", levels_of(new),
                    "pinned", "-" if pinned is None else pinned,
                    "marks", int((marks == REFINE).sum()), int((marks == COARSEN).sum()),
                    "departures", int((report.realized != marks).sum()),
                    "mass", after["mass"], "dm_step", relative(after["mass"], before["mass"]),
                    "dm_start", relative(after["mass"], first["mass"]), "hash", after["hash of solution"],
                    "seconds", seconds, "first_visit", first_visit,
                ))
                if bool(j["u_sized"](after_snap, before_snap)):
                    equal = sum(np.array_equal(getattr(new, a), getattr(state, a)) for a in ARRAYS)
                    same_globals = all(getattr(new, g) == getattr(state, g) for g in GLOBALS)
                    rows.append((
                        "same", name, k, label,
                        "u_bits", bool(j["u_bits"](after_snap, before_snap)),
                        "coords_bits", bool(j["coords_bits"](after_snap, before_snap)),
                        "M_bits", bool(j["M_bits"](after_snap, before_snap)),
                        "mass_text", after["mass"] == before["mass"],
                        "hash", after["hash of solution"] == before["hash of solution"],
                        "state_arrays", equal, "of", len(ARRAYS), "globals", same_globals,
                        "epoch", state.mesh_epoch, new.mesh_epoch,
                        "span", str(j["span_text"](adapter._run)) == before_span,
                        "all_unchanged", unchanged, "all_hold_marks", bool((marks == HOLD).all()),
                    ))
                if bool(j["u_sized"](after_snap, origin)):
                    sized = bool(j["coords_sized"](after_snap, origin))
                    rows.append((
                        "back", name, k, label,
                        "coords_bits", bool(j["coords_bits"](after_snap, origin)),
                        "coords_max_diff", repr(float(j["coords_max_diff"](after_snap, origin))) if sized else "-",
                        "M_bits", bool(j["M_bits"](after_snap, origin)),
                        "u_bits", bool(j["u_bits"](after_snap, origin)),
                        "u_same", int(j["u_same"](after_snap, origin)), "of", int(j["u_length"](origin)),
                        "u_max_diff", repr(float(j["u_max_diff"](after_snap, origin))),
                        "u_max_abs", repr(float(j["u_max_abs"](origin))),
                        "hash_of_coords", after["hash of coords"] == first["hash of coords"],
                    ))
                state = new
            rows.append(("record", "end", name, "adapts_segments_epoch", str(j["counters"](adapter._run))))
            # The solver's own output can end without a newline.
            print(flush=True)
            for row in rows:
                line(*row)

        mine = [script for script in SCRIPTS if tuple(script.periodic) == periodic]
        line("record", "scripts", [script.name for script in mine])
        for script in mine:
            makers = [from_step(number, step) for number, step in enumerate(script.steps, start=1)]
            walk(script.name, [*makers, hold])
        walk("hold3", [hold, hold, hold])
        walk("there_and_back", [everywhere("all_refine", REFINE), everywhere("all_coarsen", COARSEN), hold])
        walk("chain3", [at_point, at_point, at_point])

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

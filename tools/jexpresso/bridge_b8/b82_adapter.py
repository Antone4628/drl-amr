"""Bridge B8.2 through the adapter: what a frame on demand holds, read with the Python tools.

One ``JexpressoBackend`` is built with ``output=False`` on the bridge's own
case, and everything after it goes through the public verbs. Every frame here
is written by ``get_snapshot(write=True)``. The frames the solver's own output
writes are judged by ``b82_snapshot.jl`` through the glue, and by the adapter
probes of bridge B6.3 and B6.4, whose reports carry them.

The process, in order:

    before   describe(), and the verb before any reset
    levels   a reset at each uniform level from 0 to 3 and a frame of it; at
             level 0 the verb with no frame written yet, and the last frame
             after one is
    adapted  a reset at level 0, a round that refines one element, a frame; an
             interval to 0.25 and a frame; an interval to 0.5 and a frame
    pins     at levels 0 and 1, a frame and then one interval, set beside the
             digest a control of bridge B7.1 or B7.2 holds
    refuse   a ``write`` that is not a Boolean; a failure made on purpose, the
             verb after it, and the frame after the reset
    last     what the output directory holds

A frame is judged four ways, one check each (``judge``):

    fields   the PathSnapshot: its file exists, its directory is the next
             ``snapshots/snap_NNNN``, its number is the next, and it holds the
             state's time, epoch and element count, with pre_adapt false and
             no checkpoint
    content  the frame's file read by ``tools.bracket_2d.read_vtu``: 25 points
             an element, ``q`` equal to the run's solution entry by entry in
             order, ``TimeValue`` the state's time by bits, and each element's
             25 points spanning the state's centroid plus and minus half its h
    tools    ``tools.bracket_2d.load_frames`` on the snapshot's directory
             returns one frame with the snapshot's number and time, and
             ``tools.gate_2d_mortar.Mesh2`` with ``tools.amr_overlay_2d.classify``
             accept it and count the state's elements and levels
    unmoved  the solution's digest and the state's arrays, epoch and time are
             what they were before the call

The signals judged here (the B8 explanation file, B8.2, beat 1):

    N1   fields, and at the end one directory a frame, each with two files
    N2   content, at times 0, 0.25 and 0.5, at uniform levels 0 to 3 and on a
         mesh with a 2:1 face
    N3   tools
    N4   unmoved, and an interval after a frame ends on the control's digest
    N5   no frame before the first, the last frame after it, and an output
         directory that holds the deck's copy and ``snapshots/`` alone
    N7   with output off an interval's report has no snapshot
    N9   a ``write`` that is not a Boolean raises ValueError; before a reset
         and after a failure the verb raises RuntimeError; the reset after
         the failure can write a frame
    N10  describe() lists dry_run and get_snapshot

Checks: 51.

Lines, tab-separated: ``check``, ``record``, ``frame`` (label, the frame's
number, its time, its element count, its epoch, its points, the digest of its
``q``), ``pin`` (label, the end time, the steps, the digest), then ``result
python`` and ``mode_done``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b82_adapter.py --mesh periodic --cases /path/to/cases \
        --b71 /path/to/b71_control_lines.txt --b72 /path/to/b72_control_lines.txt
"""

import argparse
import hashlib
import os
import sys

CASE = "advection2d_dg_bridge"
EQUATIONS = "AdvDiff"
# Written here and not read from the glue: git's tree hash of the case
# directory, and per mesh the file, git's blob hash of it and the walled axes
# as the Python tools take them.
TREE = "b7a0a9952b4a5ba46e40641f36b7946ac85e5163"
MESHES = {
    "periodic": ("gate2d_4x4_periodic_native.msh", "79072abf9e7a58d37833bc038737ba9ddb9bf53e", ()),
    "walled": ("gate2d_4x4_walled.msh", "0d1ec56bcb456496855d1855a6d19374e0e898af", "xy"),
}
RECORDED = ("OPENBLAS_NUM_THREADS", "PYTHON_JULIACALL_HANDLE_SIGNALS", "JEXPRESSO_GLUE_UNVERIFIED", "BRIDGE_MESH")
# The parameters of the case at their defaults (bridge roadmap B7.1).
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
# Base steps per remesh interval, the deck's own count, and the base step in time units.
FREQ = 20
BASE_STEP = 0.025
# The base grid, the polynomial order and the points a frame holds for each element.
NEX, NEY, NOP, POINTS = 4, 4, 4, 25
# The element the adapted walk refines, as fractions of the domain (bridge B3.1's point).
POINT = (0.26, 0.26)
# One tolerance for a frame's coordinates, as a fraction of the domain's extent (the harness's).
RTOL = 1e-9
DECK = "user_inputs.jl"

# The probe's own Julia lines, evaluated once in Julia's Main. They read the
# run the adapter holds, and `poison` writes one entry of its state.
JULIA = r'''
module B82Adapter
using SHA

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
run_digest(run) = digest(run.u)
output_dir(run) = abspath(String(run.built.case.inputs[:output_dir]))
"The run's solution as a plain vector of Float64."
run_vector(run) = Vector{Float64}(run.u)
"Make the run's state not finite, by hand."
poison(run) = (run.u[1] = NaN; nothing)
end
'''
HELPERS = ("run_digest", "output_dir", "run_vector", "poison")

failed = 0


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def check(signal, ok, *detail):
    global failed
    failed += 0 if ok else 1
    line("check", signal, "OK" if ok else "FAIL", *detail)
    return ok


def files(root):
    """Every file under root, by its path relative to root."""
    return sorted(os.path.relpath(os.path.join(folder, name), root)
                  for folder, _, names in os.walk(root) for name in names)


def frame_files(number):
    """The two files of frame `number` on demand, relative to the run's output directory."""
    folder = os.path.join("snapshots", f"snap_{number:04d}")
    return sorted([os.path.join(folder, f"iter_{number}.pvtu"),
                   os.path.join(folder, f"iter_{number}", f"iter_{number}_1.vtu")])


def read_ends(b71, b72):
    """The digest the default pulse's first interval ends on, by level, as the two controls printed it.

    Level 0 is b71_controls.py's ``solve`` line for the set ``default`` and
    levels 1 to 3 are b72_controls.py's, read as bridge B8.1's adapter probe
    reads them.
    """
    ends = {}
    with open(b71) as handle:
        for text in handle:
            fields = text.rstrip("\n").split("\t")
            if fields[0] == "solve" and len(fields) == 6 and fields[1] == "default":
                ends[0] = fields[5]
    with open(b72) as handle:
        for text in handle:
            fields = text.rstrip("\n").split("\t")
            if fields[0] == "solve" and len(fields) == 7 and fields[1] == "default":
                ends[int(fields[2])] = fields[6]
    return ends


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--b71", required=True, help="the lines file of b71_controls.py on this mesh")
    parser.add_argument("--b72", required=True, help="the lines file of b72_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob, walls = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    b71, b72 = os.path.abspath(args.b71), os.path.abspath(args.b72)
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_b71_lines", b71, os.path.isfile),
                             ("no_b72_lines", b72, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2
    ends = read_ends(b71, b72)

    # The deck reads this from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "unset"))

    # Julia first, before numpy: the session module imports neither.
    from backends.jexpresso import session

    try:
        jl = session.start_julia()
    except RuntimeError as error:
        line("refused", "start_julia", error)
        return 2

    import numpy as np

    from backends.jexpresso.backend import ARRAYS, JexpressoBackend
    from contract.backend import BackendFailure
    from contract.reports import PathSnapshot
    from contract.solver_contract import REFINE
    from tools.amr_overlay_2d import classify
    from tools.bracket_2d import load_frames, read_vtu
    from tools.gate_2d_mortar import Mesh2

    line("record", "numpy", np.__version__)

    def raised(call):
        """What `call` raised, as ``Name: first line``, or the empty string if it returned."""
        try:
            call()
        except Exception as error:  # the check names what was raised
            return f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"
        return ""

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B82Adapter." + name) for name in HELPERS}

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob,
                                   output=False)
        print(flush=True)
        out_dir = str(j["output_dir"](adapter._run))
        line("record", "output_dir", out_dir)
        written = [0]  # the frames on demand this process has written

        def digest():
            return str(j["run_digest"](adapter._run))

        def judge(label):
            """Ask for a frame on demand and judge it: four checks. Returns the snapshot."""
            before = adapter.get_state()
            kept = {name: getattr(before, name).copy() for name in ARRAYS}
            start = digest()
            snapshot = adapter.get_snapshot(write=True)
            print(flush=True)
            written[0] += 1
            number = written[0]
            state = adapter.get_state()

            folder = os.path.join(out_dir, "snapshots", f"snap_{number:04d}")
            fields = (
                isinstance(snapshot, PathSnapshot)
                and snapshot.output_dir == folder
                and snapshot.path == os.path.join(folder, f"iter_{number}.pvtu") and os.path.isfile(snapshot.path)
                and snapshot.frame_index == number
                and snapshot.time == state.time and snapshot.mesh_epoch == state.mesh_epoch
                and snapshot.n_active == state.n_active
                and snapshot.pre_adapt is False and snapshot.checkpoint_path is None
            )
            check("N1", fields, label, "the_snapshot_names_the_next_frame_and_the_states_mesh", snapshot.frame_index,
                  repr(snapshot.time), snapshot.n_active, snapshot.mesh_epoch)

            points, same, timed, spans, shown = -1, False, False, False, "-"
            try:
                frame = read_vtu(os.path.join(folder, f"iter_{number}", f"iter_{number}_1.vtu"))
                values = np.asarray(frame["q"], dtype=np.float64).ravel()
                ours = np.asarray(j["run_vector"](adapter._run), dtype=np.float64)
                points = int(values.size)
                same = values.size == ours.size and bool(np.array_equal(values, ours))
                timed = float(np.asarray(frame["TimeValue"]).ravel()[0]) == state.time
                shown = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()[:16]
                if points == POINTS * state.n_active:
                    xy = np.asarray(frame["Points"], dtype=np.float64)[:, :2].reshape(state.n_active, POINTS, 2)
                    reach = RTOL * (state.domain_hi - state.domain_lo)
                    spans = bool((np.abs(xy.min(axis=1) - (state.centroid - state.h / 2)) <= reach).all()
                                 and (np.abs(xy.max(axis=1) - (state.centroid + state.h / 2)) <= reach).all())
            except Exception as error:  # a frame that cannot be read is a failed check, and the probe goes on
                line("record", "frame_error", label, f"{type(error).__name__}: {error}".splitlines()[0])
            line("frame", label, number, repr(snapshot.time), snapshot.n_active, snapshot.mesh_epoch, points, shown)
            check("N2", points == POINTS * state.n_active and same and timed and spans, label,
                  "the_frame_holds_the_runs_solution_in_order_on_the_states_mesh", "points", points,
                  "values", same, "time", timed, "elements", spans)

            read, counted, text = False, False, "-"
            try:
                frames = load_frames(folder)
                read = len(frames) == 1 and frames[0][0] == number and frames[0][1] == snapshot.time
                domain = ((float(state.domain_lo[0]), float(state.domain_hi[0])),
                          (float(state.domain_lo[1]), float(state.domain_hi[1])))
                census = classify(Mesh2(frames[0][2], frames[0][3], NOP, domain, NEX, NEY, walls=walls))["census"]
                counted = (census["nelem"] == state.n_active
                           and census["levels"] == np.bincount(state.level).tolist())
                text = f"{census['nelem']} {census['levels']}"
            except Exception as error:  # a frame the tools refuse is a failed check, and the probe goes on
                line("record", "tools_error", label, f"{type(error).__name__}: {error}".splitlines()[0])
            check("N3", read and counted, label, "the_tools_read_the_frame_and_count_the_states_mesh", "read", read,
                  "counted", counted, text)

            unmoved = (
                digest() == start and state.mesh_epoch == before.mesh_epoch and state.time == before.time
                and all(np.array_equal(getattr(state, name), kept[name]) for name in ARRAYS)
            )
            check("N4", unmoved, label, "the_solution_and_the_state_are_what_they_were")
            return snapshot

        # --- before: describe(), and the verb before any reset (two checks) ---
        check("N10", adapter.describe().optional_verbs == frozenset({"dry_run", "get_snapshot"}), "before",
              "describe_lists_dry_run_and_get_snapshot", sorted(adapter.describe().optional_verbs))
        what = raised(lambda: adapter.get_snapshot(write=True))
        check("N9", what.startswith("RuntimeError: no episode") and files(out_dir) == [DECK], "before",
              "the_verb_before_a_reset_raises_and_writes_nothing", what)

        # --- levels: a frame at each uniform level, 4 * 4 checks, and two more at level 0 ---
        for level in range(4):
            adapter.reset(DEFAULT_IC, FREQ, level)
            print(flush=True)
            if level == 0:
                what = raised(adapter.get_snapshot)
                check("N5", what.startswith("RuntimeError: no frame") and files(out_dir) == [DECK], "levels",
                      "no_frame_before_the_first_and_nothing_written", what)
            snapshot = judge(f"level_{level}")
            if level == 0:
                held = files(out_dir)
                again = adapter.get_snapshot()
                check("N5", again == snapshot and files(out_dir) == held, "levels",
                      "the_last_frame_is_the_one_written_and_asking_writes_nothing")

        # --- adapted: a 2:1 face at time 0, then times 0.25 and 0.5 (3 * 4 checks, and two) ---
        state = adapter.reset(DEFAULT_IC, 10, 0)
        print(flush=True)
        point = state.domain_lo + np.asarray(POINT) * (state.domain_hi - state.domain_lo)
        holder = np.flatnonzero((np.abs(state.centroid - point) < state.h / 2).all(axis=1))
        marks = np.zeros(state.n_active, dtype=np.int8)
        marks[holder] = REFINE
        state = adapter.apply_marks(marks)[0]
        print(flush=True)
        line("record", "adapted", "n_active", state.n_active, "levels", np.bincount(state.level).tolist())
        judge("adapted_t0")
        for label, wanted in (("adapted_t025", 10 * BASE_STEP), ("adapted_t05", 20 * BASE_STEP)):
            report = adapter.step_interval((), "scalar", 1)
            print(flush=True)
            check("N7", report.snapshot is None and report.time == wanted, label,
                  "with_output_off_an_interval_reports_no_snapshot", repr(report.time))
            judge(label)

        # --- pins: a frame, then an interval that ends on the control's digest (2 * 5 checks) ---
        for level in (0, 1):
            adapter.reset(DEFAULT_IC, FREQ, level)
            print(flush=True)
            judge(f"pin_L{level}")
            report = adapter.step_interval((), "scalar", 1)
            print(flush=True)
            end = digest()
            line("pin", f"after_a_frame_L{level}", repr(report.time), report.n_substeps, end)
            check("N4", end == ends.get(level) and report.n_substeps == FREQ * 2**level, f"pin_L{level}",
                  "after_a_frame_the_interval_ends_on_the_controls_digest", end, ends.get(level))

        # --- refuse: a write that is not a Boolean, and a failure (three checks, and one frame's four) ---
        held = files(out_dir)
        what = raised(lambda: adapter.get_snapshot(write=1))
        check("N9", what.startswith("ValueError: write: 1") and files(out_dir) == held, "refuse",
              "a_write_of_1_is_refused_with_nothing_written", what)
        adapter.reset(DEFAULT_IC, FREQ, 0)
        print(flush=True)
        j["poison"](adapter._run)
        failure = ""
        try:
            adapter.step_interval((), "scalar", 1)
        except BackendFailure as error:
            failure = str(error).splitlines()[0]
        what = raised(lambda: adapter.get_snapshot(write=True))
        check("N9", failure.startswith("The run failed at stage") and what.startswith("RuntimeError: no episode")
              and files(out_dir) == held, "refuse", "after_a_failure_the_verb_raises_and_writes_nothing", what)
        adapter.reset(DEFAULT_IC, FREQ, 0)
        print(flush=True)
        judge("after_failure")

        # --- last: the output directory (one check) ---
        held = files(out_dir)
        wanted = sorted([DECK] + [name for number in range(1, written[0] + 1) for name in frame_files(number)])
        check("N5", held == wanted, "last", "the_decks_copy_and_one_directory_a_frame", written[0], len(held))

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    bad = failed + (1 if error_text else 0)
    line("result", "python", "OK" if bad == 0 else "FAIL", failed)
    line("mode_done", "adapter")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

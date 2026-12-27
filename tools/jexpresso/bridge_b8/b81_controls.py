"""Bridge B8.1, the control: what a run through the adapter writes to disk, stage by stage.

B8.1 lets a run be started with output off. Before anything is built, this
file records what a run writes with output on, which is the only way a run
can be started today: the files a start leaves, the files an interval adds,
and the frame a reset at a level leaves at time 0.

It builds one ``JexpressoBackend`` on the bridge's own case and never passes
the argument B8.1 adds, so it reads the same before and after the build in
every expectation but C8. After every stage it lists the run's output
directory, each file with its size, its modification time and the SHA-256 of
its bytes, and compares the listing with the one before. A file is "added"
when its name is new and "touched" when its time or its bytes changed.

The deck's output times are every 0.5 and its base step is 0.025, so at
``amr_freq`` 20 every interval ends on an output time, at 10 every second
interval does, and at 30 the first interval, which ends at 0.75, holds the
output time 0.5 inside it.

The control runs twice, with ``--stage before`` on the glue as it is and with
``--stage after`` once B8.1 is built. Only C8 depends on the stage.

The expectations, written before the first run. Frame 1 is ``iter_1.pvtu``
and ``iter_1/iter_1_1.vtu``. A later frame N has a third file, the forest's
checkpoint ``iter_N/iter_N.p4est``.

    C1   after the constructor the output directory holds the deck's copy,
         ``simulation.pvd`` with one entry, and frame 1, and the working
         directory holds ``mesh.log``, ``meshes`` and ``output``
    C2   a reset at level 0 touches ``simulation.pvd`` and frame 1, and adds
         and removes nothing
    C3   a round of all HOLD and a round that refines one element add and
         touch nothing
    C4   at amr_freq 20 an interval ends at 0.5 in 20 steps on the banked
         digest of the default pulse's first interval, adds the three files
         of frame 2 and touches ``simulation.pvd`` alone, which then has two
         entries
    C5   at amr_freq 10 the interval to 0.25 takes 10 steps and adds and
         touches nothing, and the interval to 0.5 takes 10 steps and touches
         ``simulation.pvd`` and frame 2
    C6   at amr_freq 30 the interval to 0.75 takes 30 steps at level 0 and
         60 at level 1, and touches ``simulation.pvd`` and frame 2
    C7   a reset after an episode leaves that episode's frame 2 on disk,
         untouched, while ``simulation.pvd`` is back to one entry
    C8   before: after a reset at level 1 or 2, frame 1 holds as many points
         as a base mesh's frame
         after: it holds 4 times as many at level 1 and 16 times at level 2

Lines, tab-separated:

    fact       label, the element count, the time, the epoch
    stage      label, the count of files, the files added, the files touched,
               the entries of ``simulation.pvd``
    interval   label, the time reached, the steps, the final state's digest
    frame      label, the level, the points frame 1 holds, whether its values
               are the run's solution values in some order
    expect     the eight expectations
    record     everything else

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b81_controls.py --mesh periodic --stage before --cases /path/to/cases
"""

import argparse
import hashlib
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
# The parameters of the case at their defaults (bridge roadmap B7.1).
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
# The deck's base step, in time units. Its output times are every 20 base steps.
BASE_STEP = 0.025
# The digest of the state the default pulse's first interval ends on at
# amr_freq 20 and level 0, as banked at bridge B7.4 (periodic) and B7.1
# (walled): JEXPRESSO_RUN_RECIPES_BRIDGE_B7.md sections 8.47 and 8.44.
INTERVAL_PINS = {"periodic": "c9b3c231c9fb66b0", "walled": "1547b6a21487faf0"}

DECK = "user_inputs.jl"
PVD = "simulation.pvd"
CWD_HOLDS = ["mesh.log", "meshes", "output"]


def frame_files(number):
    """The files of frame `number`: frame 1 has no checkpoint."""
    files = [f"iter_{number}.pvtu", f"iter_{number}/iter_{number}_1.vtu"]
    return sorted(files + ([f"iter_{number}/iter_{number}.p4est"] if number > 1 else []))


# The control's own Julia lines, evaluated once in Julia's Main. They read the
# run the adapter holds and call nothing that B8.1 changes.
JULIA = r'''
module B81Control
using SHA

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
run_digest(run) = digest(run.u)
output_dir(run) = String(run.built.case.inputs[:output_dir])
"The run's solution as a plain vector of Float64."
run_vector(run) = Vector{Float64}(run.u)
end
'''
HELPERS = ("run_digest", "output_dir", "run_vector")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def listing(root):
    """Every file under root by its path relative to root: its size, its modification time and its SHA-256."""
    found = {}
    for folder, _, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            status = os.stat(path)
            found[os.path.relpath(path, root)] = (status.st_size, status.st_mtime_ns, digest)
    return found


def moved(before, after):
    """The names added, removed and touched between two listings. Touched is a new time or new bytes."""
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    touched = sorted(name for name in set(before) & set(after) if before[name][1:] != after[name][1:])
    return added, removed, touched


def pvd_entries(root):
    """The frames `simulation.pvd` lists, or -1 when there is no such file."""
    path = os.path.join(root, PVD)
    if not os.path.isfile(path):
        return -1
    with open(path, "rb") as handle:
        return handle.read().count(b"<DataSet")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--stage", required=True, choices=("before", "after"), help="before or after B8.1 is built")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    after_build = args.stage == "after"
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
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

    line("record", "numpy", np.__version__)

    read = {"stages": {}, "intervals": {}, "frames": {}}  # what the expectations are judged from

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B81Control." + name) for name in HELPERS}

        begin = time.perf_counter()
        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))
        out_dir = os.path.abspath(str(j["output_dir"](adapter._run)))
        line("record", "output_dir", out_dir)
        held = {"listing": {}}

        def stage(label):
            """List the output directory, set it beside the listing before, and keep what moved."""
            now = listing(out_dir)
            added, removed, touched = moved(held["listing"], now)
            held["listing"] = now
            entries = pvd_entries(out_dir)
            read["stages"][label] = {"files": sorted(now), "added": added, "removed": removed, "touched": touched,
                                     "entries": entries}
            line("stage", label, len(now), "added", ",".join(added), "touched", ",".join(touched), "entries", entries)
            if removed:
                line("record", "removed", label, ",".join(removed))

        def reset(label, freq, level):
            state = adapter.reset(DEFAULT_IC, freq, level)
            print(flush=True)
            line("fact", label, "n", state.n_active, "time", repr(state.time), "epoch", state.mesh_epoch)
            stage(label)
            return state

        def interval(label):
            report = adapter.step_interval([], "scalar", 1)
            print(flush=True)
            found = {"time": float(report.time), "steps": int(report.n_substeps),
                     "digest": str(j["run_digest"](adapter._run))}
            read["intervals"][label] = found
            line("interval", label, repr(found["time"]), found["steps"], found["digest"])
            stage(label)

        def frame_one(label, level):
            """The points frame 1 holds, and whether its values are the run's solution values in some order."""
            path = os.path.join(out_dir, "iter_1", "iter_1_1.vtu")
            try:
                from tools.bracket_2d import read_vtu

                values = np.asarray(read_vtu(path)["q"], dtype=np.float64).ravel()
                ours = np.asarray(j["run_vector"](adapter._run), dtype=np.float64)
                same = values.size == ours.size and bool(np.array_equal(np.sort(values), np.sort(ours)))
                read["frames"][label] = {"level": level, "points": int(values.size), "same": same}
                line("frame", label, level, int(values.size), same)
            except Exception as error:  # a frame that cannot be read is a finding, and the control goes on
                text = " | ".join(f"{type(error).__name__}: {error}".splitlines()[:3])
                line("record", "frame_error", label, text)

        # C1: what the constructor's own start leaves.
        stage("constructor")
        read["cwd"] = sorted(os.listdir("."))
        line("record", "cwd_holds", ",".join(read["cwd"]))

        # C2 and C3: a reset at level 0, then two rounds.
        state = reset("reset_0", 20, 0)
        frame_one("reset_0", 0)
        adapter.apply_marks(np.zeros(state.n_active, dtype=np.int8))
        print(flush=True)
        stage("round_hold")
        marks = np.zeros(state.n_active, dtype=np.int8)
        marks[0] = 1
        adapter.apply_marks(marks)
        print(flush=True)
        stage("round_refine")

        # C4: an interval that ends on an output time.
        reset("reset_20", 20, 0)
        interval("freq20")

        # C7 and C5: a reset after that episode, then two intervals of half its length.
        reset("reset_10", 10, 0)
        interval("freq10_a")
        interval("freq10_b")

        # C6 and C8: an output time inside the interval, at level 0 and at level 1.
        reset("reset_30_L0", 30, 0)
        interval("freq30_L0")
        reset("reset_30_L1", 30, 1)
        frame_one("reset_30_L1", 1)
        interval("freq30_L1")

        # C8: the frame a reset at level 2 leaves.
        reset("reset_L2", 20, 2)
        frame_one("reset_L2", 2)

    error_text = ""
    try:
        drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)

    # --- The eight expectations, judged from what was read ---
    missed = 0

    def expect(name, ok, *detail):
        nonlocal missed
        missed += 0 if ok else 1
        line("expect", name, "met" if ok else "missed", *detail)

    stages, intervals, frames = read["stages"], read["intervals"], read["frames"]
    nothing = {"files": None, "added": None, "removed": None, "touched": None, "entries": None}

    def at(label):
        return stages.get(label, nothing)

    def ran(label, time_reached, steps):
        found = intervals.get(label, {})
        return found.get("time") == time_reached and found.get("steps") == steps

    def unmoved(label):
        found = at(label)
        return found["added"] == [] and found["removed"] == [] and found["touched"] == []

    start_files = sorted([PVD] + frame_files(1))
    second = sorted([PVD] + frame_files(2))

    found = at("constructor")
    ok = found["files"] == sorted([DECK] + start_files) and found["entries"] == 1 and read.get("cwd") == CWD_HOLDS
    expect("C1_the_constructor_leaves_the_deck_the_pvd_and_frame_1", ok, "files", found["files"],
           "entries", found["entries"], "cwd", read.get("cwd"))

    found = at("reset_0")
    ok = found["added"] == [] and found["removed"] == [] and found["touched"] == start_files and found["entries"] == 1
    expect("C2_a_reset_touches_the_pvd_and_frame_1_and_adds_nothing", ok, "added", found["added"],
           "touched", found["touched"], "entries", found["entries"])

    expect("C3_a_round_writes_nothing", unmoved("round_hold") and unmoved("round_refine"),
           "hold", at("round_hold")["touched"], at("round_hold")["added"],
           "refine", at("round_refine")["touched"], at("round_refine")["added"])

    found = at("freq20")
    digest = intervals.get("freq20", {}).get("digest")
    ok = (ran("freq20", 20 * BASE_STEP, 20) and digest == INTERVAL_PINS[args.mesh]
          and found["added"] == frame_files(2) and found["removed"] == [] and found["touched"] == [PVD]
          and found["entries"] == 2)
    expect("C4_an_interval_that_ends_on_an_output_time_adds_frame_2", ok, "interval", intervals.get("freq20"),
           "pin", INTERVAL_PINS[args.mesh], "added", found["added"], "touched", found["touched"],
           "entries", found["entries"])

    found = at("freq10_b")
    ok = (ran("freq10_a", 10 * BASE_STEP, 10) and unmoved("freq10_a")
          and ran("freq10_b", 10 * BASE_STEP + 10 * BASE_STEP, 10)
          and found["added"] == [] and found["removed"] == [] and found["touched"] == second
          and found["entries"] == 2)
    expect("C5_only_the_interval_that_ends_on_an_output_time_writes", ok, "first", intervals.get("freq10_a"),
           at("freq10_a")["touched"], at("freq10_a")["added"], "second", intervals.get("freq10_b"),
           "touched", found["touched"], "entries", found["entries"],
           "ends_on_the_freq20_digest", intervals.get("freq10_b", {}).get("digest") == digest)

    low, high = at("freq30_L0"), at("freq30_L1")
    ok = (ran("freq30_L0", 30 * BASE_STEP, 30) and ran("freq30_L1", 30 * BASE_STEP, 60)
          and all(f["added"] == [] and f["removed"] == [] and f["touched"] == second and f["entries"] == 2
                  for f in (low, high)))
    expect("C6_an_output_time_inside_an_interval_writes_frame_2", ok, "level_0", intervals.get("freq30_L0"),
           low["touched"], "level_1", intervals.get("freq30_L1"), high["touched"])

    found = at("reset_10")
    ok = (found["added"] == [] and found["removed"] == [] and found["touched"] == start_files
          and found["entries"] == 1 and found["files"] is not None
          and all(name in found["files"] for name in frame_files(2)))
    expect("C7_a_reset_leaves_the_last_episodes_frame_2_on_disk", ok, "touched", found["touched"],
           "entries", found["entries"], "files", found["files"])

    base = frames.get("reset_0", {}).get("points")
    counts = {label: frames.get(label, {}).get("points") for label in ("reset_30_L1", "reset_L2")}
    wanted = {"reset_30_L1": 4, "reset_L2": 16} if after_build else {"reset_30_L1": 1, "reset_L2": 1}
    ok = base is not None and base > 0 and all(counts[label] == wanted[label] * base for label in wanted)
    name = "C8_frame_1_at_a_level_is_the_refined_meshs" if after_build else "C8_frame_1_at_a_level_is_the_base_meshs"
    expect(name, ok, args.stage, "base_points", base, "at_a_level", counts,
           "values_are_the_runs", {label: found.get("same") for label, found in frames.items()})

    if error_text:
        line("record", "error", error_text)
    line("record", "ran_without_error", not error_text)
    line("result", "control", "OK" if not missed and not error_text else "MISSED", missed)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

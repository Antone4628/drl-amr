"""Bridge B8.1 through the adapter: a backend built with output off writes nothing and ends on the banked digests.

One ``JexpressoBackend`` is built with ``output=False`` on the bridge's own
case, and everything after it goes through the public verbs. A backend's
output is fixed when it is built, so this process has no run with output on:
what it compares with are digests banked from runs that had it on.

The process, in order:

    built    after the constructor the output directory holds the deck's
             copy alone
    walks    each walk that a control of bridge B7.1 or B7.2 holds: a reset
             and one interval with nothing sampled, each set beside that
             control's digest
    inside   one interval at amr_freq 30 at level 0 and at level 1, where an
             output time falls inside the interval, beside the digests of
             this item's control
    sampled  one interval with ``modal``, ``face_jump`` and ``true_error``
             sampled at every step, which must end on the unsampled digest
    failure  a state made not finite by hand, the ``BackendFailure`` it
             gives, and the reset after it
    refuse   a second backend asked for with an ``output`` that is not a
             Boolean
    last     the output directory once more

The signals judged here (the B8 explanation file, B8.1, beat 1):

    O2   the output directory holds the deck's copy alone after the
         constructor, after every walk and at the end
    O4   every walk's reset digest and first-interval digest is the banked
         control's, in 20 * 2^level steps
    O5   at amr_freq 30 the interval ends on this item's control's digest,
         in its steps
    O6   a sampled interval ends on the unsampled interval's digest
    O8   the constructor refuses an ``output`` that is not a Boolean, before
         it calls the glue
    O9   a failure with output off raises ``BackendFailure``, the episode is
         over until a reset, and the reset's interval has the banked digest

Checks: 37.

Lines, tab-separated: ``check``, ``record``, ``walk`` (set, level, the element
count, the reset's digest, the interval's end time, steps and digest), ``pin``
(label, the end time, the steps, the digest), then ``result python`` and
``mode_done``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b81_adapter.py --mesh periodic --cases /path/to/cases \
        --control /path/to/b81_control_lines.txt --b71 /path/to/b71_control_lines.txt \
        --b72 /path/to/b72_control_lines.txt
"""

import argparse
import os
import sys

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
NAMES = ("xc", "yc", "sx", "sy", "A", "hat")
# Base steps per remesh interval, the deck's own count, and the base step in
# time units.
FREQ = 20
BASE_STEP = 0.025
# Bridge B7.3's ten walks. A control of B7.1 (level 0) or B7.2 (levels 1 to
# 3) holds nine of them.
WALKS = (("default", 0), ("hat", 0), ("default", 1), ("hat", 1), ("mixed", 1),
         ("default", 2), ("hat", 2), ("mixed", 2), ("default", 3), ("hat", 3))
HELD = 9
# This item's control's intervals with an output time inside them: the label
# and the level.
INSIDE = (("freq30_L0", 0), ("freq30_L1", 1))
INSIDE_FREQ = 30
DECK = "user_inputs.jl"

# The probe's own Julia lines, evaluated once in Julia's Main. They read the
# run the adapter holds, and `poison` writes one entry of its state.
JULIA = r'''
module B81Adapter
using SHA

digest(a) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Array{Float64}(a))))))[1:16]
run_digest(run) = digest(run.u)
output_dir(run) = String(run.built.case.inputs[:output_dir])
run_output(run) = run.output
"Make the run's state not finite, by hand."
poison(run) = (run.u[1] = NaN; nothing)
end
'''
HELPERS = ("run_digest", "output_dir", "run_output", "poison")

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


def read_controls(b71, b72):
    """What the two controls printed on this mesh, as bridge B7.3's probes read it.

    Each set's six numbers, and for each walk a control holds, the digest of
    the solution after its reset and the digest of the state its first
    interval ends on. Level 0 is read from b71_controls.py's ``pulse`` and
    ``solve`` lines and levels 1 to 3 from b72_controls.py's ``field`` and
    ``solve`` lines.
    """
    numbers, resets, ends = {}, {}, {}
    with open(b71) as handle:
        for text in handle:
            fields = text.rstrip("\n").split("\t")
            if fields[0] == "pulse" and len(fields) == 12:
                numbers[fields[1]] = [float(f) for f in fields[2:8]]
                resets[(fields[1], 0)] = fields[8]
            elif fields[0] == "solve" and len(fields) == 6:
                ends[(fields[1], 0)] = fields[5]
    with open(b72) as handle:
        for text in handle:
            fields = text.rstrip("\n").split("\t")
            if fields[0] == "field" and len(fields) == 9:
                resets[(fields[1], int(fields[2]))] = fields[3]
            elif fields[0] == "solve" and len(fields) == 7:
                ends[(fields[1], int(fields[2]))] = fields[6]
    return numbers, resets, ends


def read_intervals(path):
    """This item's control's intervals by label: the end time, the steps and the end's digest."""
    found = {}
    with open(path) as handle:
        for text in handle:
            fields = text.rstrip("\n").split("\t")
            if fields[0] == "interval" and len(fields) == 5:
                found[fields[1]] = (float(fields[2]), int(fields[3]), fields[4])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the lines file of b81_controls.py on this mesh")
    parser.add_argument("--b71", required=True, help="the lines file of b71_controls.py on this mesh")
    parser.add_argument("--b72", required=True, help="the lines file of b72_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    control, b71, b72 = (os.path.abspath(p) for p in (args.control, args.b71, args.b72))
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_control_lines", control, os.path.isfile),
                             ("no_b71_lines", b71, os.path.isfile), ("no_b72_lines", b72, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2
    numbers, resets, ends = read_controls(b71, b72)
    inside = read_intervals(control)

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

    from backends.jexpresso.backend import JexpressoBackend
    from contract.backend import BackendFailure

    line("record", "numpy", np.__version__)

    def drive():
        glue = session.glue_handles(jl)
        jl.seval(JULIA)
        j = {name: jl.seval("B81Adapter." + name) for name in HELPERS}

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob,
                                   output=False)
        print(flush=True)
        out_dir = os.path.abspath(str(j["output_dir"](adapter._run)))
        line("record", "output_dir", out_dir)

        def ic(name):
            return dict(zip(NAMES, numbers[name], strict=True))

        def digest():
            return str(j["run_digest"](adapter._run))

        # --- The constructor (one check) ---
        held = files(out_dir)
        check("O2", held == [DECK] and not bool(j["run_output"](adapter._run)), "built",
              "the_constructor_writes_nothing", ",".join(held))

        # --- The walks a control holds (one check, then three a walk) ---
        walks = [walk for walk in WALKS if walk in resets and walk in ends]
        check("O4", len(walks) == HELD, "walks", "a_control_holds_nine_walks", len(walks))
        for name, level in walks:
            state = adapter.reset(ic(name), FREQ, level)
            print(flush=True)
            start = digest()
            report = adapter.step_interval((), "scalar", 1)
            print(flush=True)
            end = digest()
            line("walk", name, level, state.n_active, start, repr(report.time), report.n_substeps, end)
            check("O4", start == resets[(name, level)], name, level, "the_reset_has_the_controls_digest",
                  start, resets[(name, level)])
            check("O4", end == ends[(name, level)] and report.n_substeps == FREQ * 2**level
                  and report.time == FREQ * BASE_STEP, name, level, "the_interval_ends_on_the_controls_digest",
                  end, ends[(name, level)], report.n_substeps)
            held = files(out_dir)
            check("O2", held == [DECK], name, level, "the_decks_copy_alone", ",".join(held))

        # --- An output time inside the interval (two checks) ---
        for label, level in INSIDE:
            adapter.reset(ic("default"), INSIDE_FREQ, level)
            print(flush=True)
            report = adapter.step_interval((), "scalar", 1)
            print(flush=True)
            end = digest()
            wanted = inside.get(label, (float("nan"), -1, "(the control holds no such interval)"))
            line("pin", label, repr(report.time), report.n_substeps, end)
            check("O5", (report.time, report.n_substeps, end) == wanted, label,
                  "ends_on_the_controls_digest_in_its_steps", end, wanted[2], report.n_substeps, wanted[1])

        # --- A sampled interval (one check) ---
        adapter.reset(ic("default"), FREQ, 1)
        print(flush=True)
        report = adapter.step_interval(("modal", "face_jump"), "scalar", 1, ("true_error",))
        print(flush=True)
        end = digest()
        line("pin", "sampled_L1", repr(report.time), report.n_substeps, end)
        check("O6", end == ends[("default", 1)] and sorted(report.acc) == ["face_jump", "modal"]
              and sorted(report.aux.fields) == ["true_error"], "sampled",
              "a_sampled_interval_ends_on_the_unsampled_digest", end, ends[("default", 1)])

        # --- A failure, and the reset after it (three checks) ---
        adapter.reset(ic("default"), FREQ, 0)
        print(flush=True)
        j["poison"](adapter._run)
        raised = ""
        try:
            adapter.step_interval((), "scalar", 1)
        except BackendFailure as error:
            raised = str(error).splitlines()[0]
        check("O9", raised.startswith("The run failed at stage"), "failure", "a_backend_failure_is_raised", raised)
        refused = ""
        try:
            adapter.get_state()
        except RuntimeError as error:
            refused = str(error)
        check("O9", refused.startswith("no episode"), "failure", "the_episode_is_over_until_a_reset", refused)
        adapter.reset(ic("default"), FREQ, 0)
        print(flush=True)
        report = adapter.step_interval((), "scalar", 1)
        print(flush=True)
        end = digest()
        line("pin", "after_failure", repr(report.time), report.n_substeps, end)
        check("O9", end == ends[("default", 0)] and report.n_substeps == FREQ, "failure",
              "the_reset_after_it_ends_on_the_controls_digest", end, ends[("default", 0)])

        # --- An output that is not a Boolean (one check) ---
        before = files(out_dir)
        message = ""
        try:
            JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob, output=1)
        except ValueError as error:
            message = str(error)
        check("O8", message.startswith("output: 1") and files(out_dir) == before, "refuse",
              "an_output_of_1_is_refused_before_the_glue_is_called", message)

        # --- The output directory at the end (one check) ---
        held = files(out_dir)
        check("O2", held == [DECK] and not bool(j["run_output"](adapter._run)), "last", "the_decks_copy_alone",
              ",".join(held))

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

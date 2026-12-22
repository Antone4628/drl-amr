"""Bridge B6.1 through the adapter: one remesh interval by ``JexpressoBackend._advance``.

It walks the intervals ``b61_step.jl`` walks in its steps mode, in the same
order, with every call made through the adapter: ``reset``, ``apply_marks``,
``_advance``, ``get_state`` and ``compute_error``. The Julia file is included
in its host mode for its reporter, so the ``interval`` lines here can be set
beside the plain-Julia process's line for line, and its checks (A1, A2, A3,
A9) are judged by the same lines of code in both hosts.

Judged here, beside the reporter's checks:

    A3   the adapter's state after an interval carries the time ``_advance``
         returned
    A4   a second interval with no round between is not refused
    A6   an interval after a round of all HOLD ends on the bits of the same
         interval with no round, at levels 0 and 1
    A7   ``compute_error`` after an interval returns the control's digests for
         ``modal`` and ``face_jump``, and the largest ``face_jump`` is above
         1e-10 of the solution's largest absolute value
    A8   ``_advance`` before a reset raises and changes nothing

Checks declared: 58 on the periodic mesh and 50 on the walled, of which the
reporter judges 40 and 32.

Lines, tab-separated: ``check``, ``record``, ``interval``, ``reading``, then
``result step`` (the reporter's count of failures), ``result python`` (this
file's) and ``mode_done adapter``.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b61_adapter.py --mesh periodic \\
        --julia-file /path/to/b61_step.jl --cases /path/to/cases --control /path/to/control_lines.txt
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
INDICATORS = ("modal", "face_jump")
# Base steps per interval: the deck's own value, which b61_step.jl reads from the deck.
FREQ = 20
# Declared before the first run, as in b61_step.jl.
JUMP_FLOOR = 1.0e-10
REPORTER = ("b61_before", "b61_after", "b61_close", "b61_largest")

failed = 0


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def check(signal, ok, *detail):
    global failed
    failed += 0 if ok else 1
    line("check", signal, "OK" if ok else "FAIL", *detail)
    return ok


def control_reads(path):
    """The control's digests of the indicators the adapter returned after an advance."""
    reads = {}
    with open(path) as handle:
        for text in handle:
            fields = text.rstrip("\n").split("\t")
            if fields[0] == "read" and len(fields) == 10 and fields[3] == "run":
                reads[(fields[1], fields[2], fields[4])] = fields[9]
    return reads


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--julia-file", required=True, help="b61_step.jl, included in its host mode")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the lines file of b61_controls.py on this mesh")
    args = parser.parse_args()

    mesh_file, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    julia_file = os.path.abspath(args.julia_file)
    control = os.path.abspath(args.control)
    for what, path, test in (("no_case_dir", case_dir, os.path.isdir), ("no_julia_file", julia_file, os.path.isfile),
                             ("no_control", control, os.path.isfile)):
        if not test(path):
            line("refused", what, path)
            return 2

    # Julia reads these when it starts and when the file is included.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B61_MODE"] = "host"
    os.environ["B61_MESH"] = args.mesh
    os.environ["B61_CASES"] = os.path.abspath(args.cases)
    os.environ["B61_CONTROL"] = control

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
    from contract.solver_contract import REFINE
    from tools.scripted_harness import fractions

    line("record", "numpy", np.__version__)
    pins = control_reads(control)

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]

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
        # The reporter, with B4.1's, B3.2's and B3.1's helpers: it runs nothing in host mode.
        jl.seval("include(" + '"' + julia_file.replace("\\", "\\\\").replace('"', '\\"') + '"' + ")")
        j = {name: jl.seval(name) for name in REPORTER}

        adapter = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)

        # --- A8: before any reset ---
        try:
            adapter._advance()
            text = "returned"
        except RuntimeError as error:
            text = str(error)
        check("A8", text.startswith("no episode: call reset first"), "advance_before_a_reset_raises", text)

        def reset():
            return adapter.reset(DEFAULT_IC, FREQ, 0)

        def refine(state):
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            return adapter.apply_marks(marks)[0]

        def hold(state):
            return adapter.apply_marks(np.zeros(state.n_active, dtype=np.int8))[0]

        def step(label, level, sequence, state_name):
            """One interval through the adapter, read by the reporter. Returns the solution's digest."""
            kept = j["b61_before"](adapter._run)
            begin = time.perf_counter()
            when, n_substeps = adapter._advance()
            line("record", "seconds", label, round(time.perf_counter() - begin, 4))
            found = str(j["b61_after"](label, adapter._run, kept, when, n_substeps, level, sequence, state_name))
            state = adapter.get_state()
            check("A3", state.time == when and type(when) is float and type(n_substeps) is int, label,
                  "the_adapter's_state_carries_the_time_returned", repr(state.time), repr(when))
            return found

        def indicators(label, sequence, control_label):
            errors = adapter.compute_error(list(INDICATORS), "scalar")
            for name in INDICATORS:
                found, pin = digest(errors[name]), pins.get((sequence, control_label, name), "no pin")
                line("reading", label, name, errors[name].shape[0], repr(float(errors[name].min())),
                     repr(float(errors[name].max())), found)
                check("A7", found == pin, label, name, "the_digest_is_the_control's", found, pin)
            largest = float(j["b61_largest"](adapter._run))
            most = float(errors["face_jump"].max())
            check("A7", most > JUMP_FLOOR * largest, label, "the_largest_face_jump_is_above_node_noise",
                  repr(most), repr(JUMP_FLOOR * largest))

        # --- The base mesh: an interval, then a second with no round between ---
        reset()
        base = step("L0", 0, "base", "L0")
        indicators("L0", "base", "first_advance")
        try:
            step("L0_again", 0, "base", "t1_L0")
            text = ""
        except Exception as error:  # a Julia error arrives as juliacall.JuliaError
            text = " | ".join(str(error).splitlines()[:3])
        check("A4", text == "", "L0_again", "a_second_interval_with_no_round_is_not_refused", text)

        # --- A round of all HOLD before the interval ---
        hold(reset())
        held = step("L0_hold", 0, "base", "L0")
        check("A6", held == base, "L0_hold", "the_bits_of_the_interval_with_no_round", held, base)

        # --- Level 1, then a refine after the advance ---
        refine(reset())
        one = step("L1", 1, "level1", "L1")
        refine(adapter.get_state())
        step("t1_L2", 2, "level1", "t1_L2")
        indicators("t1_L2", "level1", "second_interval")

        hold(refine(reset()))
        held = step("L1_hold", 1, "level1", "L1")
        check("A6", held == one, "L1_hold", "the_bits_of_the_interval_with_no_round", held, one)

        # --- Levels 2 and 3 ---
        refine(refine(reset()))
        step("L2", 2, "level2", "L2")
        refine(refine(refine(reset())))
        step("L3", 3, "level3", "L3")
        return int(j["b61_close"]())

    error_text = ""
    reporter_failed = -1
    try:
        reporter_failed = drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    bad = failed + (0 if reporter_failed == 0 else 1) + (1 if error_text else 0)
    line("result", "python", "OK" if bad == 0 else "FAIL", failed)
    line("mode_done", "adapter")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

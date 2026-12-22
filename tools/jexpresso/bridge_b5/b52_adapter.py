"""Bridge B5.2: the Jexpresso backend's two registered indicators, live, from Python.

Starts Julia through ``backends.jexpresso.session``, includes ``b52_error.jl``
in host mode for its reporters, builds a ``JexpressoBackend`` on the bridge's
own case and walks the episode that file's header lists, with a reading at
each state. Every call into the glue for the solution's indicators is the
backend's, made through handles that count their calls.

Including the Julia file judges G2, B6 and R2. Its reporter prints the
``error`` lines and judges E5 and F3 at every reading, and B4.1's reporter
judges N3, so the lines can be compared with the plain-Julia process's. This
script judges the signals that live here:

  D7   describe() lists ``modal`` and ``face_jump`` and the two reductions as
       tuples of str; every array is a read-only float64 view of shape
       (n_active, 1) that owns no data; read_round builds a RoundCache with
       both names in one call; an array kept from the base mesh is unchanged
       at the end
  S9   one call of the glue's compute_error serves both names; both orders
       and each name alone return equal bits; a second call returns equal
       bits in other memory, with a per_variable call between, and
       per_variable returns the same; mesh_epoch and the parameters' uaux do
       not move
  N5   a numpy reading of each indicator agrees with the glue's to 1e-10
       relative, on the solution and on the probe's wave: the modal indicator
       with numpy's Legendre matrix and a numerical inverse, the face jump
       from the contract state's neighbors
  H8   a round of all HOLD leaves both indicators bit for bit, and the 15, 15
       and 27 elements the refining rounds leave unchanged keep ``modal``
  W6   the harness's scripts of this mesh, run through a wrapper that calls
       compute_error with both names before every apply_marks, return no
       finding and no skipped check, and their leaf texts have the pinned sums

Checks: 70 of this script's own (2 before the walk, 11 at each of five
readings, 4 for H8, 2 at the walk's end, 4 for W6 and 3 at the close) and 60
from the Julia reporters (15 at the include and 9 at each reading): 130.

``time`` lines are a record, in two visits, and no signal.

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b52_adapter.py --mesh periodic \
        --julia-file /path/to/b52_error.jl --cases /path/to/cases \
        --control /path/to/22_ctl_periodic_lines.txt \
        --pins /path/to/test_scripted_harness.py
"""

import argparse
import ast
import collections
import hashlib
import os
import sys
import threading
import time
from pathlib import Path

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
NAMES = ("modal", "face_jump")
REDUCTIONS = ("scalar", "per_variable")
# The elements each refining round leaves unchanged: the control's.
UNCHANGED = {"refine1": 15, "refine2": 15, "refine3": 27}
COUNTS = [16, 19, 31, 43, 43]
# The bound of N5, on elements whose numpy value is above SMALL.
BOUND = 1e-10
SMALL = 1e-12
# Calls in one timed block.
K = 200


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def pinned_sums(path):
    """The LEAF_SHA table of the harness's test file, read without importing it."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "LEAF_SHA" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"no LEAF_SHA table in {path}")


class Beside:
    """Forward every verb, and call compute_error with both indicators before every apply_marks."""

    def __init__(self, inner):
        self.inner = inner
        self.readings = 0

    def apply_marks(self, marks):
        self.inner.compute_error(NAMES, "scalar")
        self.readings += 1
        return self.inner.apply_marks(marks)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the two meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b52_error.jl")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the control's lines file on this mesh, its second version's")
    parser.add_argument("--pins", required=True, help="tests/tools/test_scripted_harness.py")
    args = parser.parse_args()

    mesh_file, blob, periodic = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    needed = (
        ("no_julia_file", args.julia_file, os.path.isfile),
        ("no_case_dir", case_dir, os.path.isdir),
        ("no_control_file", args.control, os.path.isfile),
        ("no_pins_file", args.pins, os.path.isfile),
    )
    for what, path, test in needed:
        if not test(path):
            line("refused", what, path)
            return 2
    pins = pinned_sums(args.pins)

    # The deck and the Julia file read these from the environment.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    os.environ["B52_MODE"] = "host"
    os.environ["B52_MESH"] = args.mesh
    os.environ["B52_CASES"] = os.path.abspath(args.cases)
    os.environ["B52_CONTROL"] = os.path.abspath(args.control)

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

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

    from agent.round_cache import RoundCache, read_round
    from backends.jexpresso.backend import JexpressoBackend
    from contract.backend import SolverBackend
    from contract.solver_contract import REFINE
    from tools.scripted_harness import SCRIPTS, fractions, run_script

    line("record", "numpy", np.__version__)
    mine = [script for script in SCRIPTS if tuple(script.periodic) == periodic]

    def holder(state, at):
        """The position of the one element that holds the point at fractions `at`."""
        half = state.h / (state.domain_hi - state.domain_lo) / 2
        inside = (np.abs(fractions(state) - np.asarray(at, dtype=np.float64)) < half).all(axis=1)
        found = np.flatnonzero(inside)
        if len(found) != 1:
            raise RuntimeError(f"{len(found)} elements hold the point {at}; the probe expects one")
        return int(found[0])

    def spread(values):
        """Least, middle and most of a block, in microseconds."""
        ordered = sorted(float(v) for v in values)
        return round(ordered[0], 2), round(ordered[len(ordered) // 2], 2), round(ordered[-1], 2)

    def same_bits(a, b):
        return all(np.array_equal(a[name], b[name]) for name in NAMES)

    def copied(array):
        return np.array(np.asarray(array), dtype=np.float64, copy=True)

    def worst(got, want):
        """The largest relative difference on the elements whose numpy value is above SMALL."""
        big = np.abs(want) > SMALL
        return float((np.abs(got - want)[big] / np.abs(want[big])).max()) if big.any() else 0.0

    # --- The numpy readings: they share no line with the glue's ---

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

    def jump_by_neighbors(values, state, weights, interp):
        """The face-jump indicator from the state's neighbors, levels, centroids and sizes."""
        num = np.zeros(state.n_active)
        length = np.zeros(state.n_active)
        for p in range(state.n_active):
            for face in range(4):
                tangent = 1 if face < 2 else 0
                first, second = (int(q) for q in state.neighbors[p, face])
                if first < 0:
                    continue
                mine = trace(values, p, face)
                if second >= 0:
                    # Slots ascend along the tangential axis: the first is the lower half,
                    # which is numpy's index 1 of interp's third axis.
                    pieces = [(first, float(state.h[first, tangent]), 1), (second, float(state.h[second, tangent]), 0)]
                    for q, extent, half in pieces:
                        difference = trace(values, q, face ^ 1) - interp[:, :, half] @ mine
                        num[p] += extent / 2.0 * float(np.sum(weights * np.abs(difference)))
                        length[p] += extent
                    continue
                theirs = trace(values, first, face ^ 1)
                if state.level[first] < state.level[p]:
                    half = 0 if state.centroid[p, tangent] > state.centroid[first, tangent] else 1
                    theirs = interp[:, :, half] @ theirs
                extent = float(state.h[p, tangent])
                num[p] += extent / 2.0 * float(np.sum(weights * np.abs(mine - theirs)))
                length[p] += extent
        return np.where(length > 0, num / np.where(length > 0, length, 1.0), 0.0)

    def drive():
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        report = jl.seval("Main.b52_report")
        close = jl.seval("Main.b52_close")
        aux_now = jl.seval("Main.b52_aux")
        glue_ns = jl.seval("Main.b52_ns")
        field = jl.seval("Main.b52_field")
        reduce = jl.seval("Main.b52_reduce")
        snap = jl.seval("Main.b41_snap")
        unmoved = jl.seval("Main.b41_unmoved")
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")
        nodes_of = jl.seval("run -> Float64[x for x in run.built.sem.ξ]")
        weights_of = jl.seval("run -> Float64[x for x in run.prob.p.ω]")
        interp_of = jl.seval("run -> Array{Float64,3}(run.prob.p.interp)")

        calls = collections.Counter()

        def counted(name, function):
            def call(*positional, **keywords):
                calls[name] += 1
                return function(*positional, **keywords)

            return call

        glue = {name: counted(name, function) for name, function in session.glue_handles(jl).items()}

        begin = time.perf_counter()
        backend = JexpressoBackend(glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob)
        print(flush=True)
        line("record", "constructor_s", round(time.perf_counter() - begin, 2))

        # --- D7: what describe() lists ---
        info = backend.describe()
        check("D7", isinstance(backend, SolverBackend) and info.indicators == NAMES and info.reductions == REDUCTIONS,
              "describe_lists_modal_and_face_jump_and_the_two_reductions", info.indicators, info.reductions)
        check("D7", all(type(name) is str for name in info.indicators + info.reductions), "every_name_is_a_str")

        state = backend.reset(DEFAULT_IC, 20, 0)
        run = backend._run
        xi, weights, interp = copied(nodes_of(run)), copied(weights_of(run)), copied(interp_of(run))

        def reading(label):
            """Everything at one state. Returns copies of the two scalar arrays, by name."""
            run = backend._run
            state = backend.get_state()
            n = state.n_active
            snap0, aux0, epoch0 = snap(run), str(aux_now(run)), int(epoch_now())

            made = calls["compute_error"]
            out = backend.compute_error(NAMES, "scalar")
            unmoved(f"{label} scalar", snap0, run)
            check("S9", calls["compute_error"] == made + 1, label, "one_call_of_the_glue_serves_both_names",
                  calls["compute_error"] - made)
            arrays = [out[name] for name in NAMES]
            check("D7", list(out) == list(NAMES) and all(
                a.dtype == np.float64 and a.shape == (n, 1) and not a.flags.owndata and not a.flags.writeable
                for a in arrays), label, "read_only_float64_views_of_n_active_by_one_that_own_no_data", n)

            turned = backend.compute_error(NAMES[::-1], "scalar")
            alone = {name: backend.compute_error([name], "scalar")[name] for name in NAMES}
            check("S9", same_bits(out, turned) and same_bits(out, alone) and list(turned) == list(NAMES[::-1]), label,
                  "the_other_order_and_each_name_alone_give_equal_bits")
            each = backend.compute_error(NAMES, "per_variable")
            again = backend.compute_error(NAMES, "scalar")
            check("S9", same_bits(out, again) and all(not np.shares_memory(out[name], again[name]) for name in NAMES),
                  label, "a_second_call_gives_equal_bits_in_other_memory")
            check("S9", same_bits(out, each) and all(each[name].shape == (n, 1) for name in NAMES), label,
                  "per_variable_returns_the_same_with_one_variable")
            unmoved(f"{label} after_the_calls", snap0, run)
            check("S9", str(aux_now(run)) == aux0 and int(epoch_now()) == epoch0, label,
                  "mesh_epoch_and_the_parameters'_uaux_have_not_moved", int(epoch_now()))

            kept = {name: np.array(out[name], copy=True) for name in NAMES}
            report(label, run, kept[NAMES[0]], kept[NAMES[1]])

            # --- N5: numpy's own reading, on the solution and on the probe's wave ---
            for kind in ("solution", "wave"):
                values = copied(field(run, kind))[:, :, :, 0]
                if kind == "solution":
                    got = {name: kept[name][:, 0] for name in NAMES}
                else:
                    got = {name: copied(matrix)[:, 0] for name, matrix in zip(NAMES, reduce(run, kind), strict=True)}
                modal = worst(got["modal"], modal_by_numpy(values, xi, state.h))
                jump = worst(got["face_jump"], jump_by_neighbors(values, state, weights, interp))
                check("N5", modal <= BOUND, label, kind, "modal_agrees_with_numpy's_reading", repr(modal))
                check("N5", jump <= BOUND, label, kind, "face_jump_agrees_with_the_reading_from_neighbors", repr(jump))

            made = calls["compute_error"]
            cache = read_round(backend, state, NAMES, "scalar")
            check("D7", isinstance(cache, RoundCache) and calls["compute_error"] == made + 1 and
                  (cache.n_active, cache.n_comp, cache.indicators) == (n, 1, NAMES) and
                  all(np.array_equal(cache.errors[name], kept[name]) for name in NAMES), label,
                  "read_round_builds_a_cache_with_both_names_in_one_call", cache.n_comp)
            return kept

        def timed(label):
            run = backend._run
            for visit in (1, 2):
                seconds = []
                backend.compute_error(NAMES, "scalar")
                for _ in range(K):
                    begin = time.perf_counter()
                    backend.compute_error(NAMES, "scalar")
                    seconds.append(time.perf_counter() - begin)
                line("time", label, "adapter", visit, *spread(np.asarray(seconds) * 1e6), K)
                line("time", label, "glue", visit, *spread(np.asarray(glue_ns(run, K)) / 1e3), K)

        # --- The walk: the base mesh, three refines of one point, one round of all HOLD ---
        counts = [state.n_active]
        base = backend.compute_error(NAMES, "scalar")
        base_copy = {name: np.array(base[name], copy=True) for name in NAMES}
        got = reading("base16")
        timed("base16")
        for number in (1, 2, 3):
            label = f"refine{number}"
            marks = np.zeros(state.n_active, dtype=np.int8)
            marks[holder(state, POINT)] = REFINE
            state, record = backend.apply_marks(marks)
            print(flush=True)
            counts.append(state.n_active)
            new = reading(label)
            unchanged = np.flatnonzero(record.new_kind == 0)
            source = record.new_to_old[unchanged, 0]
            same = int((new["modal"][unchanged, 0] == got["modal"][source, 0]).sum())
            check("H8", unchanged.size == UNCHANGED[label] and same == unchanged.size, label,
                  "every_unchanged_element_keeps_modal", unchanged.size, same)
            line("record", "unchanged_elements_that_keep_face_jump", label,
                 int((new["face_jump"][unchanged, 0] == got["face_jump"][source, 0]).sum()))
            got = new
        state, record = backend.apply_marks(np.zeros(state.n_active, dtype=np.int8))
        print(flush=True)
        counts.append(state.n_active)
        new = reading("hold")
        check("H8", same_bits(new, got), "hold", "a_round_of_all_hold_leaves_both_bit_for_bit")
        timed("hold43")
        check("D7", same_bits(base, base_copy) and base[NAMES[0]].shape == (16, 1), "end",
              "an_array_kept_from_the_base_mesh_is_unchanged")
        check("S9", counts == COUNTS and int(epoch_now()) == 5, "end", "five_epochs_and_no_compute_error_raised_one",
              counts, int(epoch_now()))

        # --- W6: the harness's scripts, with a reading before every round ---
        beside = Beside(backend)
        findings, skipped, pinned = [], [], 0
        for script in mine:
            result = run_script(beside, script)
            print(flush=True)
            findings += [f"{script.name}: {finding}" for finding in result.findings]
            skipped += [f"{script.name}: {skip}" for skip in result.skipped]
            pinned += sha(result.leaves) == pins[script.name]
            line("record", "script", script.name, "findings", len(result.findings), "pinned",
                 sha(result.leaves) == pins[script.name])
        steps = sum(len(script.steps) for script in mine)
        check("W6", findings == [], "no_finding_on_any_script", findings)
        check("W6", skipped == [], "no_skipped_check_on_any_script", skipped)
        check("W6", pinned == len(mine), "every_leaf_text_has_its_pinned_sum", pinned, len(mine))
        check("W6", beside.readings == steps, "one_reading_before_every_round", beside.readings, steps)
        return int(close())

    julia_failed = -1
    error_text = ""
    try:
        julia_failed = drive()
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()

    line("record", "julia_failed_checks", julia_failed)
    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text and julia_failed == 0, "the_sequence_ran_and_the_julia_side_is_clean")
    check("L2", threading.current_thread() is threading.main_thread(), "main_thread")
    check("L2", "juliapkg" not in sys.modules, "juliapkg_never_imported")

    line("result", "python", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "adapter")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

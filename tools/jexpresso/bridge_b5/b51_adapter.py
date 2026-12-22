"""Bridge B5.1: the Jexpresso backend's compute_error, live, from Python.

Starts Julia through ``backends.jexpresso.session``, includes ``b51_error.jl``
in host mode for its reporters, builds a ``JexpressoBackend`` on the bridge's
own case and walks the episode that file's header lists, with a reading at
each state. Every call into the glue is the backend's, made through handles
that count their calls.

Including the Julia file judges R1, C7 and L6 on values made by hand and
registers its two stand-ins, so the file is included before the backend is
built. Its reporter prints the ``error`` lines and judges L6 and E3 at every
reading, and B4.1's reporter judges N3, so the lines can be compared with the
plain-Julia process's. This script judges the signals that live here:

  D6   describe() lists the two stand-ins and the two reductions as tuples of
       str, calls nothing, and the constructor made one call of error_names
  P10  compute_error before the first reset raises RuntimeError with no call
       of the glue; an unknown name, an unknown reduction and a bare string
       raise ValueError in the mock's words with none; a name registered
       after the backend was built is refused, and describe() does not list it
  M2   one call of the glue's compute_error serves two names; both orders and
       each name alone return equal bits, the keys in the order asked; a
       repeated name is dropped; no name returns {} with no call
  A9   every array is a read-only float64 view of shape (n_active, 1) that
       owns no data; per_variable returns the same; an array kept from the
       base mesh is unchanged at the end
  S8   a second call returns equal bits in other memory, with a per_variable
       call between; mesh_epoch and the parameters' uaux do not move
  Q5   read_round builds a RoundCache under both reductions with one call
       each, its arrays equal to a direct call's
  H7   a round of all HOLD leaves both stand-ins bit for bit, and the 15, 15
       and 27 elements the refining rounds leave unchanged keep both values
  W5   the harness's scripts of this mesh, run through a wrapper that calls
       compute_error before every apply_marks, return no finding and no
       skipped check, and their leaf texts have the pinned sums

``time`` lines are a record, in two visits, and no signal.

``--mesh`` names one of two meshes of ``advection2d_dg_bridge``. The process
must run in a directory of its own, outside the clone, with ``meshes`` linked
in and with OPENBLAS_NUM_THREADS=1, the six variables of
JEXPRESSO_RUN_RECIPES_BRIDGE_B1.md section 8.21 set, and ``drl-amr`` on
``PYTHONPATH``.

    PYTHONPATH=/path/to/drl-amr python b51_adapter.py --mesh periodic \
        --julia-file /path/to/b51_error.jl --cases /path/to/cases \
        --control /path/to/20_ctl_periodic_lines.txt \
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
NAMES = ("standin_range", "standin_absmean")
# The glue's own indicators, registered when it is loaded (B5.2).
PRODUCTION = ("modal", "face_jump")
REDUCTIONS = ("scalar", "per_variable")
# The elements each refining round leaves unchanged: the control's.
UNCHANGED = {"refine1": 15, "refine2": 15, "refine3": 27}
COUNTS = [16, 19, 31, 43, 43]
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
    """Forward every verb, and call compute_error with both stand-ins before every apply_marks."""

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
    parser.add_argument("--julia-file", required=True, help="absolute path of b51_error.jl")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    parser.add_argument("--control", required=True, help="the control's lines file on this mesh")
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
    os.environ["B51_MODE"] = "host"
    os.environ["B51_MESH"] = args.mesh
    os.environ["B51_CASES"] = os.path.abspath(args.cases)
    os.environ["B51_CONTROL"] = os.path.abspath(args.control)

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    def raised(call):
        """What `call` raised, as its type's name and its first line, or the empty string if it returned."""
        try:
            call()
        except Exception as error:
            return f"{type(error).__name__}: {str(error).splitlines()[0]}"
        return ""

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

    def drive():
        # The Julia file first: it judges the empty registry and registers the stand-ins.
        include = jl.seval("f -> Base.include(Main, f)")
        include(os.path.abspath(args.julia_file))
        report = jl.seval("Main.b51_report")
        plants = jl.seval("Main.b51_check_plants")
        close = jl.seval("Main.b51_close")
        aux_now = jl.seval("Main.b51_aux")
        glue_ns = jl.seval("Main.b51_ns")
        snap = jl.seval("Main.b41_snap")
        unmoved = jl.seval("Main.b41_unmoved")
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")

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

        # --- D6: what describe() lists ---
        info = backend.describe()
        listed = info.indicators == PRODUCTION + NAMES and info.reductions == REDUCTIONS
        check("D6", isinstance(backend, SolverBackend) and listed,
              "describe_lists_the_two_stand_ins_and_the_two_reductions", info.indicators, info.reductions)
        check("D6", all(type(name) is str for name in info.indicators + info.reductions), "every_name_is_a_str")
        check("D6", calls["error_names"] == 1, "the_constructor_made_one_call_of_error_names", calls["error_names"])
        before = dict(calls)
        backend.describe()
        check("D6", dict(calls) == before and backend.describe() is info, "describe_calls_nothing")

        # --- P10: no episode yet ---
        before = dict(calls)
        answer = raised(lambda: backend.compute_error(NAMES, "scalar"))
        check("P10", answer.startswith("RuntimeError: no episode"), "compute_error_before_reset", answer)
        check("P10", dict(calls) == before, "and_the_glue_was_not_called")

        def reading(label):
            """Everything at one state. Returns copies of the two scalar arrays, by name."""
            run = backend._run
            state = backend.get_state()
            n = state.n_active
            snap0, aux0, epoch0 = snap(run), str(aux_now(run)), int(epoch_now())

            made = calls["compute_error"]
            out = backend.compute_error(NAMES, "scalar")
            unmoved(f"{label} scalar", snap0, run)
            check("M2", calls["compute_error"] == made + 1, label, "one_call_of_the_glue_serves_two_names",
                  calls["compute_error"] - made)
            arrays = [out[name] for name in NAMES]
            check("A9", list(out) == list(NAMES) and all(
                a.dtype == np.float64 and a.shape == (n, 1) and not a.flags.owndata and not a.flags.writeable
                for a in arrays), label, "read_only_float64_views_of_n_active_by_one_that_own_no_data", n)

            turned = backend.compute_error(NAMES[::-1], "scalar")
            alone = {name: backend.compute_error([name], "scalar")[name] for name in NAMES}
            check("M2", same_bits(out, turned) and same_bits(out, alone), label,
                  "the_other_order_and_each_name_alone_give_equal_bits")
            check("M2", list(turned) == list(NAMES[::-1]), label, "the_keys_are_in_the_order_asked", list(turned))
            made = calls["compute_error"]
            repeated = backend.compute_error([NAMES[1], NAMES[0], NAMES[1]], "scalar")
            check("M2", list(repeated) == [NAMES[1], NAMES[0]] and calls["compute_error"] == made + 1, label,
                  "a_repeated_name_is_dropped", list(repeated))
            made = calls["compute_error"]
            check("M2", backend.compute_error([], "scalar") == {} and calls["compute_error"] == made, label,
                  "no_name_returns_an_empty_mapping_with_no_call")

            each = backend.compute_error(NAMES, "per_variable")
            again = backend.compute_error(NAMES, "scalar")
            check("S8", same_bits(out, again) and all(not np.shares_memory(out[name], again[name]) for name in NAMES),
                  label, "a_second_call_gives_equal_bits_in_other_memory")
            check("A9", same_bits(out, each) and all(each[name].shape == (n, 1) for name in NAMES), label,
                  "per_variable_returns_the_same_with_one_variable")
            unmoved(f"{label} after_the_calls", snap0, run)
            check("S8", str(aux_now(run)) == aux0 and int(epoch_now()) == epoch0, label,
                  "mesh_epoch_and_the_parameters'_uaux_have_not_moved", int(epoch_now()))

            kept = {name: np.array(out[name], copy=True) for name in NAMES}
            report(label, run, kept[NAMES[0]], kept[NAMES[1]])

            for reduction in REDUCTIONS:
                made = calls["compute_error"]
                cache = read_round(backend, state, NAMES, reduction)
                check("Q5", isinstance(cache, RoundCache) and calls["compute_error"] == made + 1 and
                      (cache.n_active, cache.n_comp, cache.indicators) == (n, 1, NAMES) and
                      all(np.array_equal(cache.errors[name], kept[name]) for name in NAMES), label, reduction,
                      "read_round_builds_a_cache_with_one_call", cache.n_comp)
            return kept

        def timed(label):
            run = backend._run
            for visit in (1, 2):
                seconds = []
                for _ in range(K):
                    begin = time.perf_counter()
                    backend.compute_error(NAMES, "scalar")
                    seconds.append(time.perf_counter() - begin)
                line("time", label, "adapter", visit, *spread(np.asarray(seconds) * 1e6), K)
                line("time", label, "glue", visit, *spread(np.asarray(glue_ns(run, K)) / 1e3), K)

        # --- The walk: the base mesh, three refines of one point, one round of all HOLD ---
        state = backend.reset(DEFAULT_IC, 20, 0)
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
            same = int(np.all([new[name][unchanged, 0] == got[name][source, 0] for name in NAMES], axis=0).sum())
            check("H7", unchanged.size == UNCHANGED[label] and same == unchanged.size, label,
                  "every_unchanged_element_keeps_both_values", unchanged.size, same)
            got = new
        state, record = backend.apply_marks(np.zeros(state.n_active, dtype=np.int8))
        print(flush=True)
        counts.append(state.n_active)
        new = reading("hold")
        check("H7", same_bits(new, got), "hold", "a_round_of_all_hold_leaves_both_bit_for_bit")
        timed("hold43")
        check("A9", same_bits(base, base_copy) and base[NAMES[0]].shape == (16, 1), "end",
              "an_array_kept_from_the_base_mesh_is_unchanged")
        check("S8", counts == COUNTS and int(epoch_now()) == 5, "end", "five_epochs_and_no_compute_error_raised_one",
              counts, int(epoch_now()))

        # --- P10: what the adapter refuses, with no call of the glue ---
        before = dict(calls)
        answer = raised(lambda: backend.compute_error(["standin_range", "nope"], "scalar"))
        check("P10", answer == "ValueError: indicators: unknown names ['nope'], expected names from "
              "['modal', 'face_jump', 'standin_range', 'standin_absmean']", "an_unknown_name", answer)
        answer = raised(lambda: backend.compute_error(NAMES, "mean"))
        check("P10", answer == "ValueError: reduction: 'mean', expected one of ['scalar', 'per_variable']",
              "an_unknown_reduction", answer)
        answer = raised(lambda: backend.compute_error("standin_range", "scalar"))
        check("P10", answer.startswith("ValueError: indicators: unknown names ['s', 't'"), "a_bare_string", answer)
        check("P10", dict(calls) == before, "and_none_of_the_three_called_the_glue")

        # --- V5 in Julia, which registers the plants; then a name the backend never listed ---
        plants()
        before = dict(calls)
        answer = raised(lambda: backend.compute_error(["plant_counter"], "scalar"))
        check("P10", answer.startswith("ValueError: indicators: unknown names ['plant_counter']") and
              dict(calls) == before, "a_name_registered_after_the_backend_was_built_is_refused", answer)
        check("P10", backend.describe().indicators == PRODUCTION + NAMES, "and_describe_still_lists_the_two_stand_ins")

        # --- W5: the harness's scripts, with a reading before every round ---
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
        check("W5", findings == [], "no_finding_on_any_script", findings)
        check("W5", skipped == [], "no_skipped_check_on_any_script", skipped)
        check("W5", pinned == len(mine), "every_leaf_text_has_its_pinned_sum", pinned, len(mine))
        check("W5", beside.readings == steps, "one_reading_before_every_round", beside.readings, steps)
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

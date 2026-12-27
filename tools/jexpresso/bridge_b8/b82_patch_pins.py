"""Bridge B8.2: change the probes and tests that pin the backend without get_snapshot.

B8.2 builds ``JexpressoBackend.get_snapshot``. Three things that existing files
hold then stop being true: ``describe().optional_verbs`` is no longer
``dry_run`` alone, ``get_snapshot`` no longer raises ``NotImplementedError``,
and an interval's report carries the frame the solver's output wrote where it
carried ``None``. The session also fetches a fifteenth glue function, so every
test stand-in that builds its handles from the session's names needs one more
method.

This script makes those changes by exact replacement. Each entry names a file,
an old text, a new text and how many times the old text must occur. Every
entry of every file is checked first, and nothing is written unless all of
them match. A second run therefore refuses, since the old texts are gone.

It changes ``check`` lines and docstrings in five probes (``b24_adapter.py``,
``b41_adapter.py``, ``b42_harness.py``, ``b63_adapter.py``, ``b64_adapter.py``)
and eleven files of ``tests/jexpresso``. It changes no line a regression
comparison reads.

    python tools/jexpresso/bridge_b8/b82_patch_pins.py
    python tools/jexpresso/bridge_b8/b82_patch_pins.py --check
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

ONE_VERB = 'optional_verbs == frozenset({"dry_run"})'
TWO_VERBS = 'optional_verbs == frozenset({"dry_run", "get_snapshot"})'

HANDLES = (
    "    def handles(self) -> dict:\n"
    "        return {name: getattr(self, name) for name in session.GLUE_NAMES}\n"
)
# What a stand-in glue hands back for a frame: the fields of the glue's FrameRecord.
STAND_IN = (
    "    def get_snapshot(self, run, *, write=False):\n"
    '        return types.SimpleNamespace(path="/out/iter_1.pvtu", directory="/out", frame_index=1, time=0.0,\n'
    '                                     mesh_epoch=0, n_active=1, pre_adapt=False, checkpoint="")\n'
    "\n"
) + HANDLES
STAND_IN_FILES = (
    "accumulate", "advance", "backend", "dry_run", "error", "failure", "ic", "interval", "level", "marks", "report",
)

B24 = "tools/jexpresso/bridge_b2/b24_adapter.py"
B41 = "tools/jexpresso/bridge_b4/b41_adapter.py"
B42 = "tools/jexpresso/bridge_b4/b42_harness.py"
B63 = "tools/jexpresso/bridge_b6/b63_adapter.py"
B64 = "tools/jexpresso/bridge_b6/b64_adapter.py"
TESTS = "tests/jexpresso/test_jexpresso_{}.py"

REPORTS_OLD = "    from contract.reports import AuxFields, IntervalReport\n"
REPORTS_NEW = "    from contract.reports import AuxFields, IntervalReport, PathSnapshot\n"

# (file, old text, new text, occurrences of the old text)
CHANGES = [
    # --- b24_adapter.py: P1 lists two optional verbs, and P2 reads get_snapshot before a reset ---
    (B24, "       dry_run the one optional verb offered\n",
     "       dry_run and get_snapshot the two optional verbs offered\n", 1),
    (B24, "       and each of the two verbs not built raises NotImplementedError\n",
     "       get_snapshot before a reset raises RuntimeError too, and\n"
     "       reinitialize_ic raises NotImplementedError\n", 1),
    (B24, 'NOT_BUILT = ("get_snapshot", "reinitialize_ic")\n', 'NOT_BUILT = ("reinitialize_ic",)\n', 1),
    (B24, 'IC_BOUNDS, frozenset({"dry_run"}))', 'IC_BOUNDS, frozenset({"dry_run", "get_snapshot"}))', 1),
    (B24, '"two_indicators_six_ic_params_two_reductions_and_dry_run_the_one_optional_verb"',
     '"two_indicators_six_ic_params_two_reductions_and_the_two_optional_verbs"', 1),
    (B24,
     "        for name in NOT_BUILT:\n"
     '            check("P2", raised(calls[name]) == "NotImplementedError", name, raised(calls[name]))\n',
     "        for name in NOT_BUILT:\n"
     '            check("P2", raised(calls[name]) == "NotImplementedError", name, raised(calls[name]))\n'
     '        check("P2", raised(calls["get_snapshot"]) == "RuntimeError", "get_snapshot_before_reset",\n'
     '              raised(calls["get_snapshot"]))\n', 1),
    # --- b41_adapter.py: P9, at the start and at the end ---
    (B41, "describe() lists dry_run and\n       no other optional verb, and the backend is a SolverBackend\n",
     "describe() lists dry_run and\n       get_snapshot, and the backend is a SolverBackend\n", 1),
    (B41, "backend.describe()." + ONE_VERB, "backend.describe()." + TWO_VERBS, 2),
    (B41, '"describe_lists_dry_run_and_no_other_optional_verb"', '"describe_lists_dry_run_and_get_snapshot"', 1),
    (B41, '"describe_still_lists_dry_run_alone"', '"describe_still_lists_the_two"', 1),
    # --- b42_harness.py: O2, through its constant ---
    (B42, "  O2   describe().optional_verbs is exactly dry_run, before any reset and at\n",
     "  O2   describe().optional_verbs is dry_run and get_snapshot, before any reset and at\n", 1),
    (B42, 'VERBS = frozenset({"dry_run"})\n', 'VERBS = frozenset({"dry_run", "get_snapshot"})\n', 1),
    (B42, '"describe_lists_dry_run_and_no_other_optional_verb"', '"describe_lists_dry_run_and_get_snapshot"', 1),
    (B42, '"describe_still_lists_dry_run_alone"', '"describe_still_lists_the_two"', 1),
    # --- b63_adapter.py and b64_adapter.py: every interval there ends on an output time with output on ---
    (B63, "         whose snapshot is None\n",
     "         whose snapshot is the frame the interval's output wrote, at the report's time\n", 1),
    (B63, REPORTS_OLD, REPORTS_NEW, 1),
    (B63, "                and report.snapshot is None\n",
     "                and isinstance(report.snapshot, PathSnapshot) and report.snapshot.time == report.time\n", 1),
    (B64, "mass is (1,) and snapshot is None; under\n",
     "mass is (1,) and snapshot is the frame written at the report's time; under\n", 1),
    (B64, REPORTS_OLD, REPORTS_NEW, 1),
    (B64, "and report.mass.shape == (1,) and report.snapshot is None\n",
     "and report.mass.shape == (1,) and isinstance(report.snapshot, PathSnapshot)\n"
     "                and report.snapshot.time == report.time\n", 1),
    # --- tests/jexpresso: the four lines that hold describe() to dry_run alone ---
    (TESTS.format("backend"), ONE_VERB, TWO_VERBS, 1),
    (TESTS.format("dry_run"), ONE_VERB, TWO_VERBS, 1),
    (TESTS.format("advance"), ONE_VERB, TWO_VERBS, 1),
    (TESTS.format("interval"), ONE_VERB, TWO_VERBS, 1),
    (TESTS.format("dry_run"), "def test_dry_run_is_the_one_optional_verb_that_describe_lists(",
     "def test_dry_run_is_an_optional_verb_that_describe_lists(", 1),
    # --- test_jexpresso_backend.py: one verb is not built, and the session's names are fifteen ---
    (TESTS.format("backend"),
     "    [\n"
     "        lambda b: b.get_snapshot(),\n"
     "        lambda b: b.reinitialize_ic(),\n"
     "    ],\n"
     '    ids=["get_snapshot", "reinitialize_ic"],\n',
     "    [\n"
     "        lambda b: b.reinitialize_ic(),\n"
     "    ],\n"
     '    ids=["reinitialize_ic"],\n', 1),
    (TESTS.format("backend"), "def test_glue_names_are_the_fourteen_the_backend_calls():",
     "def test_glue_names_are_the_fifteen_the_backend_calls():", 1),
    (TESTS.format("backend"),
     '        "error_names", "aux_names", "compute_error", "step_interval", "failure_message", "ic_table",\n    )\n',
     '        "error_names", "aux_names", "compute_error", "step_interval", "failure_message", "ic_table",\n'
     '        "get_snapshot",\n    )\n', 1),
]
# --- tests/jexpresso: each stand-in glue gains the fifteenth function ---
CHANGES += [(TESTS.format(stem), HANDLES, STAND_IN, 1) for stem in STAND_IN_FILES]
# A stand-in's new method names this module, so each of those files must import it.
NEEDS = {TESTS.format(stem): "import types\n" for stem in STAND_IN_FILES}


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=str(REPO), help="the drl-amr clone")
    parser.add_argument("--check", action="store_true", help="check every entry and write nothing")
    args = parser.parse_args()
    repo = Path(args.repo)

    texts = {}
    wrong = 0
    for name, old, new, wanted in CHANGES:
        path = repo / name
        if name not in texts:
            if not path.is_file():
                line("missing", name)
                wrong += 1
                continue
            texts[name] = path.read_text(encoding="utf-8")
            need = NEEDS.get(name)
            if need and need not in texts[name]:
                line("wrong", name, "the file does not import types")
                wrong += 1
        found = texts[name].count(old)
        if found != wanted:
            line("wrong", name, f"found {found}, wanted {wanted}", repr(old[:70]))
            wrong += 1
            continue
        texts[name] = texts[name].replace(old, new)
        line("match", name, wanted, repr(old[:70]))
    line("record", "entries", len(CHANGES), "files", len(texts), "wrong", wrong)
    if wrong:
        line("result", "patch", "REFUSED", wrong)
        return 1
    if args.check:
        line("result", "patch", "CHECKED", 0)
        return 0
    for name, text in texts.items():
        (repo / name).write_text(text, encoding="utf-8")
        line("wrote", name)
    line("result", "patch", "OK", 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())

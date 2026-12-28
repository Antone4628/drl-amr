"""Bridge B9.1: the scripted harness's ten scripts on one backend by one command, and the diff of two runs.

Three forms.

    python b91_harness.py --backend mock --out A
    python b91_harness.py --backend jexpresso --out B
    python b91_harness.py --diff A B

``--backend mock`` runs ``tools.scripted_harness.run_scripts`` on the mock quad
backend, which is what ``python -m tools.scripted_harness`` does, and adds the
checks below. ``--backend jexpresso`` runs the same ten scripts through the
Jexpresso adapter. The glue holds one case a process and a case has one mesh,
so this form starts two children of this file one after the other, the eight
periodic scripts in the first and the two walled ones in the second. It then
copies the ten leaf files into ``--out`` and writes one ``harness.json`` there
that lists the ten scripts in the harness's order. Both forms leave the same
eleven file names, so ``--diff`` can compare the two directories pair by pair.

The Jexpresso form sets juliacall's variables itself, from the paths
``bridge_regression.py`` holds, and gives each child a directory of its own
with ``meshes`` linked in, under ``--scratch``. The adapter is built with
``output=False``, so a child writes no frame. The case's tree hash and the
meshes' blob hashes are read from ``bridge_b3/b33_harness.py``.

  M1   mock: each script has no finding and no skipped check
  M2   mock: the SHA-256 of each leaf file on disk is the one pinned as
       LEAF_SHA in tests/tools/test_scripted_harness.py
  M3   mock: --out holds the ten leaf files and harness.json, and nothing else
  J1   a child: each script of its mesh has no finding and no skipped check
  J2   a child: the SHA-256 of each leaf file on disk is the pinned one
  J3   a child: the factory was called once a script with this mesh's grid,
       and mesh_epoch at each call and after the scripts is the count of
       resets and rounds made so far (28 on the periodic mesh, 6 on the
       walled one)
  L1   a child: the sequence ran with no error
  P1   the parent: each child exited 0 and wrote one leaf file a script
  P2   the parent: --out holds the ten leaf files and harness.json, which
       lists the ten scripts in the harness's order
  D1   --diff: both directories hold the eleven names and nothing else
  D2   --diff: ``diff`` exits 0 on each pair of leaf files
  D3   --diff: ``diff`` exits 0 on the two harness.json files
  D4   --diff: ``diff`` exits 1 on a leaf file and a copy of it with one
       integer raised by one, so a difference would be found

The check counts are 21 for the mock, 27 for Jexpresso (18 and 6 in the
children, 3 in the parent) and 13 for the diff. The exit code is 0 when no
check failed, 1 when one did and 2 when the command was refused.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve()
TOOLS = HERE.parents[1]
REPO = HERE.parents[3]
PINS = REPO / "tests/tools/test_scripted_harness.py"
MESH_NAMES = ("periodic", "walled")
# How many of the ten scripts run on each mesh.
SCRIPT_COUNT = {"periodic": 8, "walled": 2}
# mesh_epoch after a mesh's scripts, one per reset and one per round, as b33_harness.py counts it.
EPOCH_AFTER = {"periodic": 28, "walled": 6}


def reach():
    """Put drl-amr, the runner's folder and B3.3's probe folder on the import path."""
    for folder in (REPO, TOOLS, TOOLS / "bridge_b3"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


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


def file_sum(path):
    """The SHA-256 of a file's bytes, or a note that there is no file."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "no_file"


def leaf_name(script):
    return f"{script.name}.leaves.txt"


def wanted_names(scripts):
    """What a finished directory holds: a leaf file a script, and harness.json."""
    return sorted([leaf_name(script) for script in scripts] + ["harness.json"])


def held_names(folder):
    return sorted(entry.name for entry in folder.iterdir()) if folder.is_dir() else []


def judge(check, letter, scripts, results, pins, out):
    """The two checks a script: a clean result, and the pinned sum on the file written."""
    for script, item in zip(scripts, results, strict=True):
        for finding in item.findings:
            line("finding", script.name, finding)
        found = file_sum(out / leaf_name(script))
        line("leaf", script.name, found)
        clean = item.name == script.name and item.findings == () and item.skipped == ()
        skipped = list(item.skipped)
        check(f"{letter}1", clean, script.name, "no_finding_and_nothing_skipped", len(item.findings), skipped)
        check(f"{letter}2", found == pins[script.name], script.name, "the_leaf_file's_sha_256_is_the_pinned_one")


def run_mock(args):
    reach()
    from b33_harness import pinned_sums

    from tools.scripted_harness import SCRIPTS, make_mock, run_scripts

    out = Path(args.out).resolve()
    if out.exists():
        line("refused", "the_out_directory_exists", out)
        return 2
    pins = pinned_sums(args.pins)
    check = Checks()
    line("record", "backend", "mock")
    line("record", "out", out)
    begin = time.perf_counter()
    results = run_scripts(make_mock, out)
    line("record", "run_scripts_s", round(time.perf_counter() - begin, 2))
    judge(check, "M", SCRIPTS, results, pins, out)
    held = held_names(out)
    check("M3", held == wanted_names(SCRIPTS), "the_out_directory_holds_the_eleven_files", len(held))
    return check.finish("b91_mock")


def run_child(args):
    """One mesh's scripts through one adapter, in this process."""
    reach()
    from b33_harness import CASE, EQUATIONS, MESHES, TREE, pinned_sums

    mesh = args.child
    mesh_file, blob, periodic = MESHES[mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), CASE)
    out = Path(args.out).resolve()
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2
    if out.exists():
        line("refused", "the_out_directory_exists", out)
        return 2
    pins = pinned_sums(args.pins)
    # The deck reads the mesh's path from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file

    check = Checks()
    line("record", "child", mesh)
    line("record", "cwd", os.getcwd())
    line("record", "out", out)

    # Julia starts before numpy is imported: the session module imports neither.
    from backends.jexpresso import session

    begin = time.perf_counter()
    try:
        jl = session.start_julia()
    except RuntimeError as error:
        line("refused", "start_julia", error)
        return 2
    line("record", "juliacall_up_s", round(time.perf_counter() - begin, 2))

    from backends.jexpresso.backend import JexpressoBackend
    from tools.scripted_harness import SCRIPTS, run_scripts

    mine = [script for script in SCRIPTS if tuple(script.periodic) == periodic]
    grid_here = {"nx": 4, "ny": 4, "periodic": list(periodic), "max_level": 3}

    def drive():
        glue = session.glue_handles(jl)
        epoch_now = jl.seval("JexpressoGlue.mesh_epoch")
        adapter = JexpressoBackend(
            glue, case_dir, equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob, output=False
        )
        print(flush=True)
        built = []

        def factory(grid):
            """The one adapter of this process, for a script on its grid."""
            if grid != grid_here:
                raise ValueError(f"this process holds the {mesh} mesh, not {grid}")
            built.append(int(epoch_now()))
            return adapter

        begin = time.perf_counter()
        results = run_scripts(factory, out, scripts=mine)
        print(flush=True)
        line("record", "run_scripts_s", round(time.perf_counter() - begin, 2))
        judge(check, "J", mine, results, pins, out)
        # The epoch before each script: one reset and one round a step for every script before it.
        sums = [0]
        for script in mine:
            sums.append(sums[-1] + 1 + len(script.steps))
        last = int(epoch_now())
        counted = len(mine) == SCRIPT_COUNT[mesh] and built == sums[:-1] and last == sums[-1] == EPOCH_AFTER[mesh]
        check("J3", counted, "one_factory_call_a_script_and_mesh_epoch_counts_resets_and_rounds", built, last)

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
    return check.finish(f"b91_child_{mesh}")


def run_jexpresso(args):
    """Two children, one a mesh, then the ten leaf files and one harness.json in --out."""
    reach()
    import bridge_regression as runner

    from tools.scripted_harness import SCRIPTS

    out = Path(args.out).resolve()
    scratch = Path(args.scratch).resolve() if args.scratch else out.with_name(out.name + "_scratch")
    cases = Path(args.cases).resolve() if args.cases else runner.K
    for name, folder in (("the_out_directory_exists", out), ("the_scratch_directory_exists", scratch)):
        if folder.exists():
            line("refused", name, folder)
            return 2
    if not runner.M.is_dir():
        line("refused", "no_meshes_directory", runner.M)
        return 2

    check = Checks()
    line("record", "backend", "jexpresso")
    line("record", "out", out)
    line("record", "scratch", scratch)
    # The runner's environment for a Python process that hosts Julia, with its probe variables cleared.
    env = {**runner.base_env(), **dict(runner.JC)}
    child_out = {}
    for mesh in MESH_NAMES:
        cwd = scratch / mesh
        cwd.mkdir(parents=True)
        (cwd / "meshes").symlink_to(runner.M)
        child_out[mesh] = cwd / "harness"
        argv = [sys.executable, str(HERE), "--child", mesh, "--out", str(child_out[mesh])]
        argv += ["--cases", str(cases), "--pins", str(args.pins)]
        begin = time.perf_counter()
        done = subprocess.run(argv, cwd=cwd, env=env)
        line("record", "child_s", mesh, round(time.perf_counter() - begin, 1))
        wrote = len(list(child_out[mesh].glob("*.leaves.txt")))
        whole = done.returncode == 0 and wrote == SCRIPT_COUNT[mesh]
        check("P1", whole, mesh, "the_child_exited_0_and_wrote_a_leaf_file_a_script", done.returncode, wrote)

    out.mkdir(parents=True)
    heads, entries = [], {}
    for mesh in MESH_NAMES:
        summary = child_out[mesh] / "harness.json"
        if summary.is_file():
            read = json.loads(summary.read_text())
            heads.append((read["rtol"], read["replay_rule"]))
            entries.update({entry["name"]: entry for entry in read["scripts"]})
    for script in SCRIPTS:
        source = child_out["periodic" if all(script.periodic) else "walled"] / leaf_name(script)
        if source.is_file():
            shutil.copyfile(source, out / source.name)
    listed = len(heads) == 2 and heads[0] == heads[1] and all(script.name in entries for script in SCRIPTS)
    if listed:
        # The keys and their order are run_scripts's, so the file can be compared with the mock's by diff.
        merged = {"rtol": heads[0][0], "replay_rule": heads[0][1], "scripts": [entries[s.name] for s in SCRIPTS]}
        (out / "harness.json").write_text(json.dumps(merged, indent=2) + "\n")
    gathered = listed and held_names(out) == wanted_names(SCRIPTS)
    check("P2", gathered, "the_out_directory_holds_the_eleven_files", len(held_names(out)))
    return check.finish("b91_jexpresso")


def diff_exit(first, second):
    """The exit code of the system's diff on two files, with its first lines printed."""
    done = subprocess.run(["diff", str(first), str(second)], capture_output=True, text=True)
    for row in (done.stdout + done.stderr).splitlines()[:8]:
        line("diff", first.name, row)
    return done.returncode


def run_diff(args):
    reach()
    from tools.scripted_harness import SCRIPTS

    first, second = (Path(folder).resolve() for folder in args.diff)
    for folder in (first, second):
        if not folder.is_dir():
            line("refused", "no_such_directory", folder)
            return 2
    check = Checks()
    line("record", "first", first)
    line("record", "second", second)
    names = wanted_names(SCRIPTS)
    check("D1", held_names(first) == held_names(second) == names, "both_hold_the_eleven_names",
          len(held_names(first)), len(held_names(second)))
    for script in SCRIPTS:
        code = diff_exit(first / leaf_name(script), second / leaf_name(script))
        check("D2", code == 0, script.name, "diff_exits_0_on_the_pair", code)
    code = diff_exit(first / "harness.json", second / "harness.json")
    check("D3", code == 0, "harness.json", "diff_exits_0_on_the_pair", code)

    # The plant: the first leaf file against a copy whose last integer is one higher.
    original = first / leaf_name(SCRIPTS[0])
    code = "no_file"
    if original.is_file():
        rows = original.read_text().splitlines()
        cells = rows[-1].split()
        cells[-1] = str(int(cells[-1]) + 1)
        with tempfile.TemporaryDirectory() as folder:
            planted = Path(folder) / original.name
            planted.write_text("\n".join(rows[:-1] + [" ".join(cells)]) + "\n")
            code = diff_exit(original, planted)
    check("D4", code == 1, SCRIPTS[0].name, "diff_exits_1_on_a_copy_with_one_integer_changed", code)
    return check.finish("b91_diff")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    form = parser.add_mutually_exclusive_group(required=True)
    form.add_argument("--backend", choices=("mock", "jexpresso"), help="run the ten scripts on this backend")
    form.add_argument("--diff", nargs=2, metavar=("A", "B"), help="compare two finished directories pair by pair")
    form.add_argument("--child", choices=MESH_NAMES, help=argparse.SUPPRESS)
    parser.add_argument("--out", help="a directory that does not exist, for the leaf files and harness.json")
    parser.add_argument("--scratch", help="jexpresso: the children's directories; by default <out>_scratch")
    parser.add_argument("--cases", help="jexpresso: the bank's cases directory; by default the runner's")
    parser.add_argument("--pins", default=str(PINS), help="tests/tools/test_scripted_harness.py")
    args = parser.parse_args()
    if args.diff:
        return run_diff(args)
    if not args.out:
        parser.error("--backend needs --out")
    if args.child:
        return run_child(args)
    return run_mock(args) if args.backend == "mock" else run_jexpresso(args)


if __name__ == "__main__":
    sys.exit(main())

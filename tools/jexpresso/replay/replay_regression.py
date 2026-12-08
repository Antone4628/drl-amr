"""The replay regression: the glue's loop against the solver's own, one command.

Bridge roadmap item B1.4. The glue (``backends/jexpresso/JexpressoGlue``)
repeats lines of the solver's time loop. This instrument shows that the
repeated lines still do what the solver's own loop does: it runs the in-solve
adaptive case natively and through the glue, and compares the output
directories file by file. It runs after every rebase of the solver and
whenever the glue's loop changes.

Four legs, each a child process in a working directory of its own under
``--out`` with ``meshes`` linked in:

  native        one ``run_case`` in plain Julia (``replay_native.jl``)
  glue_julia    the glue's ``replay!`` in plain Julia (``replay_glue.jl``)
  glue_python   every call of the glue made from Python (``replay_glue.py``)
  one_flag      the glue to t = 2 with one flag changed at the first adapt,
                which the comparison must see

Signals (the B1.4 explanation, beat 1): P1 the preconditions, V1 the glue
loaded against verified source, N1 the native leg, G1 and G2 the glue legs,
R1 the replay identity (each glue leg's output equals the native leg's),
A1 the anchor (the native leg equals the banked reference manifest, judged
only when V1 holds), M1 the mesh logs, H1 the final hashes, X1 the one-flag
leg. One line ends the run, ``result replay OK 0`` or ``result replay FAIL n``,
and the exit code is 0 only for the first.

    conda activate rl-amr
    python tools/jexpresso/replay/replay_regression.py --out ~/projects/jx/sessions/<date>/replay

A rebase sitting sets ``JEXPRESSO_GLUE_UNVERIFIED=1`` in front of the same
command: R1 is still judged, and A1 is recorded and not judged.

The driver imports no juliacall: it builds each child's environment (the six
variables of JEXPRESSO_RUN_RECIPES.md section 8.21, one BLAS thread, no
``INSOLVE_TEND``) and prints it.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

EQUATIONS = "AdvDiff"
CASE = "advection2d_dg_insolve_native"
# git's tree hash of the case directory in drl-amr and git's blob hash of its
# mesh file: what the glue's load_case checks.
TREE = "4d878ee8d4880433418f6ca7766aec9f7b77d04a"
BLOB = "79072abf9e7a58d37833bc038737ba9ddb9bf53e"
JULIACALL_VERSION = "0.9.36"
FRAMES = 41
FILES = 124
ALL_LEGS = ("native", "glue_julia", "glue_python", "one_flag")
GLUE_LEGS = ("glue_julia", "glue_python")
REFERENCE_NAME = f"reference_{CASE}_0d48a80d1.sha256"
DEFAULT_JULIA = (
    Path.home()
    / ".julia/juliaup/julia-1.11.9+0.aarch64.apple.darwin14"
    / "Julia-1.11.app/Contents/Resources/julia/bin/julia"
)
# Never handed to a child: a run length or a mode left over in the caller's shell.
DROPPED = (
    "INSOLVE_TEND",
    "INSOLVE_DT_OUT",
    "REPLAY_MODE",
    "REPLAY_CASE_DIR",
    "REPLAY_EQUATIONS",
    "REPLAY_TREE",
    "REPLAY_BLOB",
    "PYTHON_JULIACALL_HANDLE_SIGNALS",
)
OVERRIDE = "JEXPRESSO_GLUE_UNVERIFIED"
WARNING_TEXT = "is not the source JexpressoGlue was verified against"


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


# --- Pure functions (tests/tools/test_replay_regression.py) -----------------------


def manifest(directory: Path, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """Every file under ``directory``: its relative path and its SHA-256."""
    found = {}
    for path in sorted(Path(directory).rglob("*")):
        relative = path.relative_to(directory)
        if not path.is_file() or any(part in skip for part in relative.parts):
            continue
        found[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def read_manifest(path: Path) -> dict[str, str]:
    """A manifest as ``shasum -a 256`` writes it: a digest, two spaces, a path."""
    found = {}
    for text in Path(path).read_text().splitlines():
        if not text.strip():
            continue
        digest, name = text.split(maxsplit=1)
        name = name.lstrip("*").strip()
        found[name[2:] if name.startswith("./") else name] = digest
    return found


def compare(first: dict[str, str], second: dict[str, str]) -> list[str]:
    """One line of text for each path on which two manifests disagree."""
    found = []
    for name in sorted(set(first) | set(second)):
        if name not in second:
            found.append(f"only_first {name}")
        elif name not in first:
            found.append(f"only_second {name}")
        elif first[name] != second[name]:
            found.append(f"differs {name}")
    return found


def frame_files(names, number: int) -> list[str]:
    """The paths of one frame: its .pvtu file and everything in its directory."""
    return sorted(n for n in names if n == f"iter_{number}.pvtu" or n.startswith(f"iter_{number}/"))


def child_env(base: dict[str, str], kind: str, julia: Path, jexpresso: Path, side_env: Path, glue_parent: Path):
    """The environment of one leg. ``kind`` is native, julia_glue or python_glue."""
    env = {k: v for k, v in base.items() if k not in DROPPED}
    env["OPENBLAS_NUM_THREADS"] = "1"
    load_path = f"@:{side_env}:{glue_parent}:@stdlib"
    if kind == "native":
        env.pop("JULIA_LOAD_PATH", None)
        env.pop(OVERRIDE, None)
    elif kind == "julia_glue":
        env["JULIA_LOAD_PATH"] = load_path
    elif kind == "python_glue":
        env["PYTHON_JULIACALL_EXE"] = str(julia)
        env["PYTHON_JULIACALL_PROJECT"] = str(jexpresso)
        env["JULIA_LOAD_PATH"] = load_path
        env["JULIA_CONDAPKG_BACKEND"] = "Null"
        env["PYTHON_JULIACALL_STARTUP_FILE"] = "no"
        env["PYTHON_JULIACALL_THREADS"] = "1"
    else:
        raise ValueError(f"unknown kind of leg: {kind}")
    return env


def fields(text: str, *head: str) -> list[list[str]]:
    """The tab-separated lines of a leg's output that begin with ``head``."""
    found = []
    for raw in text.splitlines():
        parts = raw.split("\t")
        if tuple(parts[: len(head)]) == head:
            found.append(parts)
    return found


@dataclasses.dataclass
class Leg:
    name: str
    kind: str
    argv: list[str]
    extra: dict[str, str]
    done: tuple[str, ...]


def plan(names, julia: Path, python: Path, jexpresso: Path, bank: Path, here: Path) -> list[Leg]:
    """The legs to run, in order."""
    julia_head = [str(julia), "--startup-file=no", f"--project={jexpresso}"]
    glue_vars = {
        "REPLAY_CASE_DIR": str(bank),
        "REPLAY_EQUATIONS": EQUATIONS,
        "REPLAY_TREE": TREE,
        "REPLAY_BLOB": BLOB,
    }
    glue_done = ("result\tglue\tOK\t0", "glue_done")
    table = {
        "native": Leg(
            "native", "native", [*julia_head, str(here / "replay_native.jl"), EQUATIONS, CASE], {}, ("native_done",)
        ),
        "glue_julia": Leg(
            "glue_julia",
            "julia_glue",
            [*julia_head, str(here / "replay_glue.jl")],
            {**glue_vars, "REPLAY_MODE": "replay"},
            glue_done,
        ),
        "glue_python": Leg(
            "glue_python",
            "python_glue",
            [
                str(python),
                str(here / "replay_glue.py"),
                "--julia-file",
                str(here / "replay_glue.jl"),
                "--case-dir",
                str(bank),
                "--equations",
                EQUATIONS,
                "--tree",
                TREE,
                "--blob",
                BLOB,
            ],
            {},
            (*glue_done, "result\tpython\tOK\t0", "python_done"),
        ),
        "one_flag": Leg(
            "one_flag",
            "julia_glue",
            [*julia_head, str(here / "replay_glue.jl")],
            {**glue_vars, "REPLAY_MODE": "one_flag", "INSOLVE_TEND": "2.0"},
            glue_done,
        ),
    }
    return [table[name] for name in ALL_LEGS if name in names]


def installed_juliacall() -> str:
    for name in ("juliacall", "pyjuliacall"):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "not installed"


# --- The run -----------------------------------------------------------------------


def main(argv=None) -> int:
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path, help="a directory that does not exist yet")
    parser.add_argument("--jexpresso", type=Path, default=Path.home() / "projects/Jexpresso")
    parser.add_argument("--meshes", type=Path, default=Path.home() / "projects/JexpressoMeshes/meshes")
    parser.add_argument("--julia", type=Path, default=DEFAULT_JULIA, help="the Julia binary, not the launcher")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--reference", type=Path, default=here / REFERENCE_NAME)
    parser.add_argument("--legs", default=",".join(ALL_LEGS), help="comma-separated, of: " + ", ".join(ALL_LEGS))
    parser.add_argument("--timeout", type=float, default=1200.0, help="seconds allowed to one leg")
    args = parser.parse_args(argv)

    out = args.out.expanduser().resolve()
    if out.exists():
        line("refused", "out_exists", out)
        return 2
    names = [n for n in args.legs.split(",") if n]
    unknown = [n for n in names if n not in ALL_LEGS]
    if unknown:
        line("refused", "unknown_legs", ",".join(unknown))
        return 2

    jexpresso = args.jexpresso.expanduser().resolve()
    meshes = args.meshes.expanduser().resolve()
    bank = repo / "tools/jexpresso/cases" / CASE
    clone_case = jexpresso / "problems" / EQUATIONS / CASE
    side_env = repo / "tools/jexpresso/juliacall_env"
    glue_parent = repo / "backends/jexpresso"
    override = os.environ.get(OVERRIDE, "") == "1"

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)
        return ok

    line("record", "instrument", "replay_regression", EQUATIONS, CASE)
    line("record", "out", out)
    line("record", "drl_amr", repo)
    line("record", "jexpresso", jexpresso)
    line("record", "julia", args.julia)
    line("record", "python", args.python)
    line("record", "legs", ",".join(names))
    line("record", "override", override)

    # P1: the preconditions, before any process starts.
    for label, path, is_dir in (
        ("jexpresso", jexpresso, True),
        ("meshes", meshes, True),
        ("bank_case", bank, True),
        ("clone_case", clone_case, True),
        ("side_env", side_env, True),
        ("glue", glue_parent / "JexpressoGlue", True),
        ("julia", args.julia, False),
        ("reference", args.reference, False),
    ):
        check("P1", path.is_dir() if is_dir else path.is_file(), "exists", label, path)
    if failed:
        line("result", "replay", "FAIL", failed)
        return 1
    case_differences = compare(manifest(bank), manifest(clone_case, skip=(".jexpresso_cache",)))
    check("P1", not case_differences, "bank_case_equals_clone_case", *case_differences[:5])
    reference = read_manifest(args.reference)
    check("P1", len(reference) == FILES, "reference_entries", len(reference))
    version = installed_juliacall()
    check("P1", version == JULIACALL_VERSION, "juliacall", version)
    if failed:
        line("result", "replay", "FAIL", failed)
        return 1

    out.mkdir(parents=True)
    outputs: dict[str, str] = {}
    manifests: dict[str, dict[str, str]] = {}
    workdirs: dict[str, Path] = {}
    for leg in plan(names, args.julia, args.python, jexpresso, bank, here):
        workdir = out / leg.name
        workdir.mkdir()
        (workdir / "meshes").symlink_to(meshes, target_is_directory=True)
        workdirs[leg.name] = workdir
        env = child_env(dict(os.environ), leg.kind, args.julia, jexpresso, side_env, glue_parent)
        env.update(leg.extra)
        for key in ("JULIA_LOAD_PATH", "OPENBLAS_NUM_THREADS", "INSOLVE_TEND", OVERRIDE, "REPLAY_MODE"):
            line("record", "leg_env", leg.name, key, env.get(key, "(unset)"))
        line("record", "leg_argv", leg.name, " ".join(leg.argv))
        log = out / f"{leg.name}.txt"
        started = time.perf_counter()
        timed_out = False
        with log.open("w") as handle:
            try:
                code = subprocess.run(
                    leg.argv, cwd=workdir, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=args.timeout
                ).returncode
            except subprocess.TimeoutExpired:
                code, timed_out = -1, True
        line("record", "leg_seconds", leg.name, round(time.perf_counter() - started, 2))
        text = log.read_text(errors="replace")
        outputs[leg.name] = text
        signal = {"native": "N1", "glue_julia": "G1", "glue_python": "G2", "one_flag": "X1"}[leg.name]
        check(signal, code == 0 and not timed_out, "returncode", leg.name, code, "timed_out" if timed_out else "")
        lines = set(text.splitlines())
        for done in leg.done:
            check(signal, done in lines, "line", leg.name, done.replace("\t", " "))
        bad = fields(text, "check")
        bad = [parts for parts in bad if len(parts) > 2 and parts[2] == "FAIL"]
        check(signal, not bad, "failed_checks_in_leg", leg.name, len(bad))
        for parts in bad[:10]:
            line("record", "leg_failed_check", leg.name, *parts[1:])
        found = sorted((workdir / "output" / EQUATIONS / CASE).glob("output-*"))
        if check(signal, len(found) == 1, "one_output_directory", leg.name, len(found)):
            manifests[leg.name] = manifest(found[0])
            line("record", "output_dir", leg.name, found[0])
            (out / f"{leg.name}.sha256").write_text(
                "".join(f"{digest}  ./{name}\n" for name, digest in sorted(manifests[leg.name].items()))
            )
        if leg.name == "native" and leg.name in manifests:
            frames = len({n.split("/")[0] for n in manifests["native"] if n.startswith("iter_") and "/" in n})
            check("N1", frames == FRAMES, "frames", frames)
            check("N1", len(manifests["native"]) == FILES, "files", len(manifests["native"]))

    native = manifests.get("native")

    # V1: verified source, and no warning at the load.
    verified = True
    for name in (*GLUE_LEGS, "one_flag"):
        if name not in outputs:
            continue
        records = fields(outputs[name], "record", "verified")
        leg_verified = bool(records) and records[-1][2] == "true"
        verified = verified and leg_verified
        line("record", "verified", name, leg_verified)
        for parts in fields(outputs[name], "record", "mismatch"):
            line("record", "mismatch", name, *parts[2:])
        if not override:
            check("V1", leg_verified, "verified_source", name)
            check("V1", WARNING_TEXT not in outputs[name], "no_warning_at_load", name)

    # R1, the replay identity, with M1 and the record of diff -rq.
    for name in GLUE_LEGS:
        if name not in manifests or native is None:
            line("record", "skipped", "R1", name)
            continue
        differences = compare(native, manifests[name])
        count = len(manifests[name])
        check("R1", not differences and count == FILES, "output_equals_native", name, count)
        for text in differences[:20]:
            line("record", "R1_difference", name, text)
        first = next((workdirs["native"] / "output" / EQUATIONS / CASE).glob("output-*"))
        second = next((workdirs[name] / "output" / EQUATIONS / CASE).glob("output-*"))
        code = subprocess.run(["diff", "-rq", str(first), str(second)], capture_output=True).returncode
        line("record", "diff_rq_exit", name, code)
        logs = [workdirs[n] / "mesh.log" for n in ("native", name)]
        same = all(p.is_file() for p in logs) and logs[0].read_bytes() == logs[1].read_bytes()
        check("M1", same, "mesh_log_equals_native", name)

    # A1, the anchor: judged only on verified source.
    if native is not None:
        differences = compare(reference, native)
        if verified and not override:
            check("A1", not differences, "native_equals_reference", args.reference.name)
        else:
            line("undeclared", "A1", not differences, "the source is not the verified source")
        for text in differences[:20]:
            line("record", "A1_difference", text)

    # H1: the final hashes agree between the two glue legs.
    if all(name in outputs for name in GLUE_LEGS):
        finals = []
        for name in GLUE_LEGS:
            pairs = {parts[2]: parts[3] for parts in fields(outputs[name], "summary", "final") if len(parts) > 3}
            finals.append({k: v for k, v in pairs.items() if k.startswith("hash of")})
            for key, value in sorted(finals[-1].items()):
                line("record", "final", name, key, value)
        check("H1", len(finals[0]) == 3 and finals[0] == finals[1], "final_hashes_equal")

    # X1: frames 1 and 2 as the native leg wrote them, frame 3 not.
    if "one_flag" in manifests and native is not None:
        altered = manifests["one_flag"]
        early = frame_files(native, 1) + frame_files(native, 2)
        unequal = [n for n in early if altered.get(n) != native[n]]
        check("X1", bool(early) and not unequal, "frames_1_and_2_equal_native", len(early), *unequal[:5])
        third = "iter_3/iter_3_1.vtu"
        check("X1", third in altered and third in native and altered[third] != native[third], "frame_3_differs", third)
        for key in ("nelem_before_the_altered_adapt", "nelem_after_the_altered_adapt", "altered_element"):
            for parts in fields(outputs["one_flag"], "record", key):
                line("record", "one_flag", *parts[1:])

    line("result", "replay", "OK" if failed == 0 else "FAIL", failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

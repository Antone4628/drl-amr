"""The bridge's regression in three tiers, as one command.

    conda activate rl-amr
    python ~/projects/drl-amr/tools/jexpresso/bridge_regression.py --tier whole

The tiers, by what an item changes:

    quick   no production change: the checkpoint, ruff, and the item's own
            probes (named with --groups).
    scoped  a glue or adapter change away from the loop: quick, with B1.1's
            two processes, the internals count, the replay, the harness with
            dry_run offered, tests/jexpresso and the probes of the files
            touched (--touched, and --verbs or --groups to narrow or add).
            The suite runs if Python under drl-amr changed.
    whole   a phase close, a rebase, an environment rebuild or a change to the
            glue's loop: every row of the table.

Every process runs in a scratch directory of its own with `meshes` linked in.
B1.1's two processes run first, alone, since the first load after a change to
the glue rebuilds its cache. A control finishes before the probes it pins. The
suite runs alone after the pool, and the cost processes of B4.2 and B7.3, the
only ones that judge times, run after it, one at a time. The checkpoint is
read last.

The run writes one summary, `00_summary.txt`, a line as each process ends and
the comparisons against the evidence directories at the end. Its last line is
`regression <tier> OK 0` or `regression <tier> FAIL <n>`. A line is written to
`00_heartbeat.txt` every minute, so a sleep shows as a gap. The script holds
its own `caffeinate -is` for as long as it runs: that keeps the Mac from idle
sleep on AC power with the lid open, and does nothing for a closed lid.

An item adds its own rows to `table()` and its comparisons to `comparisons()`
in the commit that builds it. The commands are those of the run recipes
(§8.36 and §8.37 in JEXPRESSO_RUN_RECIPES_BRIDGE_B5.md), row for row, with
the items since: B6.1's control and four processes (the group b61), B6.2's
(the group b62), B6.3's (the group b63), B6.4's, with one process on a case
that has no exact solution (the group b64), B6.5's control and four
processes, which make an interval fail on purpose (the group b65),
B7.1's control and four processes, which reset the bridge's case with nine
sets of its initial-condition parameters (the group b71), B7.2's control
and four processes, which reset it at a uniform level (the group b72), and
B7.3's four processes, which run each episode again in one process and
compare the two by bits (the group b73), with its two cost processes, which
time a reset at each level (the group b73c), and B7.4's control, which sets
the field a reset leaves beside the exact solution at time 0 (the group b74),
and B8.1's control and four processes, which start runs with output off and
set them beside runs with output on (the group b81), and B8.2's four
processes, which ask for frames on demand and read them (the group b82),
and B9.1's three rows, which run the harness's ten scripts on the mock and
on Jexpresso by one command each and compare the two directories with diff
(the group b91), and B9.2's five rows, which drive a full advection run
through the contract with a threshold policy in two arms and score its frames
beside the native in-solve run's (the group b92). Its two arm rows print
wall-clock times that nothing judges, and they run one at a time with the
cost processes so that the times are not shared with the pool. B9.3's four
rows time the adapter's verbs on uniform meshes, on a first and a second visit
of a mesh and over six whole episodes, and print the costs beside the model of
B0.6 (the group b93). Its table row judges a warm round against that model, so
its three timed rows also run one at a time with the cost processes.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HOME = Path.home()
D = Path(__file__).resolve().parents[2]
C = HOME / "projects/Jexpresso"
J = HOME / ".julia/juliaup/julia-1.11.9+0.aarch64.apple.darwin14/Julia-1.11.app/Contents/Resources/julia/bin/julia"
TOOLS = D / "tools/jexpresso"
E = TOOLS / "juliacall_env"
Q, P2, P3, P4, P5, P6, P7, P8, P9 = (TOOLS / f"bridge_b{n}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 9))
G = D / "backends/jexpresso"
M = HOME / "projects/JexpressoMeshes/meshes"
K = TOOLS / "cases"
B = K / "advection2d_dg_insolve_native"
W = "./meshes/gmsh_grids/gate2d_4x4_channel_native.msh"
T = D / "tests/tools/test_scripted_harness.py"
EV = HOME / "projects/jx/evidence"
V31 = EV / "2026-12-11_b31_apply_marks"
V32 = EV / "2026-12-11_b32_adapt_report"
V33 = EV / "2026-12-13_b33_harness"
V34 = EV / "2026-12-13_b34_rounds"
V41 = EV / "2026-12-13_b41_dry_run"
V51 = EV / "2026-12-14_b51_compute_error"
V52 = EV / "2026-12-15_b52_indicators"
V53 = EV / "2026-12-15_b53_checks"
V61 = EV / "2026-12-16_b61_advance"
V62 = EV / "2026-12-16_b62_accumulate"
V63 = EV / "2026-12-17_b63_mass"
V64 = EV / "2026-12-18_b64_true_error"
V65 = EV / "2026-12-21_b65_failure"
V71 = EV / "2026-12-22_b71_parameters"
V72 = EV / "2026-12-23_b72_initial_level"
V73 = EV / "2026-12-25_b73_reentry"
V74 = EV / "2026-12-25_b74_periodic_ic"
V81 = EV / "2026-12-26_b81_output_control"
V82 = EV / "2026-12-27_b82_snapshot"
COMPILED = HOME / ".julia/compiled/v1.11/Jexpresso"
PIN_PAIR = "0w0vX_BBDxZ"
LP = f"@:{E}:{G}:@stdlib"
PY = sys.executable
OVERLAP = TOOLS / "bridge_b0/manifest_overlap.py"

JC6 = (
    ("PYTHON_JULIACALL_EXE", str(J)),
    ("PYTHON_JULIACALL_PROJECT", str(C)),
    ("JULIA_LOAD_PATH", LP),
    ("JULIA_CONDAPKG_BACKEND", "Null"),
    ("PYTHON_JULIACALL_STARTUP_FILE", "no"),
    ("PYTHON_JULIACALL_THREADS", "1"),
)
JC = JC6 + (("OPENBLAS_NUM_THREADS", "1"), ("PYTHONPATH", str(D)))
BLAS = (("OPENBLAS_NUM_THREADS", "1"),)
GLUE = (("JULIA_LOAD_PATH", LP),)
T2 = (("INSOLVE_TEND", "2.0"),)

# What the recipes' `unset` line clears, with any probe variable (B31_MESH and the like).
UNSET = (
    "INSOLVE_TEND INSOLVE_DT_OUT INSOLVE_SCRIPT WALL_MESH WALL_PREADAPT WALL_LAMR WALL_STATIC WALL_GRID_ONLY "
    "BRIDGE_MESH JEXPRESSO_GLUE_UNVERIFIED"
).split()
PROBE_VARIABLE = re.compile(r"^B\d\d_")

CTL51 = (
    r"^(check|record|fact|layout|arrive|crossed|value|again|order|reduce|numpy|round|kept|hold|cache|refuse|time"
    r"|refused|sequence_done|exit)|ERROR|signal"
)
CTL52 = (
    r"^(check|record|fact|basis|solver|census|value|numpy|closed|noise|peak|touch|lengths|round|kept|hold|time"
    r"|refused|sequence_done|exit)|ERROR|signal"
)
CTL61 = r"^(expect|fact|solve|read|kept|loop|round|record|result|refused|sequence_done|exit)|ERROR|signal"
CTL62 = (
    r"^(expect|fact|solve|sample|acc|bounds|time|cost|kept|joined|round|record|result|refused|sequence_done|exit)"
    r"|ERROR|signal"
)
CTL63 = (
    r"^(expect|fact|mass|field|drift|hand|kept|round|time|record|result|refused|sequence_done|exit)|ERROR|signal"
)
CTL64 = (
    r"^(expect|fact|ic|image|quad|nodal|bracket|series|acc|te|round|tail|kept|hand|time|record|result|refused"
    r"|sequence_done|exit)|ERROR|signal"
)
CTL65 = r"^(expect|fact|case|registry|mass|python|kept|record|result|refused|sequence_done|exit)|ERROR|signal"
CTL71 = r"^(expect|fact|pulse|mass|solve|te|key|moved|record|result|refused|sequence_done|exit)|ERROR|signal"
CTL72 = r"^(expect|fact|base|field|same|mass|solve|te|m3|record|result|refused|sequence_done|exit)|ERROR|signal"
CTL74 = r"^(expect|fact|walk|record|result|refused|sequence_done|exit)|ERROR|signal"
CTL81 = r"^(expect|fact|stage|interval|frame|record|result|refused|sequence_done|exit)|ERROR|signal"
CHECKPOINT = (
    f"shasum -a 256 {C}/Project.toml {C}/Manifest.toml {C}/LocalPreferences.toml; "
    f"git -C {C} rev-parse --short=9 HEAD; git -C {C} status --short; "
    f"ls -l {COMPILED}; shasum -a 256 {COMPILED}/*.dylib"
)
STAGES = ("alone", "pool", "solo", "quiet", "last")


@dataclass(frozen=True)
class Row:
    """One process: where it runs, with what, after what, and how it is read."""

    name: str
    group: str
    host: str  # "jl", "py", "ctl" or "tool"
    argv: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()
    after: tuple[str, ...] = ()
    stage: str = "pool"
    in_repo: bool = False  # run in drl-amr, not in a scratch directory
    lines: str = ""  # a control's lines file: the pattern its lines are kept by
    tail: int = 0  # lines of the output's end copied into the summary
    checks: int = -1  # the check count declared for it, where one is on record
    timeout: float = 3600.0


@dataclass(frozen=True)
class Compare:
    """A row's lines of some kinds against an evidence file's."""

    row: str
    kinds: tuple[str, ...]
    reference: Path


@dataclass(frozen=True)
class Leaves:
    """The sums of a harness's leaf files against B3.3's."""

    name: str
    rows: tuple[str, ...]
    folders: tuple[str, ...]
    reference: Path


def jl(name, group, script, env=(), after=(), stage="pool", args=(), glue=True, blas=True, checks=-1):
    """A plain-Julia process on Jexpresso's project."""
    whole = (BLAS if blas else ()) + tuple(env) + (GLUE if glue else ())
    argv = (str(J), "--startup-file=no", f"--project={C}", str(script), *args)
    return Row(name, group, "jl", argv, whole, tuple(after), stage, checks=checks)


def py(name, group, script, args, env=(), after=(), stage="pool", host="py", base=JC, lines="", checks=-1):
    """A Python process that hosts Julia through juliacall."""
    argv = (PY, str(script), *(str(a) for a in args))
    return Row(name, group, host, argv, base + tuple(env), tuple(after), stage, lines=lines, checks=checks)


def tool(name, argv, stage="pool", tail=0, timeout=3600.0, in_repo=True):
    """A check with no solver of its own: a count, a lint, a test run."""
    argv = tuple(str(a) for a in argv)
    return Row(name, name, "tool", argv, stage=stage, in_repo=in_repo, tail=tail, timeout=timeout)


def table() -> list[Row]:
    """Every process of the whole regression, in the recipes' order."""
    rows = [
        jl("b11_jl", "b11", Q / "b11_glue.jl", stage="alone", blas=False),
        py("b11_py", "b11", Q / "b11_glue.py", ("--julia-file", Q / "b11_glue.jl"), stage="alone", base=JC6),
        jl("b13_ctl", "b13", Q / "b13_control.jl", T2, args=("AdvDiff", "advection2d_dg_insolve_native"), glue=False),
        jl(
            "b13_loop",
            "b13",
            Q / "b13_loop.jl",
            T2
            + (("B13_MODE", "steps"), ("B13_CASE_DIR", str(B)), ("B13_CONTROL_MESH_LOG", "{scratch:b13_ctl}/mesh.log")),
            after=("b13_ctl",),
        ),
        jl("b21_jl", "b21", P2 / "b21_state.jl", T2 + (("B21_MODE", "steps"), ("B21_CASE_DIR", str(B)))),
        py("b21_py", "b21", P2 / "b21_state.py", ("--julia-file", P2 / "b21_state.jl", "--case-dir", B), T2),
    ]
    walled = (("WALL_PREADAPT", "corner_ll"),)
    for tag, stem in (("b22", "b22_neighbors"), ("b23", "b23_family")):
        number = tag.upper()
        for mesh, extra in (("replay", ()), ("walled", walled), ("channel", walled + (("WALL_MESH", W),))):
            env = T2 + extra + ((f"{number}_MODE", "steps"), (f"{number}_MESH", mesh), (f"{number}_CASES", str(K)))
            rows.append(jl(f"{tag}_{mesh}", tag, P2 / f"{stem}.jl", env))
        args = ("--julia-file", P2 / f"{stem}.jl", "--cases", K, "--mesh", "l2")
        rows.append(py(f"{tag}_l2", tag, P2 / f"{stem}.py", args, (("INSOLVE_TEND", "3"), ("INSOLVE_SCRIPT", "1"))))
    three = (
        ("b24", P2, "b24_reset.jl", "b24_adapter.py"),
        ("b31", P3, "b31_marks.jl", "b31_adapter.py"),
        ("b32", P3, "b32_report.jl", "b32_adapter.py"),
    )
    for tag, folder, julia, adapter in three:
        number = tag.upper()
        for mesh in ("periodic", "walled", "channel"):
            env = ((f"{number}_MESH", mesh), (f"{number}_CASES", str(K)))
            rows.append(jl(f"{tag}_jl_{mesh}", tag, folder / julia, env))
            args = ("--julia-file", folder / julia, "--cases", K, "--mesh", mesh)
            rows.append(py(f"{tag}_py_{mesh}", tag, folder / adapter, args))
    dry = P4 / "b41_dry_run.jl"
    controls34 = {"periodic": V34 / "20_ctl_periodic_lines.txt", "walled": V34 / "21_ctl_walled_lines.txt"}
    controls52 = {"periodic": V52 / "22_ctl_periodic_lines.txt", "walled": V52 / "23_ctl_walled_lines.txt"}
    meshes = ("periodic", "walled")
    for mesh in meshes:
        args = ("--mesh", mesh, "--cases", K, "--pins", T, "--out", f"{{out}}/r_harness_{mesh}")
        rows.append(py(f"b33_{mesh}", "b33", P3 / "b33_harness.py", args))
    for mesh in meshes:
        args = ("--mesh", mesh, "--cases", K, "--control", controls34[mesh])
        rows.append(py(f"b34_{mesh}", "b34", P3 / "b34_rounds.py", args))
    for mesh in meshes:
        rows.append(jl(f"b41_jl_{mesh}", "b41", dry, (("B41_MESH", mesh), ("B41_CASES", str(K)))))
        args = ("--julia-file", dry, "--cases", K, "--mesh", mesh)
        rows.append(py(f"b41_py_{mesh}", "b41", P4 / "b41_adapter.py", args))
    for mesh in meshes:
        args = ("--mesh", mesh, "--julia-file", dry, "--cases", K, "--pins", T, "--out", f"{{out}}/r_harness42_{mesh}")
        rows.append(py(f"b42h_{mesh}", "b42h", P4 / "b42_harness.py", args))
    for mesh in meshes:
        rows.append(py(f"b42c_{mesh}", "b42c", P4 / "b42_cost.py", ("--mesh", mesh, "--cases", K), stage="quiet"))
    for tag, pattern, counts in (("b51", CTL51, (112, 151)), ("b52", CTL52, (90, 130))):
        number = tag.upper()
        probe = P5 / f"{tag}_error.jl"
        for mesh in meshes:
            control = f"{tag}_ctl_{mesh}"
            args = ("--mesh", mesh, "--julia-file", dry, "--cases", K)
            rows.append(py(control, tag, P5 / f"{tag}_controls.py", args, host="ctl", lines=pattern))
            pinned = f"{{lines:{control}}}"
            env = ((f"{number}_MESH", mesh), (f"{number}_CASES", str(K)), (f"{number}_CONTROL", pinned))
            rows.append(jl(f"{tag}_jl_{mesh}", tag, probe, env, after=(control,), checks=counts[0]))
            args = ("--mesh", mesh, "--julia-file", probe, "--cases", K, "--control", pinned, "--pins", T)
            rows.append(py(f"{tag}_py_{mesh}", tag, P5 / f"{tag}_adapter.py", args, after=(control,), checks=counts[1]))
    rows.append(Row("b53_ctl", "b53", "ctl", (PY, str(P5 / "b53_controls.py"))))
    for mesh in meshes:
        env = (("B53_MESH", mesh), ("B53_CASES", str(K)), ("B53_CONTROL", str(controls52[mesh])))
        rows.append(jl(f"b53_chk_{mesh}", "b53", P5 / "b53_checks.jl", env, after=("b53_ctl",), checks=49))
    for mesh, counts in (("periodic", (53, 58)), ("walled", (45, 50))):
        control = f"b61_ctl_{mesh}"
        rows.append(py(control, "b61", P6 / "b61_controls.py", ("--mesh", mesh, "--cases", K), host="ctl", lines=CTL61))
        pinned = f"{{lines:{control}}}"
        env = (("B61_MESH", mesh), ("B61_CASES", str(K)), ("B61_CONTROL", pinned))
        rows.append(jl(f"b61_jl_{mesh}", "b61", P6 / "b61_step.jl", env, after=(control,), checks=counts[0]))
        args = ("--mesh", mesh, "--julia-file", P6 / "b61_step.jl", "--cases", K, "--control", pinned)
        rows.append(py(f"b61_py_{mesh}", "b61", P6 / "b61_adapter.py", args, after=(control,), checks=counts[1]))
    for mesh, number, counts in (("periodic", 20, (211, 208)), ("walled", 21, (186, 183))):
        control = f"b62_ctl_{mesh}"
        rows.append(py(control, "b62", P6 / "b62_controls.py", ("--mesh", mesh, "--cases", K), host="ctl", lines=CTL62))
        pinned, b61 = f"{{lines:{control}}}", str(V61 / f"{number}_ctl_{mesh}_lines.txt")
        env = (("B62_MESH", mesh), ("B62_CASES", str(K)), ("B62_CONTROL", pinned), ("B62_B61", b61))
        rows.append(jl(f"b62_jl_{mesh}", "b62", P6 / "b62_accumulate.jl", env, after=(control,), checks=counts[0]))
        args = ("--mesh", mesh, "--julia-file", P6 / "b62_accumulate.jl", "--cases", K)
        args += ("--control", pinned, "--b61", b61)
        rows.append(py(f"b62_py_{mesh}", "b62", P6 / "b62_adapter.py", args, after=(control,), checks=counts[1]))
    for mesh, number, counts in (("periodic", 20, (144, 161)), ("walled", 21, (102, 119))):
        control = f"b63_ctl_{mesh}"
        rows.append(py(control, "b63", P6 / "b63_controls.py", ("--mesh", mesh, "--cases", K), host="ctl", lines=CTL63))
        pinned = f"{{lines:{control}}}"
        b62, b61 = (str(folder / f"{number}_ctl_{mesh}_lines.txt") for folder in (V62, V61))
        env = (("B63_MESH", mesh), ("B63_CASES", str(K)), ("B63_CONTROL", pinned), ("B63_B62", b62), ("B63_B61", b61))
        rows.append(jl(f"b63_jl_{mesh}", "b63", P6 / "b63_mass.jl", env, after=(control,), checks=counts[0]))
        args = ("--mesh", mesh, "--julia-file", P6 / "b63_mass.jl", "--cases", K)
        args += ("--control", pinned, "--b62", b62, "--b61", b61)
        rows.append(py(f"b63_py_{mesh}", "b63", P6 / "b63_adapter.py", args, after=(control,), checks=counts[1]))
    for mesh, number, counts in (("periodic", 20, (212, 202)), ("walled", 21, (191, 180))):
        control = f"b64_ctl_{mesh}"
        rows.append(py(control, "b64", P6 / "b64_controls.py", ("--mesh", mesh, "--cases", K), host="ctl", lines=CTL64))
        pinned = f"{{lines:{control}}}"
        b62, b61 = (str(folder / f"{number}_ctl_{mesh}_lines.txt") for folder in (V62, V61))
        env = (("B64_MESH", mesh), ("B64_CASES", str(K)), ("B64_CONTROL", pinned), ("B64_B62", b62), ("B64_B61", b61))
        rows.append(jl(f"b64_jl_{mesh}", "b64", P6 / "b64_exact.jl", env, after=(control,), checks=counts[0]))
        args = ("--mesh", mesh, "--julia-file", P6 / "b64_exact.jl", "--cases", K)
        args += ("--control", pinned, "--b62", b62, "--b61", b61)
        rows.append(py(f"b64_py_{mesh}", "b64", P6 / "b64_adapter.py", args, after=(control,), checks=counts[1]))
    b62, b61 = (str(folder / "20_ctl_periodic_lines.txt") for folder in (V62, V61))
    env = (("B64_MODE", "none"), ("B64_MESH", "periodic"), ("B64_CASES", str(K)), ("B64_CASE_DIR", str(B)))
    rows.append(jl("b64_none", "b64", P6 / "b64_exact.jl", env + (("B64_B62", b62), ("B64_B61", b61)), checks=4))
    for mesh, number, counts in (("periodic", 20, (154, 167)), ("walled", 21, (141, 154))):
        control = f"b65_ctl_{mesh}"
        rows.append(py(control, "b65", P6 / "b65_controls.py", ("--mesh", mesh, "--cases", K), host="ctl", lines=CTL65))
        b62, b61 = (str(folder / f"{number}_ctl_{mesh}_lines.txt") for folder in (V62, V61))
        env = (("B65_MESH", mesh), ("B65_CASES", str(K)), ("B65_B62", b62), ("B65_B61", b61))
        rows.append(jl(f"b65_jl_{mesh}", "b65", P6 / "b65_failure.jl", env, checks=counts[0]))
        args = ("--mesh", mesh, "--julia-file", P6 / "b65_failure.jl", "--cases", K, "--b62", b62, "--b61", b61)
        rows.append(py(f"b65_py_{mesh}", "b65", P6 / "b65_adapter.py", args, checks=counts[1]))
    for mesh in meshes:
        control = f"b71_ctl_{mesh}"
        rows.append(py(control, "b71", P7 / "b71_controls.py", ("--mesh", mesh, "--cases", K), host="ctl", lines=CTL71))
        pinned = f"{{lines:{control}}}"
        env = (("B71_MESH", mesh), ("B71_CASES", str(K)), ("B71_CONTROL", pinned))
        rows.append(jl(f"b71_jl_{mesh}", "b71", P7 / "b71_reset.jl", env, after=(control,), checks=66))
        args = ("--mesh", mesh, "--julia-file", P7 / "b71_reset.jl", "--cases", K, "--control", pinned)
        rows.append(py(f"b71_py_{mesh}", "b71", P7 / "b71_adapter.py", args, after=(control,), checks=59))
    for mesh in meshes:
        control = f"b72_ctl_{mesh}"
        rows.append(py(control, "b72", P7 / "b72_controls.py", ("--mesh", mesh, "--cases", K), host="ctl", lines=CTL72))
        pinned = f"{{lines:{control}}}"
        env = (("B72_MESH", mesh), ("B72_CASES", str(K)), ("B72_CONTROL", pinned))
        rows.append(jl(f"b72_jl_{mesh}", "b72", P7 / "b72_level.jl", env, after=(control,), checks=110))
        args = ("--mesh", mesh, "--julia-file", P7 / "b72_level.jl", "--cases", K, "--control", pinned)
        rows.append(py(f"b72_py_{mesh}", "b72", P7 / "b72_adapter.py", args, after=(control,), checks=116))
    for mesh, number in (("periodic", 20), ("walled", 21)):
        b71, b72 = (str(folder / f"{number}_ctl_{mesh}_lines.txt") for folder in (V71, V72))
        env = (("B73_MESH", mesh), ("B73_CASES", str(K)), ("B73_B71", b71), ("B73_B72", b72))
        rows.append(jl(f"b73_jl_{mesh}", "b73", P7 / "b73_reentry.jl", env, checks=153))
        args = ("--mesh", mesh, "--julia-file", P7 / "b73_reentry.jl", "--cases", K, "--b71", b71, "--b72", b72)
        rows.append(py(f"b73_py_{mesh}", "b73", P7 / "b73_adapter.py", args, checks=202))
    for mesh in meshes:
        args = ("--mesh", mesh, "--cases", K)
        rows.append(py(f"b73c_{mesh}", "b73c", P7 / "b73_cost.py", args, stage="quiet", checks=48))
    for mesh in meshes:
        args = ("--mesh", mesh, "--stage", "after", "--cases", K)
        args += ("--b72-walled", V72 / "21_ctl_walled_lines.txt")
        rows.append(py(f"b74_ctl_{mesh}", "b74", P7 / "b74_controls.py", args, host="ctl", lines=CTL74))
    for mesh, number in (("periodic", 20), ("walled", 21)):
        control = f"b81_ctl_{mesh}"
        args = ("--mesh", mesh, "--stage", "after", "--cases", K)
        rows.append(py(control, "b81", P8 / "b81_controls.py", args, host="ctl", lines=CTL81))
        pinned = f"{{lines:{control}}}"
        b71, b72 = (str(folder / f"{number}_ctl_{mesh}_lines.txt") for folder in (V71, V72))
        env = (("B81_MESH", mesh), ("B81_CASES", str(K)), ("B81_CONTROL", pinned))
        rows.append(jl(f"b81_jl_{mesh}", "b81", P8 / "b81_output.jl", env, after=(control,), checks=54))
        args = ("--mesh", mesh, "--cases", K, "--control", pinned, "--b71", b71, "--b72", b72)
        rows.append(py(f"b81_py_{mesh}", "b81", P8 / "b81_adapter.py", args, after=(control,), checks=37))
    for mesh, number in (("periodic", 20), ("walled", 21)):
        # B8.1's banked control lines pin the intervals, so these rows wait on no control of this run.
        b71, b72, b81 = (str(folder / f"{number}_ctl_{mesh}_lines.txt") for folder in (V71, V72, V81))
        env = (("B82_MESH", mesh), ("B82_CASES", str(K)), ("B82_CONTROL", b81))
        rows.append(jl(f"b82_jl_{mesh}", "b82", P8 / "b82_snapshot.jl", env, checks=31))
        args = ("--mesh", mesh, "--cases", K, "--b71", b71, "--b72", b72)
        rows.append(py(f"b82_py_{mesh}", "b82", P8 / "b82_adapter.py", args, checks=51))
    # B9.1: the tool sets juliacall's variables for its own two children, so its rows take none from here.
    harness91 = str(P9 / "b91_harness.py")
    mock91, live91 = "{out}/r_b91_mock", "{out}/r_b91_jexpresso"
    rows += [
        Row("b91_mock", "b91", "tool", (PY, harness91, "--backend", "mock", "--out", mock91), checks=21),
        Row("b91_jexpresso", "b91", "py", (PY, harness91, "--backend", "jexpresso", "--out", live91), checks=27),
        Row(
            "b91_diff",
            "b91",
            "tool",
            (PY, harness91, "--diff", mock91, live91),
            after=("b91_mock", "b91_jexpresso"),
            checks=13,
        ),
    ]
    # B9.2: a control, two arms and the native run's scores, then a row that reads those four outputs.
    deploy92 = P9 / "b92_deploy.py"
    outputs92 = ("--ctl", "{out}/b92_ctl.txt", "--arm-a", "{out}/b92_arm_a.txt", "--arm-b", "{out}/b92_arm_b.txt")
    outputs92 += ("--native-out", "{out}/b92_native.txt")
    # A row's output is past a megabyte of the solver's own lines, so the tool's lines are kept beside it.
    kept92 = r"^(check|record|peak|drop|score|time|interval|result)\t"
    rows += [
        py("b92_ctl", "b92", deploy92, ("--form", "control"), lines=kept92, checks=7),
        py("b92_arm_a", "b92", deploy92, ("--form", "arm", "--arm", "a"), stage="quiet", lines=kept92, checks=9),
        py("b92_arm_b", "b92", deploy92, ("--form", "arm", "--arm", "b"), stage="quiet", lines=kept92, checks=9),
        Row("b92_native", "b92", "tool", (PY, str(deploy92), "--form", "native"), checks=4),
        Row(
            "b92_judge",
            "b92",
            "tool",
            (PY, str(deploy92), "--form", "judge", *outputs92),
            after=("b92_ctl", "b92_arm_a", "b92_arm_b", "b92_native"),
            stage="last",
            checks=5,
        ),
    ]
    # B9.3: three forms that time the adapter's verbs, one at a time, then a row that reads their outputs.
    throughput93 = P9 / "b93_throughput.py"
    kept93 = r"^(check|record|control|round|step|micro|visit|verdict|episode|interval|cost|census|result)\t"
    outputs93 = ("--ladder", "{out}/b93_ladder.txt", "--visit", "{out}/b93_visit.txt")
    outputs93 += ("--episodes", "{out}/b93_episodes.txt")
    rows += [
        py("b93_ladder", "b93", throughput93, ("--form", "ladder"), stage="quiet", lines=kept93, checks=6),
        py("b93_visit", "b93", throughput93, ("--form", "visit"), stage="quiet", lines=kept93, checks=6),
        py("b93_episodes", "b93", throughput93, ("--form", "episodes"), stage="quiet", lines=kept93, checks=8),
        Row(
            "b93_table",
            "b93",
            "tool",
            (PY, str(throughput93), "--form", "table", *outputs93),
            after=("b93_ladder", "b93_visit", "b93_episodes"),
            stage="last",
            checks=4,
        ),
    ]
    lint = ["backends/jexpresso", "tests/jexpresso", "tools/jexpresso/bridge_regression.py"]
    lint += sorted(f"tools/jexpresso/{p.name}" for p in TOOLS.glob("bridge_b[2-9]") if p.is_dir())
    rows += [
        tool("replay", (PY, TOOLS / "replay/replay_regression.py", "--out", "{out}/replay"), tail=3, timeout=7200.0),
        tool("internals", (PY, Q / "b12_internals.py", G / "JexpressoGlue/src"), tail=4),
        tool("overlap", (PY, OVERLAP, C / "Manifest.toml", E / "Manifest.toml"), tail=2),
        tool("ruff", ("ruff", "check", *lint), tail=3),
        tool("tests", (PY, "-m", "pytest", "tests/jexpresso", "-q"), tail=2),
        tool("suite", (PY, "-m", "pytest", "-q"), stage="solo", tail=3, timeout=5400.0),
        tool("checkpoint", ("/bin/sh", "-c", CHECKPOINT), stage="last"),
    ]
    return rows


def comparisons() -> tuple[list[Compare], list[Leaves]]:
    """What is compared with which evidence file, as the recipes' summary compares it."""
    state, both, three = ("state",), ("state", "report"), ("state", "report", "dry")
    out = [Compare("b21_jl", state, V31 / "64_b21_julia.txt"), Compare("b21_py", state, V31 / "65_b21_python.txt")]
    for number, tag in ((66, "b22"), (70, "b23")):
        for offset, mesh in enumerate(("replay", "walled", "channel", "l2")):
            out.append(Compare(f"{tag}_{mesh}", state, V31 / f"{number + offset}_{tag}_{mesh}.txt"))
    for jn, pn, mesh in ((50, 54, "periodic"), (51, 55, "walled"), (52, 56, "channel")):
        out += [
            Compare(f"b24_jl_{mesh}", state, V31 / f"74_b24_julia_{mesh}.txt"),
            Compare(f"b24_py_{mesh}", state, V31 / f"75_b24_python_{mesh}.txt"),
            Compare(f"b31_jl_{mesh}", state, V31 / f"{jn}_marks_julia_{mesh}.txt"),
            Compare(f"b31_py_{mesh}", state, V31 / f"{pn}_adapter_{mesh}.txt"),
            Compare(f"b32_jl_{mesh}", both, V32 / f"{jn}_report_julia_{mesh}.txt"),
            Compare(f"b32_py_{mesh}", both, V32 / f"{pn}_adapter_{mesh}.txt"),
        ]
    for jn, pn, cn52, mesh in ((50, 54, 22, "periodic"), (51, 55, 23, "walled")):
        out += [
            Compare(f"b41_jl_{mesh}", three, V41 / f"{jn}_dry_julia_{mesh}.txt"),
            Compare(f"b41_py_{mesh}", three, V41 / f"{pn}_adapter_{mesh}.txt"),
            Compare(f"b51_ctl_{mesh}", ("value",), V51 / f"{cn52 - 2}_ctl_{mesh}_lines.txt"),
            Compare(f"b51_jl_{mesh}", ("error",), V51 / f"{jn}_error_julia_{mesh}.txt"),
            Compare(f"b51_py_{mesh}", ("error",), V51 / f"{pn}_adapter_{mesh}.txt"),
            Compare(f"b52_ctl_{mesh}", ("value",), V52 / f"{cn52}_ctl_{mesh}_lines.txt"),
            Compare(f"b52_jl_{mesh}", ("error",), V52 / f"{jn}_error_julia_{mesh}.txt"),
            Compare(f"b52_py_{mesh}", ("error",), V52 / f"{pn}_adapter_{mesh}.txt"),
        ]
    control61 = ("expect", "loop", "read", "round", "kept")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b61_ctl_{mesh}", control61, V61 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b61_jl_{mesh}", ("interval", "reading"), V61 / f"{jn}_step_julia_{mesh}.txt"),
            Compare(f"b61_py_{mesh}", ("interval", "reading"), V61 / f"{pn}_adapter_{mesh}.txt"),
        ]
    control62 = ("expect\tY", "result", "solve", "sample", "acc", "bounds", "kept", "round", "joined")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b62_ctl_{mesh}", control62, V62 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b62_jl_{mesh}", ("interval", "acc"), V62 / f"{jn}_acc_julia_{mesh}.txt"),
            Compare(f"b62_py_{mesh}", ("interval", "acc"), V62 / f"{pn}_adapter_{mesh}.txt"),
        ]
    control63 = ("expect", "mass", "field", "drift", "hand", "kept", "round")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b63_ctl_{mesh}", control63, V63 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b63_jl_{mesh}", ("interval", "acc", "mass"), V63 / f"{jn}_mass_julia_{mesh}.txt"),
            Compare(f"b63_py_{mesh}", ("interval", "acc", "mass"), V63 / f"{pn}_adapter_{mesh}.txt"),
        ]
    control64 = ("expect", "fact", "ic", "image", "quad", "nodal", "series", "acc", "te", "round", "tail")
    control64 += ("kept", "hand")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b64_ctl_{mesh}", control64, V64 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b64_jl_{mesh}", ("interval", "acc", "true"), V64 / f"{jn}_exact_julia_{mesh}.txt"),
            Compare(f"b64_py_{mesh}", ("interval", "acc", "true"), V64 / f"{pn}_adapter_{mesh}.txt"),
        ]
    control65 = ("expect", "case", "registry", "mass", "python", "kept")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b65_ctl_{mesh}", control65, V65 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b65_jl_{mesh}", ("failure", "interval", "acc"), V65 / f"{jn}_failure_julia_{mesh}.txt"),
            Compare(f"b65_py_{mesh}", ("failure", "interval", "acc"), V65 / f"{pn}_adapter_{mesh}.txt"),
        ]
    control71 = ("expect", "fact", "pulse", "mass", "solve", "te", "key", "moved")
    probe71 = ("reset", "interval", "true", "sign")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b71_ctl_{mesh}", control71, V71 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b71_jl_{mesh}", probe71, V71 / f"{jn}_reset_julia_{mesh}.txt"),
            Compare(f"b71_py_{mesh}", probe71, V71 / f"{pn}_adapter_{mesh}.txt"),
        ]
    control72 = ("expect", "fact", "base", "field", "same", "mass", "solve", "te", "m3")
    probe72 = ("level", "interval", "transfer", "base")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b72_ctl_{mesh}", control72, V72 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b72_jl_{mesh}", probe72, V72 / f"{jn}_level_julia_{mesh}.txt"),
            Compare(f"b72_py_{mesh}", probe72, V72 / f"{pn}_adapter_{mesh}.txt"),
        ]
    probe73 = ("episode", "other")
    for jn, pn, mesh in ((50, 54, "periodic"), (51, 55, "walled")):
        out += [
            Compare(f"b73_jl_{mesh}", probe73, V73 / f"{jn}_reentry_julia_{mesh}.txt"),
            Compare(f"b73_py_{mesh}", probe73, V73 / f"{pn}_adapter_{mesh}.txt"),
        ]
    for cn, mesh in ((20, "periodic"), (21, "walled")):
        out.append(Compare(f"b74_ctl_{mesh}", ("expect", "fact", "walk"), V74 / f"{cn}_ctl_{mesh}_lines.txt"))
    control81 = ("expect", "stage", "interval", "frame")
    for jn, pn, cn, mesh in ((50, 54, 20, "periodic"), (51, 55, 21, "walled")):
        out += [
            Compare(f"b81_ctl_{mesh}", control81, V81 / f"{cn}_ctl_{mesh}_lines.txt"),
            Compare(f"b81_jl_{mesh}", ("episode", "pin"), V81 / f"{jn}_output_julia_{mesh}.txt"),
            Compare(f"b81_py_{mesh}", ("walk", "pin"), V81 / f"{pn}_adapter_{mesh}.txt"),
        ]
    for jn, pn, mesh in ((50, 54, "periodic"), (51, 55, "walled")):
        out += [
            Compare(f"b82_jl_{mesh}", ("frame", "pin"), V82 / f"{jn}_snapshot_julia_{mesh}.txt"),
            Compare(f"b82_py_{mesh}", ("frame", "pin"), V82 / f"{pn}_adapter_{mesh}.txt"),
        ]
    sums = V33 / "57_leaf_sums.txt"
    leaves = [
        Leaves("leaf_sums", ("b33_periodic", "b33_walled"), ("r_harness_periodic", "r_harness_walled"), sums),
        Leaves("leaf_sums_b42", ("b42h_periodic", "b42h_walled"), ("r_harness42_periodic", "r_harness42_walled"), sums),
    ]
    return out, leaves


# The scoped tier: the groups whose probes read a file of the glue or the adapter.
FILE_GROUPS = {
    "JexpressoGlue.jl": ("b11",),
    "case.jl": ("b11", "b24"),
    "state.jl": ("b21", "b22", "b23", "b24"),
    "report.jl": ("b32", "b34"),
    "error.jl": ("b51", "b52", "b53"),
}
VERB_GROUPS = {
    "reset": "b24", "apply_marks": "b31", "dry_run": "b41", "compute_error": "b51", "step_interval": "b61",
}
WHOLE_ONLY = ("loop.jl", "verified.jl")
ADAPTER = ("backend.py", "session.py")
SCOPED_ALWAYS = ("b11", "b42h", "replay", "internals", "tests", "ruff", "checkpoint")
QUICK_ALWAYS = ("ruff", "checkpoint")


def select(rows: list[Row], args) -> list[Row]:
    """The rows a tier runs, with the rows they wait on."""
    by_name = {row.name: row for row in rows}
    groups = {row.group for row in rows}
    chosen: set[str] = set()

    def add_groups(names, host=None):
        for group in names:
            if group not in groups:
                raise SystemExit(f"refused: no group {group!r}; --list names them")
            chosen.update(r.name for r in rows if r.group == group and (host is None or r.host == host))

    extra = [g for g in args.groups if g != "none"]
    if args.only:
        missing = [name for name in args.only if name not in by_name]
        if missing:
            raise SystemExit(f"refused: no row named {missing}; --list names them")
        chosen.update(args.only)
    elif args.tier == "whole":
        chosen.update(by_name)
    elif args.tier == "quick":
        add_groups(QUICK_ALWAYS + tuple(extra))
    else:
        add_groups(SCOPED_ALWAYS + tuple(extra))
        verbs = args.verbs or tuple(VERB_GROUPS)
        for name in args.touched:
            if name in WHOLE_ONLY:
                raise SystemExit(f"refused: a change to {name} runs the whole tier")
            if name == "internals.jl":
                if not args.groups:
                    raise SystemExit("refused: internals.jl needs --groups: the groups that call what changed, or none")
            elif name == "verbs.jl":
                add_groups(VERB_GROUPS[v] for v in verbs)
            elif name in ADAPTER:
                add_groups(["b24"] + [VERB_GROUPS[v] for v in verbs], host="py")
                chosen.add("suite")
            elif name in FILE_GROUPS:
                add_groups(FILE_GROUPS[name])
            else:
                raise SystemExit(f"refused: no probes are mapped to {name!r}")
        if args.python_changed:
            chosen.add("suite")
    grew = True
    while grew:  # a probe brings the control it is pinned to
        wanted = {dep for name in chosen for dep in by_name[name].after} - chosen
        chosen |= wanted
        grew = bool(wanted)
    return [row for row in rows if row.name in chosen]


def stamp() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def capture(argv) -> str:
    """A short command's output, or a note that it could not run."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as problem:
        return f"not run ({type(problem).__name__})"
    return (done.stdout + done.stderr).strip()


def base_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in UNSET and not PROBE_VARIABLE.match(k)}


class Run:
    """One run of some rows into one output directory."""

    def __init__(self, out: Path, jobs: int):
        self.out = out
        self.jobs = jobs
        self.scratch = out / "scratch"
        self.summary = out / "00_summary.txt"
        self.heartbeat = out / "00_heartbeat.txt"
        self.failed: list[str] = []
        self.ended: dict[str, int] = {}
        self.beats: list[float] = []

    def say(self, line: str) -> None:
        with self.summary.open("a") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(line, flush=True)

    def fail(self, name: str) -> None:
        if name not in self.failed:
            self.failed.append(name)

    def fill(self, text: str) -> str:
        text = text.replace("{out}", str(self.out))
        text = re.sub(r"\{scratch:(\w+)\}", lambda m: str(self.scratch / m.group(1)), text)
        return re.sub(r"\{lines:(\w+)\}", lambda m: str(self.out / f"{m.group(1)}_lines.txt"), text)

    def command(self, row: Row) -> tuple[list[str], dict[str, str], Path]:
        argv = [self.fill(a) for a in row.argv]
        added = {key: self.fill(value) for key, value in row.env}
        return argv, added, (D if row.in_repo else self.scratch / row.name)

    def start(self, row: Row):
        argv, added, cwd = self.command(row)
        if not row.in_repo:
            cwd.mkdir(parents=True, exist_ok=True)
            link = cwd / "meshes"
            if not link.is_symlink():
                link.symlink_to(M)
        handle = (self.out / f"{row.name}.txt").open("w")
        try:
            env = {**base_env(), **added}
            proc = subprocess.Popen(
                argv, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
            )
        except OSError as problem:
            handle.write(f"could not start: {problem}\n")
            proc = None
        return proc, handle, time.monotonic()

    def end(self, row: Row, proc, handle, began: float, timed_out: bool) -> None:
        handle.close()
        code = 127 if proc is None else proc.returncode
        path = self.out / f"{row.name}.txt"
        with path.open("a") as more:
            if timed_out:
                more.write(f"timed out after {row.timeout:.0f} s\n")
            more.write(f"exit {code}\n")
        text = path.read_text(errors="replace").splitlines()
        if row.lines:
            pinned = [line for line in text if re.search(row.lines, line)]
            (self.out / f"{row.name}_lines.txt").write_text("".join(line + "\n" for line in pinned))
        checks = sum(1 for line in text if line.startswith("check\t"))
        fails = sum(1 for line in text if re.match(r"check\t.*\tFAIL", line))
        marks = [line for line in text if re.match(r"(result|sequence_done|mode_done)", line)]
        good = code == 0 and fails == 0 and not timed_out and row.checks in (-1, checks)
        self.ended[row.name] = code
        if not good:
            self.fail(row.name)
        declared = "" if row.checks < 0 else f" declared {row.checks}"
        verdict = "ok" if good else "FAILED"
        self.say(
            f"== {row.name} {verdict} exit {code} checks {checks}{declared} fail {fails} "
            f"secs {time.monotonic() - began:.0f} | {' | '.join(marks)}"
        )
        for line in text[-(row.tail + 1) : -1] if row.tail else []:
            self.say(f"   {row.name}: {line}")

    def beat(self, running: list[str]) -> None:
        now = time.time()
        self.beats.append(now)
        with self.heartbeat.open("a") as handle:
            handle.write(f"beat\t{stamp()}\t{now:.0f}\t{' '.join(running)}\n")

    def stage(self, rows: list[Row], width: int) -> None:
        pending = list(rows)
        running: dict[str, tuple] = {}
        last_beat = 0.0
        while pending or running:
            for row in list(pending):
                if len(running) >= width:
                    break
                if all(dep in self.ended for dep in row.after):
                    pending.remove(row)
                    running[row.name] = (row, *self.start(row))
            for name, (row, proc, handle, began) in list(running.items()):
                late = time.monotonic() - began > row.timeout
                if proc is not None and proc.poll() is None and late:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                if proc is None or proc.poll() is not None:
                    del running[name]
                    self.end(row, proc, handle, began, late)
            if pending and not running and not any(all(d in self.ended for d in r.after) for r in pending):
                for row in pending:
                    self.say(f"== {row.name} FAILED never started: it waits on {row.after}")
                    self.fail(row.name)
                return
            if time.monotonic() - last_beat >= 60.0:
                self.beat(sorted(running))
                last_beat = time.monotonic()
            time.sleep(0.5)

    def rows(self, rows: list[Row]) -> None:
        for stage in STAGES:
            mine = [row for row in rows if row.stage == stage]
            if mine:
                self.say(f"-- stage {stage}: {len(mine)} processes, {self.jobs if stage == 'pool' else 1} at a time")
                self.stage(mine, self.jobs if stage == "pool" else 1)


def kept(path: Path, kinds: tuple[str, ...]) -> list[str] | None:
    if not path.is_file():
        return None
    return [line for line in path.read_text(errors="replace").splitlines() if line.startswith(kinds)]


def compare_all(run: Run, ran: set[str]) -> None:
    lines, leaves = comparisons()
    for item in lines:
        if item.row not in ran:
            continue
        old, new = kept(item.reference, item.kinds), kept(run.out / f"{item.row}.txt", item.kinds)
        if old is None:
            verdict = f"FAILED no reference {item.reference}"
        elif not old:
            verdict = f"FAILED the reference holds no {'/'.join(item.kinds)} line"
        else:
            verdict = "0" if old == new else f"FAILED {len(old)} lines in the reference, {len(new or [])} here"
        if verdict != "0":
            run.fail(f"cmp_{item.row}")
        run.say(f"cmp {item.row} {'/'.join(item.kinds)} {verdict}")
    for item in leaves:
        if not set(item.rows) <= ran:
            continue
        files = [p for folder in item.folders for p in sorted((run.out / folder).glob("*.leaves.txt"))]
        new = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
        old = []
        if item.reference.is_file():
            old = [line.split()[0] for line in item.reference.read_text().splitlines() if line.strip()]
        verdict = "0" if old and old == new else f"FAILED {len(old)} sums in the reference, {len(new)} here"
        if verdict != "0" and old and sorted(old) == sorted(new):
            verdict += " (the same sums in another order)"
        if verdict != "0":
            run.fail(item.name)
        run.say(f"cmp {item.name} {verdict}")


def checkpoint_facts(text: str) -> dict[str, object]:
    found = re.findall(r"(?m)^([0-9a-f]{64})\s+\S*?([^/\s]+\.(?:toml|dylib))$", text)
    by_name = {name: digest for digest, name in found}
    return {
        "toml": {n: s for n, s in by_name.items() if n.endswith(".toml")},
        "dylib": {n: s for n, s in by_name.items() if n.endswith(".dylib")},
        "head": re.findall(r"(?m)^[0-9a-f]{9}$", text),
        "status": re.findall(r"(?m)^(?:\?\?|[ MADRCU]{2}) .*$", text),
    }


def judge_checkpoint(run: Run, reference: Path) -> None:
    """The pin's files, commit, tree and cache pair are judged; other cache pairs are declared."""
    if not reference.is_file():
        run.say(f"checkpoint FAILED no reference {reference}")
        run.fail("checkpoint_reference")
        return
    old = checkpoint_facts(reference.read_text(errors="replace"))
    new = checkpoint_facts((run.out / "checkpoint.txt").read_text(errors="replace"))
    for key in ("toml", "head", "status"):
        same = bool(old[key]) and old[key] == new[key]
        run.say(f"checkpoint {key} {'0' if same else 'FAILED differs from the reference, or is empty'}")
        if not same:
            run.fail(f"checkpoint_{key}")
    pin = [n for n in new["dylib"] if n.startswith(PIN_PAIR)]
    same = bool(pin) and all(old["dylib"].get(n) == new["dylib"][n] for n in pin)
    run.say(f"checkpoint pin_pair {PIN_PAIR} {'0' if same else 'FAILED the library sum moved, or the pair is absent'}")
    if not same:
        run.fail("checkpoint_pin_pair")
    for name in sorted(set(old["dylib"]) | set(new["dylib"])):
        if not name.startswith(PIN_PAIR):
            before, after = old["dylib"].get(name), new["dylib"].get(name)
            what = "same" if before == after else "new" if before is None else "gone" if after is None else "rebuilt"
            run.say(f"checkpoint declared {name} {what} (another worktree's cache pair; not judged)")


def describe(rows: list[Row], run: Run) -> None:
    for row in rows:
        argv, added, cwd = run.command(row)
        after = f" after {','.join(row.after)}" if row.after else ""
        print(f"[{row.stage}] {row.name} ({row.group}, {row.host}){after}\n    cd {cwd}")
        print("    " + " ".join(f"{k}={v}" for k, v in added.items()))
        print("    " + " ".join(argv))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", choices=("quick", "scoped", "whole"))
    parser.add_argument("--touched", nargs="*", default=[], help="scoped: the glue or adapter files changed, by name")
    parser.add_argument("--verbs", nargs="*", default=[], choices=tuple(VERB_GROUPS), help="scoped: narrow verbs.jl")
    parser.add_argument("--groups", nargs="*", default=[], help="groups to add: the item's own, or internals.jl's")
    parser.add_argument("--python-changed", action="store_true", help="scoped: run the suite too")
    parser.add_argument("--only", nargs="*", default=[], help="run these rows alone, with the controls they wait on")
    parser.add_argument("--jobs", type=int, default=4, help="processes at a time in the pool")
    parser.add_argument("--out", type=Path, help="a directory that does not exist yet")
    parser.add_argument("--checkpoint-ref", type=Path, default=V53 / "82_checkpoint.txt")
    parser.add_argument("--list", action="store_true", help="name the rows by group and stop")
    parser.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    parser.add_argument("--no-caffeinate", action="store_true")
    parser.add_argument("--any-env", action="store_true", help="run outside the rl-amr conda environment")
    args = parser.parse_args(argv)
    rows = table()
    if args.list:
        for group in dict.fromkeys(row.group for row in rows):
            print(group, " ".join(row.name for row in rows if row.group == group))
        return 0
    if not args.tier and not args.only:
        parser.error("give --tier, or --only with row names")
    label = args.tier or "only"
    chosen = select(rows, args)
    now = datetime.datetime.now()
    out = args.out or HOME / f"projects/jx/sessions/{now:%Y-%m-%d}/regression_{label}_{now:%H%M%S}"
    run = Run(out.expanduser().resolve(), max(1, args.jobs))
    if args.dry_run:
        describe(chosen, run)
        return 0
    if os.environ.get("CONDA_DEFAULT_ENV") != "rl-amr" and not args.any_env:
        raise SystemExit("refused: run `conda activate rl-amr` first, or pass --any-env")
    run.out.mkdir(parents=True)
    keeper = None
    if not args.no_caffeinate:
        try:
            keeper = subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])
        except OSError:
            keeper = None
    began = time.time()
    run.say(f"regression tier={label} jobs={run.jobs} rows={len(chosen)} started={stamp()} out={run.out}")
    head = capture(["git", "-C", str(D), "rev-parse", "--abbrev-ref", "HEAD"])
    tip = capture(["git", "-C", str(D), "rev-parse", "--short", "HEAD"])
    dirty = len(capture(["git", "-C", str(D), "status", "--short"]).splitlines())
    solver = capture(["git", "-C", str(C), "rev-parse", "--short=9", "HEAD"])
    run.say(f"drl-amr {head} {tip}, {dirty} paths not committed; jexpresso {solver}")
    run.say(f"python {PY}")
    time.sleep(1.0)
    asserted = capture(["pmset", "-g", "assertions"]).splitlines()
    held = sum(1 for line in asserted if "caffeinate" in line and "pid" in line)
    run.say(f"caffeinate {'not started' if keeper is None else f'pid {keeper.pid}'}, {held} assertions held")
    run.say("power at the start: " + " ".join(capture(["pmset", "-g", "batt"]).split()))
    run.beat([])
    try:
        run.rows(chosen)
        ran = set(run.ended)
        compare_all(run, ran)
        if "checkpoint" in ran:
            judge_checkpoint(run, args.checkpoint_ref)
    finally:
        run.beat([])
        gaps = [b - a for a, b in zip(run.beats, run.beats[1:], strict=False)]
        widest = max(gaps, default=0.0)
        note = " WARNING: a gap past three minutes, the machine may have slept" if widest > 180.0 else ""
        run.say(f"heartbeat {len(run.beats)} beats, the widest gap {widest:.0f} s{note}")
        run.say("power at the end: " + " ".join(capture(["pmset", "-g", "batt"]).split()))
        run.say(f"ended={stamp()} after {(time.time() - began) / 60.0:.1f} minutes")
        if keeper is not None:
            keeper.terminate()
    never = [row.name for row in chosen if row.name not in run.ended]
    for name in never:
        run.fail(name)
    if run.failed:
        run.say("failed: " + " ".join(run.failed))
    run.say(f"regression {label} {'FAIL' if run.failed else 'OK'} {len(run.failed)}")
    return 1 if run.failed else 0


if __name__ == "__main__":
    sys.exit(main())

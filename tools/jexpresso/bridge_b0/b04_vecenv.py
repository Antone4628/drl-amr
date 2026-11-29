"""Bridge roadmap B0.4: stable-baselines3's SubprocVecEnv holding one Julia runtime per worker.

With the `rl-amr` environment active and the variables of REQUIRED set:

    python b04_vecenv.py --root SCRATCH --label venv_stock --meshes MESHES \
        --case AdvDiff advection2d_dg_insolve_native --reference REFERENCE_DIR
    B04_GUARD=1 python b04_vecenv.py --root SCRATCH --label venv_guard ... the same

The parent imports stable-baselines3, and so torch, and never juliacall. It
builds a SubprocVecEnv of `--n` environments with `start_method="spawn"`. Each
environment's constructor records which of WATCHED its process has imported
already, and in what order, then changes into its own directory
(`ROOT/LABEL/e<k>`, with `meshes` linked in), imports juliacall and loads
Jexpresso. `reset` runs the case once through `Jexpresso.run_case`.

The guard is the block under the imports below: with B04_GUARD=1, a process
that executes this file under the name `__mp_main__` imports juliacall at
once. That is the name a spawned child gives its parent's main file, which it
executes before it unpickles its target, so the guard is meant to put
juliacall ahead of the torch that unpickling SubprocVecEnv's worker function
imports. The parent executes the file as `__main__` and imports no juliacall.

With the guard this file checks signal V1. Without it, what the stock worker
does is recorded and nothing is declared: it imports juliacall after torch
(the order juliacall warns against) and then runs a case.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import threading
import time
from pathlib import Path

from b04_worker import (
    EXPECTED_JULIACALL,
    REQUIRED,
    SNIPPETS_JL,
    Checks,
    episode_dirs,
    frame_count,
    make_worker_dir,
    mpi_dict,
    same_tree,
    say,
)

GUARD = os.environ.get("B04_GUARD") == "1"
WATCHED = ("juliacall", "numpy", "torch", "stable_baselines3", "gymnasium", "juliapkg")

if GUARD and __name__ == "__mp_main__":
    if all(os.environ.get(name) for name in REQUIRED):
        import juliacall  # noqa: F401


def import_order() -> list[str]:
    """Those of WATCHED that are imported, in the order they entered sys.modules."""
    return [name for name in sys.modules if name in WATCHED]


def make_env(index: int, cwd: str, case: tuple[str, str]):
    """Build one environment; called in the worker process."""
    import gymnasium as gym
    import numpy as np

    class CaseEnv(gym.Env):
        """One Julia runtime, one case; `reset` is an episode."""

        def __init__(self) -> None:
            self.found = import_order()
            self.index = index
            self.case = case
            self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(2)
            missing = [name for name in REQUIRED if not os.environ.get(name)]
            if missing:
                raise RuntimeError("refusing to import juliacall; not set: " + ", ".join(missing))
            os.chdir(cwd)
            t0 = time.perf_counter()
            import juliacall

            self.jl = juliacall.Main
            self.jl.seval(f'Base.include(Main, raw"{SNIPPETS_JL}")')
            self.b03 = self.jl.B03
            self.jl.seval("using Jexpresso")
            self.construct_seconds = time.perf_counter() - t0
            self.episode_seconds: list[float] = []

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            t0 = time.perf_counter()
            self.jl.seval(f'Jexpresso.run_case("{self.case[0]}", "{self.case[1]}")')
            self.jl.seval("flush(stdout)")
            self.episode_seconds.append(time.perf_counter() - t0)
            return np.zeros(1, dtype=np.float32), {"episode_seconds": self.episode_seconds[-1]}

        def step(self, action):
            return np.zeros(1, dtype=np.float32), 0.0, False, False, {}

        def report(self) -> dict:
            import juliacall

            return {
                "index": self.index,
                "pid": os.getpid(),
                "cwd": os.getcwd(),
                "found_at_construction": self.found,
                "order_now": import_order(),
                "juliacall_version": juliacall.__version__,
                "juliapkg": "juliapkg" in sys.modules,
                "main_thread": threading.current_thread() is threading.main_thread(),
                "construct_seconds": round(self.construct_seconds, 2),
                "episode_seconds": [round(s, 2) for s in self.episode_seconds],
                "mpi": mpi_dict(self.b03.mpi_text()),
                "add_ok": int(self.b03.add(40, 2)) == 42,
            }

    return CaseEnv()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--meshes", type=Path, required=True)
    parser.add_argument("--case", nargs=2, required=True, metavar=("BENCHMARK", "CASE"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--frames", type=int, default=41)
    args = parser.parse_args(argv)

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        raise SystemExit("the workers would refuse to import juliacall; not set: " + ", ".join(missing))
    root = args.root.resolve()
    rung = root / args.label
    if not root.is_dir() or rung.exists():
        raise SystemExit(f"--root must exist and --label must be new under it: {rung}")
    for place in (root, *root.parents):
        if (place / "Project.toml").exists():
            raise SystemExit(f"--root is inside a Julia project: {place}")
    meshes = args.meshes.resolve()
    reference = args.reference.resolve() if args.reference is not None else None
    case = (args.case[0], args.case[1])

    mode = "vecenv_guard" if GUARD else "vecenv_stock"
    say("mode", mode, "n", args.n, "pid", os.getpid(), "guard", GUARD)
    from stable_baselines3.common.vec_env import SubprocVecEnv

    say("parent_order", *import_order())
    cwds = [make_worker_dir(rung, f"e{k}", meshes) for k in range(args.n)]
    fns = [functools.partial(make_env, k, str(cwds[k]), case) for k in range(args.n)]
    t0 = time.perf_counter()
    venv = SubprocVecEnv(fns, start_method="spawn")
    say("constructed_seconds", f"{time.perf_counter() - t0:.2f}")
    before = venv.env_method("report")
    for report in before:
        say("record", "at_construction", f"e{report['index']}", report)
    t0 = time.perf_counter()
    obs = venv.reset()
    say("reset_seconds", f"{time.perf_counter() - t0:.2f}", "obs_shape", obs.shape)
    after = venv.env_method("report")
    for report in after:
        say("record", "after_reset", f"e{report['index']}", report)
    venv.close()
    say("closed")

    checks = Checks()
    signal = "V1" if GUARD else "stock"
    for report, cwd in zip(after, cwds, strict=True):
        tag = f"e{report['index']}"
        found = report["found_at_construction"]
        first = "juliacall" in found and ("torch" not in found or found.index("juliacall") < found.index("torch"))
        if GUARD:
            checks.check(signal, f"{tag}:juliacall_before_torch", first, found)
        else:
            say("record", signal, f"{tag}:juliacall_before_torch", first, found)
        checks.check(signal, f"{tag}:juliacall_version", report["juliacall_version"] == EXPECTED_JULIACALL)
        checks.check(signal, f"{tag}:juliapkg_never_imported", not report["juliapkg"])
        checks.check(signal, f"{tag}:main_thread", report["main_thread"])
        checks.check(signal, f"{tag}:own_directory", Path(report["cwd"]).resolve() == cwd.resolve(), report["cwd"])
        directories = episode_dirs(cwd, *case)
        checks.check(signal, f"{tag}:directory_count", len(directories) == 1, len(directories))
        for directory in directories:
            frames = frame_count(directory)
            checks.check(signal, f"{tag}:{directory.name}:frames", frames == args.frames, frames)
            if reference is not None:
                same, detail = same_tree(reference, directory)
                checks.check(signal, f"{tag}:{directory.name}:identical", same, detail)
    checks.check(signal, "juliacall_absent_from_parent", "juliacall" not in sys.modules)
    say("parent_order_at_end", *import_order())
    say("result", mode, "OK" if checks.failures == 0 else "FAIL", checks.failures)
    say("mode_done", mode)
    return 0 if checks.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

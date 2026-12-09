"""Bridge B2.2: the glue's ``neighbors`` and ``neighbor_wrap``, from Python.

Starts Julia through juliacall on Jexpresso's own project, includes
``b22_neighbors.jl`` for its reporters, and makes every call of the glue
itself on handles it keeps, the way an adapter will: load, build, start, and
then advance, flags and adapt until the run is finished. The state is read at
the start, after every adapt and after the last segment.

Each reading is handed to the Julia file's reporter, which judges the signals
that live on the Julia side. This script judges the ones that live here:

  S2   a ``contract.state.SolverState`` is constructed from the views, with
       the two neighbor arrays as returned and ``family`` left empty
  V1   ``topology_violations`` returns the one finding an empty family array
       must give, counting the elements in complete families
  N2   the two arrays equal ``b22_geometry.geometric_neighbors`` of the same
       state, which reads no face list
  M1   on copies, one thing altered at a time fires the rule that names it
  F2   the state built at the start is unchanged after the run

``--mesh`` names one of four meshes; the case's own selectors (INSOLVE_TEND,
INSOLVE_SCRIPT, WALL_MESH, WALL_PREADAPT) are the caller's, and the declared
combinations are the ones ``b22_neighbors.jl`` lists. With any other, V1's
counts are printed as ``undeclared`` lines.

The process must run in a directory of its own, outside the clone, with
``meshes`` linked in and with OPENBLAS_NUM_THREADS=1. It refuses to import
juliacall unless the six variables of JEXPRESSO_RUN_RECIPES.md section 8.21
are set, and needs ``drl-amr`` on ``PYTHONPATH`` for the ``contract`` package.

    PYTHONPATH=/path/to/drl-amr python b22_neighbors.py --mesh replay \
        --julia-file /path/to/b22_neighbors.jl --cases /path/to/cases
"""

import argparse
import dataclasses
import os
import sys
import threading
import time

REQUIRED = (
    "PYTHON_JULIACALL_EXE",
    "PYTHON_JULIACALL_PROJECT",
    "JULIA_LOAD_PATH",
    "JULIA_CONDAPKG_BACKEND",
    "PYTHON_JULIACALL_STARTUP_FILE",
    "PYTHON_JULIACALL_THREADS",
)
RECORDED = (
    "OPENBLAS_NUM_THREADS",
    "PYTHON_JULIACALL_HANDLE_SIGNALS",
    "JEXPRESSO_GLUE_UNVERIFIED",
    "INSOLVE_TEND",
    "INSOLVE_SCRIPT",
    "WALL_MESH",
    "WALL_PREADAPT",
)
JULIACALL_VERSION = "0.9.36"
EQUATIONS = "AdvDiff"

# Written here and not read from the glue: the case directory's name, git's
# tree hash of it in drl-amr and git's blob hash of the mesh file.
MESHES = {
    "replay": (
        "advection2d_dg_insolve_native",
        "4d878ee8d4880433418f6ca7766aec9f7b77d04a",
        "79072abf9e7a58d37833bc038737ba9ddb9bf53e",
    ),
    "walled": (
        "advection2d_dg_insolve_walled",
        "79d9f1ce792e1e7ef7110547f06173be278ec85e",
        "0d1ec56bcb456496855d1855a6d19374e0e898af",
    ),
    "channel": (
        "advection2d_dg_insolve_walled",
        "79d9f1ce792e1e7ef7110547f06173be278ec85e",
        "dc462d1d17d2d52794c500a407bdec8823d45c0f",
    ),
    "l2": (
        "advection2d_dg_insolve_l2_native",
        "55cb71e9f55149a38787040b4b10cf0277f7a1b7",
        "e1bdda5ee95f839b972b6fce3cadaa5732112149",
    ),
}

# By declared run: the elements in complete families at the start and after
# each adapt, which is what the one predicted finding counts. The reading
# after the last segment is on the last adapt's mesh. The full-length list is
# the control's (30_replay_digest.txt, B2.2).
FAMILY_COUNTS = {
    "replay_short": [8, 16, 16, 16],
    "walled": [4, 16, 16, 16],
    "channel": [4, 16, 16, 16],
    "l2": [8, 12, 24, 24, 28, 24],
    "replay_full": [8, 16, 16, 16, 24, 24, 24, 20, 20, 16, 8, 16, 16, 16, 24, 24, 24, 20, 20, 16]
    + [16, 24, 20, 16, 24, 24, 24, 20, 20, 16, 16, 24, 24, 16, 24, 24, 24, 20, 20, 16],
}

# The most segments a run driven from here may take before it is stopped: the
# deck's default end time gives 40.
SEGMENT_LIMIT = 100


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def declared_run(mesh, env):
    """The declared run this process is, or the empty string: as b22_neighbors.jl decides it."""
    tend = env.get("INSOLVE_TEND", "")
    corner = env.get("WALL_PREADAPT", "") == "corner_ll"
    wall_mesh = env.get("WALL_MESH", "")
    if mesh == "replay" and tend == "2.0":
        return "replay_short"
    if mesh == "replay" and tend == "":
        return "replay_full"
    if mesh == "walled" and tend == "2.0" and corner and wall_mesh == "":
        return "walled"
    if mesh == "channel" and tend == "2.0" and corner and wall_mesh.endswith("gate2d_4x4_channel_native.msh"):
        return "channel"
    if mesh == "l2" and tend == "3" and env.get("INSOLVE_SCRIPT", "") == "1":
        return "l2"
    return ""


def reading_index(label):
    """Which mesh a reading is on: 0 at the start, k after adapt k, -1 after the last segment."""
    if label == "start":
        return 0
    if label == "end":
        return -1
    return int(label.split()[1])


def to_contract(np, solver_state, state):
    """The contract's SolverState from a MeshState: the glue's arrays as views, the rest empty."""
    n = int(state.n_active)
    names = ("level", "neighbors", "neighbor_wrap", "centroid", "h", "attributes", "domain_lo", "domain_hi", "periodic")
    views = {name: np.asarray(getattr(state, name)) for name in names}
    built = solver_state(
        family=np.full((n, 4), -1, dtype=np.int32),
        can_refine=np.zeros(n, dtype=bool),
        can_coarsen=np.zeros(n, dtype=bool),
        n_active=n,
        ndim=int(state.ndim),
        nvar=int(state.nvar),
        max_level=int(state.max_level),
        mesh_epoch=0,
        time=float(state.time),
        interval_T=float(state.interval_T),
        dt_base=float(state.dt_base),
        amr_freq=int(state.amr_freq),
        dt_stable=float(state.dt_stable),
        **views,
    )
    return built, views


def judge_topology(np, built, label, run_name, tools, check, judge):
    """V1, N2 and M1 on one reading. `built` is a SolverState with an empty family array."""
    topology_violations, geometric_neighbors = tools
    neighbors, wrap = built.neighbors, built.neighbor_wrap

    # V1: the whole set of checks, and the one finding an empty family gives.
    found = topology_violations(built)
    only = len(found) == 1 and found[0].startswith("uniform_base.family_complete: ")
    check("V1", only, label, "exactly_the_family_finding", found)
    if run_name in FAMILY_COUNTS and only:
        expected = FAMILY_COUNTS[run_name][reading_index(label)]
        judge("V1", found[0].startswith(f"uniform_base.family_complete: {expected},"), label, "counting", expected)
    else:
        line("undeclared", "V1", label, "count", found)

    # N2: the same arrays from geometry alone.
    try:
        by_geometry, wrap_by_geometry = geometric_neighbors(
            built.centroid, built.h, built.domain_lo, built.domain_hi, built.periodic
        )
        differing = int((by_geometry != neighbors).sum())
        check("N2", differing == 0, label, "neighbors_equal_the_geometric_search", differing)
        differing = int((wrap_by_geometry != wrap).sum())
        check("N2", differing == 0, label, "neighbor_wrap_equals_the_geometric_search", differing)
    except ValueError as err:
        check("N2", False, label, "the_geometric_search_refused", err)

    # M1: one thing altered at a time, on copies.
    def rules(**changes):
        return [finding.split(":")[0] for finding in topology_violations(dataclasses.replace(built, **changes))]

    fired = rules(neighbors=np.where(neighbors >= 0, neighbors + 1, neighbors))
    check("M1", fired == ["indices.range"], label, "every_index_raised", fired)

    doubled = np.argwhere(neighbors[:, :, 1] >= 0)
    if len(doubled):
        p, f = (int(x) for x in doubled[0])
        altered = neighbors.copy()
        altered[p, f] = altered[p, f, ::-1]
        fired = rules(neighbors=altered)
        check("M1", "faces.tangential" in fired, label, "two_slots_swapped", p, f, fired)
    else:
        line("record", "M1", label, "no_face_with_two_neighbors")

    altered = wrap.copy()
    altered[0, 0] = not altered[0, 0]
    fired = rules(neighbor_wrap=altered)
    check("M1", "faces.wrap" in fired, label, "a_flag_flipped", fired)

    single = np.argwhere((neighbors[:, :, 0] >= 0) & (neighbors[:, :, 1] < 0))
    p, f = (int(x) for x in single[0])
    altered = neighbors.copy()
    altered[p, f, 0] = -1
    fired = rules(neighbors=altered)
    check("M1", "neighbors.symmetry" in fired, label, "one_direction_lost", p, f, fired)

    bare = np.argwhere(neighbors[:, :, 0] < 0)
    if len(bare):
        p, f = (int(x) for x in bare[0])
        altered = neighbors.copy()
        altered[p, f, 0] = (p + 1) % built.n_active
        fired = rules(neighbors=altered)
        check("M1", "faces.wall" in fired, label, "a_neighbor_on_a_wall_face", p, f, fired)
    elif not built.periodic.all():
        check("M1", False, label, "a_walled_mesh_with_no_bare_face")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, choices=sorted(MESHES), help="which of the four meshes")
    parser.add_argument("--julia-file", required=True, help="absolute path of b22_neighbors.jl")
    parser.add_argument("--cases", required=True, help="the bank's cases directory")
    args = parser.parse_args()

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        line("refused", "missing", ",".join(missing))
        return 2
    if not os.path.isfile(args.julia_file):
        line("refused", "no_julia_file", args.julia_file)
        return 2
    case_name, tree, blob = MESHES[args.mesh]
    case_dir = os.path.join(os.path.abspath(args.cases), case_name)
    if not os.path.isdir(case_dir):
        line("refused", "no_case_dir", case_dir)
        return 2
    if not os.path.isdir("meshes"):
        line("refused", "no_meshes_in_cwd", os.getcwd())
        return 2

    # The Julia file reads these three from the environment.
    os.environ["B22_MODE"] = "host"
    os.environ["B22_MESH"] = args.mesh
    os.environ["B22_CASES"] = os.path.abspath(args.cases)
    run_name = declared_run(args.mesh, os.environ)

    failed = 0

    def check(signal, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    def judge(signal, ok, *detail):
        """A check that is judged only on a declared run."""
        if run_name:
            check(signal, ok, *detail)
        else:
            line("undeclared", signal, ok, *detail)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())
    line("record", "mesh", args.mesh)
    line("record", "declared_run", run_name or "(none)")
    for name in REQUIRED:
        line("record", "env", name, os.environ[name])
    for name in RECORDED:
        line("record", "env", name, os.environ.get(name, "unset"))

    start = time.perf_counter()
    import juliacall
    from juliacall import Main as jl

    version = getattr(juliacall, "__version__", "unknown")
    line("record", "juliacall_up_s", round(time.perf_counter() - start, 2))
    check("L2", version == JULIACALL_VERSION, "juliacall", version)

    import numpy as np
    from b22_geometry import geometric_neighbors

    from contract.checks import topology_violations
    from contract.state import SolverState

    line("record", "numpy", np.__version__)
    tools = (topology_violations, geometric_neighbors)

    def read(glue, report, run, label):
        """One reading: the glue's state, the Julia reporter, then S2, V1, N2 and M1 here."""
        begin = time.perf_counter()
        state = glue["mesh_state"](run)
        line("record", "mesh_state_s_from_python", label, round(time.perf_counter() - begin, 6))
        report["report_state"](label, run, state)

        begin = time.perf_counter()
        try:
            built, views = to_contract(np, SolverState, state)
        except ValueError as err:
            check("S2", False, label, "constructor_refused", err)
            return None
        line("record", "to_contract_s", label, round(time.perf_counter() - begin, 6))
        check("S2", True, label, "solver_state_constructed", built.n_active)
        check("S2", all(not v.flags.owndata for v in views.values()), label, "every_array_is_a_view")
        check("S2", all(not v.flags.writeable for v in views.values()), label, "every_view_is_frozen")
        line("record", "dtypes", label, " ".join(f"{k}={v.dtype}{v.shape}" for k, v in views.items()))

        begin = time.perf_counter()
        judge_topology(np, built, label, run_name, tools, check, judge)
        line("record", "judge_topology_s", label, round(time.perf_counter() - begin, 6))
        return built

    def drive():
        """Make every call of the glue from Python."""
        names = ("load_case", "build_mesh", "start_run", "advance!", "case_flags", "adapt!", "finished", "mesh_state")
        glue = {name: jl.seval("JexpressoGlue." + name) for name in names}
        report = {name: jl.seval("Main.b22_" + name) for name in ("report_state", "close")}

        case = glue["load_case"](case_dir, equations=EQUATIONS, expected_tree=tree, expected_mesh_blob=blob)
        built = glue["build_mesh"](case)
        run = glue["start_run"](built)
        first = read(glue, report, run, "start")
        kept = None if first is None else (first.neighbors.copy(), first.neighbor_wrap.copy(), first.level.copy())

        for _ in range(SEGMENT_LIMIT):
            glue["advance!"](run)
            if glue["finished"](run):
                break
            flags = glue["case_flags"](run)
            glue["adapt!"](run, flags)
            read(glue, report, run, f"adapt {int(run.adapts)}")
        else:
            raise RuntimeError(f"the run was not finished after {SEGMENT_LIMIT} segments")
        read(glue, report, run, "end")

        if first is not None:
            same = (
                np.array_equal(first.neighbors, kept[0])
                and np.array_equal(first.neighbor_wrap, kept[1])
                and np.array_equal(first.level, kept[2])
            )
            check("F2", same, "end", "the_start's_solver_state_is_unchanged", first.n_active)
        report["close"](run)

    julia_error = ""
    include = jl.seval("f -> Base.include(Main, f)")
    try:
        include(os.path.abspath(args.julia_file))
        drive()
    except Exception as err:  # a Julia error arrives as juliacall.JuliaError
        julia_error = " | ".join(str(err).splitlines()[:8])
    sys.stdout.flush()

    julia_failed = int(jl.seval("isdefined(Main, :B22_FAILED) ? Main.B22_FAILED[] : -1"))
    line("record", "julia_failed_checks", julia_failed)
    if julia_error:
        line("record", "julia_error", julia_error)
    check("L1", not julia_error and julia_failed == 0, "julia_sequence_clean")

    check("L2", "juliapkg" not in sys.modules, "juliapkg_never_imported")
    check("L2", "torch" not in sys.modules, "torch_absent")
    check("L2", threading.current_thread() is threading.main_thread(), "main_thread")

    line("result", "python", "OK" if failed == 0 else "FAIL", failed)
    line("mode_done", "neighbors")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

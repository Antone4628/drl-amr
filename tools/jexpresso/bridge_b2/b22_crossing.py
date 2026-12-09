"""Bridge B2.2, controls: the two new array kinds on the Python side, and what
the topology checks say about a neighbor array.

Two controls, run before any neighbor code is written. Neither loads
Jexpresso.

The crossing. B2.1 crossed vectors and matrices of ``Int32``, ``Bool`` and
``Float64``. ``neighbors`` is a three-dimensional ``Int32`` array and
``neighbor_wrap`` a ``Bool`` matrix, so one of each is made in Julia, handed
to numpy as a view and to the contract's ``check_and_freeze``. Recorded: each
view's dtype, shape and flags, and where one Julia entry lands in numpy. A
Julia entry ``[p, f, k]`` (1-based) must read as numpy ``[p-1, f-1, k-1]``.

The topology checks. A hand-made mesh on a 2 by 2 base grid over
[0, 2] x [0, 4], with cell (0, 0) refined: three base cells and four
children. Its neighbor arrays are built by ``b22_geometry.geometric_neighbors``
and handed, with an empty family array, to ``topology_violations``, once
periodic on both axes and once walled on both. Then one thing at a time is
altered in a copy, and the findings are compared with the ones worked out
beforehand from ``contract/checks.py``:

  every index raised by one      ``indices.range`` alone
  two slots of a face swapped    ``faces.tangential``
  a wrap flag flipped            ``faces.wrap``
  one direction of a pair lost   ``neighbors.symmetry`` and ``faces.wall``
  a neighbor on a wall face      ``neighbors.symmetry``, ``faces.wall``, ``faces.normal``
                                 and ``faces.tangential``

The process refuses to import juliacall unless the six variables of
JEXPRESSO_RUN_RECIPES.md section 8.21 are set, and needs ``drl-amr`` on
``PYTHONPATH`` for the ``contract`` package. ``--no-julia`` runs the second
control alone.

    PYTHONPATH=/path/to/drl-amr python b22_crossing.py
"""

import argparse
import dataclasses
import os
import sys

REQUIRED = (
    "PYTHON_JULIACALL_EXE",
    "PYTHON_JULIACALL_PROJECT",
    "JULIA_LOAD_PATH",
    "JULIA_CONDAPKG_BACKEND",
    "PYTHON_JULIACALL_STARTUP_FILE",
    "PYTHON_JULIACALL_THREADS",
)
JULIACALL_VERSION = "0.9.36"

# name, the Julia expression, the dtype and the shape the contract asks for.
# The first holds 0 to 39 in Julia's column-major order, so its entry
# [p, f, k] (1-based) is (p-1) + 5*(f-1) + 20*(k-1).
CROSSINGS = (
    ("neighbors", "reshape(Int32.(collect(0:39)), 5, 4, 2)", "int32", (5, 4, 2)),
    ("neighbors_absent", "fill(Int32(-1), 5, 4, 2)", "int32", (5, 4, 2)),
    ("neighbor_wrap", "(m = fill(false, 5, 4); m[2, 3] = true; m)", "bool", (5, 4)),
)

FAMILY_FINDING = "uniform_base.family_complete: 4, first at position 3"


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def flags_of(array):
    f = array.flags
    return f"f_contiguous={f.f_contiguous} c_contiguous={f.c_contiguous} writeable={f.writeable} owndata={f.owndata}"


def make_state(np, solver_state, neighbors, wrap, periodic):
    """The hand-made mesh as a SolverState, with an empty family array.

    Positions 0 to 2 are the base cells (1, 0), (0, 1) and (1, 1); positions
    3 to 6 are the children of cell (0, 0) in child order.
    """
    centroid = [(1.5, 1.0), (0.5, 3.0), (1.5, 3.0), (0.25, 0.5), (0.75, 0.5), (0.25, 1.5), (0.75, 1.5)]
    h = [(1.0, 2.0)] * 3 + [(0.5, 1.0)] * 4
    level = [0, 0, 0, 1, 1, 1, 1]
    n = len(level)
    return solver_state(
        level=np.asarray(level, dtype=np.int32),
        neighbors=np.array(neighbors, dtype=np.int32),
        neighbor_wrap=np.array(wrap, dtype=bool),
        family=np.full((n, 4), -1, dtype=np.int32),
        can_refine=np.zeros(n, dtype=bool),
        can_coarsen=np.zeros(n, dtype=bool),
        centroid=np.asarray(centroid, dtype=np.float64),
        h=np.asarray(h, dtype=np.float64),
        attributes=np.zeros((n, 0), dtype=np.float64),
        n_active=n,
        ndim=2,
        nvar=1,
        max_level=1,
        mesh_epoch=0,
        time=0.0,
        interval_T=0.5,
        dt_base=0.025,
        amr_freq=20,
        dt_stable=0.0125,
        domain_lo=np.zeros(2),
        domain_hi=np.array([2.0, 4.0]),
        periodic=np.array(periodic, dtype=bool),
    )


def handmade(np, solver_state, topology_violations, geometric_neighbors, check):
    """The second control: the hand-made mesh, clean and then altered."""
    empty = make_state(np, solver_state, np.full((7, 4, 2), -1), np.zeros((7, 4)), (True, True))

    def built(periodic):
        neighbors, wrap = geometric_neighbors(empty.centroid, empty.h, empty.domain_lo, empty.domain_hi, periodic)
        return make_state(np, solver_state, neighbors, wrap, periodic), neighbors, wrap

    def altered(state, neighbors=None, wrap=None):
        changes = {}
        if neighbors is not None:
            changes["neighbors"] = neighbors
        if wrap is not None:
            changes["neighbor_wrap"] = wrap
        return topology_violations(dataclasses.replace(state, **changes))

    # Periodic on both axes: every one of the 28 element sides has a neighbor,
    # and four of them (two on each of positions 0 and 1) hold two.
    state, neighbors, wrap = built((True, True))
    entries, empty_faces = int((neighbors >= 0).sum()), int((neighbors < 0).all(axis=2).sum())
    line("record", "periodic", "entries", entries, "empty_faces", empty_faces)
    line("record", "periodic", "wrap_flags", int(wrap.sum()))
    line("record", "periodic", "position_0", neighbors[0].tolist(), wrap[0].tolist())
    check("periodic_counts", entries == 32 and empty_faces == 0 and int(wrap.sum()) == 10, "entries_32_wrap_10")
    # Position 0 is the base cell at (1.5, 1.0): its x-min face holds the two
    # children beside it, its x-max face the two across the x wrap, and its
    # y faces the cell above it, the upper one through the y wrap.
    expected = [[4, 6], [3, 5], [2, -1], [2, -1]]
    check("periodic_position_0", neighbors[0].tolist() == expected and wrap[0].tolist() == [False, True, True, False])
    found = topology_violations(state)
    check("periodic_clean", found == [FAMILY_FINDING], found)

    raised = np.where(neighbors >= 0, neighbors + 1, neighbors)
    found = altered(state, neighbors=raised)
    check("every_index_raised", found == ["indices.range: 4, first at position 0"], found)

    swapped = neighbors.copy()
    swapped[0, 0] = swapped[0, 0, ::-1]
    found = altered(state, neighbors=swapped)
    check("slots_swapped", found == ["faces.tangential: 1, first at position 0, face 0", FAMILY_FINDING], found)

    flipped = wrap.copy()
    flipped[1, 1] = True
    found = altered(state, wrap=flipped)
    check("wrap_flag_flipped", found == ["faces.wrap: 1, first at position 1, face 1", FAMILY_FINDING], found)

    lost = neighbors.copy()
    lost[1, 1, 0] = -1
    found = altered(state, neighbors=lost)
    predicted = [
        "neighbors.symmetry: 1, first at position 2, face 0",
        "faces.wall: 1, first at position 1, face 1",
        FAMILY_FINDING,
    ]
    check("one_direction_lost", found == predicted, found)

    # Walled on both axes: the sides on the rim have no neighbor.
    state, neighbors, wrap = built((False, False))
    entries, empty_faces = int((neighbors >= 0).sum()), int((neighbors < 0).all(axis=2).sum())
    line("record", "walled", "entries", entries, "empty_faces", empty_faces)
    check("walled_counts", entries == 20 and empty_faces == 10, "entries_20_empty_10")
    check("walled_no_wrap", not wrap.any())
    found = topology_violations(state)
    check("walled_clean", found == [FAMILY_FINDING], found)

    # Position 0's x-max face is on the rim; give it the cell above as a neighbor.
    onwall = neighbors.copy()
    onwall[0, 1, 0] = 2
    found = altered(state, neighbors=onwall)
    predicted = [
        "neighbors.symmetry: 1, first at position 0, face 1",
        "faces.wall: 1, first at position 0, face 1",
        "faces.normal: 1, first at position 0, face 1",
        "faces.tangential: 1, first at position 0, face 1",
        FAMILY_FINDING,
    ]
    check("neighbor_on_a_wall_face", found == predicted, found)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-julia", action="store_true", help="skip the crossing and run the hand-made mesh alone")
    args = parser.parse_args()

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing and not args.no_julia:
        line("refused", "missing", ",".join(missing))
        return 2

    failed = 0

    def check(name, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", name, "OK" if ok else "FAIL", *detail)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())

    if not args.no_julia:
        import juliacall
        from juliacall import Main as jl

        line("record", "juliacall", getattr(juliacall, "__version__", "unknown"), "expected", JULIACALL_VERSION)

    import numpy as np
    from b22_geometry import geometric_neighbors

    from contract._arrays import check_and_freeze
    from contract.checks import topology_violations
    from contract.state import SolverState

    line("record", "numpy", np.__version__)
    line("record", "torch_absent", "torch" not in sys.modules)
    line("record", "juliapkg_never_imported", "juliapkg" not in sys.modules)

    # --- The crossing ---------------------------------------------------------
    if not args.no_julia:
        kept = {}
        for name, expression, dtype, shape in CROSSINGS:
            value = jl.seval(expression)
            view = np.asarray(value)
            line("record", "crossing", name, "julia", jl.seval("x -> string(typeof(x))")(value))
            line("record", "crossing", name, "python", type(value).__name__, view.dtype, view.shape)
            line("record", "crossing", name, "flags_before", flags_of(view))
            try:
                check_and_freeze(name, view, np.dtype(dtype).type, shape)
                passed = True
                line("record", "crossing", name, "check_and_freeze", "passed")
            except ValueError as err:
                passed = False
                line("record", "crossing", name, "check_and_freeze", "refused", err)
            check("crossing_" + name, passed and not view.flags.owndata and not view.flags.writeable, "a_frozen_view")
            line("record", "crossing", name, "flags_after", flags_of(view))
            kept[name] = view

        view = kept["neighbors"]
        # Julia's [2, 3, 2] is 1 + 5*2 + 20*1 = 31, and must be numpy's [1, 2, 1].
        line("record", "orientation", "neighbors[1, 2, 1]", int(view[1, 2, 1]))
        check("orientation_neighbors", int(view[1, 2, 1]) == 31 and int(view[4, 3, 1]) == 39, "two_entries")
        every = all(int(view[p, f, k]) == p + 5 * f + 20 * k for p in range(5) for f in range(4) for k in range(2))
        check("orientation_neighbors", every, "every_entry")
        check("absent_is_minus_one", bool((kept["neighbors_absent"] == -1).all()))
        view = kept["neighbor_wrap"]
        line("record", "orientation", "neighbor_wrap_true_at", np.argwhere(view).tolist())
        check("orientation_neighbor_wrap", np.argwhere(view).tolist() == [[1, 2]])

    # --- The topology checks on a hand-made mesh ------------------------------
    handmade(np, SolverState, topology_violations, geometric_neighbors, check)

    line("result", "crossing", "OK" if failed == 0 else "FAIL", failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

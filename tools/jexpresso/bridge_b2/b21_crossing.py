"""Bridge B2.1, controls: what the state's arrays are on the Python side.

Two controls, run before any state code is written. Neither loads Jexpresso.

The crossing. Four small Julia arrays of the kinds the glue's state will
return (an ``Int32`` vector, a ``Bool`` vector, an ``(n, 2)`` ``Float64``
matrix and an ``(n, 0)`` one) are handed to numpy as views and to the
contract's ``check_and_freeze``. Recorded: each view's dtype, shape and flags
before and after; whether a write through a frozen view is refused; whether a
second view of the same Julia array is writable; and whether a write on the
Julia side shows through the frozen view.

The topology checks. Three hand-made states on a 2 by 2 base grid, with the
neighbor and family arrays left empty as B2.1's probe will leave them, are
handed to ``uniform_base_violations``: a clean one, one with a level altered,
and one with a cell refined. The findings are compared with what the rule's
text predicts.

The process refuses to import juliacall unless the six variables of
JEXPRESSO_RUN_RECIPES.md section 8.21 are set, and needs ``drl-amr`` on
``PYTHONPATH`` for the ``contract`` package.

    PYTHONPATH=/path/to/drl-amr python b21_crossing.py
"""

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
CROSSINGS = (
    ("level", "Int32[0, 1, 1, 0, 2]", "int32", (5,)),
    ("mask", "Bool[true, false, true, true, false]", "bool", (5,)),
    ("centroid", "reshape(collect(1.0:10.0), 5, 2)", "float64", (5, 2)),
    ("attributes", "zeros(Float64, 5, 0)", "float64", (5, 0)),
)


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def flags_of(array):
    f = array.flags
    return f"f_contiguous={f.f_contiguous} c_contiguous={f.c_contiguous} writeable={f.writeable} owndata={f.owndata}"


def make_state(np, solver_state, level, centroid, h):
    """A state on [0, 2] x [0, 2] with empty neighbor and family arrays."""
    n = len(level)
    return solver_state(
        level=np.asarray(level, dtype=np.int32),
        neighbors=np.full((n, 4, 2), -1, dtype=np.int32),
        neighbor_wrap=np.zeros((n, 4), dtype=bool),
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
        dt_stable=0.025,
        domain_lo=np.zeros(2),
        domain_hi=np.full(2, 2.0),
        periodic=np.ones(2, dtype=bool),
    )


def main():
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        line("refused", "missing", ",".join(missing))
        return 2

    failed = 0

    def check(name, ok, *detail):
        nonlocal failed
        failed += 0 if ok else 1
        line("check", name, "OK" if ok else "FAIL", *detail)

    line("record", "python", sys.version.split()[0])
    line("record", "cwd", os.getcwd())

    import juliacall
    from juliacall import Main as jl

    line("record", "juliacall", getattr(juliacall, "__version__", "unknown"), "expected", JULIACALL_VERSION)

    import numpy as np

    from contract._arrays import check_and_freeze
    from contract.checks import uniform_base_violations
    from contract.state import SolverState

    line("record", "numpy", np.__version__)
    line("record", "torch_absent", "torch" not in sys.modules)
    line("record", "juliapkg_never_imported", "juliapkg" not in sys.modules)

    # --- The crossing ---------------------------------------------------------
    kept = {}
    for name, expression, dtype, shape in CROSSINGS:
        value = jl.seval(expression)
        view = np.asarray(value)
        line("record", "crossing", name, "julia", jl.seval("x -> string(typeof(x))")(value))
        line("record", "crossing", name, "python", type(value).__name__, view.dtype, view.shape)
        line("record", "crossing", name, "flags_before", flags_of(view))
        try:
            check_and_freeze(name, view, np.dtype(dtype).type, shape)
            line("record", "crossing", name, "check_and_freeze", "passed")
        except ValueError as err:
            line("record", "crossing", name, "check_and_freeze", "refused", err)
        line("record", "crossing", name, "flags_after", flags_of(view))
        kept[name] = (value, view)

    value, view = kept["centroid"]
    # reshape(1.0:10.0, 5, 2) holds 1 to 5 in its first column and 6 to 10 in
    # its second, so row 0 of an (n, 2) view reads (1.0, 6.0).
    line("record", "orientation", "row_0", float(view[0, 0]), float(view[0, 1]))
    try:
        view[0, 0] = 99.0
        line("record", "frozen_view", "numpy_write", "accepted", float(view[0, 0]))
    except ValueError as err:
        line("record", "frozen_view", "numpy_write", "refused", err)
    second = np.asarray(value)
    line("record", "frozen_view", "second_view_of_the_same_array", flags_of(second))
    line("record", "frozen_view", "views_share_memory", bool(np.shares_memory(view, second)))
    jl.seval("m -> (m[1, 1] = -7.0; nothing)")(value)
    line("record", "frozen_view", "after_a_julia_write_the_frozen_view_reads", float(view[0, 0]))
    copied = value.to_numpy()
    line("record", "frozen_view", "to_numpy", flags_of(copied), "shares", bool(np.shares_memory(view, copied)))

    # --- The topology checks on hand-made states ------------------------------
    base_centroid = [(0.5, 0.5), (1.5, 0.5), (0.5, 1.5), (1.5, 1.5)]
    base_h = [(1.0, 1.0)] * 4

    clean = make_state(np, SolverState, [0, 0, 0, 0], base_centroid, base_h)
    found = uniform_base_violations(clean)
    check("clean_state", found == [], found)

    altered = make_state(np, SolverState, [0, 0, 0, 1], base_centroid, base_h)
    found = uniform_base_violations(altered)
    check("altered_level", found == ["uniform_base.h: 1, first at position 3"], found)

    # Cell (0, 0) refined: three base cells, then its four children.
    refined = make_state(
        np,
        SolverState,
        [0, 0, 0, 1, 1, 1, 1],
        base_centroid[1:] + [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)],
        base_h[1:] + [(0.5, 0.5)] * 4,
    )
    found = uniform_base_violations(refined)
    check("refined_cell_with_empty_family", found == ["uniform_base.family_complete: 4, first at position 3"], found)

    line("result", "crossing", "OK" if failed == 0 else "FAIL", failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

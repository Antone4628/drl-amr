"""Bridge B3.2, control: how a report made in Julia arrives in Python.

Run from a working directory of its own with juliacall's six variables set and
PYTHONPATH on drl-amr. It loads no case and does not load the glue: it starts
Julia through backends.jexpresso.session, defines one struct in Julia's Main
with the fields a report would have, and records for each field what numpy
sees: the dtype, the shape, the values, and whether the array is a writable
view. It then builds the contract's AdaptReport from the views and records
whether that raised.

Expected, written before any run: the Int8 vectors arrive as int8, the Int32
matrix as int32 with shape (n, 4), its rows as Julia wrote them, each a
writable view; an empty report (no element) crosses with shapes (0,) and
(0, 4); the two integers arrive as Python ints after int(); AdaptReport
accepts the views.

Every line is a record: a control observes and declares nothing.
"""
from __future__ import annotations

import sys

from backends.jexpresso import session

DEFINE = """
struct B32Record
    realized::Vector{Int8}
    new_to_old::Matrix{Int32}
    new_kind::Vector{Int8}
    epoch_old::Int
    epoch_new::Int
end
"""
# Three old elements and three new: one unchanged, one child, one merged.
SOME = "() -> B32Record(Int8[-1, 0, 1], Int32[0 -1 -1 -1; 1 -1 -1 -1; 2 3 4 5], Int8[0, 1, 2], 3, 4)"
EMPTY = "() -> B32Record(Int8[], Matrix{Int32}(undef, 0, 4), Int8[], 0, 1)"
NAMED = "() -> (realized=Int8[0, 1], epoch_old=3)"
ARRAYS = ("realized", "new_to_old", "new_kind")


def line(*parts) -> None:
    """Print one tab-separated line and flush it."""
    print("\t".join(str(part) for part in parts), flush=True)


def flat(error: Exception) -> str:
    """An exception as one line."""
    return f"raised {type(error).__name__}: {error}".replace("\n", " | ").replace("\t", " ")


def main() -> int:
    """Fetch each record from Julia and record what arrived."""
    jl = session.start_julia()
    import numpy as np

    from contract.reports import AdaptReport

    line("record", "juliacall", sys.modules["juliacall"].__version__, "numpy", np.__version__)
    jl.seval(DEFINE)
    for label, source in (("some", SOME), ("empty", EMPTY)):
        record = jl.seval(source)()
        line("record", label, "python_type", type(record).__name__)
        views = {}
        for name in ARRAYS:
            try:
                view = np.asarray(getattr(record, name))
            except Exception as error:  # a control records what was raised
                line("record", label, name, flat(error))
                continue
            views[name] = view
            line("record", label, name, "dtype", view.dtype, "shape", view.shape, "values", view.tolist(),
                 "writeable", view.flags.writeable, "owns_data", view.flags.owndata,
                 "f_contiguous", view.flags.f_contiguous, "c_contiguous", view.flags.c_contiguous)
        for name in ("epoch_old", "epoch_new"):
            value = getattr(record, name)
            line("record", label, name, type(value).__name__, int(value))
        if len(views) == len(ARRAYS):
            try:
                report = AdaptReport(epoch_old=int(record.epoch_old), epoch_new=int(record.epoch_new), **views)
                line("record", label, "AdaptReport", "built", "n_old", report.n_old, "n_new", report.n_new,
                     "frozen", not any(views[name].flags.writeable for name in ARRAYS))
            except Exception as error:  # a control records what was raised
                line("record", label, "AdaptReport", flat(error))
            again = np.asarray(record.realized)
            line("record", label, "a_second_view_of_realized_is_writeable", again.flags.writeable)

    # A named tuple, for the record: the glue returns structs, and this says what the other choice would give.
    try:
        named = jl.seval(NAMED)()
        line("record", "named_tuple", "python_type", type(named).__name__)
        line("record", "named_tuple", "realized", np.asarray(named.realized).tolist(),
             "epoch_old", int(named.epoch_old))
    except Exception as error:  # a control records what was raised
        line("record", "named_tuple", flat(error))
    line("sequence_done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

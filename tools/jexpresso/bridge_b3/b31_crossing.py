"""Bridge B3.1, control: how an array of marks made in Python arrives in Julia.

Run from a working directory of its own with juliacall's six variables set and
PYTHONPATH on drl-amr. It loads no case and does not load the glue: it starts
Julia through backends.jexpresso.session, hands one anonymous Julia function a
series of arrays, and records for each what Julia received: its type, whether
it is an AbstractVector of integers, its length, and what collect(Cint, x)
makes of it.

Every line is a record: a control observes and declares nothing.
"""
from __future__ import annotations

import sys

from backends.jexpresso import session

LOOK = """
function (x)
    kind = string(typeof(x))
    integers = x isa AbstractVector{<:Integer}
    count = try
        string(length(x))
    catch err
        string("threw ", sprint(showerror, err))
    end
    made = try
        repr(collect(Cint, x))
    catch err
        string("threw ", sprint(showerror, err))
    end
    return string(kind, "\\t", integers, "\\t", count, "\\t", replace(made, "\\n" => " | "))
end
"""


def line(*parts) -> None:
    """Print one tab-separated line and flush it."""
    print("\t".join(str(part) for part in parts), flush=True)


def main() -> int:
    """Hand each array to Julia and record what arrived."""
    jl = session.start_julia()
    import numpy as np

    look = jl.seval(LOOK)
    values = [-1, 0, 1, 1, 0, -1]
    frozen = np.array(values, dtype=np.int8)
    frozen.setflags(write=False)
    cases = [
        ("int8", np.array(values, dtype=np.int8)),
        ("int16", np.array(values, dtype=np.int16)),
        ("int32", np.array(values, dtype=np.int32)),
        ("int64", np.array(values, dtype=np.int64)),
        ("uint8_no_negative", np.array([0, 1, 1, 0], dtype=np.uint8)),
        ("int8_read_only", frozen),
        ("int8_every_other", np.array(values, dtype=np.int8)[::2]),
        ("int8_reversed", np.array(values, dtype=np.int8)[::-1]),
        ("int8_empty", np.array([], dtype=np.int8)),
        ("int8_two_dimensional", np.array(values, dtype=np.int8).reshape(2, 3)),
        ("bool", np.array([True, False, True])),
        ("float64", np.array([-1.0, 0.0, 1.0])),
        ("float64_not_whole", np.array([0.5, 1.0])),
        ("int64_out_of_vocabulary", np.array([2, -2, 7], dtype=np.int64)),
        ("python_list", values),
        ("python_tuple", tuple(values)),
    ]
    line("record", "juliacall", sys.modules["juliacall"].__version__, "numpy", np.__version__)
    for name, array in cases:
        described = f"{array.dtype} {array.shape}" if isinstance(array, np.ndarray) else type(array).__name__
        try:
            arrived = str(look(array))
        except Exception as error:  # a control records what was raised
            arrived = f"raised {type(error).__name__}: {error}".replace("\n", " | ").replace("\t", " ")
        line("record", name, described, arrived)
    line("sequence_done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

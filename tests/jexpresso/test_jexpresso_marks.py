"""Tests for the Jexpresso backend's marks check and its private adapt, against
a stand-in for the glue (backends/jexpresso/backend.py).

No Julia runs here. The stand-in counts the epoch as verbs.jl does and keeps
what apply_marks was handed. Its mesh never changes: what the marks realize is
the glue's and the solver's, judged live by
tools/jexpresso/bridge_b3/b31_adapter.py, run by hand (bridge roadmap B3.1,
recipes section 8.29).

Run: pytest tests/jexpresso/test_jexpresso_marks.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend, check_marks
from contract.solver_contract import COARSEN, HOLD, REFINE
from contract.state import SolverState

N = 6
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")


def strip_mesh(epoch: int) -> types.SimpleNamespace:
    """A periodic N-by-1 strip at level 0, in the glue's MeshState field names."""
    ix = np.arange(N)
    neighbors = np.full((N, 4, 2), -1, dtype=np.int32)
    neighbors[:, 0, 0] = (ix - 1) % N
    neighbors[:, 1, 0] = (ix + 1) % N
    neighbors[:, 2, 0] = ix
    neighbors[:, 3, 0] = ix
    wrap = np.stack([ix == 0, ix == N - 1, np.ones(N, dtype=bool), np.ones(N, dtype=bool)], axis=1)
    return types.SimpleNamespace(
        level=np.zeros(N, dtype=np.int32),
        neighbors=neighbors,
        neighbor_wrap=wrap,
        family=np.full((N, 4), -1, dtype=np.int32),
        can_refine=np.ones(N, dtype=bool),
        can_coarsen=np.zeros(N, dtype=bool),
        centroid=np.column_stack([ix + 0.5, np.full(N, 0.5)]).astype(np.float64),
        h=np.ones((N, 2), dtype=np.float64),
        attributes=np.zeros((N, 0), dtype=np.float64),
        n_active=N,
        ndim=2,
        nvar=1,
        max_level=3,
        mesh_epoch=epoch,
        time=0.0,
        interval_T=0.5,
        dt_base=0.025,
        amr_freq=20,
        dt_stable=0.025,
        domain_lo=np.zeros(2),
        domain_hi=np.array([float(N), 1.0]),
        periodic=np.ones(2, dtype=bool),
    )


class MarksGlue:
    """The glue's twelve functions: the epoch rises at a reset and at apply_marks."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.received: list[np.ndarray] = []
        self.runs: list[int] = []
        self.epoch = 0
        self.run = 0

    def load_case(self, directory, *, equations, expected_tree, expected_mesh_blob):
        return "case"

    def build_mesh(self, case):
        return "built"

    def start_run(self, built):
        self.run += 1
        return self.run

    def reset_run(self, case, *, amr_freq):
        self.calls.append("reset_run")
        self.epoch += 1
        self.run += 1
        return self.run

    def mesh_state(self, run):
        self.calls.append("mesh_state")
        return strip_mesh(self.epoch)

    def apply_marks(self, run, marks):
        self.calls.append("apply_marks")
        self.runs.append(run)
        self.received.append(marks)
        self.epoch += 1
        return run

    def adapt_report(self, before, after):
        self.calls.append("adapt_report")
        rows = np.full((N, 4), -1, dtype=np.int32)
        rows[:, 0] = np.arange(N)
        return types.SimpleNamespace(
            realized=np.zeros(N, dtype=np.int8),
            new_to_old=rows,
            new_kind=np.zeros(N, dtype=np.int8),
            epoch_old=before.mesh_epoch,
            epoch_new=after.mesh_epoch,
        )

    def dry_run(self, run, marks):
        self.calls.append("dry_run")
        return types.SimpleNamespace(n_active=N, realized=np.zeros(N, dtype=np.int8))

    def error_names(self):
        return (), ("scalar", "per_variable")

    def compute_error(self, run, names, reduction):
        return [np.zeros((N, 1)) for _ in names]

    def step_interval(self, run):
        return types.SimpleNamespace(time=0.5, n_substeps=20, dt=0.025)

    def aux_names(self):
        return ()

    def failure_message(self, exception):
        return None

    def ic_table(self):
        return types.SimpleNamespace(names=(), low=(), high=(), default=())

    def get_snapshot(self, run, *, write=False):
        return types.SimpleNamespace(path="/out/iter_1.pvtu", directory="/out", frame_index=1, time=0.0,
                                     mesh_epoch=0, n_active=1, pre_adapt=False, checkpoint="")

    def handles(self) -> dict:
        return {name: getattr(self, name) for name in session.GLUE_NAMES}


@pytest.fixture
def glue():
    return MarksGlue()


@pytest.fixture
def backend(glue, tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


def some_marks(dtype=np.int8) -> np.ndarray:
    return np.array([REFINE, HOLD, COARSEN, HOLD, REFINE, COARSEN], dtype=dtype)


# --- check_marks -------------------------------------------------------------

def test_the_vocabulary_is_the_contracts():
    assert (COARSEN, HOLD, REFINE) == (-1, 0, 1)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_check_marks_returns_contiguous_int8_with_the_same_values(dtype):
    marks = some_marks(dtype)
    checked = check_marks(marks, N)
    assert checked.dtype == np.int8 and checked.shape == (N,) and checked.flags.c_contiguous
    assert checked.tolist() == marks.tolist()


def test_check_marks_does_not_copy_a_contiguous_int8_array():
    marks = some_marks()
    assert np.shares_memory(check_marks(marks, N), marks)


def test_check_marks_copies_a_strided_array_and_leaves_it_alone():
    wide = np.zeros(2 * N, dtype=np.int8)
    wide[::2] = some_marks()
    marks = wide[::2]
    kept = wide.copy()
    checked = check_marks(marks, N)
    assert checked.flags.c_contiguous and not np.shares_memory(checked, wide)
    assert checked.tolist() == some_marks().tolist()
    assert np.array_equal(wide, kept)


def test_check_marks_takes_a_read_only_array_and_a_list():
    frozen = some_marks()
    frozen.setflags(write=False)
    assert check_marks(frozen, N).tolist() == some_marks().tolist()
    assert check_marks(some_marks().tolist(), N).tolist() == some_marks().tolist()


def test_check_marks_takes_an_empty_round_on_an_empty_mesh():
    assert check_marks(np.zeros(0, dtype=np.int8), 0).shape == (0,)


@pytest.mark.parametrize(
    "marks, message",
    [
        (np.zeros(N + 1, dtype=np.int8), r"^marks: shape \(7,\), expected \(6,\)"),
        (np.zeros(N - 1, dtype=np.int8), r"^marks: shape \(5,\), expected \(6,\)"),
        (np.zeros((N, 1), dtype=np.int8), r"^marks: shape \(6, 1\), expected \(6,\)"),
        (np.zeros(N, dtype=np.float64), r"^marks: dtype float64, expected an integer dtype"),
        (np.zeros(N, dtype=bool), r"^marks: dtype bool, expected an integer dtype"),
        (np.array([0, 0, 2, 0, 0, 0], dtype=np.int8), r"^marks: values must be COARSEN, HOLD or REFINE"),
        (np.array([0, -2, 0, 0, 0, 0], dtype=np.int64), r"^marks: values must be COARSEN, HOLD or REFINE"),
    ],
    ids=["too_long", "too_short", "two_dimensional", "float", "bool", "above", "below"],
)
def test_check_marks_refuses(marks, message):
    with pytest.raises(ValueError, match=message):
        check_marks(marks, N)


# --- _adapt ------------------------------------------------------------------

def test_adapt_before_a_reset_raises_and_calls_nothing(glue, backend):
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend._adapt(some_marks())
    assert glue.calls == before and glue.received == []


def test_adapt_reads_the_count_applies_and_reads_the_state(glue, backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    glue.calls.clear()
    state = backend._adapt(some_marks())
    assert glue.calls == ["mesh_state", "apply_marks", "mesh_state", "adapt_report"]
    assert isinstance(state, SolverState)
    assert state.mesh_epoch == first.mesh_epoch + 1
    assert state.time == first.time


def test_adapt_hands_the_glue_int8_marks_on_the_current_run(glue, backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    backend._adapt(some_marks(np.int64))
    backend._adapt(np.zeros(N, dtype=np.int8))
    assert [r.dtype for r in glue.received] == [np.int8, np.int8]
    assert glue.received[0].tolist() == some_marks().tolist()
    assert glue.runs == [glue.run, glue.run]


def test_a_round_of_all_hold_still_raises_the_epoch(backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    epochs = [backend._adapt(np.zeros(N, dtype=np.int8)).mesh_epoch for _ in range(3)]
    assert epochs == [first.mesh_epoch + 1, first.mesh_epoch + 2, first.mesh_epoch + 3]


def test_adapt_does_not_write_the_callers_marks(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    marks = some_marks()
    backend._adapt(marks)
    assert marks.tolist() == some_marks().tolist()


@pytest.mark.parametrize(
    "marks",
    [
        np.zeros(N + 1, dtype=np.int8),
        np.zeros(N, dtype=np.float64),
        np.zeros(N, dtype=bool),
        np.full(N, 2, dtype=np.int8),
    ],
    ids=["shape", "float", "bool", "vocabulary"],
)
def test_a_refused_adapt_changes_nothing(glue, backend, marks):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    with pytest.raises(ValueError, match=r"^marks: "):
        backend._adapt(marks)
    assert "apply_marks" not in glue.calls and glue.received == []
    assert backend.get_state().mesh_epoch == first.mesh_epoch

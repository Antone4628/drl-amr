"""Tests for the Jexpresso backend's public apply_marks and its report, against
a stand-in for the glue (backends/jexpresso/backend.py).

No Julia runs here. The stand-in's mesh never changes, so its adapt_report
hands back the report of a round that realized nothing, in the glue's field
names, and keeps what it was handed. What a round realizes, and the report of
it, are the glue's: judged live by tools/jexpresso/bridge_b3/b32_adapter.py,
run by hand (bridge roadmap B3.2, recipes section 8.30).

Run: pytest tests/jexpresso/test_jexpresso_report.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import REPORT_ARRAYS, JexpressoBackend, to_report
from contract.reports import KIND_CHILD, KIND_MERGED, KIND_UNCHANGED, AdaptReport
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


def record_of(realized, new_to_old, new_kind, epoch_old, epoch_new) -> types.SimpleNamespace:
    """A report in the glue's AdaptRecord field names, with the glue's dtypes."""
    return types.SimpleNamespace(
        realized=np.asarray(realized, dtype=np.int8),
        new_to_old=np.asarray(new_to_old, dtype=np.int32).reshape(-1, 4),
        new_kind=np.asarray(new_kind, dtype=np.int8),
        epoch_old=epoch_old,
        epoch_new=epoch_new,
    )


class ReportGlue:
    """The glue's twelve functions: the epoch rises at a reset and at apply_marks."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.pairs: list[tuple] = []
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
        self.epoch += 1
        return run

    def adapt_report(self, before, after):
        self.calls.append("adapt_report")
        self.pairs.append((before, after))
        rows = np.full((N, 4), -1, dtype=np.int32)
        rows[:, 0] = np.arange(N)
        return record_of(np.zeros(N), rows, np.zeros(N), before.mesh_epoch, after.mesh_epoch)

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
    return ReportGlue()


@pytest.fixture
def backend(glue, tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


# --- to_report -----------------------------------------------------------------

def test_the_kinds_and_the_marks_are_the_contracts():
    assert (KIND_UNCHANGED, KIND_CHILD, KIND_MERGED) == (0, 1, 2)
    assert (COARSEN, HOLD, REFINE) == (-1, 0, 1)


def test_to_report_keeps_the_glue_arrays_and_freezes_them():
    source = record_of([REFINE, HOLD], [[0, -1, -1, -1]] * 4 + [[1, -1, -1, -1]], [1, 1, 1, 1, 0], 3, 4)
    report = to_report(source)
    assert isinstance(report, AdaptReport)
    for name in REPORT_ARRAYS:
        assert getattr(report, name) is getattr(source, name)
        assert not getattr(report, name).flags.writeable
    assert (report.epoch_old, report.epoch_new, report.n_old, report.n_new) == (3, 4, 2, 5)


def test_to_report_takes_a_merged_row_and_an_empty_report():
    merged = to_report(record_of([COARSEN] * 4 + [HOLD], [[1, 3, 0, 2], [4, -1, -1, -1]], [2, 0], 5, 6))
    assert merged.new_to_old.tolist() == [[1, 3, 0, 2], [4, -1, -1, -1]]
    assert merged.new_kind.tolist() == [KIND_MERGED, KIND_UNCHANGED]
    empty = to_report(record_of([], np.zeros((0, 4)), [], 0, 1))
    assert (empty.n_old, empty.n_new, empty.new_to_old.shape) == (0, 0, (0, 4))


def test_to_report_takes_a_fortran_ordered_matrix_as_julia_hands_one():
    source = record_of([HOLD, HOLD], [[0, -1, -1, -1], [1, -1, -1, -1]], [0, 0], 1, 2)
    source.new_to_old = np.asfortranarray(source.new_to_old)
    report = to_report(source)
    assert report.new_to_old.flags.f_contiguous and report.new_to_old.tolist() == [[0, -1, -1, -1], [1, -1, -1, -1]]


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("realized", np.zeros(2, dtype=np.int64), r"^realized: "),
        ("new_to_old", np.full((2, 4), -1, dtype=np.int64), r"^new_to_old: "),
        ("new_kind", np.zeros(2, dtype=np.int32), r"^new_kind: "),
        ("realized", np.array([0, 2], dtype=np.int8), r"^realized: values must be COARSEN, HOLD or REFINE"),
        ("new_kind", np.array([0, 3], dtype=np.int8), r"^new_kind: values must be 0, 1 or 2"),
    ],
    ids=["realized_dtype", "new_to_old_dtype", "new_kind_dtype", "realized_value", "new_kind_value"],
)
def test_to_report_refuses_what_the_contract_refuses(field, value, message):
    source = record_of([HOLD, HOLD], [[0, -1, -1, -1], [1, -1, -1, -1]], [0, 0], 1, 2)
    setattr(source, field, value)
    with pytest.raises(ValueError, match=message):
        to_report(source)


def test_to_report_refuses_epochs_that_are_not_consecutive():
    source = record_of([HOLD], [[0, -1, -1, -1]], [0], 1, 3)
    with pytest.raises(ValueError, match=r"^epoch_new: 3, expected epoch_old \+ 1 = 2"):
        to_report(source)


# --- apply_marks ---------------------------------------------------------------

def test_apply_marks_before_a_reset_raises_and_calls_nothing(glue, backend):
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend.apply_marks(np.zeros(N, dtype=np.int8))
    assert glue.calls == before


def test_apply_marks_returns_the_new_state_and_its_report(backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    state, report = backend.apply_marks(np.zeros(N, dtype=np.int8))
    assert isinstance(state, SolverState) and isinstance(report, AdaptReport)
    assert state.mesh_epoch == first.mesh_epoch + 1 and state.time == first.time
    assert (report.epoch_old, report.epoch_new) == (first.mesh_epoch, state.mesh_epoch)
    assert (report.n_old, report.n_new) == (first.n_active, state.n_active)


def test_apply_marks_reads_applies_reads_and_reports_in_that_order(glue, backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    glue.calls.clear()
    backend.apply_marks(np.zeros(N, dtype=np.int8))
    assert glue.calls == ["mesh_state", "apply_marks", "mesh_state", "adapt_report"]


def test_the_report_is_made_from_the_glues_own_two_states(glue, backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    state, _ = backend.apply_marks(np.zeros(N, dtype=np.int8))
    before, after = glue.pairs[-1]
    assert (before.mesh_epoch, after.mesh_epoch) == (1, 2)
    # The state returned is made from the same read the report was.
    assert state.level is after.level


def test_every_report_array_is_frozen(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    _, report = backend.apply_marks(np.zeros(N, dtype=np.int8))
    for name in REPORT_ARRAYS:
        assert not getattr(report, name).flags.writeable
    assert report.realized.dtype == np.int8 and report.new_kind.dtype == np.int8
    assert report.new_to_old.dtype == np.int32 and report.new_to_old.shape == (N, 4)


def test_three_rounds_give_three_consecutive_reports(backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    reports = [backend.apply_marks(np.zeros(N, dtype=np.int8))[1] for _ in range(3)]
    assert [r.epoch_old for r in reports] == [first.mesh_epoch, first.mesh_epoch + 1, first.mesh_epoch + 2]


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
def test_a_refused_apply_marks_changes_nothing_and_makes_no_report(glue, backend, marks):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    with pytest.raises(ValueError, match=r"^marks: "):
        backend.apply_marks(marks)
    assert "apply_marks" not in glue.calls and "adapt_report" not in glue.calls
    assert backend.get_state().mesh_epoch == first.mesh_epoch


def test_adapt_returns_the_state_apply_marks_returns(glue, backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    state = backend._adapt(np.zeros(N, dtype=np.int8))
    assert isinstance(state, SolverState) and state.mesh_epoch == 2
    assert glue.calls[-1] == "adapt_report"

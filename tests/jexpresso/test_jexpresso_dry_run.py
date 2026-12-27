"""Tests for the Jexpresso backend's dry_run, against a stand-in for the glue
(backends/jexpresso/backend.py).

No Julia runs here. The stand-in's dry_run hands back a count and an int8
array it made, as the glue's DryRecord does, and counts the epoch as verbs.jl
does. What a round of marks would realize is the glue's and p4est's, judged
live by tools/jexpresso/bridge_b4/b41_adapter.py, run by hand (bridge roadmap
B4.1, recipes section 8.33).

Run: pytest tests/jexpresso/test_jexpresso_dry_run.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend
from contract.backend import OPTIONAL_VERBS, SolverBackend
from contract.solver_contract import COARSEN, HOLD, REFINE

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


class DryGlue:
    """The glue's twelve functions: dry_run predicts three more elements per REFINE mark and moves nothing."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.received: list[np.ndarray] = []
        self.runs: list[int] = []
        self.made: list[np.ndarray] = []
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
        self.runs.append(run)
        self.received.append(marks)
        realized = np.where(np.asarray(marks) == REFINE, REFINE, HOLD).astype(np.int8)
        self.made.append(realized)
        return types.SimpleNamespace(n_active=N + 3 * int((realized == REFINE).sum()), realized=realized)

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
    return DryGlue()


@pytest.fixture
def backend(glue, tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


def some_marks(dtype=np.int8) -> np.ndarray:
    return np.array([REFINE, HOLD, COARSEN, HOLD, REFINE, COARSEN], dtype=dtype)


# --- What the verb is ----------------------------------------------------------

def test_dry_run_is_one_of_the_names_the_session_fetches():
    assert "dry_run" in session.GLUE_NAMES


def test_dry_run_is_an_optional_verb_that_describe_lists(backend):
    assert "dry_run" in OPTIONAL_VERBS
    assert backend.describe().optional_verbs == frozenset({"dry_run", "get_snapshot"})
    assert isinstance(backend, SolverBackend)


OPTIONAL_CALLS = {
    "dry_run": lambda b: b.dry_run(some_marks()),
    "get_snapshot": lambda b: b.get_snapshot(),
    "reinitialize_ic": lambda b: b.reinitialize_ic(),
}


@pytest.mark.parametrize("verb", sorted(OPTIONAL_VERBS))
def test_an_optional_verb_is_listed_exactly_when_it_is_built(backend, verb):
    backend.reset({}, amr_freq=20, initial_level=0)
    try:
        OPTIONAL_CALLS[verb](backend)
        built = True
    except NotImplementedError:
        built = False
    assert (verb in backend.describe().optional_verbs) == built


# --- The call -------------------------------------------------------------------

def test_dry_run_before_a_reset_raises_and_calls_nothing(glue, backend):
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend.dry_run(some_marks())
    assert glue.calls == before and glue.received == []


def test_dry_run_reads_the_count_and_calls_the_glue_once(glue, backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    glue.calls.clear()
    backend.dry_run(some_marks())
    assert glue.calls == ["mesh_state", "dry_run"]


def test_dry_run_returns_an_int_and_the_glues_int8_array(glue, backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    n_active, realized = backend.dry_run(some_marks())
    assert type(n_active) is int and n_active == N + 6
    assert isinstance(realized, np.ndarray)
    assert realized.dtype == np.int8 and realized.shape == (N,)
    assert realized.tolist() == [REFINE, HOLD, HOLD, HOLD, REFINE, HOLD]
    assert np.shares_memory(realized, glue.made[0])


def test_the_realized_array_is_read_only(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    _, realized = backend.dry_run(some_marks())
    assert not realized.flags.writeable
    with pytest.raises(ValueError):
        realized[0] = HOLD


def test_dry_run_hands_the_glue_int8_marks_on_the_current_run(glue, backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    backend.dry_run(some_marks(np.int64))
    backend.dry_run([0] * N)
    assert [r.dtype for r in glue.received] == [np.int8, np.int8]
    assert glue.received[0].tolist() == some_marks().tolist()
    assert glue.runs == [glue.run, glue.run]


def test_dry_run_does_not_write_the_callers_marks(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    marks = some_marks()
    backend.dry_run(marks)
    assert marks.tolist() == some_marks().tolist()


# --- What it leaves alone ---------------------------------------------------------

def test_dry_run_moves_no_epoch_and_applies_nothing(glue, backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    for _ in range(3):
        backend.dry_run(some_marks())
    assert "apply_marks" not in glue.calls and "adapt_report" not in glue.calls
    after = backend.get_state()
    assert after.mesh_epoch == first.mesh_epoch and after.n_active == first.n_active
    assert after.time == first.time


def test_two_dry_runs_return_arrays_that_are_not_the_same_array(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    _, one = backend.dry_run(some_marks())
    _, two = backend.dry_run(some_marks())
    assert one.tolist() == two.tolist() and not np.shares_memory(one, two)


def test_apply_marks_after_a_dry_run_is_the_round_it_always_was(glue, backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    backend.dry_run(some_marks())
    glue.calls.clear()
    state, report = backend.apply_marks(some_marks())
    assert glue.calls == ["mesh_state", "apply_marks", "mesh_state", "adapt_report"]
    assert state.mesh_epoch == first.mesh_epoch + 1
    assert (report.epoch_old, report.epoch_new) == (first.mesh_epoch, first.mesh_epoch + 1)


# --- Refusals ---------------------------------------------------------------------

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
def test_a_refused_dry_run_never_reaches_the_glue(glue, backend, marks):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    with pytest.raises(ValueError, match=r"^marks: "):
        backend.dry_run(marks)
    assert "dry_run" not in glue.calls and glue.received == []
    assert backend.get_state().mesh_epoch == first.mesh_epoch

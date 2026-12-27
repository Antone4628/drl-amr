"""Tests for the Jexpresso backend's BackendFailure, against a stand-in for the
glue (backends/jexpresso/backend.py).

No Julia runs here. The stand-in's step_interval and apply_marks can be told
to raise as the Julia bridge raises: an error that carries the Julia exception
as its ``exception``. The stand-in's failure_message says, as the glue's does,
whether that exception is a RunFailure. What fails inside the solver, and what
the glue's run holds afterward, is judged live by
tools/jexpresso/bridge_b6/b65_adapter.py, run by hand (bridge roadmap B6.5).

Run: pytest tests/jexpresso/test_jexpresso_failure.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend
from contract.backend import BackendFailure
from contract.reports import IntervalReport

N = 6
T = 0.5
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")
INDICATORS = ("modal", "face_jump")
TEXT = 'The run failed at stage "solve", at time 0.0: the cause'


class RunFailure:
    """What the glue throws for a run that could not go on, as the bridge hands it over."""

    def __init__(self, text: str) -> None:
        self.text = text


class BridgeError(Exception):
    """What the Julia bridge raises: a Python error that carries the Julia exception."""

    def __init__(self, exception) -> None:
        super().__init__("a Julia error")
        self.exception = exception


def strip_mesh(epoch: int, time: float) -> types.SimpleNamespace:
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
        time=time,
        interval_T=0.5,
        dt_base=0.025,
        amr_freq=20,
        dt_stable=0.025,
        domain_lo=np.zeros(2),
        domain_hi=np.array([float(N), 1.0]),
        periodic=np.ones(2, dtype=bool),
    )


class FailureGlue:
    """The glue's thirteen functions. `raises` names a verb and the error its next call raises."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.asked: list[object] = []
        self.raises: dict[str, Exception] = {}
        self.epoch = 0
        self.run = 0
        self.time = 0.0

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
        self.time = 0.0
        return self.run

    def mesh_state(self, run):
        self.calls.append("mesh_state")
        return strip_mesh(self.epoch, self.time)

    def apply_marks(self, run, marks):
        self.calls.append("apply_marks")
        if "apply_marks" in self.raises:
            raise self.raises.pop("apply_marks")
        self.epoch += 1
        return run

    def adapt_report(self, before, after):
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
        return types.SimpleNamespace(n_active=N, realized=np.zeros(N, dtype=np.int8))

    def error_names(self):
        return INDICATORS, ("scalar", "per_variable")

    def aux_names(self):
        return ()

    def failure_message(self, exception):
        self.asked.append(exception)
        return exception.text if isinstance(exception, RunFailure) else None

    def compute_error(self, run, names, reduction):
        return [np.zeros((N, 1)) for _ in names]

    def step_interval(self, run, names, reduction, cadence):
        self.calls.append("step_interval")
        if "step_interval" in self.raises:
            raise self.raises.pop("step_interval")
        self.time += T
        return types.SimpleNamespace(
            time=np.float64(self.time),
            n_substeps=np.int64(20),
            dt=np.float64(0.025),
            acc=[np.full((N, 1), 2.0) for _ in names],
            n_samples=np.int64(21 if names else 0),
            mass=np.array([3.25]),
        )

    def ic_table(self):
        return types.SimpleNamespace(names=(), low=(), high=(), default=())

    def get_snapshot(self, run, *, write=False):
        return types.SimpleNamespace(path="/out/iter_1.pvtu", directory="/out", frame_index=1, time=0.0,
                                     mesh_epoch=0, n_active=1, pre_adapt=False, checkpoint="")

    def handles(self) -> dict:
        return {name: getattr(self, name) for name in session.GLUE_NAMES}


HOLD = np.zeros(N, dtype=np.int8)
# Every verb that needs an episode, as a call on a backend.
VERBS = {
    "get_state": lambda backend: backend.get_state(),
    "compute_error": lambda backend: backend.compute_error(["modal"], "scalar"),
    "apply_marks": lambda backend: backend.apply_marks(HOLD),
    "dry_run": lambda backend: backend.dry_run(HOLD),
    "step_interval": lambda backend: backend.step_interval([], "scalar", 1),
}


@pytest.fixture
def glue():
    return FailureGlue()


@pytest.fixture
def started(glue, tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    backend = JexpressoBackend(glue.handles(), "/bank/case", **CASE)
    backend.reset({}, amr_freq=20, initial_level=0)
    return backend


def fail_interval(glue, started) -> BackendFailure:
    """Make the next interval fail as the glue fails, and return what the adapter raised."""
    glue.raises["step_interval"] = BridgeError(RunFailure(TEXT))
    with pytest.raises(BackendFailure) as caught:
        started.step_interval(["modal"], "scalar", 1)
    return caught.value


# --- The name --------------------------------------------------------------------

def test_failure_message_is_one_of_the_names_the_session_fetches():
    assert "failure_message" in session.GLUE_NAMES


# --- A failed interval -----------------------------------------------------------

def test_a_run_failure_out_of_step_interval_is_a_backend_failure_with_the_glues_text(glue, started):
    bridge = BridgeError(RunFailure(TEXT))
    glue.raises["step_interval"] = bridge
    with pytest.raises(BackendFailure) as caught:
        started.step_interval(["modal"], "scalar", 1)
    assert str(caught.value) == TEXT
    assert caught.value.__cause__ is bridge


def test_the_failure_is_a_runtime_error_and_the_glue_is_asked_about_the_carried_exception(glue, started):
    failure = RunFailure(TEXT)
    glue.raises["step_interval"] = BridgeError(failure)
    with pytest.raises(RuntimeError):
        started.step_interval([], "scalar", 1)
    assert glue.asked == [failure]


@pytest.mark.parametrize("verb", sorted(VERBS))
def test_after_a_failed_interval_a_verb_raises_for_no_episode(glue, started, verb):
    fail_interval(glue, started)
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        VERBS[verb](started)
    assert glue.calls == before


def test_after_a_failed_interval_describe_still_returns(glue, started):
    fail_interval(glue, started)
    assert started.describe().indicators == INDICATORS


def test_a_reset_after_a_failure_begins_an_episode(glue, started):
    fail_interval(glue, started)
    state = started.reset({}, amr_freq=20, initial_level=0)
    assert state.time == 0.0 and state.mesh_epoch == 2
    report = started.step_interval(["modal"], "scalar", 1)
    assert isinstance(report, IntervalReport) and report.time == T


# --- What is not a failure -------------------------------------------------------

def test_another_julia_error_passes_through_and_the_episode_goes_on(glue, started):
    other = BridgeError(ValueError("a refusal, or a bug"))
    glue.raises["step_interval"] = other
    with pytest.raises(BridgeError) as caught:
        started.step_interval([], "scalar", 1)
    assert caught.value is other
    assert started.get_state().time == 0.0
    assert started.step_interval([], "scalar", 1).time == T


def test_an_error_that_carries_no_julia_exception_passes_through_unasked(glue, started):
    glue.raises["step_interval"] = KeyError("not from Julia")
    with pytest.raises(KeyError):
        started.step_interval([], "scalar", 1)
    assert glue.asked == []
    assert started.get_state().time == 0.0


def test_a_refusal_by_the_adapter_calls_nothing_and_keeps_the_episode(glue, started):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^cadence: "):
        started.step_interval(["modal"], "scalar", 0)
    assert glue.calls == before and glue.asked == []
    assert started.get_state().time == 0.0


# --- A failed round --------------------------------------------------------------

def test_a_run_failure_out_of_apply_marks_is_a_backend_failure_and_ends_the_episode(glue, started):
    bridge = BridgeError(RunFailure('The run failed at stage "adapt", at time 0.0: the rebuild'))
    glue.raises["apply_marks"] = bridge
    with pytest.raises(BackendFailure, match=r'at stage "adapt"') as caught:
        started.apply_marks(HOLD)
    assert caught.value.__cause__ is bridge
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        started.get_state()


def test_another_error_out_of_apply_marks_passes_through_and_the_episode_goes_on(glue, started):
    other = BridgeError(ValueError("a refusal, or a bug"))
    glue.raises["apply_marks"] = other
    with pytest.raises(BridgeError):
        started.apply_marks(HOLD)
    assert started.get_state().mesh_epoch == 1

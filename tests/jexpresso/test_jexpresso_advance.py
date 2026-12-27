"""Tests for the Jexpresso backend's private _advance, against a stand-in for
the glue (backends/jexpresso/backend.py).

No Julia runs here. The stand-in's step_interval moves a clock by one interval
and hands back a record with the glue's IntervalRecord fields, as numpy
scalars and arrays, and counts the epoch as verbs.jl does: an advance raises
none. _advance is the public step_interval with nothing accumulated, less the
rest of its report (bridge roadmap B6.3), so the stand-in takes the glue's
four arguments. What an interval does to a solution is the solver's, judged
live by tools/jexpresso/bridge_b6/b61_adapter.py, run by hand (bridge roadmap
B6.1). The public verb's own tests are test_jexpresso_interval.py.

Run: pytest tests/jexpresso/test_jexpresso_advance.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend
from contract.backend import SolverBackend

N = 6
T = 0.5
STEPS = 20
MASS = 3.25
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")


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


class AdvanceGlue:
    """The glue's twelve functions: step_interval moves the clock by T and raises no epoch."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.advanced: list[int] = []
        self.handed: list[tuple] = []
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
        return types.SimpleNamespace(n_active=N, realized=np.zeros(N, dtype=np.int8))

    def error_names(self):
        return (), ("scalar", "per_variable")

    def compute_error(self, run, names, reduction):
        return [np.zeros((N, 1)) for _ in names]

    def step_interval(self, run, names, reduction, cadence):
        self.calls.append("step_interval")
        self.advanced.append(run)
        self.handed.append((run, list(names), reduction, cadence))
        self.time += T
        return types.SimpleNamespace(
            time=np.float64(self.time),
            n_substeps=np.int64(STEPS),
            dt=np.float64(0.025),
            acc=[],
            n_samples=np.int64(0),
            mass=np.array([MASS]),
        )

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
    return AdvanceGlue()


@pytest.fixture
def backend(glue, tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


@pytest.fixture
def started(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    return backend


# --- What the method is ----------------------------------------------------------

def test_step_interval_is_one_of_the_names_the_session_fetches():
    assert "step_interval" in session.GLUE_NAMES


def test_advance_is_the_public_verb_with_nothing_accumulated(glue, started):
    started._advance()
    assert glue.handed == [(glue.run, [], "scalar", 1)]


def test_describe_is_unchanged_by_the_private_method(backend):
    assert backend.describe().optional_verbs == frozenset({"dry_run", "get_snapshot"})
    assert isinstance(backend, SolverBackend)


# --- The call --------------------------------------------------------------------

def test_advance_before_a_reset_raises_and_calls_nothing(glue, backend):
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend._advance()
    assert glue.calls == before


def test_advance_returns_the_time_and_the_step_count_as_python_numbers(started):
    time, n_substeps = started._advance()
    assert type(time) is float and time == T
    assert type(n_substeps) is int and n_substeps == STEPS


def test_one_call_of_the_glue_on_the_run_the_backend_holds(glue, started):
    before = len(glue.calls)
    started._advance()
    assert glue.calls[before:] == ["step_interval"]
    assert glue.advanced == [glue.run]


def test_an_advance_moves_the_time_and_not_the_epoch(started):
    first = started.get_state()
    started._advance()
    after = started.get_state()
    assert after.time == first.time + T
    assert after.mesh_epoch == first.mesh_epoch
    assert after.n_active == first.n_active


def test_two_advances_in_a_row_need_no_round_between(glue, started):
    assert started._advance() == (T, STEPS)
    assert started._advance() == (2 * T, STEPS)
    assert "apply_marks" not in glue.calls


def test_after_a_second_reset_the_new_run_is_advanced(glue, started):
    started._advance()
    started.reset({}, amr_freq=20, initial_level=0)
    assert started.get_state().time == 0.0
    started._advance()
    assert glue.advanced == [glue.run - 1, glue.run]

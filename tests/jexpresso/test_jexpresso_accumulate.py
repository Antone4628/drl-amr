"""Tests for the Jexpresso backend's private _accumulated, against a stand-in
for the glue (backends/jexpresso/backend.py).

No Julia runs here. The stand-in's step_interval takes the glue's four
arguments: it moves a clock by one interval and hands back one matrix per
name, a sample count and a mass, in the glue's IntervalRecord field names.
_accumulated is the public step_interval with no aux, less its mass (bridge
roadmap B6.3), so every call reaches the glue in that one form. What an
interval's maximum is on a solution is the solver's and the glue's, judged
live by tools/jexpresso/bridge_b6/b62_adapter.py, run by hand (bridge roadmap
B6.2). The public verb's own tests are test_jexpresso_interval.py.

Run: pytest tests/jexpresso/test_jexpresso_accumulate.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend

N = 6
T = 0.5
STEPS = 20
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")
INDICATORS = ("modal", "face_jump")
VALUES = {"modal": 2.0, "face_jump": 3.0}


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


class AccumulateGlue:
    """The glue's twelve functions: step_interval records what it is handed and returns a whole record."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.handed: list[tuple] = []
        self.made: list[np.ndarray] = []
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

    def compute_error(self, run, names, reduction):
        return [np.zeros((N, 1)) for _ in names]

    def step_interval(self, run, names, reduction, cadence):
        self.calls.append("step_interval")
        self.handed.append((run, list(names), reduction, cadence))
        self.time += T
        acc = [np.full((N, 1), VALUES[name]) for name in names]
        self.made = acc
        return types.SimpleNamespace(
            time=np.float64(self.time),
            n_substeps=np.int64(STEPS),
            dt=np.float64(0.025),
            acc=acc,
            n_samples=np.int64(STEPS + 1 if acc else 0),
            mass=np.array([3.25]),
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
    return AccumulateGlue()


@pytest.fixture
def backend(glue, tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


@pytest.fixture
def started(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    return backend


# --- Refused, with the glue not called ---------------------------------------------

def test_accumulated_before_a_reset_raises_and_calls_nothing(glue, backend):
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend._accumulated(["modal"], "scalar", 1)
    assert glue.calls == before


def test_an_unknown_indicator_is_refused_and_the_glue_is_not_called(glue, started):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^accumulate: unknown names \['zz'\]"):
        started._accumulated(["modal", "zz"], "scalar", 1)
    assert glue.calls == before


def test_an_unknown_reduction_is_refused_and_the_glue_is_not_called(glue, started):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^reduction: 'sum'"):
        started._accumulated(["modal"], "sum", 1)
    assert glue.calls == before


@pytest.mark.parametrize("cadence", [0, -1, 1.5, True, "2"])
def test_a_cadence_that_is_not_an_integer_of_at_least_one_is_refused(glue, started, cadence):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^cadence: "):
        started._accumulated(["modal"], "scalar", cadence)
    assert glue.calls == before


# --- The call ------------------------------------------------------------------------

def test_one_call_of_the_glue_with_the_names_the_reduction_and_the_cadence(glue, started):
    before = len(glue.calls)
    started._accumulated(["face_jump", "modal"], "per_variable", 5)
    assert glue.calls[before:] == ["step_interval"]
    assert glue.handed == [(glue.run, ["face_jump", "modal"], "per_variable", 5)]


def test_a_numpy_integer_cadence_reaches_the_glue_as_an_int(glue, started):
    started._accumulated(["modal"], "scalar", np.int64(4))
    cadence = glue.handed[-1][3]
    assert type(cadence) is int and cadence == 4


def test_a_repeated_name_is_asked_for_once(glue, started):
    _time, _steps, acc = started._accumulated(["modal", "face_jump", "modal"], "scalar", 1)
    assert glue.handed[-1][1] == ["modal", "face_jump"]
    assert list(acc) == ["modal", "face_jump"]


def test_no_name_hands_the_glue_an_empty_list_and_returns_no_array(glue, started):
    time, n_substeps, acc = started._accumulated([], "scalar", 3)
    assert glue.handed == [(glue.run, [], "scalar", 3)]
    assert (time, n_substeps, acc) == (T, STEPS, {})


# --- The return ----------------------------------------------------------------------

def test_the_return_is_the_time_the_step_count_and_acc_by_name(started):
    time, n_substeps, acc = started._accumulated(["face_jump", "modal"], "scalar", 1)
    assert type(time) is float and time == T
    assert type(n_substeps) is int and n_substeps == STEPS
    assert list(acc) == ["face_jump", "modal"]
    for name, array in acc.items():
        assert array.shape == (N, 1) and array.dtype == np.float64
        assert (array == VALUES[name]).all()


def test_acc_is_read_only_views_of_the_arrays_the_glue_made(glue, started):
    _time, _steps, acc = started._accumulated(["modal", "face_jump"], "scalar", 1)
    for made, array in zip(glue.made, acc.values(), strict=True):
        assert np.shares_memory(made, array)
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0, 0] = 1.0


def test_an_accumulated_interval_moves_the_time_and_not_the_epoch(started):
    first = started.get_state()
    started._accumulated(["modal"], "scalar", 1)
    after = started.get_state()
    assert after.time == first.time + T
    assert after.mesh_epoch == first.mesh_epoch
    assert after.n_active == first.n_active


# --- What is beside it ---------------------------------------------------------------

def test_advance_beside_it_returns_what_it_returned(glue, started):
    assert started._advance() == (T, STEPS)
    assert glue.handed == [(glue.run, [], "scalar", 1)]

"""Tests for the Jexpresso backend's get_snapshot and the snapshot in an interval's report,
against a stand-in for the glue (backends/jexpresso/backend.py; bridge roadmap B8.2).

No Julia runs here. The stand-in's get_snapshot hands back whatever record the
test gave it, and keeps the run and the keyword of every call. What a frame
holds on disk is the glue's and the solver's, judged live by
tools/jexpresso/bridge_b8/b82_adapter.py.

Run: pytest tests/jexpresso/test_jexpresso_snapshot.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend, to_snapshot
from contract.backend import BackendFailure
from contract.reports import PathSnapshot

N = 4
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")


def base_mesh(epoch: int) -> types.SimpleNamespace:
    """Four elements in a row at level 0, walled, in the glue's MeshState field names."""
    neighbors = np.full((N, 4, 2), -1, dtype=np.int32)
    neighbors[1:, 0, 0] = np.arange(N - 1)
    neighbors[:-1, 1, 0] = np.arange(1, N)
    return types.SimpleNamespace(
        level=np.zeros(N, dtype=np.int32),
        neighbors=neighbors,
        neighbor_wrap=np.zeros((N, 4), dtype=bool),
        family=np.full((N, 4), -1, dtype=np.int32),
        can_refine=np.ones(N, dtype=bool),
        can_coarsen=np.zeros(N, dtype=bool),
        centroid=np.column_stack([np.arange(N) + 0.5, np.full(N, 0.5)]).astype(np.float64),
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
        periodic=np.zeros(2, dtype=bool),
    )


def frame(**changes) -> types.SimpleNamespace:
    """A frame in the glue's FrameRecord field names: the callback's frame 2 at time 0.5."""
    fields = dict(path="/out/iter_2.pvtu", directory="/out", frame_index=2, time=0.5, mesh_epoch=1, n_active=N,
                  pre_adapt=True, checkpoint="")
    fields.update(changes)
    return types.SimpleNamespace(**fields)


class JuliaError(Exception):
    """An error as the Julia bridge raises it: the Julia exception is its ``exception``."""

    def __init__(self, exception):
        super().__init__("a Julia error")
        self.exception = exception


class SnapGlue:
    """The glue's functions a constructor, a reset, an interval and a snapshot call.

    get_snapshot returns ``record`` and keeps each call's run and keyword.
    step_interval returns a record whose ``frame`` is ``interval_frame``, or
    one with no such field when that is the text "absent". With ``fail`` set
    it raises as a failed interval does.
    """

    def __init__(self) -> None:
        self.record = frame()
        self.interval_frame = None
        self.fail = False
        self.asked: list[tuple] = []
        self.epoch = 0
        self.run = 0

    def load_case(self, directory, *, equations, expected_tree, expected_mesh_blob):
        return "case"

    def build_mesh(self, case):
        return "built"

    def start_run(self, built, **keywords):
        self.run += 1
        return self.run

    def reset_run(self, case, **keywords):
        self.epoch += 1
        self.run += 1
        return self.run

    def mesh_state(self, run):
        return base_mesh(self.epoch)

    def error_names(self):
        return (), ("scalar", "per_variable")

    def aux_names(self):
        return ()

    def ic_table(self):
        return types.SimpleNamespace(names=(), low=(), high=(), default=())

    def step_interval(self, run, names, reduction, cadence):
        if self.fail:
            raise JuliaError("a RunFailure")
        record = types.SimpleNamespace(time=0.5, n_substeps=20, dt=0.025, acc=[], n_samples=0, mass=np.ones(1))
        if self.interval_frame != "absent":
            record.frame = self.interval_frame
        return record

    def failure_message(self, exception):
        return "The run failed" if exception == "a RunFailure" else None

    def get_snapshot(self, run, *, write):
        self.asked.append((run, write))
        return self.record

    def handles(self) -> dict:
        return {name: getattr(self, name, None) for name in session.GLUE_NAMES}


@pytest.fixture
def glue(tmp_path, monkeypatch):
    """A stand-in glue, in a working directory with a meshes directory in it."""
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return SnapGlue()


@pytest.fixture
def backend(glue):
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


@pytest.fixture
def started(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    return backend


# --- What the verb is ----------------------------------------------------------

def test_get_snapshot_is_a_name_the_session_fetches_and_a_verb_describe_lists(backend):
    assert "get_snapshot" in session.GLUE_NAMES
    assert backend.describe().optional_verbs == frozenset({"dry_run", "get_snapshot"})


def test_get_snapshot_before_a_reset_raises_and_calls_nothing(glue, backend):
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend.get_snapshot(write=True)
    assert glue.asked == []


# --- The call -------------------------------------------------------------------

def test_write_is_false_by_default_and_reaches_the_glue_with_the_current_run(glue, started):
    started.get_snapshot()
    assert glue.asked == [(glue.run, False)]


def test_write_true_reaches_the_glue(glue, started):
    started.get_snapshot(write=True)
    assert glue.asked == [(glue.run, True)]


@pytest.mark.parametrize("value", [1, 0, "yes", None], ids=["one", "zero", "text", "none"])
def test_a_write_that_is_not_a_boolean_is_refused_before_the_glue_is_called(glue, started, value):
    with pytest.raises(ValueError, match=r"^write: .*, expected True or False$"):
        started.get_snapshot(write=value)
    assert glue.asked == []


# --- What comes back ---------------------------------------------------------------

def test_the_glues_record_comes_back_as_a_path_snapshot(started):
    assert started.get_snapshot() == PathSnapshot(
        path="/out/iter_2.pvtu", output_dir="/out", frame_index=2, time=0.5, mesh_epoch=1, n_active=N,
        pre_adapt=True, checkpoint_path=None,
    )


def test_a_checkpoint_the_glue_names_is_kept(glue, started):
    glue.record = frame(checkpoint="/out/iter_2/iter_2.p4est")
    assert started.get_snapshot().checkpoint_path == "/out/iter_2/iter_2.p4est"


def test_no_frame_in_the_episode_raises(glue, started):
    glue.record = None
    with pytest.raises(RuntimeError, match=r"^no frame: "):
        started.get_snapshot()
    assert glue.asked == [(glue.run, False)]


def test_to_snapshot_returns_plain_python_values():
    snapshot = to_snapshot(frame(frame_index=np.int64(7), time=np.float64(0.25), mesh_epoch=np.int64(3),
                                 n_active=np.int64(19), pre_adapt=np.bool_(False)))
    assert (type(snapshot.frame_index), type(snapshot.time), type(snapshot.mesh_epoch)) == (int, float, int)
    assert type(snapshot.n_active) is int and snapshot.pre_adapt is False
    assert (snapshot.frame_index, snapshot.time, snapshot.mesh_epoch, snapshot.n_active) == (7, 0.25, 3, 19)


# --- The snapshot in an interval's report -----------------------------------------------

def test_an_interval_that_wrote_a_frame_reports_it(glue, started):
    glue.interval_frame = frame(checkpoint="/out/iter_2/iter_2.p4est")
    report = started.step_interval((), "scalar", 1)
    assert report.snapshot == PathSnapshot(
        path="/out/iter_2.pvtu", output_dir="/out", frame_index=2, time=0.5, mesh_epoch=1, n_active=N,
        pre_adapt=True, checkpoint_path="/out/iter_2/iter_2.p4est",
    )


def test_an_interval_that_wrote_no_frame_reports_none(glue, started):
    glue.interval_frame = None
    assert started.step_interval((), "scalar", 1).snapshot is None


def test_an_interval_record_with_no_frame_field_reports_none(glue, started):
    glue.interval_frame = "absent"
    assert started.step_interval((), "scalar", 1).snapshot is None


# --- After a failure ---------------------------------------------------------------------

def test_after_a_failed_interval_the_verb_raises_until_a_reset(glue, started):
    glue.fail = True
    with pytest.raises(BackendFailure):
        started.step_interval((), "scalar", 1)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        started.get_snapshot(write=True)
    assert glue.asked == []
    glue.fail = False
    started.reset({}, amr_freq=20, initial_level=0)
    assert started.get_snapshot(write=True).frame_index == 2

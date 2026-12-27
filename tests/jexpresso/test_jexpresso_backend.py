"""Tests for the Jexpresso backend's own logic, against a stand-in for the glue
(backends/jexpresso/backend.py, backends/jexpresso/session.py).

No Julia runs here. The stand-in is ten plain Python functions with the
glue's names, which hand back a uniform base mesh in the glue's field names.
The live adapter is judged by tools/jexpresso/bridge_b2/b24_adapter.py, run by
hand (bridge roadmap B2.4, recipes section 8.28).

Run: pytest tests/jexpresso/test_jexpresso_backend.py -v
"""
from __future__ import annotations

import sys
import threading
import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import ARRAYS, JexpressoBackend, to_contract
from contract.backend import BackendInfo, SolverBackend
from contract.state import SolverState

NX, NY = 4, 3
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")


def base_mesh(epoch: int, amr_freq: int) -> types.SimpleNamespace:
    """A periodic NX-by-NY grid at level 0, in the glue's MeshState field names."""
    n = NX * NY
    ix, iy = np.arange(n) % NX, np.arange(n) // NX
    neighbors = np.full((n, 4, 2), -1, dtype=np.int32)
    neighbors[:, 0, 0] = (ix - 1) % NX + NX * iy
    neighbors[:, 1, 0] = (ix + 1) % NX + NX * iy
    neighbors[:, 2, 0] = ix + NX * ((iy - 1) % NY)
    neighbors[:, 3, 0] = ix + NX * ((iy + 1) % NY)
    wrap = np.stack([ix == 0, ix == NX - 1, iy == 0, iy == NY - 1], axis=1)
    return types.SimpleNamespace(
        level=np.zeros(n, dtype=np.int32),
        neighbors=neighbors,
        neighbor_wrap=wrap,
        family=np.full((n, 4), -1, dtype=np.int32),
        can_refine=np.ones(n, dtype=bool),
        can_coarsen=np.zeros(n, dtype=bool),
        centroid=np.column_stack([ix + 0.5, iy + 0.5]).astype(np.float64),
        h=np.ones((n, 2), dtype=np.float64),
        attributes=np.zeros((n, 0), dtype=np.float64),
        n_active=n,
        ndim=2,
        nvar=1,
        max_level=3,
        mesh_epoch=epoch,
        time=0.0,
        interval_T=amr_freq * 0.025,
        dt_base=0.025,
        amr_freq=amr_freq,
        dt_stable=0.025,
        domain_lo=np.zeros(2),
        domain_hi=np.array([float(NX), float(NY)]),
        periodic=np.ones(2, dtype=bool),
    )


class FakeGlue:
    """The glue's twelve functions, counting the epoch as verbs.jl does."""

    def __init__(self, deck_freq: int = 20) -> None:
        self.calls: list[tuple] = []
        self.epoch = 0
        self.freq = deck_freq
        self.run = 0

    def load_case(self, directory, *, equations, expected_tree, expected_mesh_blob):
        self.calls.append(("load_case", directory, equations, expected_tree, expected_mesh_blob))
        return "case"

    def build_mesh(self, case):
        self.calls.append(("build_mesh", case))
        return "built"

    def start_run(self, built):
        self.calls.append(("start_run", built))
        self.run += 1
        return self.run

    def reset_run(self, case, *, amr_freq):
        self.calls.append(("reset_run", case, amr_freq))
        self.freq = amr_freq
        self.epoch += 1
        self.run += 1
        return self.run

    def mesh_state(self, run):
        self.calls.append(("mesh_state", run))
        if run != self.run:
            raise RuntimeError("This run was replaced by a later start in this process")
        return base_mesh(self.epoch, self.freq)

    def apply_marks(self, run, marks):
        self.calls.append(("apply_marks", run))
        self.epoch += 1
        return run

    def adapt_report(self, before, after):
        self.calls.append(("adapt_report", before.mesh_epoch, after.mesh_epoch))
        n = NX * NY
        rows = np.full((n, 4), -1, dtype=np.int32)
        rows[:, 0] = np.arange(n)
        return types.SimpleNamespace(
            realized=np.zeros(n, dtype=np.int8),
            new_to_old=rows,
            new_kind=np.zeros(n, dtype=np.int8),
            epoch_old=before.mesh_epoch,
            epoch_new=after.mesh_epoch,
        )

    def dry_run(self, run, marks):
        self.calls.append(("dry_run", run))
        return types.SimpleNamespace(n_active=NX * NY, realized=np.zeros(NX * NY, dtype=np.int8))

    def error_names(self):
        self.calls.append(("error_names",))
        return (), ("scalar", "per_variable")

    def compute_error(self, run, names, reduction):
        self.calls.append(("compute_error", run, list(names), reduction))
        return [np.zeros((NX * NY, 1)) for _ in names]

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
def in_run_dir(tmp_path, monkeypatch):
    """A working directory with a meshes directory in it."""
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def fake():
    return FakeGlue()


@pytest.fixture
def backend(fake, in_run_dir):
    return JexpressoBackend(fake.handles(), "/bank/case", **CASE)


# --- The constructor ---------------------------------------------------------

def test_the_constructor_loads_builds_and_starts_once(fake, backend):
    assert fake.calls == [
        ("load_case", "/bank/case", "AdvDiff", "tree", "blob"),
        ("build_mesh", "case"),
        ("start_run", "built"),
        ("mesh_state", 1),
        ("error_names",),
    ]
    assert fake.epoch == 0


def test_the_case_directory_may_be_a_path(fake, in_run_dir):
    JexpressoBackend(fake.handles(), in_run_dir / "case", **CASE)
    assert fake.calls[0][1] == str(in_run_dir / "case")


def test_refused_without_a_meshes_directory(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="no meshes directory"):
        JexpressoBackend(fake.handles(), "/bank/case", **CASE)
    assert fake.calls == []


def test_refused_off_the_main_thread(fake, in_run_dir):
    raised = []

    def build():
        try:
            JexpressoBackend(fake.handles(), "/bank/case", **CASE)
        except RuntimeError as error:
            raised.append(str(error))

    worker = threading.Thread(target=build)
    worker.start()
    worker.join()
    assert len(raised) == 1 and "main thread" in raised[0]
    assert fake.calls == []


def test_a_handle_that_is_missing_is_a_key_error(fake, in_run_dir):
    handles = fake.handles()
    del handles["build_mesh"]
    with pytest.raises(KeyError, match="build_mesh"):
        JexpressoBackend(handles, "/bank/case", **CASE)


# --- The protocol and describe ---------------------------------------------------

def test_is_a_solver_backend(backend):
    assert isinstance(backend, SolverBackend)


def test_describe_needs_no_reset_and_is_read_from_the_first_start(backend):
    info = backend.describe()
    assert isinstance(info, BackendInfo)
    assert (info.ndim, info.nvar, info.max_level) == (2, 1, 3)
    assert info.indicators == () and info.reductions == ("scalar", "per_variable")
    assert dict(info.ic_params) == {}
    assert info.optional_verbs == frozenset({"dry_run", "get_snapshot"})


def test_describe_calls_nothing(fake, backend):
    before = list(fake.calls)
    backend.describe()
    backend.describe()
    assert fake.calls == before


def test_get_state_before_reset_raises(backend):
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend.get_state()


@pytest.mark.parametrize(
    "call",
    [
        lambda b: b.reinitialize_ic(),
    ],
    ids=["reinitialize_ic"],
)
def test_verbs_not_built_raise(backend, call):
    backend.reset({}, amr_freq=1, initial_level=0)
    with pytest.raises(NotImplementedError):
        call(backend)


# --- reset ---------------------------------------------------------------------

def test_reset_returns_the_base_mesh_at_epoch_1(fake, backend):
    state = backend.reset({}, amr_freq=20, initial_level=0)
    assert isinstance(state, SolverState)
    assert (state.n_active, state.ndim, state.nvar, state.max_level) == (NX * NY, 2, 1, 3)
    assert state.mesh_epoch == 1
    assert int(state.level.max()) == 0 and not state.can_coarsen.any() and state.can_refine.all()
    assert fake.calls[-2:] == [("reset_run", "case", 20), ("mesh_state", 2)]


def test_three_resets_return_epochs_1_2_3(backend):
    epochs = [backend.reset({}, amr_freq=20, initial_level=0).mesh_epoch for _ in range(3)]
    assert epochs == [1, 2, 3]


def test_reset_hands_amr_freq_to_the_glue_and_reads_the_interval_back(fake, backend):
    state = backend.reset({}, amr_freq=np.int64(1), initial_level=0)
    assert fake.calls[-2] == ("reset_run", "case", 1)
    assert type(fake.calls[-2][2]) is int
    assert (state.amr_freq, state.interval_T) == (1, 0.025)


@pytest.mark.parametrize(
    "arguments, error, message",
    [
        (dict(ic={"x0": 0.5}, amr_freq=1, initial_level=0), ValueError, r"^ic: unknown names \['x0'\]"),
        (dict(ic={}, amr_freq=0, initial_level=0), ValueError, r"^amr_freq: 0"),
        (dict(ic={}, amr_freq=1, initial_level=4), ValueError, r"^initial_level: 4, expected 0 to max_level = 3"),
        (dict(ic={}, amr_freq=1, initial_level=-1), ValueError, r"^initial_level: -1, expected 0 to max_level = 3"),
    ],
    ids=["ic", "amr_freq", "above_the_maximum_level", "below_level_0"],
)
def test_a_refused_reset_changes_nothing(fake, backend, arguments, error, message):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    before = list(fake.calls)
    with pytest.raises(error, match=message):
        backend.reset(**arguments)
    assert fake.calls == before
    assert backend.get_state().mesh_epoch == first.mesh_epoch


def test_a_refused_first_reset_leaves_no_episode(backend):
    with pytest.raises(ValueError):
        backend.reset({}, amr_freq=0, initial_level=0)
    with pytest.raises(RuntimeError, match=r"^no episode"):
        backend.get_state()


# --- get_state and to_contract ---------------------------------------------------

def test_get_state_reads_the_current_run_again(fake, backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    again = backend.get_state()
    assert fake.calls[-1] == ("mesh_state", 2)
    assert again.mesh_epoch == first.mesh_epoch
    for name in ARRAYS:
        assert np.array_equal(getattr(again, name), getattr(first, name))
        assert getattr(again, name) is not getattr(first, name)


def test_a_state_kept_across_a_reset_is_unchanged(backend):
    first = backend.reset({}, amr_freq=20, initial_level=0)
    kept = {name: getattr(first, name).copy() for name in ARRAYS}
    backend.reset({}, amr_freq=1, initial_level=0)
    assert first.mesh_epoch == 1 and first.amr_freq == 20
    for name in ARRAYS:
        assert np.array_equal(getattr(first, name), kept[name])


def test_to_contract_keeps_the_glue_arrays_and_freezes_them():
    source = base_mesh(epoch=5, amr_freq=4)
    state = to_contract(source)
    for name in ARRAYS:
        assert getattr(state, name) is getattr(source, name)
        assert not getattr(state, name).flags.writeable
    assert (state.mesh_epoch, state.amr_freq, state.interval_T) == (5, 4, 0.1)
    assert state.state_mean is None and state.element_id is None


def test_to_contract_refuses_a_wrong_dtype_by_field_name():
    source = base_mesh(epoch=1, amr_freq=1)
    source.level = source.level.astype(np.int64)
    with pytest.raises(ValueError, match=r"^level: dtype int64"):
        to_contract(source)


def test_arrays_names_every_array_field_of_the_state():
    state = to_contract(base_mesh(epoch=1, amr_freq=1))
    found = {name for name in SolverState.__dataclass_fields__ if isinstance(getattr(state, name), np.ndarray)}
    assert found == set(ARRAYS)


# --- session: the refusals that need no Julia ---------------------------------------

def test_glue_names_are_the_fifteen_the_backend_calls():
    assert session.GLUE_NAMES == (
        "load_case", "build_mesh", "start_run", "reset_run", "mesh_state", "apply_marks", "adapt_report", "dry_run",
        "error_names", "aux_names", "compute_error", "step_interval", "failure_message", "ic_table",
        "get_snapshot",
    )


def test_start_julia_refuses_a_missing_variable(monkeypatch):
    for name in session.REQUIRED:
        monkeypatch.setenv(name, "set")
    monkeypatch.delenv("JULIA_LOAD_PATH")
    with pytest.raises(RuntimeError, match=r"variables are not set: \['JULIA_LOAD_PATH'\]"):
        session.start_julia()
    assert "juliacall" not in sys.modules


def test_start_julia_refuses_numpy_before_juliacall(monkeypatch):
    # numpy is imported by this file, and juliacall never is in the suite.
    for name in session.REQUIRED:
        monkeypatch.setenv(name, "set")
    assert "juliacall" not in sys.modules
    with pytest.raises(RuntimeError, match=r"imported before juliacall"):
        session.start_julia()
    assert "juliacall" not in sys.modules


def test_glue_handles_loads_the_glue_and_fetches_each_name():
    seen = []

    class Main:
        def seval(self, text):
            seen.append(text)
            return text

    handles = session.glue_handles(Main())
    assert seen[0] == "using JexpressoGlue"
    assert handles == {name: "JexpressoGlue." + name for name in session.GLUE_NAMES}

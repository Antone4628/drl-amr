"""Tests for the Jexpresso backend's initial level, against a stand-in for
the glue (backends/jexpresso/backend.py; bridge roadmap B7.2).

No Julia runs here. The stand-in records the keywords reset_run is handed
and returns the base mesh whatever the level: what a level does to the mesh
is the glue's, and the live adapter is judged by
tools/jexpresso/bridge_b7/b72_adapter.py.

Run: pytest tests/jexpresso/test_jexpresso_level.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend

NX, NY = 4, 3
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")
NAMES = ("xc", "yc", "sx", "sy", "A", "hat")
LOW = (-5.0, 0.0, 0.5, 0.5, -2.0, 0.0)
HIGH = (5.0, 20.0, 2.0, 2.0, 2.0, 1.0)
DEFAULT = (0.0, 8.0, 1.0, 1.0, 1.0, 0.0)
GOOD = dict(zip(NAMES, DEFAULT, strict=True))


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
    """The glue's fourteen functions, with a record of the keywords of each reset."""

    def __init__(self, with_table: bool = True) -> None:
        self.with_table = with_table
        self.resets: list[dict] = []
        self.throws = False
        self.epoch = 0
        self.freq = 20
        self.run = 0

    def load_case(self, directory, *, equations, expected_tree, expected_mesh_blob):
        return "case"

    def build_mesh(self, case):
        return "built"

    def start_run(self, built):
        self.run += 1
        return self.run

    def reset_run(self, case, **keywords):
        self.resets.append(keywords)
        if self.throws:
            raise RuntimeError("the adapt to the level threw")
        self.freq = keywords["amr_freq"]
        self.epoch += 1
        self.run += 1
        return self.run

    def mesh_state(self, run):
        return base_mesh(self.epoch, self.freq)

    def ic_table(self):
        if not self.with_table:
            return types.SimpleNamespace(names=(), low=(), high=(), default=())
        return types.SimpleNamespace(names=NAMES, low=LOW, high=HIGH, default=DEFAULT)

    def error_names(self):
        return (), ("scalar", "per_variable")

    def aux_names(self):
        return ()

    def failure_message(self, exception):
        return None

    def unused(self, *args, **kwargs):
        raise AssertionError("a verb these tests do not call")

    apply_marks = adapt_report = dry_run = compute_error = step_interval = unused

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


@pytest.mark.parametrize("level", [1, 2, 3])
def test_a_level_above_0_reaches_the_glue_as_a_keyword(fake, backend, level):
    state = backend.reset(GOOD, amr_freq=20, initial_level=level)
    assert state.mesh_epoch == 1
    keywords = fake.resets[-1]
    assert set(keywords) == {"amr_freq", "ic", "initial_level"}
    assert keywords["initial_level"] == level and type(keywords["initial_level"]) is int


def test_level_0_hands_the_glue_no_level(fake, backend):
    backend.reset(GOOD, amr_freq=20, initial_level=0)
    assert set(fake.resets[-1]) == {"amr_freq", "ic"}


def test_the_default_level_is_1(fake, backend):
    backend.reset(GOOD, amr_freq=20)
    assert fake.resets[-1]["initial_level"] == 1


def test_a_numpy_integer_level_reaches_the_glue_as_an_int(fake, backend):
    backend.reset(GOOD, amr_freq=20, initial_level=np.int64(2))
    assert fake.resets[-1]["initial_level"] == 2 and type(fake.resets[-1]["initial_level"]) is int


@pytest.mark.parametrize(
    "level, message",
    [
        (4, r"^initial_level: 4, expected 0 to max_level = 3$"),
        (-1, r"^initial_level: -1, expected 0 to max_level = 3$"),
        (True, r"^initial_level: True, expected an integer$"),
        (1.5, r"^initial_level: 1\.5, expected an integer$"),
        ("1", r"^initial_level: '1', expected an integer$"),
    ],
    ids=["above_the_maximum", "below_0", "a_bool", "a_float", "a_text"],
)
def test_a_refused_level_changes_nothing(fake, backend, level, message):
    first = backend.reset(GOOD, amr_freq=20, initial_level=1)
    before = list(fake.resets)
    with pytest.raises(ValueError, match=message):
        backend.reset(GOOD, amr_freq=20, initial_level=level)
    assert fake.resets == before
    assert backend.get_state().mesh_epoch == first.mesh_epoch


def test_a_refused_level_on_a_first_reset_leaves_no_episode(backend):
    with pytest.raises(ValueError):
        backend.reset(GOOD, amr_freq=20, initial_level=4)
    with pytest.raises(RuntimeError, match=r"^no episode"):
        backend.get_state()


def test_a_reset_that_throws_in_the_glue_leaves_no_episode(fake, backend):
    backend.reset(GOOD, amr_freq=20, initial_level=1)
    fake.throws = True
    with pytest.raises(RuntimeError, match=r"^the adapt to the level threw"):
        backend.reset(GOOD, amr_freq=20, initial_level=2)
    with pytest.raises(RuntimeError, match=r"^no episode"):
        backend.get_state()
    fake.throws = False
    assert backend.reset(GOOD, amr_freq=20, initial_level=2).mesh_epoch == 2


def test_a_case_with_no_table_is_handed_a_level_and_no_values(in_run_dir):
    fake = FakeGlue(with_table=False)
    backend = JexpressoBackend(fake.handles(), "/bank/case", **CASE)
    backend.reset({}, amr_freq=20, initial_level=2)
    assert fake.resets[-1] == {"amr_freq": 20, "initial_level": 2}

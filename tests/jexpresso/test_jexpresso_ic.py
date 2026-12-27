"""Tests for the Jexpresso backend's initial-condition parameters, against a
stand-in for the glue (backends/jexpresso/backend.py; bridge roadmap B7.1).

No Julia runs here. The stand-in hands the backend a table of six parameters,
as the glue's ic_table does for the bridge's case, and records what reset_run
is handed. The live adapter is judged by
tools/jexpresso/bridge_b7/b71_adapter.py.

Run: pytest tests/jexpresso/test_jexpresso_ic.py -v
"""
from __future__ import annotations

import re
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
ABSENT = "absent"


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
    """The glue's fourteen functions, with a table of parameters and a record of each reset."""

    def __init__(self, with_table: bool = True) -> None:
        self.with_table = with_table
        self.resets: list[tuple] = []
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

    def reset_run(self, case, *, amr_freq, ic=ABSENT):
        self.resets.append((amr_freq, ic))
        self.freq = amr_freq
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


def test_describe_publishes_the_table_in_its_order(backend):
    params = backend.describe().ic_params
    assert list(params) == list(NAMES)
    assert dict(params) == {name: (low, high) for name, low, high in zip(NAMES, LOW, HIGH, strict=True)}
    assert all(type(bound) is float for bounds in params.values() for bound in bounds)


def test_reset_hands_the_values_to_the_glue_in_the_table_s_order(fake, backend):
    ic = {"hat": 0.5, "A": -1.5, "sy": 0.75, "sx": 1.5, "yc": 4.0, "xc": 1.25}
    state = backend.reset(ic, amr_freq=20, initial_level=0)
    assert state.mesh_epoch == 1
    amr_freq, values = fake.resets[-1]
    assert amr_freq == 20 and type(amr_freq) is int
    assert isinstance(values, np.ndarray) and values.dtype == np.float64 and values.shape == (6,)
    assert values.tolist() == [1.25, 4.0, 1.5, 0.75, -1.5, 0.5]


@pytest.mark.parametrize(
    "ic, message",
    [
        ({**GOOD, "x0": 0.5}, "ic: unknown names ['x0'], missing names []"),
        ({k: v for k, v in GOOD.items() if k != "hat"}, "ic: unknown names [], missing names ['hat']"),
        ({**GOOD, "xc": -5.5}, "ic['xc']: -5.5, expected within [-5.0, 5.0]"),
        ({**GOOD, "hat": 1.5}, "ic['hat']: 1.5, expected within [0.0, 1.0]"),
        ({**GOOD, "A": float("nan")}, "ic['A']: nan, expected within [-2.0, 2.0]"),
    ],
    ids=["an_unknown_name", "a_missing_name", "below_its_bound", "above_its_bound", "not_a_number"],
)
def test_a_refused_ic_changes_nothing(fake, backend, ic, message):
    first = backend.reset(GOOD, amr_freq=20, initial_level=0)
    before = list(fake.resets)
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        backend.reset(ic, amr_freq=20, initial_level=0)
    assert fake.resets == before
    assert backend.get_state().mesh_epoch == first.mesh_epoch


def test_both_ends_of_every_bound_are_accepted(fake, backend):
    backend.reset(dict(zip(NAMES, LOW, strict=True)), amr_freq=20, initial_level=0)
    backend.reset(dict(zip(NAMES, HIGH, strict=True)), amr_freq=20, initial_level=0)
    assert [values.tolist() for _, values in fake.resets] == [list(LOW), list(HIGH)]


def test_integers_are_handed_over_as_floats(fake, backend):
    backend.reset({**GOOD, "A": 2, "yc": 8}, amr_freq=20, initial_level=0)
    values = fake.resets[-1][1]
    assert values.dtype == np.float64 and values.tolist() == [0.0, 8.0, 1.0, 1.0, 2.0, 0.0]


def test_a_case_with_no_table_is_reset_with_no_ic(in_run_dir):
    fake = FakeGlue(with_table=False)
    backend = JexpressoBackend(fake.handles(), "/bank/case", **CASE)
    assert dict(backend.describe().ic_params) == {}
    backend.reset({}, amr_freq=20, initial_level=0)
    assert fake.resets == [(20, ABSENT)]
    with pytest.raises(ValueError, match=r"^ic: unknown names \['xc'\], missing names \[\]"):
        backend.reset({"xc": 0.0}, amr_freq=20, initial_level=0)

"""Tests for the Jexpresso backend's output argument, against a stand-in for the glue
(backends/jexpresso/backend.py; bridge roadmap B8.1).

No Julia runs here. The stand-in records the keywords each start and each
reset is called with. The live adapter with output off is judged by
tools/jexpresso/bridge_b8/b81_adapter.py.

Run: pytest tests/jexpresso/test_jexpresso_output.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend

N = 4
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")


def base_mesh(epoch: int, amr_freq: int) -> types.SimpleNamespace:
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
        interval_T=amr_freq * 0.025,
        dt_base=0.025,
        amr_freq=amr_freq,
        dt_stable=0.025,
        domain_lo=np.zeros(2),
        domain_hi=np.array([float(N), 1.0]),
        periodic=np.zeros(2, dtype=bool),
    )


class KeywordGlue:
    """The glue's functions the constructor and a reset call, keeping each start's and each reset's keywords."""

    def __init__(self) -> None:
        self.loads = 0
        self.starts: list[dict] = []
        self.resets: list[dict] = []
        self.epoch = 0
        self.freq = 20

    def load_case(self, directory, *, equations, expected_tree, expected_mesh_blob):
        self.loads += 1
        return "case"

    def build_mesh(self, case):
        return "built"

    def start_run(self, built, **keywords):
        self.starts.append(keywords)
        return len(self.starts)

    def reset_run(self, case, **keywords):
        self.resets.append(keywords)
        self.freq = keywords["amr_freq"]
        self.epoch += 1
        return len(self.starts) + len(self.resets)

    def mesh_state(self, run):
        return base_mesh(self.epoch, self.freq)

    def error_names(self):
        return (), ("scalar", "per_variable")

    def aux_names(self):
        return ()

    def ic_table(self):
        return types.SimpleNamespace(names=(), low=(), high=(), default=())

    def handles(self) -> dict:
        return {name: getattr(self, name, None) for name in session.GLUE_NAMES}


@pytest.fixture
def glue(tmp_path, monkeypatch):
    """A stand-in glue, in a working directory with a meshes directory in it."""
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return KeywordGlue()


def test_output_is_on_by_default_and_no_keyword_reaches_the_glue(glue):
    backend = JexpressoBackend(glue.handles(), "/bank/case", **CASE)
    backend.reset({}, amr_freq=20, initial_level=0)
    assert glue.starts == [{}]
    assert glue.resets == [{"amr_freq": 20}]


def test_output_off_tells_the_first_start(glue):
    JexpressoBackend(glue.handles(), "/bank/case", **CASE, output=False)
    assert glue.starts == [{"output": False}]


def test_output_off_tells_every_reset(glue):
    backend = JexpressoBackend(glue.handles(), "/bank/case", **CASE, output=False)
    backend.reset({}, amr_freq=20, initial_level=0)
    backend.reset({}, amr_freq=10, initial_level=0)
    assert glue.resets == [{"amr_freq": 20, "output": False}, {"amr_freq": 10, "output": False}]


def test_output_off_goes_with_a_level(glue):
    backend = JexpressoBackend(glue.handles(), "/bank/case", **CASE, output=False)
    backend.reset({}, amr_freq=20, initial_level=2)
    assert glue.resets == [{"amr_freq": 20, "initial_level": 2, "output": False}]


@pytest.mark.parametrize("value", [1, 0, "no", None], ids=["one", "zero", "text", "none"])
def test_an_output_that_is_not_a_boolean_is_refused_before_the_glue_is_called(glue, value):
    with pytest.raises(ValueError, match=r"^output: .*, expected True or False$"):
        JexpressoBackend(glue.handles(), "/bank/case", **CASE, output=value)
    assert glue.loads == 0 and glue.starts == []

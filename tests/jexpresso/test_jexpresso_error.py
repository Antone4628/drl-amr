"""Tests for the Jexpresso backend's compute_error, against a stand-in for the
glue (backends/jexpresso/backend.py).

No Julia runs here. The stand-in registers two names, hands back one fresh
Fortran-ordered float64 matrix per name it is asked for, as the glue's verb
does, and keeps what it was handed. What an indicator computes, and the
reductions, are the glue's: judged live by
tools/jexpresso/bridge_b5/b51_error.jl and b51_adapter.py, run by hand
(bridge roadmap B5.1, recipes section 8.35).

Run: pytest tests/jexpresso/test_jexpresso_error.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from agent.round_cache import RoundCache, read_round
from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend
from contract.backend import SolverBackend

N = 6
NVAR = 2
NAMES = ("ind_x", "ind_y")
REDUCTIONS = ("scalar", "per_variable")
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
        nvar=NVAR,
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


class Text:
    """A name that is not a str until str() is called on it, as a wrapped Julia String may be."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __str__(self) -> str:
        return self.text


class ErrorGlue:
    """The glue's twelve functions: compute_error makes one matrix per name and moves nothing.

    Matrix `ind_x` holds 1 + position in its first column and `ind_y` ten
    times that; a second column, under per_variable, holds the first doubled.
    """

    def __init__(self, short: int = 0) -> None:
        self.calls: list[str] = []
        self.received: list[tuple] = []
        self.made: list[np.ndarray] = []
        self.epoch = 0
        self.run = 0
        self.short = short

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
        return types.SimpleNamespace(n_active=N, realized=np.zeros(N, dtype=np.int8))

    def error_names(self):
        self.calls.append("error_names")
        return [Text(name) for name in NAMES], [Text(name) for name in REDUCTIONS]

    def compute_error(self, run, names, reduction):
        self.calls.append("compute_error")
        self.received.append((run, names, reduction))
        out = []
        for name in names:
            scale = 1.0 if name == "ind_x" else 10.0
            first = scale * (1.0 + np.arange(N))
            columns = [first] if reduction == "scalar" else [first, 2.0 * first]
            out.append(np.asfortranarray(np.column_stack(columns)))
        self.made.extend(out)
        return out[: len(out) - self.short]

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
def glue():
    return ErrorGlue()


@pytest.fixture
def backend(glue, in_run_dir):
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


@pytest.fixture
def started(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    return backend


def errors_calls(glue) -> int:
    return glue.calls.count("compute_error")


# --- What the verb is, and what describe() lists ----------------------------------

def test_the_two_names_are_among_those_the_session_fetches():
    assert "compute_error" in session.GLUE_NAMES and "error_names" in session.GLUE_NAMES


def test_describe_lists_the_glue_names_as_tuples_of_str(backend):
    info = backend.describe()
    assert info.indicators == NAMES and info.reductions == REDUCTIONS
    assert all(type(name) is str for name in info.indicators + info.reductions)
    assert isinstance(backend, SolverBackend)


def test_the_names_are_read_once_in_the_constructor(glue, started):
    started.describe()
    started.compute_error(NAMES, "scalar")
    started.describe()
    assert glue.calls.count("error_names") == 1
    assert glue.calls[0] == "mesh_state" and glue.calls[1] == "error_names"


# --- Before an episode ---------------------------------------------------------------

def test_compute_error_before_a_reset_raises_and_calls_nothing(glue, backend):
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend.compute_error(NAMES, "scalar")
    assert glue.calls == before


# --- What it returns -------------------------------------------------------------------

def test_one_array_per_name_in_the_order_asked(started):
    out = started.compute_error(NAMES, "scalar")
    assert list(out) == ["ind_x", "ind_y"]
    assert list(started.compute_error(NAMES[::-1], "scalar")) == ["ind_y", "ind_x"]
    assert list(started.compute_error(["ind_y"], "scalar")) == ["ind_y"]


def test_each_array_is_the_glue_matrix_as_a_read_only_float64_view(glue, started):
    out = started.compute_error(NAMES, "scalar")
    for position, name in enumerate(NAMES):
        array = out[name]
        assert array is glue.made[position]
        assert array.dtype == np.float64 and array.shape == (N, 1)
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0, 0] = 0.0
    assert out["ind_x"][:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert out["ind_y"][:, 0].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]


def test_the_columns_are_the_glue_columns_under_per_variable(started):
    out = started.compute_error(NAMES, "per_variable")
    for name in NAMES:
        assert out[name].shape == (N, NVAR)
        assert np.array_equal(out[name][:, 1], 2.0 * out[name][:, 0])


def test_two_calls_return_equal_arrays_that_are_not_the_same(started):
    first = started.compute_error(NAMES, "scalar")
    second = started.compute_error(NAMES, "scalar")
    for name in NAMES:
        assert np.array_equal(first[name], second[name])
        assert first[name] is not second[name] and not np.shares_memory(first[name], second[name])


def test_an_array_kept_across_later_calls_and_a_round_is_unchanged(started):
    kept = started.compute_error(NAMES, "scalar")
    copies = {name: kept[name].copy() for name in NAMES}
    started.compute_error(NAMES, "per_variable")
    started.apply_marks(np.zeros(N, dtype=np.int8))
    started.compute_error(NAMES[::-1], "scalar")
    for name in NAMES:
        assert np.array_equal(kept[name], copies[name])


# --- What reaches the glue -----------------------------------------------------------------

def test_one_call_of_the_glue_serves_every_name(glue, started):
    started.compute_error(NAMES, "scalar")
    assert errors_calls(glue) == 1
    run, names, reduction = glue.received[0]
    assert run == 2 and names == ["ind_x", "ind_y"] and reduction == "scalar"
    assert type(names) is list


def test_the_names_may_be_a_tuple_a_list_or_a_generator(glue, started):
    started.compute_error(NAMES, "scalar")
    started.compute_error(list(NAMES), "scalar")
    started.compute_error([name for name in NAMES], "scalar")
    assert [received[1] for received in glue.received] == [["ind_x", "ind_y"]] * 3


def test_a_repeated_name_is_dropped_and_the_first_kept(glue, started):
    out = started.compute_error(["ind_y", "ind_x", "ind_y"], "scalar")
    assert list(out) == ["ind_y", "ind_x"]
    assert glue.received[0][1] == ["ind_y", "ind_x"]


def test_no_name_returns_an_empty_mapping_and_does_not_call_the_glue(glue, started):
    assert started.compute_error([], "scalar") == {}
    assert started.compute_error((), "per_variable") == {}
    assert errors_calls(glue) == 0


def test_the_run_handed_over_is_the_one_the_last_reset_began(glue, started):
    started.compute_error(NAMES, "scalar")
    started.reset({}, amr_freq=20, initial_level=0)
    started.compute_error(NAMES, "scalar")
    assert [received[0] for received in glue.received] == [2, 3]


# --- What it refuses -----------------------------------------------------------------------

@pytest.mark.parametrize(
    "indicators, reduction, message",
    [
        (["ind_x", "nope"], "scalar", r"^indicators: unknown names \['nope'\], expected names from \['ind_x', "),
        (["true_error"], "scalar", r"^indicators: unknown names \['true_error'\]"),
        ("ind_x", "scalar", r"^indicators: unknown names \['i', 'n', 'd', '_', 'x'\]"),
        (["ind_x"], "mean", r"^reduction: 'mean', expected one of \['scalar', 'per_variable'\]"),
        ([], "mean", r"^reduction: 'mean'"),
        (["nope"], "mean", r"^indicators: unknown names \['nope'\]"),
    ],
    ids=["a_name", "true_error", "a_bare_string", "a_reduction", "a_reduction_with_no_name", "both"],
)
def test_a_refused_call_does_not_reach_the_glue(glue, started, indicators, reduction, message):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=message):
        started.compute_error(indicators, reduction)
    assert glue.calls == before


def test_a_glue_that_returns_too_few_arrays_is_an_error(in_run_dir):
    glue = ErrorGlue(short=1)
    backend = JexpressoBackend(glue.handles(), "/bank/case", **CASE)
    backend.reset({}, amr_freq=20, initial_level=0)
    with pytest.raises(ValueError):
        backend.compute_error(NAMES, "scalar")


# --- It changes nothing ----------------------------------------------------------------------

def test_compute_error_makes_one_glue_call_and_moves_no_epoch(glue, started):
    before = started.get_state()
    seen = len(glue.calls)
    started.compute_error(NAMES, "scalar")
    assert glue.calls[seen:] == ["compute_error"]
    after = started.get_state()
    assert after.mesh_epoch == before.mesh_epoch == 1 and glue.epoch == 1


def test_a_round_after_compute_error_is_the_round_without_it(glue, started):
    started.compute_error(NAMES, "scalar")
    state, report = started.apply_marks(np.zeros(N, dtype=np.int8))
    assert (state.mesh_epoch, report.epoch_old, report.epoch_new) == (2, 1, 2)


# --- The agent's read of a round -------------------------------------------------------------

@pytest.mark.parametrize("reduction, n_comp", [("scalar", 1), ("per_variable", NVAR)])
def test_read_round_builds_a_cache_with_one_call(glue, backend, reduction, n_comp):
    state = backend.reset({}, amr_freq=20, initial_level=0)
    cache = read_round(backend, state, NAMES, reduction)
    assert isinstance(cache, RoundCache)
    assert errors_calls(glue) == 1
    assert (cache.n_active, cache.n_comp, cache.indicators, cache.reduction) == (N, n_comp, NAMES, reduction)
    direct = backend.compute_error(NAMES, reduction)
    for name in NAMES:
        assert np.array_equal(cache.errors[name], direct[name])
        assert not cache.errors[name].flags.writeable

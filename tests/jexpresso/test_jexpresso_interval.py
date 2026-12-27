"""Tests for the Jexpresso backend's step_interval, against a stand-in for the
glue (backends/jexpresso/backend.py).

No Julia runs here. The stand-in's step_interval takes the glue's four
arguments, moves a clock by one interval and hands back the glue's
IntervalRecord fields: one matrix per name asked, a sample count, and one
mass per variable. What an interval's maximum and its mass are on a solution
is the solver's and the glue's, judged live by
tools/jexpresso/bridge_b6/b63_adapter.py, run by hand (bridge roadmap B6.3).

Run: pytest tests/jexpresso/test_jexpresso_interval.py -v
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backends.jexpresso import session
from backends.jexpresso.backend import JexpressoBackend
from contract.backend import SolverBackend
from contract.reports import AuxFields, IntervalReport

N = 6
T = 0.5
STEPS = 20
CASE = dict(equations="AdvDiff", expected_tree="tree", expected_mesh_blob="blob")
INDICATORS = ("modal", "face_jump")
VALUES = {"modal": 2.0, "face_jump": 3.0, "true_error": 5.0}
MASS = 3.25


def strip_mesh(epoch: int, time: float, nvar: int) -> types.SimpleNamespace:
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
        nvar=nvar,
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


class IntervalGlue:
    """The glue's twelve functions: step_interval records what it is handed and returns a whole record."""

    def __init__(self, nvar: int = 1) -> None:
        self.nvar = nvar
        self.calls: list[str] = []
        self.handed: list[tuple] = []
        self.made: dict[str, np.ndarray] = {}
        self.mass: np.ndarray | None = None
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
        return strip_mesh(self.epoch, self.time, self.nvar)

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

    def record_mass(self) -> np.ndarray:
        """One mass per variable, as the glue's Vector{Float64} arrives."""
        return MASS / np.arange(1, self.nvar + 1)

    def step_interval(self, run, names, reduction, cadence):
        self.calls.append("step_interval")
        self.handed.append((run, list(names), reduction, cadence))
        self.time += T
        columns = 1 if reduction == "scalar" else self.nvar
        self.made = {name: np.full((N, columns), VALUES[name]) for name in names}
        self.mass = self.record_mass()
        return types.SimpleNamespace(
            time=np.float64(self.time),
            n_substeps=np.int64(STEPS),
            dt=np.float64(0.025),
            acc=list(self.made.values()),
            n_samples=np.int64(STEPS + 1 if names else 0),
            mass=self.mass,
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


class FlatMassGlue(IntervalGlue):
    """A glue whose mass is a matrix: not what the contract's report takes."""

    def record_mass(self) -> np.ndarray:
        return np.full((1, 1), MASS)


def make(glue, tmp_path, monkeypatch) -> JexpressoBackend:
    (tmp_path / "meshes").mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    backend = JexpressoBackend(glue.handles(), "/bank/case", **CASE)
    backend.reset({}, amr_freq=20, initial_level=0)
    return backend


@pytest.fixture
def glue():
    return IntervalGlue()


@pytest.fixture
def backend(glue, tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    monkeypatch.chdir(tmp_path)
    return JexpressoBackend(glue.handles(), "/bank/case", **CASE)


@pytest.fixture
def started(backend):
    backend.reset({}, amr_freq=20, initial_level=0)
    return backend


# --- What the verb is ------------------------------------------------------------

def test_step_interval_is_built_and_is_not_an_optional_verb(started):
    assert isinstance(started, SolverBackend)
    assert started.describe().optional_verbs == frozenset({"dry_run", "get_snapshot"})
    assert isinstance(started.step_interval([], "scalar", 1), IntervalReport)


# --- Refused, with the glue not called -------------------------------------------

def test_before_a_reset_it_raises_and_calls_nothing(glue, backend):
    before = list(glue.calls)
    with pytest.raises(RuntimeError, match=r"^no episode: call reset first"):
        backend.step_interval(["modal"], "scalar", 1)
    assert glue.calls == before


def test_an_unknown_name_in_accumulate_is_refused(glue, started):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^accumulate: unknown names \['zz'\]"):
        started.step_interval(["modal", "zz"], "scalar", 1)
    assert glue.calls == before


@pytest.mark.parametrize("name", ["true_error", "zz"])
def test_an_unknown_name_in_aux_is_refused(glue, started, name):
    before = list(glue.calls)
    wanted = rf"^aux: unknown names \['{name}'\], expected names from \['modal', 'face_jump'\]"
    with pytest.raises(ValueError, match=wanted):
        started.step_interval(["modal"], "scalar", 1, aux=["face_jump", name])
    assert glue.calls == before


def test_an_unknown_reduction_is_refused(glue, started):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^reduction: 'sum'"):
        started.step_interval(["modal"], "sum", 1)
    assert glue.calls == before


@pytest.mark.parametrize("cadence", [0, -1, 1.5, True, "2"])
def test_a_cadence_that_is_not_an_integer_of_at_least_one_is_refused(glue, started, cadence):
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^cadence: "):
        started.step_interval(["modal"], "scalar", cadence)
    assert glue.calls == before


# --- The call --------------------------------------------------------------------

def test_one_call_of_the_glue_with_the_names_the_reduction_and_the_cadence(glue, started):
    before = len(glue.calls)
    started.step_interval(["face_jump", "modal"], "per_variable", np.int64(5))
    assert glue.calls[before:] == ["step_interval"]
    assert glue.handed == [(glue.run, ["face_jump", "modal"], "per_variable", 5)]
    assert type(glue.handed[0][3]) is int


def test_no_name_hands_the_glue_an_empty_list(glue, started):
    report = started.step_interval([], "scalar", 3)
    assert glue.handed == [(glue.run, [], "scalar", 3)]
    assert dict(report.acc) == {} and report.aux is None


def test_the_names_of_accumulate_and_aux_reach_the_glue_together_each_once(glue, started):
    started.step_interval(["modal", "modal"], "scalar", 1, aux=["face_jump", "modal", "face_jump"])
    assert glue.handed[-1][1] == ["modal", "face_jump"]


# --- The report ------------------------------------------------------------------

def test_the_report_carries_python_numbers_and_no_snapshot(started):
    report = started.step_interval(["modal"], "scalar", 1)
    assert type(report.time) is float and report.time == T
    assert type(report.n_substeps) is int and report.n_substeps == STEPS
    assert report.aux is None and report.snapshot is None


def test_acc_is_read_only_views_by_name_in_the_order_asked(glue, started):
    report = started.step_interval(["face_jump", "modal", "face_jump"], "scalar", 1)
    assert list(report.acc) == ["face_jump", "modal"]
    for name, array in report.acc.items():
        assert array.shape == (N, 1) and array.dtype == np.float64
        assert (array == VALUES[name]).all()
        assert np.shares_memory(array, glue.made[name])
        assert not array.flags.writeable


def test_mass_is_a_read_only_view_of_the_glues_one_per_variable(glue, started):
    report = started.step_interval([], "scalar", 1)
    assert report.mass.shape == (1,) and report.mass.dtype == np.float64
    assert report.mass[0] == MASS
    assert np.shares_memory(report.mass, glue.mass)
    assert not report.mass.flags.writeable
    with pytest.raises(ValueError):
        report.mass[0] = 0.0


def test_the_mass_is_returned_whatever_is_accumulated(started):
    bare = started.step_interval([], "scalar", 1)
    full = started.step_interval(["modal", "face_jump"], "scalar", 7, aux=["modal"])
    assert bare.mass.tobytes() == full.mass.tobytes()


def test_three_variables_give_three_masses_and_three_columns(tmp_path, monkeypatch):
    glue = IntervalGlue(nvar=3)
    backend = make(glue, tmp_path, monkeypatch)
    report = backend.step_interval(["modal"], "per_variable", 1, aux=["face_jump"])
    assert report.mass.shape == (3,)
    assert report.mass.tolist() == [MASS, MASS / 2, MASS / 3]
    assert report.acc["modal"].shape == (N, 3)
    assert report.aux.fields["face_jump"].shape == (N, 3)


def test_a_mass_that_is_not_one_dimensional_is_refused_at_the_seam(tmp_path, monkeypatch):
    backend = make(FlatMassGlue(), tmp_path, monkeypatch)
    with pytest.raises(ValueError, match=r"^mass: expected a 1-D numpy array"):
        backend.step_interval([], "scalar", 1)


# --- aux -------------------------------------------------------------------------

def test_a_name_in_aux_alone_is_in_aux_and_not_in_acc(glue, started):
    report = started.step_interval(["modal"], "scalar", 1, aux=["face_jump"])
    assert isinstance(report.aux, AuxFields)
    assert list(report.acc) == ["modal"]
    assert list(report.aux.fields) == ["face_jump"]
    array = report.aux.fields["face_jump"]
    assert np.shares_memory(array, glue.made["face_jump"])
    assert not array.flags.writeable


def test_a_name_in_both_is_one_array_in_both(started):
    report = started.step_interval(["modal", "face_jump"], "scalar", 1, aux=["modal"])
    assert list(report.aux.fields) == ["modal"]
    assert report.aux.fields["modal"] is report.acc["modal"]


def test_aux_with_nothing_accumulated(started):
    report = started.step_interval([], "scalar", 1, aux=["modal"])
    assert dict(report.acc) == {}
    assert list(report.aux.fields) == ["modal"]


# --- What an interval moves ------------------------------------------------------

def test_an_interval_moves_the_time_and_not_the_epoch(started):
    first = started.get_state()
    report = started.step_interval(["modal"], "scalar", 1)
    after = started.get_state()
    assert after.time == report.time == first.time + T
    assert after.mesh_epoch == first.mesh_epoch
    assert after.n_active == first.n_active


def test_two_intervals_in_a_row_need_no_round_between(started):
    assert started.step_interval([], "scalar", 1).time == T
    assert started.step_interval([], "scalar", 1).time == 2 * T


# --- The auxiliary fields (bridge roadmap B6.4) ----------------------------------

class ExactGlue(IntervalGlue):
    """A glue whose case has an exact solution: it offers true_error."""

    def aux_names(self):
        return ("true_error",)


def exact_pair(tmp_path, monkeypatch):
    glue = ExactGlue()
    return glue, make(glue, tmp_path, monkeypatch)


def test_a_case_with_no_exact_solution_lists_no_auxiliary_field(started):
    assert started.describe().aux_fields == ()


def test_describe_lists_true_error_apart_from_the_indicators(tmp_path, monkeypatch):
    _glue, backend = exact_pair(tmp_path, monkeypatch)
    info = backend.describe()
    assert info.indicators == INDICATORS
    assert info.aux_fields == ("true_error",)


def test_true_error_in_aux_comes_back_in_aux_alone(tmp_path, monkeypatch):
    glue, backend = exact_pair(tmp_path, monkeypatch)
    report = backend.step_interval(["modal"], "scalar", 1, aux=["true_error"])
    assert glue.handed[-1][1] == ["modal", "true_error"]
    assert list(report.acc) == ["modal"]
    assert list(report.aux.fields) == ["true_error"]
    array = report.aux.fields["true_error"]
    assert array.shape == (N, 1) and (array == VALUES["true_error"]).all()
    assert np.shares_memory(array, glue.made["true_error"])
    assert not array.flags.writeable


def test_true_error_with_nothing_accumulated(tmp_path, monkeypatch):
    _glue, backend = exact_pair(tmp_path, monkeypatch)
    report = backend.step_interval([], "scalar", 3, aux=["true_error"])
    assert dict(report.acc) == {}
    assert list(report.aux.fields) == ["true_error"]


def test_true_error_in_accumulate_is_refused(tmp_path, monkeypatch):
    glue, backend = exact_pair(tmp_path, monkeypatch)
    before = list(glue.calls)
    wanted = r"^accumulate: unknown names \['true_error'\], expected names from \['modal', 'face_jump'\]"
    with pytest.raises(ValueError, match=wanted):
        backend.step_interval(["modal", "true_error"], "scalar", 1)
    assert glue.calls == before


def test_compute_error_refuses_true_error_where_the_case_offers_it(tmp_path, monkeypatch):
    glue, backend = exact_pair(tmp_path, monkeypatch)
    before = list(glue.calls)
    with pytest.raises(ValueError, match=r"^indicators: unknown names \['true_error'\]"):
        backend.compute_error(["true_error"], "scalar")
    assert glue.calls == before


def test_an_unknown_name_in_aux_is_refused_against_both_lists(tmp_path, monkeypatch):
    glue, backend = exact_pair(tmp_path, monkeypatch)
    before = list(glue.calls)
    wanted = r"^aux: unknown names \['zz'\], expected names from \['modal', 'face_jump', 'true_error'\]"
    with pytest.raises(ValueError, match=wanted):
        backend.step_interval(["modal"], "scalar", 1, aux=["true_error", "zz"])
    assert glue.calls == before

"""The v2 SolverBackend over Jexpresso, through the JexpressoGlue package.

JexpressoBackend speaks the nine verbs of contract.backend.SolverBackend
(SOLVER_CONTRACT_V2 section 6) on one Jexpresso case held in this process
through juliacall. Six verbs are built: describe, get_state and a reset onto
the base mesh (bridge roadmap B2.4), apply_marks, which applies one round of
marks (B3.1) and returns the new state with its AdaptReport (B3.2), dry_run,
which predicts that round with no mesh built (B4.1) and which describe()
lists as an optional verb (B4.2), and compute_error, which returns the glue's
registered indicators by name under one of its two reductions (B5.1). The
other three raise NotImplementedError until their phases build them. One
remesh interval is advanced by the private _advance (B6.1), and by the
private _accumulated, which also returns the named indicators' maxima over
the interval (B6.2): the public step_interval returns a whole IntervalReport
and waits for its mass (B6.3).

The backend never imports juliacall. An entry script starts Julia and fetches
the glue's functions (backends/jexpresso/session.py) and hands them in, so a
test can hand in plain Python functions instead.

One backend per process: the glue loads one case per process, and the
constructor loads it. Every state array is a read-only view of an array the
glue made for that call and never writes again.
"""
from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from contract.backend import BackendInfo
from contract.reports import AdaptReport, IntervalReport, PathSnapshot
from contract.solver_contract import COARSEN, HOLD, REFINE
from contract.state import SolverState

# The glue's MeshState fields that are arrays, by SolverState's names.
ARRAYS = (
    "level",
    "neighbors",
    "neighbor_wrap",
    "family",
    "can_refine",
    "can_coarsen",
    "centroid",
    "h",
    "attributes",
    "domain_lo",
    "domain_hi",
    "periodic",
)


def to_contract(state) -> SolverState:
    """The contract's SolverState from the glue's MeshState.

    Every array is the glue's own, held as a view and frozen by SolverState.
    Nothing is computed here: the glue's field names are the contract's.
    """
    views = {name: np.asarray(getattr(state, name)) for name in ARRAYS}
    return SolverState(
        n_active=int(state.n_active),
        ndim=int(state.ndim),
        nvar=int(state.nvar),
        max_level=int(state.max_level),
        mesh_epoch=int(state.mesh_epoch),
        time=float(state.time),
        interval_T=float(state.interval_T),
        dt_base=float(state.dt_base),
        amr_freq=int(state.amr_freq),
        dt_stable=float(state.dt_stable),
        **views,
    )


# The glue's AdaptRecord fields that are arrays, by AdaptReport's names.
REPORT_ARRAYS = ("realized", "new_to_old", "new_kind")


def to_report(record) -> AdaptReport:
    """The contract's AdaptReport from the glue's AdaptRecord.

    Every array is the glue's own, held as a view and frozen by AdaptReport.
    Nothing is computed here: the glue's field names are the contract's.
    """
    views = {name: np.asarray(getattr(record, name)) for name in REPORT_ARRAYS}
    return AdaptReport(epoch_old=int(record.epoch_old), epoch_new=int(record.epoch_new), **views)


def check_marks(marks, n_active: int) -> np.ndarray:
    """Return one round of marks as an int8 array, or raise naming what is wrong.

    The mock's rule (backends/mock_quad/realize.py), so a caller meets the
    same error on both backends: one mark per element, an integer dtype,
    every value COARSEN, HOLD or REFINE.

    Raises:
        ValueError: If marks has the wrong shape, a non-integer dtype (bool
            is not one) or a value outside the vocabulary.
    """
    marks = np.asarray(marks)
    if marks.shape != (n_active,):
        raise ValueError(f"marks: shape {marks.shape}, expected ({n_active},)")
    if not np.issubdtype(marks.dtype, np.integer):
        raise ValueError(f"marks: dtype {marks.dtype}, expected an integer dtype")
    if not np.isin(marks, (COARSEN, HOLD, REFINE)).all():
        raise ValueError("marks: values must be COARSEN, HOLD or REFINE")
    return np.ascontiguousarray(marks, dtype=np.int8)


class JexpressoBackend:
    """SolverBackend over one Jexpresso case, loaded by the glue.

    The constructor loads the case, builds its mesh and starts it once, and
    reads nvar and max_level from that start and the indicators' and the
    reductions' names from the glue, so describe() needs no reset and calls
    nothing. That first start is not an episode: get_state raises until reset.

    Args:
        glue: The glue's functions by name, as session.glue_handles()
            returns them.
        case_dir: The case directory.
        equations: The name run_case takes first, such as "AdvDiff".
        expected_tree: Git's tree hash of the case directory.
        expected_mesh_blob: Git's blob hash of the deck's mesh file.

    Raises:
        RuntimeError: If called off the main thread, or from a working
            directory with no meshes in it.
    """

    def __init__(
        self,
        glue: Mapping,
        case_dir: str | Path,
        *,
        equations: str,
        expected_tree: str,
        expected_mesh_blob: str,
    ) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("JexpressoBackend: Julia is called from the main thread only")
        if not Path("meshes").is_dir():
            raise RuntimeError(f"JexpressoBackend: no meshes directory in {Path.cwd()}")
        self._glue = dict(glue)
        self._case = self._glue["load_case"](
            str(case_dir),
            equations=equations,
            expected_tree=expected_tree,
            expected_mesh_blob=expected_mesh_blob,
        )
        built = self._glue["build_mesh"](self._case)
        self._run = self._glue["start_run"](built)
        first = self._glue["mesh_state"](self._run)
        indicators, reductions = self._glue["error_names"]()
        self._info = BackendInfo(
            ndim=int(first.ndim),
            nvar=int(first.nvar),
            max_level=int(first.max_level),
            indicators=tuple(str(name) for name in indicators),
            reductions=tuple(str(name) for name in reductions),
            ic_params={},
            optional_verbs=frozenset({"dry_run"}),
        )
        self._episode = False

    # --- What this backend is ----------------------------------------------

    def describe(self) -> BackendInfo:
        """Return what this backend is and offers. No side effects."""
        return self._info

    # --- The episode and the state -----------------------------------------

    def reset(self, ic: Mapping[str, float], amr_freq: int, initial_level: int = 1) -> SolverState:
        """Begin an episode on the base mesh and return its first state.

        The mesh is built again and the case started again in this process;
        mesh_epoch rises by one. Everything is checked before anything
        changes.

        Args:
            ic: Empty: this backend publishes no IC parameter yet.
            amr_freq: Base steps per remesh interval, at least 1.
            initial_level: 0. Another level is built at bridge roadmap B7.2.

        Raises:
            ValueError: If ic is not empty or amr_freq is below 1.
            NotImplementedError: If initial_level is not 0.
        """
        if len(ic) != 0:
            raise ValueError(f"ic: unknown names {sorted(ic)}, this backend publishes no parameter")
        if not amr_freq >= 1:
            raise ValueError(f"amr_freq: {amr_freq}, expected at least 1")
        if initial_level != 0:
            raise NotImplementedError(f"reset: initial_level {initial_level}; only 0 is built (bridge roadmap B7.2)")
        self._run = self._glue["reset_run"](self._case, amr_freq=int(amr_freq))
        self._episode = True
        return self.get_state()

    def get_state(self) -> SolverState:
        """Return the current state. No side effects.

        Each call reads the mesh again, so two calls return equal arrays
        that are not the same objects.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        return to_contract(self._glue["mesh_state"](self._run))

    # --- The adapt -----------------------------------------------------------

    def apply_marks(self, marks: np.ndarray) -> tuple[SolverState, AdaptReport]:
        """Apply one round of marks and return the new state and the report.

        The glue converts the marks, clears the ineligible ones (a REFINE at
        max_level, a COARSEN where can_coarsen is false) and realizes the
        rest. mesh_epoch rises by one, for a round of all HOLD too; time does
        not advance. The report is made in the glue from the state read
        before the adapt and the state read after it: realized is defined by
        levels, so a mark that was cleared reads as one that was not
        realized.

        Raises:
            RuntimeError: If no episode has begun.
            ValueError: If marks has the wrong shape, a non-integer dtype or
                a value outside the vocabulary. Nothing is changed.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        before = self._glue["mesh_state"](self._run)
        checked = check_marks(marks, int(before.n_active))
        self._glue["apply_marks"](self._run, checked)
        after = self._glue["mesh_state"](self._run)
        record = self._glue["adapt_report"](before, after)
        return to_contract(after), to_report(record)

    def _adapt(self, marks: np.ndarray) -> SolverState:
        """Apply one round of marks and return the new state alone.

        The first of the two things apply_marks returns. Kept for the probes
        of bridge roadmap B3.1, which were written before the report existed.
        """
        return self.apply_marks(marks)[0]

    def dry_run(self, marks: np.ndarray) -> tuple[int, np.ndarray]:
        """Predict what apply_marks(marks) would realize, changing nothing.

        The glue converts the marks and clears the ineligible ones as
        apply_marks does, then adapts the forest alone: no mesh is built, the
        solution is not touched, mesh_epoch does not move and time does not
        advance. describe() lists the verb: on the harness's scripts its
        prediction is what apply_marks realizes (bridge roadmap B4.2).

        Returns:
            The predicted n_active, and the predicted realized flags,
            (n_active,) int8, a read-only view of an array the glue made for
            this call.

        Raises:
            RuntimeError: If no episode has begun.
            ValueError: If marks has the wrong shape, a non-integer dtype or
                a value outside the vocabulary. Nothing is changed.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        n_active = int(self._glue["mesh_state"](self._run).n_active)
        checked = check_marks(marks, n_active)
        record = self._glue["dry_run"](self._run, checked)
        realized = np.asarray(record.realized)
        realized.flags.writeable = False
        return int(record.n_active), realized

    # --- The indicators ------------------------------------------------------

    def compute_error(self, indicators: Sequence[str], reduction: str) -> dict[str, np.ndarray]:
        """Return one (n_active, n_comp) float64 array per indicator name.

        The glue reads the solution once and runs each named indicator on the
        variables the reduction chooses: every variable for per_variable, the
        one declared variable for scalar. Stateless: nothing is kept between
        calls, and the mesh, the solution, mesh_epoch and time are as they
        were. One call of the glue serves every name.

        Returns:
            The arrays by name, in the order asked, a repeated name once.
            Each is a read-only view of an array the glue made for this call.
            No name gives an empty mapping, and the glue is not called.

        Raises:
            RuntimeError: If no episode has begun.
            ValueError: If a name or the reduction is not one describe()
                lists. The glue is not called.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        unknown = [name for name in indicators if name not in self._info.indicators]
        if unknown:
            raise ValueError(
                f"indicators: unknown names {unknown}, expected names from {list(self._info.indicators)}"
            )
        if reduction not in self._info.reductions:
            raise ValueError(f"reduction: {reduction!r}, expected one of {list(self._info.reductions)}")
        names = list(dict.fromkeys(indicators))
        if not names:
            return {}
        out = {}
        for name, matrix in zip(names, self._glue["compute_error"](self._run, names, reduction), strict=True):
            view = np.asarray(matrix)
            view.flags.writeable = False
            out[name] = view
        return out

    # --- The advance -----------------------------------------------------------

    def _advance(self) -> tuple[float, int]:
        """Advance exactly one remesh interval and return the time and the step count.

        The two fields of the contract's IntervalReport that bridge roadmap
        B6.1 builds. The public step_interval returns the whole report and
        stays unbuilt until the report's mass exists (B6.3), as _adapt stood
        in for apply_marks before the AdaptReport existed. The mesh does not
        change and mesh_epoch does not rise. An interval with no round since
        the last one is legal: the glue poses its problem again.

        Raises:
            RuntimeError: If no episode has begun.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        record = self._glue["step_interval"](self._run)
        return float(record.time), int(record.n_substeps)

    def _accumulated(
        self, accumulate: Sequence[str], reduction: str, cadence: int
    ) -> tuple[float, int, dict[str, np.ndarray]]:
        """Advance one remesh interval and return the time, the step count and acc.

        acc is the maximum over the interval's samples of each named
        indicator: the state the interval starts from, the state after every
        cadence-th solver step, and always the state after the last. The
        three fields of the contract's IntervalReport that bridge roadmap
        B6.1 and B6.2 build. Like _advance it stands in for the public
        step_interval until the report's mass exists (B6.3). The mesh does
        not change and mesh_epoch does not rise.

        Returns:
            The time, the step count, and the arrays by name in the order
            asked, a repeated name once. Each is (n_active, n_comp) float64,
            a read-only view of an array the glue made for this call. No
            name gives an empty mapping, and the interval is advanced with
            nothing sampled.

        Raises:
            RuntimeError: If no episode has begun.
            ValueError: If a name or the reduction is not one describe()
                lists, or cadence is not an integer of at least 1. The glue
                is not called.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        unknown = [name for name in accumulate if name not in self._info.indicators]
        if unknown:
            raise ValueError(
                f"accumulate: unknown names {unknown}, expected names from {list(self._info.indicators)}"
            )
        if reduction not in self._info.reductions:
            raise ValueError(f"reduction: {reduction!r}, expected one of {list(self._info.reductions)}")
        if isinstance(cadence, bool) or not isinstance(cadence, int | np.integer) or cadence < 1:
            raise ValueError(f"cadence: {cadence!r}, expected an integer of at least 1")
        names = list(dict.fromkeys(accumulate))
        if not names:
            record = self._glue["step_interval"](self._run)
            return float(record.time), int(record.n_substeps), {}
        record = self._glue["step_interval"](self._run, names, reduction, int(cadence))
        acc = {}
        for name, matrix in zip(names, record.acc, strict=True):
            view = np.asarray(matrix)
            view.flags.writeable = False
            acc[name] = view
        return float(record.time), int(record.n_substeps), acc

    # --- Verbs not built yet -------------------------------------------------

    def step_interval(
        self, accumulate: Sequence[str], reduction: str, cadence: int, aux: Sequence[str] = ()
    ) -> IntervalReport:
        """Not built: bridge roadmap B6."""
        raise NotImplementedError("step_interval: built at bridge roadmap B6")

    def get_snapshot(self, write: bool = False) -> PathSnapshot:
        """Not built: bridge roadmap B8."""
        raise NotImplementedError("get_snapshot: built at bridge roadmap B8")

    def reinitialize_ic(self) -> None:
        """Not offered: training does not call it."""
        raise NotImplementedError("reinitialize_ic: not offered by the Jexpresso backend")
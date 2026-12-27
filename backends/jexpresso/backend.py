"""The v2 SolverBackend over Jexpresso, through the JexpressoGlue package.

JexpressoBackend speaks the nine verbs of contract.backend.SolverBackend
(SOLVER_CONTRACT_V2 section 6) on one Jexpresso case held in this process
through juliacall. Eight verbs are built: describe, get_state and a reset onto
the base mesh (bridge roadmap B2.4) that takes the case's initial-condition
parameters (B7.1) and a uniform starting level (B7.2), apply_marks, which
applies one round of
marks (B3.1) and returns the new state with its AdaptReport (B3.2), dry_run,
which predicts that round with no mesh built (B4.1) and which describe()
lists as an optional verb (B4.2), compute_error, which returns the glue's
registered indicators by name under one of its two reductions (B5.1), and
step_interval, which advances one remesh interval (B6.1) and returns an
IntervalReport with the named indicators' maxima over it (B6.2), each
variable's mass at its end (B6.3) and, in aux, the training-only fields the
case offers, the true error among them (B6.4).
A round or an interval that fails inside the solver raises the contract's
BackendFailure and ends the episode: every verb but describe and reset then
raises until a reset (B6.5).
get_snapshot returns a frame on disk as a PathSnapshot: one written on demand
into a directory of its own, or the last one written in the episode (B8.2).
reinitialize_ic raises NotImplementedError: this backend does not offer it.
The private _advance and _accumulated are step_interval with fewer returns,
kept for the probes of B6.1 and B6.2.

A backend built with output=False writes no frame and no checkpoint: its own
first start and every reset tell the glue so (B8.1). Output is on by default.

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

from contract.backend import BackendFailure, BackendInfo
from contract.reports import AdaptReport, AuxFields, IntervalReport, PathSnapshot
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


def to_snapshot(record) -> PathSnapshot:
    """The contract's PathSnapshot from the glue's FrameRecord.

    The glue's directory is the contract's output_dir, and its empty
    checkpoint text is the contract's None.
    """
    return PathSnapshot(
        path=str(record.path),
        output_dir=str(record.directory),
        frame_index=int(record.frame_index),
        time=float(record.time),
        mesh_epoch=int(record.mesh_epoch),
        n_active=int(record.n_active),
        pre_adapt=bool(record.pre_adapt),
        checkpoint_path=str(record.checkpoint) or None,
    )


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
    reads nvar and max_level from that start and the indicators', the
    reductions' and the auxiliary fields' names and the case's table of
    initial-condition parameters from the glue, so describe()
    needs no reset and calls nothing.
    That first start is not an episode: get_state raises until reset.

    Args:
        glue: The glue's functions by name, as session.glue_handles()
            returns them.
        case_dir: The case directory.
        equations: The name run_case takes first, such as "AdvDiff".
        expected_tree: Git's tree hash of the case directory.
        expected_mesh_blob: Git's blob hash of the deck's mesh file.
        output: Whether the solver writes frames and checkpoints as it runs.
            True by default. Training passes False (bridge roadmap B8.1).

    Raises:
        RuntimeError: If called off the main thread, or from a working
            directory with no meshes in it.
        ValueError: If output is not True or False.
    """

    def __init__(
        self,
        glue: Mapping,
        case_dir: str | Path,
        *,
        equations: str,
        expected_tree: str,
        expected_mesh_blob: str,
        output: bool = True,
    ) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("JexpressoBackend: Julia is called from the main thread only")
        if not Path("meshes").is_dir():
            raise RuntimeError(f"JexpressoBackend: no meshes directory in {Path.cwd()}")
        if not isinstance(output, bool):
            raise ValueError(f"output: {output!r}, expected True or False")
        self._output = output
        self._glue = dict(glue)
        self._case = self._glue["load_case"](
            str(case_dir),
            equations=equations,
            expected_tree=expected_tree,
            expected_mesh_blob=expected_mesh_blob,
        )
        built = self._glue["build_mesh"](self._case)
        # The keyword reaches the glue only when output is off, so with output
        # on the call is the one made before B8.1.
        start = {} if output else {"output": False}
        self._run = self._glue["start_run"](built, **start)
        first = self._glue["mesh_state"](self._run)
        indicators, reductions = self._glue["error_names"]()
        aux_fields = self._glue["aux_names"]()
        table = self._glue["ic_table"]()
        ic_params = {
            str(name): (float(low), float(high))
            for name, low, high in zip(table.names, table.low, table.high, strict=True)
        }
        self._info = BackendInfo(
            ndim=int(first.ndim),
            nvar=int(first.nvar),
            max_level=int(first.max_level),
            indicators=tuple(str(name) for name in indicators),
            reductions=tuple(str(name) for name in reductions),
            aux_fields=tuple(str(name) for name in aux_fields),
            ic_params=ic_params,
            optional_verbs=frozenset({"dry_run", "get_snapshot"}),
        )
        self._episode = False

    # --- What this backend is ----------------------------------------------

    def describe(self) -> BackendInfo:
        """Return what this backend is and offers. No side effects."""
        return self._info

    # --- The episode and the state -----------------------------------------

    def reset(self, ic: Mapping[str, float], amr_freq: int, initial_level: int = 1) -> SolverState:
        """Begin an episode on a uniform mesh and return its first state.

        The mesh is built again and the case started again in this process.
        The glue then refines the mesh uniformly to initial_level, by that
        many all-refine adapts, and samples the initial condition on the
        refined mesh. mesh_epoch rises by one, whatever the level. Everything
        is checked before anything changes. The values of ic reach the case
        through the glue: its initial condition and its exact solution read
        the same ones.
        With the backend's output off the episode writes no frame.

        Args:
            ic: One float per name in describe().ic_params, within its
                bounds, both ends allowed. Empty for a case that publishes
                no parameter.
            amr_freq: Base steps per remesh interval, at least 1.
            initial_level: The uniform level the episode starts at, an
                integer from 0 to describe().max_level, both allowed.

        Raises:
            ValueError: If ic has an unknown or a missing name or a value
                outside its bounds, amr_freq is below 1, or initial_level is
                not an integer or is out of range.
        """
        params = self._info.ic_params
        if set(ic) != set(params):
            unknown, missing = sorted(set(ic) - set(params)), sorted(set(params) - set(ic))
            raise ValueError(f"ic: unknown names {unknown}, missing names {missing}")
        for name, (low, high) in params.items():
            if not low <= ic[name] <= high:
                raise ValueError(f"ic[{name!r}]: {ic[name]}, expected within [{low}, {high}]")
        if not amr_freq >= 1:
            raise ValueError(f"amr_freq: {amr_freq}, expected at least 1")
        if isinstance(initial_level, bool) or not isinstance(initial_level, int | np.integer):
            raise ValueError(f"initial_level: {initial_level!r}, expected an integer")
        if not 0 <= initial_level <= self._info.max_level:
            raise ValueError(f"initial_level: {initial_level}, expected 0 to max_level = {self._info.max_level}")
        keywords = {"amr_freq": int(amr_freq)}
        if params:
            keywords["ic"] = np.array([float(ic[name]) for name in params], dtype=np.float64)
        if initial_level > 0:
            keywords["initial_level"] = int(initial_level)
        if not self._output:
            keywords["output"] = False
        # A reset that throws inside the glue leaves no episode: the run it
        # replaced is dead, and the new one may be marked broken.
        self._episode = False
        self._run = self._glue["reset_run"](self._case, **keywords)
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

    def _call(self, name: str, *args):
        """Call one of the glue's functions that can fail inside the solver.

        When a round or an interval cannot complete, the glue marks its run
        broken and throws its RunFailure. That arrives here as whatever error
        the Julia bridge raises, carrying the Julia exception as its
        ``exception``. The glue's failure_message says whether that is a
        RunFailure. If it is, the episode is over and BackendFailure is raised
        with its text. Any other error is a refusal or a bug, and is raised
        as it came.

        Raises:
            BackendFailure: If the glue threw a RunFailure.
        """
        try:
            return self._glue[name](*args)
        except Exception as error:  # the Julia bridge's error class is not imported here
            inner = getattr(error, "exception", None)
            text = None if inner is None else self._glue["failure_message"](inner)
            if text is None:
                raise
            self._episode = False
            raise BackendFailure(str(text)) from error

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
            BackendFailure: If the solver's rebuild throws. The episode is
                over, as after a failed interval.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        before = self._glue["mesh_state"](self._run)
        checked = check_marks(marks, int(before.n_active))
        self._call("apply_marks", self._run, checked)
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

    # --- The interval ----------------------------------------------------------

    def step_interval(
        self, accumulate: Sequence[str], reduction: str, cadence: int, aux: Sequence[str] = ()
    ) -> IntervalReport:
        """Advance exactly one remesh interval and return its report. No mesh change.

        acc is the maximum over the interval's samples of each indicator named
        in accumulate: the state the interval starts from, the state after
        every cadence-th solver step, and always the state after the last.
        aux names training-only fields: a registered indicator, or a field
        describe() lists in aux_fields, such as true_error where the case has
        an exact solution. They are accumulated over the same samples and
        returned apart, as AuxFields. A field of aux_fields is refused in
        accumulate: it is never part of acc. mass is each variable's total at
        the report's time, read once, after the advance. One call of the glue
        serves every name. mesh_epoch does not rise. An interval with no round
        since the last one is legal: the glue poses its problem again.

        snapshot is the last frame the solver's own output wrote during the
        interval, or None when it wrote none, which is every interval of a
        backend built with output off.

        Returns:
            An IntervalReport. acc holds the names of accumulate in the order
            asked, a repeated name once, each (n_active, n_comp) float64. aux
            holds the names of aux likewise, or is None when none is asked. A
            name asked in both is sampled once and is the same array in both.
            mass is (nvar,) float64. Every array is a read-only view of an
            array the glue made for this call. snapshot is a PathSnapshot or
            None.

        Raises:
            RuntimeError: If no episode has begun.
            ValueError: If a name of accumulate is not an indicator
                describe() lists, a name of aux is neither an indicator nor
                one of its aux_fields, the reduction is not one it lists, or
                cadence is not an integer of at least 1. The glue is not
                called.
            BackendFailure: If the solve throws, if a state, a sample or a
                mass is not finite, or if the interval does not reach its end.
                The glue has marked its run broken and the episode is over:
                every verb but describe and reset raises RuntimeError until a
                reset.
        """
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        allowed = {"accumulate": self._info.indicators, "aux": self._info.indicators + self._info.aux_fields}
        for label, asked in (("accumulate", accumulate), ("aux", aux)):
            unknown = [name for name in asked if name not in allowed[label]]
            if unknown:
                raise ValueError(f"{label}: unknown names {unknown}, expected names from {list(allowed[label])}")
        if reduction not in self._info.reductions:
            raise ValueError(f"reduction: {reduction!r}, expected one of {list(self._info.reductions)}")
        if isinstance(cadence, bool) or not isinstance(cadence, int | np.integer) or cadence < 1:
            raise ValueError(f"cadence: {cadence!r}, expected an integer of at least 1")
        acc_names = list(dict.fromkeys(accumulate))
        aux_names = list(dict.fromkeys(aux))
        names = list(dict.fromkeys([*acc_names, *aux_names]))
        record = self._call("step_interval", self._run, names, reduction, int(cadence))
        arrays = {}
        for name, matrix in zip(names, record.acc, strict=True):
            view = np.asarray(matrix)
            view.flags.writeable = False
            arrays[name] = view
        mass = np.asarray(record.mass)
        mass.flags.writeable = False
        # A record with no frame field reads as an interval that wrote no frame.
        frame = getattr(record, "frame", None)
        return IntervalReport(
            time=float(record.time),
            n_substeps=int(record.n_substeps),
            acc={name: arrays[name] for name in acc_names},
            mass=mass,
            aux=AuxFields(fields={name: arrays[name] for name in aux_names}) if aux_names else None,
            snapshot=None if frame is None else to_snapshot(frame),
        )

    def _advance(self) -> tuple[float, int]:
        """Advance one remesh interval and return the time and the step count.

        step_interval with nothing accumulated, less the rest of its report.
        Kept for the probes of bridge roadmap B6.1, which were written before
        the report existed.
        """
        report = self.step_interval((), "scalar", 1)
        return report.time, report.n_substeps

    def _accumulated(
        self, accumulate: Sequence[str], reduction: str, cadence: int
    ) -> tuple[float, int, dict[str, np.ndarray]]:
        """Advance one remesh interval and return the time, the step count and acc.

        step_interval with no aux, less its mass. Kept for the probes of
        bridge roadmap B6.2, which were written before the report existed.
        """
        report = self.step_interval(accumulate, reduction, cadence)
        return report.time, report.n_substeps, dict(report.acc)

    # --- The snapshot ----------------------------------------------------------

    def get_snapshot(self, write: bool = False) -> PathSnapshot:
        """Return a frame on disk, writing one first if write is True.

        With write=True the glue writes the current solution, on the current
        mesh and at the current time, into a directory of its own under the
        run's output directory, numbered by a count that is never reused. It
        works with the backend's output on or off. With write=False nothing
        is written, and the last frame of the episode is returned: the frame
        the reset wrote, a frame an interval's output wrote, or one written
        on demand, whichever came last. The state, mesh_epoch and time do not
        change either way.

        Returns:
            A PathSnapshot. Its output_dir is the directory a tool reads as a
            run directory, and its mesh_epoch says which mesh the frame shows,
            which may be older than the current one.

        Raises:
            ValueError: If write is not True or False.
            RuntimeError: If no episode has begun, or if write is False and
                no frame has been written in this episode.
        """
        if not isinstance(write, bool):
            raise ValueError(f"write: {write!r}, expected True or False")
        if not self._episode:
            raise RuntimeError("no episode: call reset first")
        record = self._glue["get_snapshot"](self._run, write=write)
        if record is None:
            raise RuntimeError("no frame: none was written in this episode, call get_snapshot(write=True)")
        return to_snapshot(record)

    # --- A verb not offered ----------------------------------------------------

    def reinitialize_ic(self) -> None:
        """Not offered: training does not call it."""
        raise NotImplementedError("reinitialize_ic: not offered by the Jexpresso backend")
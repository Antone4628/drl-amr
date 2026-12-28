"""Bridge B9.2: a full advection run through the contract with a threshold policy, in two arms, scored.

Four forms. The first three print lines the fourth reads.

    python b92_deploy.py --form control
    python b92_deploy.py --form arm --arm a
    python b92_deploy.py --form arm --arm b
    python b92_deploy.py --form native
    python b92_deploy.py --form judge --ctl F --arm-a F --arm-b F --native-out F

Every run is the bridge's case on the periodic 4 by 4 with the default pulse,
to time 19.5, through ``drivers.round_driver.RoundDriver.run_interval``, on an
adapter built with ``output=False``. A frame is written on demand with
``get_snapshot(write=True)`` and scored with the readers and the exact
solution of ``tools/bracket_2d.py``: the L2 error and the mass, each on the
frame's own mesh.

The threshold policy asks ``agent.round_queue.zone_distance`` for the asked
element's distance from the neutral zone under the interval's thresholds. It
refines above the zone, coarsens below it and holds inside it, and it holds
when the mask closes the action it would take. The indicator is ``modal``,
with relative thresholds at ``--alpha`` and ``--beta`` and the coarsen rule
``first_decider``.

The two arms cover the same time with the same number of rounds.

    arm a   amr_freq 30, three rounds an interval, 26 intervals of 0.75
    arm b   amr_freq 10, one round an interval, 78 intervals of 0.25

Each arm resets at level 3 and runs its episode twice in one process. The
second episode is the one timed, and it writes a frame at each of the 13
times 1.5, 3.0, ... 19.5, which both arms and the native run share.

``--form control`` measures how far ``modal`` falls from one uniform level to
the next, and runs three episodes in which every decision is a hold: level 1
at each arm's cadence and level 2 at arm a's. ``--form native`` scores the
frames of the native in-solve run of 2026-11-27 and starts no solver.

  C1   control: the largest modal value is positive and finite at levels 0 to 3
  C2   control: it falls by less than the neutral zone's width from level 1
       to 2 and from 2 to 3, so a refined element's children stay out of the
       coarsen class
  C3   control: each hold episode ends at 19.5 with its element count unchanged
  C4   control: each hold episode keeps its mass to 1e-12 relative
  C5   control: the two cadences on the level-1 mesh agree in L2 to 1e-9 relative
  C6   control: the level-2 hold episode's L2 is below the level-1 one's
  A1   an arm: the timed episode has the arm's interval count and ends at 19.5
  A2   an arm: the mass moves by at most 1e-12 relative over the episode
  A3   an arm: the second episode's intervals equal the first's, in time,
       element count, levels, mass and level array
  A4   an arm: the two episodes' last frames hold the same values
  A5   an arm: from the fourth interval on the mesh is below 1,024 elements
  A6   an arm: 13 frames, each with the element count the state had
  A7   an arm: each frame's mass by the bracket's weights equals the
       interval's reported mass to 1e-10 relative
  A8   an arm: the policy refined at least once and coarsened at least once
  L1   control, an arm: the sequence ran with no error
  N1   native: 41 frames, the last at time 20
  N2   native: a frame at each of the 13 times
  N3   native: the mass moves by at most 1e-12 relative over the 41 frames
  N4   native: no element is above level 1
  J1   judge: each of the four outputs ends in a result line that says OK
  J2   judge: arm a's L2 at 19.5 is below the native run's
  J3   judge: arm b's L2 at 19.5 is below the native run's
  J4   judge: arm a's L2 at 19.5 is below the level-1 hold episode's
  J5   judge: arm b's L2 at 19.5 is below the level-1 hold episode's

The check counts are 7 for the control, 9 for each arm, 4 for the native form
and 5 for the judge. Wall-clock times are printed and never judged. The exit
code is 0 when no check failed, 1 when one did and 2 when the command was
refused.
"""

import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
TOOLS = HERE.parents[1]
REPO = HERE.parents[3]

# The pulse the bridge's case had before it took parameters.
DEFAULT_IC = {"xc": 0.0, "yc": 8.0, "sx": 1.0, "sy": 1.0, "A": 1.0, "hat": 0.0}
INDICATOR = "modal"
MAX_LEVEL = 3
# Elements of the uniform mesh at the finest level, 16 * 4**3.
FULL_COUNT = 1024
T_END = 19.5
# The times, in units of the run's time, at which both arms and the native run have a frame.
SHARED_STEP = 1.5
SHARED_COUNT = 13
# amr_freq, rounds an interval and intervals to T_END.
ARMS = {"a": (30, 3, 26), "b": (10, 1, 78)}
MASS_TOL = 1.0e-12
FRAME_MASS_TOL = 1.0e-10
CADENCE_TOL = 1.0e-9
NATIVE = "output/AdvDiff/advection2d_dg_insolve_native/output-27Nov2026-074444"


def reach():
    """Put drl-amr, the runner's folder and B3.3's probe folder on the import path."""
    for folder in (REPO, TOOLS, TOOLS / "bridge_b3"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


class Checks:
    """Prints one line a check and counts the failed ones."""

    def __init__(self):
        self.failed = 0

    def __call__(self, signal, ok, *detail):
        self.failed += 0 if ok else 1
        line("check", signal, "OK" if ok else "FAIL", *detail)

    def finish(self, mode):
        line("result", mode, "OK" if self.failed == 0 else "FAIL", self.failed)
        line("mode_done", mode)
        return 0 if self.failed == 0 else 1


class Timed:
    """The four verbs the driver calls, with each verb's calls and seconds counted."""

    def __init__(self, backend):
        self.backend = backend
        self.calls = {}
        self.seconds = {}

    def clear(self):
        self.calls.clear()
        self.seconds.clear()

    def _call(self, name, *args):
        begin = time.perf_counter()
        try:
            return getattr(self.backend, name)(*args)
        finally:
            self.calls[name] = self.calls.get(name, 0) + 1
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - begin

    def reset(self, ic, amr_freq, initial_level):
        return self._call("reset", ic, amr_freq, initial_level)

    def compute_error(self, names, reduction):
        return self._call("compute_error", names, reduction)

    def apply_marks(self, marks):
        return self._call("apply_marks", marks)

    def step_interval(self, accumulate, reduction, cadence):
        return self._call("step_interval", accumulate, reduction, cadence)


def open_backend(args):
    """Start Julia, then build the one adapter of this process on the periodic mesh, with output off."""
    reach()
    import bridge_regression as runner
    from b33_harness import CASE, EQUATIONS, MESHES, TREE

    mesh_file, blob, _ = MESHES["periodic"]
    cases = Path(args.cases).resolve() if args.cases else runner.K
    # The deck reads the mesh's path from the environment when the case is loaded.
    os.environ["BRIDGE_MESH"] = "./meshes/gmsh_grids/" + mesh_file
    line("record", "cwd", os.getcwd())

    # Julia starts before numpy is imported: the session module imports neither.
    from backends.jexpresso import session

    begin = time.perf_counter()
    jl = session.start_julia()
    line("record", "juliacall_up_s", round(time.perf_counter() - begin, 2))

    from backends.jexpresso.backend import JexpressoBackend

    glue = session.glue_handles(jl)
    begin = time.perf_counter()
    backend = JexpressoBackend(
        glue, str(cases / CASE), equations=EQUATIONS, expected_tree=TREE, expected_mesh_blob=blob, output=False
    )
    print(flush=True)
    line("record", "backend_built_s", round(time.perf_counter() - begin, 2))
    return backend


def make_driver(timed, rounds, args):
    """A RoundDriver whose spec holds the policy's values and this arm's rounds an interval."""
    from agent.round_observation import ObservationConfig
    from agent.round_spec import ObservationSpec
    from drivers.round_driver import RoundDriver

    config = ObservationConfig(
        indicator=INDICATOR,
        reduction="scalar",
        alpha=args.alpha,
        element_budget=FULL_COUNT,
        normalization="relative",
        floor_decades=8.0,
    )
    spec = ObservationSpec(
        observation=config,
        beta=args.beta,
        coarsen_rule="first_decider",
        ndim=2,
        max_level=MAX_LEVEL,
        n_rounds=rounds,
        n_comp=1,
    )
    return RoundDriver(timed, spec)


class Threshold:
    """The threshold policy: an action from the asked element's distance from the neutral zone."""

    def __init__(self, driver):
        from agent.round_queue import zone_distance

        self.driver = driver
        self.zone_distance = zone_distance
        self.cache = None
        self.distance = None
        # Decisions committed, by action index: coarsen, hold, refine.
        self.committed = [0, 0, 0]
        # Decisions the mask turned into a hold.
        self.masked = 0

    def __call__(self, features, mask):
        driver = self.driver
        if driver.cache is not self.cache:
            # A new round: one distance an element, under the thresholds the interval holds.
            self.cache = driver.cache
            config = driver.spec.observation
            self.distance = self.zone_distance(self.cache.errors[config.indicator], config, *driver.thresholds)
        distance = self.distance[driver.position]
        action = 2 if distance > 0 else 0 if distance < 0 else 1
        if not mask[action]:
            self.masked += 1
            action = 1
        self.committed[action] += 1
        return action


def hold(features, mask):
    """The policy of the control's episodes: every decision is a hold."""
    return 1


def shared(when):
    """Whether a time is one of the 13 that both arms and the native run have a frame at."""
    count = round(when / SHARED_STEP)
    return 1 <= count <= SHARED_COUNT and abs(when - count * SHARED_STEP) < 1.0e-9


def scorer():
    """The bracket's readers and exact solution, as one function of a frame."""
    import numpy as np

    from tools.analytic_operator_2d import GATE_DOMAIN, GATE_NEX, GATE_NEY, GATE_NOP, wall_axes
    from tools.analytic_operator_2d_mortar import geometric_mass
    from tools.bracket_2d import gaussian_exact, load_frames
    from tools.gate_2d_mortar import Mesh2

    def score(x, y, q, when):
        mesh = Mesh2(x, y, GATE_NOP, GATE_DOMAIN, GATE_NEX, GATE_NEY, walls=wall_axes(()))
        weights = geometric_mass(mesh)
        error = q - gaussian_exact(x, y, when)
        return {
            "l2": float(np.sqrt(weights @ error**2)),
            "mass": float(weights @ q),
            "nelem": int(mesh.nelem),
            "levels": np.bincount(mesh.level, minlength=MAX_LEVEL + 1).tolist(),
        }

    return score, load_frames


def score_line(run, when, scored):
    levels = "/".join(str(n) for n in scored["levels"])
    line("score", run, f"{when:.2f}", repr(scored["l2"]), repr(scored["mass"]), scored["nelem"], levels)


def episode(tag, driver, timed, backend, amr_freq, level, intervals, decide, frames):
    """One episode through the driver. Returns its intervals, its frames by time, and its seconds.

    frames is "shared" for a frame at each shared time, or "last" for one at the end. The seconds are
    the driver's alone: the time a frame takes to write is left out.
    """
    import numpy as np

    timed.clear()
    rows, shots = [], {}
    begin = time.perf_counter()
    driver.reset(DEFAULT_IC, amr_freq, level)
    seconds = time.perf_counter() - begin
    for index in range(intervals):
        begin = time.perf_counter()
        records, report = driver.run_interval(decide)
        if index < intervals - 1:
            driver.begin_interval()
        spent = time.perf_counter() - begin
        seconds += spent
        state = driver.state
        when = float(report.time)
        levels = np.bincount(np.asarray(state.level), minlength=MAX_LEVEL + 1).tolist()
        digest = hashlib.sha256(np.ascontiguousarray(state.level).tobytes()).hexdigest()[:16]
        mass = float(np.asarray(report.mass)[0])
        rows.append((when, int(state.n_active), tuple(levels), mass.hex(), digest))
        overshoot = sum(record.overshoot for record in records)
        shown = "/".join(str(n) for n in levels)
        line("interval", tag, index + 1, f"{when:.2f}", state.n_active, shown, mass.hex(), overshoot, round(spent, 4))
        last = index == intervals - 1
        if (frames == "shared" and shared(when)) or (frames == "last" and last):
            shots[when] = (backend.get_snapshot(write=True).output_dir, int(state.n_active), mass)
    line("time", tag, "episode_s", round(seconds, 3))
    for name in sorted(timed.seconds):
        line("time", tag, name, timed.calls[name], round(timed.seconds[name], 3))
    line("time", tag, "python_side_s", round(seconds - sum(timed.seconds.values()), 3))
    return rows, shots, seconds


def mass_drift(rows):
    """The largest relative move of the mass from the first interval's, over an episode."""
    masses = [float.fromhex(row[3]) for row in rows]
    return max(abs(m - masses[0]) for m in masses) / abs(masses[0])


def run_control(args):
    check = Checks()
    line("record", "form", "control")
    line("record", "alpha_beta", args.alpha, args.beta)
    error_text = ""
    try:
        backend = open_backend(args)
        import numpy as np

        score, load_frames = scorer()
        timed = Timed(backend)

        # How far the indicator's largest value falls from one uniform level to the next, at time 0.
        peaks = []
        for level in range(MAX_LEVEL + 1):
            state = backend.reset(DEFAULT_IC, 30, level)
            values = np.asarray(backend.compute_error([INDICATOR], "scalar")[INDICATOR])
            peaks.append(float(values.max()))
            # The solver's output before this ends without a newline, so the line is started here.
            print(flush=True)
            line("peak", level, state.n_active, repr(peaks[-1]), repr(float(values.min())))
        check("C1", all(math.isfinite(p) and p > 0 for p in peaks), "the_largest_modal_value_is_positive_and_finite")
        drops = [math.log10(peaks[level] / peaks[level + 1]) for level in range(MAX_LEVEL)]
        width = (args.beta - 1.0) * -math.log10(args.alpha)
        line("drop", "decades_from_each_level_to_the_next", *(round(d, 4) for d in drops))
        line("drop", "neutral_zone_decades", round(width, 4))
        check("C2", drops[1] < width and drops[2] < width, "a_refine_lowers_modal_by_less_than_the_zone's_width")

        # Three episodes of holds: level 1 at each arm's cadence, and level 2 at arm a's.
        runs = (("hold_l1_a", 1, "a"), ("hold_l1_b", 1, "b"), ("hold_l2_a", 2, "a"))
        ended, drifts, l2 = [], [], {}
        for tag, level, arm in runs:
            amr_freq, rounds, intervals = ARMS[arm]
            driver = make_driver(timed, rounds, args)
            rows, shots, _ = episode(tag, driver, timed, backend, amr_freq, level, intervals, hold, "last")
            count = 16 * 4**level
            ended.append(abs(rows[-1][0] - T_END) < 1.0e-12 and all(row[1] == count for row in rows))
            drifts.append(mass_drift(rows))
            folder = shots[rows[-1][0]][0]
            _, when, x, y, q = load_frames(folder)[0]
            scored = score(x, y, q, when)
            score_line(tag, when, scored)
            l2[tag] = scored["l2"]
        check("C3", all(ended), "each_hold_episode_ends_at_19.5_on_its_own_mesh", ended)
        check("C4", max(drifts) <= MASS_TOL, "each_hold_episode_keeps_its_mass", *(f"{d:.3e}" for d in drifts))
        apart = abs(l2["hold_l1_a"] - l2["hold_l1_b"]) / l2["hold_l1_a"]
        check("C5", apart <= CADENCE_TOL, "the_two_cadences_agree_in_l2_on_one_mesh", f"{apart:.3e}")
        check("C6", l2["hold_l2_a"] < l2["hold_l1_a"], "the_finer_uniform_mesh_scores_lower")
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text, "the_sequence_ran")
    return check.finish("b92_control")


def run_arm(args):
    check = Checks()
    arm = args.arm
    amr_freq, rounds, intervals = ARMS[arm]
    tag = f"arm_{arm}"
    line("record", "form", tag)
    line("record", "amr_freq_rounds_intervals", amr_freq, rounds, intervals)
    line("record", "alpha_beta", args.alpha, args.beta)
    error_text = ""
    try:
        backend = open_backend(args)
        import numpy as np

        score, load_frames = scorer()
        timed = Timed(backend)
        driver = make_driver(timed, rounds, args)

        # The first episode pays every first visit to a mesh. The second is the one timed.
        first_policy = Threshold(driver)
        first, first_shots, _ = episode(
            tag + "_first", driver, timed, backend, amr_freq, MAX_LEVEL, intervals, first_policy, "last"
        )
        policy = Threshold(driver)
        rows, shots, seconds = episode(tag, driver, timed, backend, amr_freq, MAX_LEVEL, intervals, policy, "shared")
        line("record", "committed_coarsen_hold_refine", *policy.committed)
        line("record", "masked_into_a_hold", policy.masked)
        line("record", "mean_n_active", round(sum(row[1] for row in rows) / len(rows), 1))
        line("record", "max_n_active_from_the_fourth_interval", max(row[1] for row in rows[3:]))

        whole = len(rows) == intervals and abs(rows[-1][0] - T_END) < 1.0e-12
        check("A1", whole, "the_episode_ends_at_19.5", len(rows))
        drift = mass_drift(rows)
        check("A2", drift <= MASS_TOL, "the_mass_is_kept", f"{drift:.3e}")
        differ = [index + 1 for index, (one, two) in enumerate(zip(first, rows, strict=True)) if one != two]
        check("A3", not differ, "the_second_episode's_intervals_equal_the_first's", differ[:5])
        ends = [load_frames(held[rows[-1][0]][0])[0][4] for held in (first_shots, shots)]
        check("A4", np.array_equal(ends[0], ends[1]), "the_two_episodes'_last_frames_hold_the_same_values")
        check("A5", all(row[1] < FULL_COUNT for row in rows[3:]), "the_mesh_stays_below_the_uniform_finest_mesh")

        counted, mass_apart = [], 0.0
        for when in sorted(shots):
            folder, n_active, mass = shots[when]
            _, stamped, x, y, q = load_frames(folder)[0]
            scored = score(x, y, q, stamped)
            score_line(tag, stamped, scored)
            counted.append(stamped == when and scored["nelem"] == n_active)
            mass_apart = max(mass_apart, abs(scored["mass"] - mass) / abs(mass))
        check("A6", len(counted) == SHARED_COUNT and all(counted), "13_frames_each_on_the_state's_mesh", len(counted))
        check("A7", mass_apart <= FRAME_MASS_TOL, "a_frame's_mass_equals_the_interval's", f"{mass_apart:.3e}")
        check("A8", policy.committed[0] > 0 and policy.committed[2] > 0, "the_policy_refined_and_coarsened")
    except Exception as error:  # a Julia error arrives as juliacall.JuliaError
        error_text = " | ".join(str(error).splitlines()[:8])
    sys.stdout.flush()
    print(flush=True)
    if error_text:
        line("record", "error", error_text)
    check("L1", not error_text, "the_sequence_ran")
    return check.finish(f"b92_{tag}")


def run_native(args):
    reach()
    import bridge_regression as runner

    folder = Path(args.native).resolve() if args.native else runner.C / NATIVE
    if not folder.is_dir():
        line("refused", "no_native_run_directory", folder)
        return 2
    check = Checks()
    line("record", "form", "native")
    line("record", "run", folder)
    score, load_frames = scorer()
    frames = load_frames(str(folder))
    check("N1", len(frames) == 41 and frames[-1][1] == 20.0, "41_frames_the_last_at_time_20", len(frames))
    masses, top, found = [], 0, 0
    for _, when, x, y, q in frames:
        scored = score(x, y, q, when)
        masses.append(scored["mass"])
        top = max(top, max(level for level, count in enumerate(scored["levels"]) if count))
        if shared(when):
            found += 1
            score_line("native", when, scored)
    check("N2", found == SHARED_COUNT, "a_frame_at_each_shared_time", found)
    drift = max(abs(m - masses[0]) for m in masses) / abs(masses[0])
    check("N3", drift <= MASS_TOL, "the_mass_is_kept", f"{drift:.3e}")
    check("N4", top == 1, "no_element_is_above_level_1", top)
    return check.finish("b92_native")


def read_output(path):
    """A form's output: whether its result line says OK, its scores by run and time, and its time lines."""
    text = Path(path).read_text(errors="replace").splitlines() if Path(path).is_file() else []
    ok = any(row.startswith("result\t") and row.split("\t")[2] == "OK" for row in text)
    scores = {}
    for row in text:
        cells = row.split("\t")
        if cells[0] == "score":
            scores[(cells[1], cells[2])] = (float(cells[3]), int(cells[5]), cells[6])
    times = [row for row in text if row.startswith(("time\t", "record\tmean_n_active", "record\tcommitted"))]
    return ok, scores, times


def run_judge(args):
    paths = (args.ctl, args.arm_a, args.arm_b, args.native_out)
    if not all(paths):
        line("refused", "the_judge_needs_--ctl_--arm-a_--arm-b_and_--native-out")
        return 2
    check = Checks()
    line("record", "form", "judge")
    read = [read_output(path) for path in paths]
    check("J1", all(item[0] for item in read), "each_output_ends_in_a_result_that_says_ok", [item[0] for item in read])
    scores = {}
    for item in read:
        scores.update(item[1])
    for count in range(1, SHARED_COUNT + 1):
        when = f"{count * SHARED_STEP:.2f}"
        cells = []
        for run in ("arm_a", "arm_b", "native"):
            l2, nelem, _ = scores.get((run, when), (math.nan, 0, ""))
            cells += [f"{l2:.6e}", nelem]
        line("table", when, *cells)
    end = f"{T_END:.2f}"
    worst = (math.inf, 0, "")
    a, b = scores.get(("arm_a", end), worst)[0], scores.get(("arm_b", end), worst)[0]
    native = scores.get(("native", end), (-math.inf, 0, ""))[0]
    uniform = scores.get(("hold_l1_a", end), (-math.inf, 0, ""))[0]
    for run in ("hold_l1_a", "hold_l1_b", "hold_l2_a"):
        l2, nelem, _ = scores.get((run, end), (math.nan, 0, ""))
        line("table_uniform", run, end, f"{l2:.6e}", nelem)
    check("J2", a < native, "arm_a_scores_below_the_native_run", f"{a:.6e}", f"{native:.6e}")
    check("J3", b < native, "arm_b_scores_below_the_native_run", f"{b:.6e}", f"{native:.6e}")
    check("J4", a < uniform, "arm_a_scores_below_the_uniform_level_1_mesh", f"{a:.6e}", f"{uniform:.6e}")
    check("J5", b < uniform, "arm_b_scores_below_the_uniform_level_1_mesh", f"{b:.6e}", f"{uniform:.6e}")
    if math.isfinite(a) and math.isfinite(b) and b > 0:
        line("record", "l2_arm_a_over_arm_b", round(a / b, 6))
    for item in read[1:3]:
        for row in item[2]:
            print(row, flush=True)
    return check.finish("b92_judge")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--form", required=True, choices=("control", "arm", "native", "judge"))
    parser.add_argument("--arm", choices=tuple(ARMS), help="arm: which of the two")
    parser.add_argument("--alpha", type=float, default=0.1, help="the threshold's fraction of the largest error")
    parser.add_argument("--beta", type=float, default=3.0, help="the hysteresis exponent, above 1")
    parser.add_argument("--cases", help="the bank's cases directory; by default the runner's")
    parser.add_argument("--native", help="native: the run's output directory; by default the run of 2026-11-27")
    parser.add_argument("--ctl", help="judge: the control form's output file")
    parser.add_argument("--arm-a", help="judge: arm a's output file")
    parser.add_argument("--arm-b", help="judge: arm b's output file")
    parser.add_argument("--native-out", help="judge: the native form's output file")
    args = parser.parse_args()
    if args.form == "control":
        return run_control(args)
    if args.form == "arm":
        if not args.arm:
            parser.error("--form arm needs --arm")
        return run_arm(args)
    return run_native(args) if args.form == "native" else run_judge(args)


if __name__ == "__main__":
    sys.exit(main())

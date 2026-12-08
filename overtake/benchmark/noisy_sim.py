"""
Fake-kart simulation WITH errors, for the clearance benchmark.

Two kinds of error are injected (see NoiseParams). Numbers are placeholders
except where noted; change them in one place when real values arrive.

1. Tracking error  -- the kart does not sit exactly on the line it follows.
   Modelled as a slowly wandering lateral offset (first-order Gauss-Markov):
       e[k+1] = a * e[k] + sqrt(1 - a^2) * sigma * N(0, 1),  a = exp(-dt / tau)
   so the kart drifts to one side for ~tau seconds, then the other. sigma is the
   standard deviation of the offset. PLACEHOLDER: sigma = 0.15 m. The real value
   is cte_p50/p90 from AutonomousSimulator's leaderboard (harness/metrics.py).

2. Perception error -- the planner sees a REPORTED box, not the true one.
   Taken from AutonomousSimulator configs/karts/kart1.json `sensors.opponents`
   (measured on the stand-in kart detector; cones have no separate numbers):
       range_bias_frac  +0.15   reported range reads 15 % long
       range_sigma_frac  0.10   +/- 10 % random
       bearing_sigma_deg 0.5
       p_detect          0.9    10 % of frames miss the box
       max_range_m       18     nothing beyond 18 m is reported
   The reported box is re-drawn every `perception_period_s` so it jitters,
   as a real detector's output would.

Scoring per run (names follow AutonomousSimulator harness/metrics.py):
   collision      kart body (half width) overlapped a TRUE box at any step
   off_track      kart EDGE went past the track edge by more than allowed
   min_clearance  smallest kart-edge-to-box gap seen (negative = collision)
   blocked        ended in BLOCKED (planner found no path)
   extra_dist_m   extra lateral distance travelled vs staying on the racing line
"""

import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from frenet import RacingLine, sd_to_xy, wrap_s, xy_to_sd  # noqa: E402
from obstacle import Obstacle, obstacle_from_corners  # noqa: E402
from state_machine import EgoState, OvertakeStateMachine, State  # noqa: E402
from track import TrackBounds  # noqa: E402


@dataclass
class NoiseParams:
    # tracking error (PLACEHOLDER until cte numbers arrive)
    track_sigma_m: float = 0.15
    track_tau_s: float = 2.0
    # perception error (AutonomousSimulator kart1.json sensors.opponents)
    range_bias_frac: float = 0.15
    range_sigma_frac: float = 0.10
    bearing_sigma_deg: float = 0.5
    p_detect: float = 0.9
    max_range_m: float = 18.0
    perception_period_s: float = 1.0 / 30.0
    # kart geometry for scoring
    kart_half_width_m: float = 0.5025
    kart_half_length_m: float = 0.775   # 1.55 m kart, s is the kart centre
    allowed_overrun_m: float = 0.2   # Shay: planned path may go 0.2 m over the edge
    enabled: bool = True             # False -> perfect kart, perfect perception
    # longitudinal limits of the fake kart, from AutonomousKart params/pathfinder.yaml
    brake_mps2: float = 3.0          # a_min_mps2: -3.0  (max braking deceleration)
    accel_mps2: float = 5.3          # a_max_mps2: 5.3
    realistic_braking: bool = True   # False -> old behaviour: speed changes instantly


@dataclass
class RunResult:
    collision: bool
    off_track: bool
    blocked: bool
    min_clearance_m: float
    max_overrun_m: float
    extra_dist_m: float
    states_seen: List[str]
    n_steps: int


# ---------------------------------------------------------------------------
# perception model
# ---------------------------------------------------------------------------
def perceive(line: RacingLine, true_obs: List[Obstacle], ego_xy, ego_yaw: float,
             p: NoiseParams, rng: np.random.Generator) -> List[Obstacle]:
    """Return the boxes the planner would be told about this frame."""
    if not p.enabled:
        return true_obs
    seen = []
    ex, ey = ego_xy
    for ob in true_obs:
        c = ob.corners_xy
        cx, cy = c[:, 0].mean(), c[:, 1].mean()
        rng_true = float(np.hypot(cx - ex, cy - ey))
        if rng_true > p.max_range_m:
            continue
        if rng.random() > p.p_detect:
            continue
        # Range / bearing error applied to the box centre; corners move rigidly with it.
        bearing = np.arctan2(cy - ey, cx - ex)
        rng_rep = rng_true * (1.0 + p.range_bias_frac + p.range_sigma_frac * rng.standard_normal())
        brg_rep = bearing + np.deg2rad(p.bearing_sigma_deg) * rng.standard_normal()
        cx_rep, cy_rep = ex + rng_rep * np.cos(brg_rep), ey + rng_rep * np.sin(brg_rep)
        shifted = c + np.array([cx_rep - cx, cy_rep - cy])
        seen.append(obstacle_from_corners(line, shifted))
    return seen


# ---------------------------------------------------------------------------
# scoring helpers
# ---------------------------------------------------------------------------
def _clearance_to_box(line: RacingLine, s: float, d: float, ob: Obstacle,
                      half_w: float, half_l: float) -> float:
    """Kart-edge-to-box lateral gap, while any part of the kart body overlaps the box in s."""
    # kart occupies [s - half_l, s + half_l]; box occupies [s_start, s_end] (wrapped)
    front = wrap_s(line, (s + half_l) - ob.s_start)        # how far kart front is past box start
    box_len = wrap_s(line, ob.s_end - ob.s_start)
    if front >= line.length / 2:
        return float("inf")       # kart front has not reached the box yet
    if front > box_len + 2 * half_l:
        return float("inf")       # kart rear is already past the box end
    # alongside: lateral gap
    if d > ob.d_center:
        return (d - half_w) - ob.d_left
    return ob.d_right - (d + half_w)


def _d_on_spline(sm: OvertakeStateMachine, s_ego: float) -> float:
    wp = sm.spline.waypoints
    s0 = float(wp[0, 0])
    rel = np.array([wrap_s(sm.line, s - s0) for s in wp[:, 0]])
    rel_ego = wrap_s(sm.line, s_ego - s0)
    if rel_ego > rel[-1]:
        return 0.0
    return float(np.interp(rel_ego, rel, sm.spline.d_profile))


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------
def run_noisy(sm: OvertakeStateMachine, bounds: TrackBounds, true_obs: List[Obstacle],
              s_start: float, v: float, distance_m: float, noise: NoiseParams,
              seed: int, dt: float = 0.05) -> RunResult:
    rng = np.random.default_rng(seed)
    line = sm.line
    half_w = noise.kart_half_width_m

    a = float(np.exp(-dt / noise.track_tau_s))
    err = 0.0 if not noise.enabled else noise.track_sigma_m * rng.standard_normal()

    s, d_plan = s_start, 0.0
    v_cmd = v
    t_since_percept = 1e9
    reported: List[Obstacle] = []
    min_clear = float("inf")
    max_overrun = -float("inf")
    collision = False
    extra = 0.0
    prev_d_actual = 0.0
    states = []

    steps = int(distance_m / (v * dt))
    for k in range(steps):
        # --- perception frame ---
        t_since_percept += dt
        if t_since_percept >= noise.perception_period_s:
            ex, ey = sd_to_xy(line, s, d_plan + err)
            reported = perceive(line, true_obs, (ex, ey), 0.0, noise, rng)
            t_since_percept = 0.0

        # --- planner tick (sees reported boxes and its own noisy position) ---
        d_actual = d_plan + err
        state = sm.update(EgoState(s=s, d=d_actual, v=v_cmd), reported)
        states.append(state.value)
        v_target = min(v, sm.speed_limit_at(s))
        if noise.realistic_braking:
            # The kart cannot change speed instantly: limit decel/accel per step.
            v_cmd = float(np.clip(v_target, v_cmd - noise.brake_mps2 * dt, v_cmd + noise.accel_mps2 * dt))
        else:
            v_cmd = v_target

        # --- scoring against TRUE boxes ---
        for ob in true_obs:
            cl = _clearance_to_box(line, s, d_actual, ob, half_w, noise.kart_half_length_m)
            if cl < min_clear:
                min_clear = cl
            if cl < 0.0:
                collision = True
        dl, dr = bounds.bounds_at(line, s)
        overrun = max((d_actual + half_w) - dl, dr - (d_actual - half_w))
        max_overrun = max(max_overrun, overrun)
        extra += abs(d_actual - prev_d_actual)
        prev_d_actual = d_actual

        if v_cmd < 1e-3:
            break

        # --- advance ---
        s = wrap_s(line, s + v_cmd * dt)
        d_plan = _d_on_spline(sm, s) if (state != State.NORMAL and sm.spline is not None) else 0.0
        if noise.enabled:
            err = a * err + np.sqrt(1 - a * a) * noise.track_sigma_m * rng.standard_normal()

    return RunResult(
        collision=collision,
        off_track=max_overrun > noise.allowed_overrun_m,
        blocked=(sm.state == State.BLOCKED),
        min_clearance_m=float(min_clear) if np.isfinite(min_clear) else float("nan"),
        max_overrun_m=float(max_overrun),
        extra_dist_m=float(extra),
        states_seen=sorted(set(states)),
        n_steps=len(states),
    )

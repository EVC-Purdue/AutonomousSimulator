"""
Overtake state machine (Shay's structure):

    NORMAL -> INTO_OVERTAKE -> OVERTAKING -> OUT_OF_OVERTAKE -> NORMAL

Called once per planner tick with the ego kart's Frenet state and the current
obstacle list. It decides which line the controller should follow this tick:
the racing line (NORMAL) or the stored evasion spline (the three overtake
states). The spline is computed ONCE when entering INTO_OVERTAKE and kept for
the whole manoeuvre, so the path does not jitter from tick to tick.

Modelled on ForzaETH state_machine/transitions.py, with the single OVERTAKE
state split into the three phases Shay asked for.
"""

import enum
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from frenet import RacingLine, wrap_s
from obstacle import Obstacle
from frenet import sd_to_xy  # noqa: F401  (kept for callers that plot)
from spliner import SplineResult, SplinerParams, build_spline, filter_obstacles, nearest_ahead, plan
from tracker import ObstacleTracker, TrackerParams


def _same_box(a: Obstacle, b: Obstacle, tol_m: float = 1.0) -> bool:
    """Same tracked object if both carry a track id; otherwise fall back to a position check."""
    if a.track_id is not None and b.track_id is not None:
        return a.track_id == b.track_id
    return abs(a.s_center - b.s_center) < tol_m and abs(a.d_center - b.d_center) < tol_m


class State(enum.Enum):
    NORMAL = "NORMAL"
    INTO_OVERTAKE = "INTO_OVERTAKE"
    OVERTAKING = "OVERTAKING"
    OUT_OF_OVERTAKE = "OUT_OF_OVERTAKE"
    BLOCKED = "BLOCKED"          # obstacle ahead, no valid path either side -> brake to a stop


@dataclass
class EgoState:
    s: float
    d: float
    v: float


@dataclass
class StateMachineParams:
    rejoin_d_m: float = 0.3          # |d| below this counts as "back on the racing line"
    spline_end_slack_m: float = 1.0  # how close to the spline's last s before we may hand back
    stop_margin_m: float = 3.0       # BLOCKED: stop this far before the box (kart front to box)
    brake_decel_mps2: float = 3.0    # BLOCKED: comfortable deceleration used for the speed ramp
    replan_patience_m: float = 8.0   # while alongside a box, tolerate a failed re-plan for a box further than this
    use_tracker: bool = True         # fuse detections into stable tracks before planning
    replan_shift_m: float = 0.25     # same box: re-plan (same side) only if its edge moved more than this
    dt_s: float = 0.05               # planner tick, used by the tracker


@dataclass
class OvertakeStateMachine:
    line: RacingLine
    spliner_params: SplinerParams = field(default_factory=SplinerParams)
    params: StateMachineParams = field(default_factory=StateMachineParams)

    state: State = State.NORMAL
    spline: Optional[SplineResult] = None   # stored on entry to INTO_OVERTAKE
    blocked_by: Optional[Obstacle] = None   # the box we are stopping for, in BLOCKED
    _spline_s_end: float = 0.0              # unwrapped s where the stored spline ends
    _s_unwrapped: float = 0.0               # ego s with laps added, for monotonic comparisons
    _last_s: Optional[float] = None
    log: List[str] = field(default_factory=list)
    tracker_params: TrackerParams = field(default_factory=TrackerParams)
    _tracker: Optional[ObstacleTracker] = None

    # ------------------------------------------------------------------ helpers
    def _unwrap(self, s: float) -> float:
        """Track ego s across the start line so 'ahead of' comparisons stay simple."""
        if self._last_s is not None and s < self._last_s - self.line.length / 2:
            self._s_unwrapped += self.line.length
        self._last_s = s
        return self._s_unwrapped + s

    def _ahead(self, s_target: float, s_ego_unwrapped: float) -> float:
        """Unwrapped position of a target that is `wrap_s(s_target - s_ego)` metres ahead."""
        return s_ego_unwrapped + wrap_s(self.line, s_target - (s_ego_unwrapped % self.line.length))

    def _enter(self, new_state: State, s_ego: float, why: str) -> None:
        self.log.append(f"s={s_ego:7.1f}  {self.state.value:>15s} -> {new_state.value:<15s} {why}")
        self.state = new_state

    # ------------------------------------------------------------------ main
    def update(self, ego: EgoState, obstacles: List[Obstacle]) -> State:
        s_u = self._unwrap(ego.s)
        if self.params.use_tracker:
            if self._tracker is None:
                self._tracker = ObstacleTracker(self.line, self.tracker_params)
            obstacles = self._tracker.update(obstacles, ego.s, ego.d, self.params.dt_s)

        if self.state in (State.NORMAL, State.BLOCKED):
            res = plan(self.line, obstacles, ego.s, ego.v, self.spliner_params, d_ego=ego.d)
            if res.valid:
                self.spline = res
                self.blocked_by = None
                self._spline_s_end = self._ahead(float(res.waypoints[-1, 0]), s_u)
                self._enter(State.INTO_OVERTAKE, ego.s,
                            f"box at s={res.obstacle.s_center:.1f}, side={res.side}, d_apex={res.d_apex:+.2f}")
            elif res.obstacle is not None:
                # A box is on the line within lookahead but neither side works.
                if self.state != State.BLOCKED:
                    self._enter(State.BLOCKED, ego.s, f"no path: {res.reason}")
                self.blocked_by = res.obstacle
            elif self.state == State.BLOCKED:
                # The box is gone (or we are past it): release.
                self._enter(State.NORMAL, ego.s, "path clear")
                self.blocked_by = None
            return self.state

        # --- in one of the overtake states: we are following self.spline ---
        obs = self.spline.obstacle
        # Latest estimate of the box we are passing (tracker refines it as we get closer).
        for o in obstacles:
            if _same_box(o, obs):
                moved = max(abs(o.d_left - obs.d_left), abs(o.d_right - obs.d_right))
                if moved > self.params.replan_shift_m and self.state != State.OUT_OF_OVERTAKE:
                    # Same box, better estimate: adjust the path but KEEP THE SAME SIDE.
                    res = build_spline(self.line, o, ego.s, ego.v, self.spliner_params,
                                       force_side=self.spline.side, d_ego=ego.d)
                    if res.valid:
                        self.spline = res
                        self._spline_s_end = self._ahead(float(res.waypoints[-1, 0]), s_u)
                        self.log.append(f"s={ego.s:7.1f}  {'':>15s}    refine: box moved {moved:.2f} m, "
                                        f"d_apex={res.d_apex:+.2f} (side {res.side} kept)")
                obs = o
                break

        # Keep looking ahead: a DIFFERENT blocking box (second cone, slalom) means the stored
        # spline is no longer safe. Re-plan from where the kart is now (s, d_ego).
        nxt = nearest_ahead(self.line, filter_obstacles(self.line, obstacles, ego.s,
                                                        self.spliner_params), ego.s)
        if nxt is not None and not _same_box(nxt, obs):
            # While still alongside the current box we may not cross the line (it would
            # sweep through that box); once past it (OUT_OF_OVERTAKE) either side is fine.
            alongside = self.state in (State.INTO_OVERTAKE, State.OVERTAKING)
            res = plan(self.line, [nxt], ego.s, ego.v, self.spliner_params,
                       d_ego=ego.d, lock_side=alongside)
            if res.valid:
                self.spline = res
                self._spline_s_end = self._ahead(float(res.waypoints[-1, 0]), s_u)
                self._enter(State.INTO_OVERTAKE, ego.s,
                            f"re-plan: new box at s={nxt.s_center:.1f}, side={res.side}, d_apex={res.d_apex:+.2f}")
                return self.state
            dist = nxt.dist_ahead(ego.s, self.line)
            if alongside and dist > self.params.replan_patience_m:
                pass   # can't switch sides yet; box is still far -> keep going, retry next tick
            else:
                # No path around the new box and it is close: brake for it.
                self.blocked_by = nxt
                self._enter(State.BLOCKED, ego.s, f"re-plan failed: {res.reason}")
                return self.state
        s_box_start = self._ahead(obs.s_start, s_u) if self.state == State.INTO_OVERTAKE else None
        s_box_end = self._ahead(obs.s_end, s_u)

        # If the box is now behind us, _ahead() wraps it a full lap forward; detect that.
        box_end_passed = s_box_end - s_u > self.line.length / 2

        if self.state == State.INTO_OVERTAKE:
            box_start_passed = s_box_start - s_u > self.line.length / 2
            if box_start_passed:
                self._enter(State.OVERTAKING, ego.s, "reached box")
            return self.state

        if self.state == State.OVERTAKING:
            if box_end_passed:
                self._enter(State.OUT_OF_OVERTAKE, ego.s, "box passed")
            return self.state

        if self.state == State.OUT_OF_OVERTAKE:
            spline_done = s_u >= self._spline_s_end - self.params.spline_end_slack_m
            on_line = abs(ego.d) < self.params.rejoin_d_m
            if spline_done or on_line:
                self._enter(State.NORMAL, ego.s,
                            f"rejoined (d={ego.d:+.2f}, spline_done={spline_done})")
                self.spline = None
            return self.state

        return self.state

    # ------------------------------------------------------------------ output
    def active_line(self) -> np.ndarray:
        """Waypoints (s, x, y, psi, kappa, vx) the controller should follow this tick."""
        racing = np.column_stack([self.line.s, self.line.x, self.line.y,
                                  self.line.psi, self.line.kappa, self.line.vx])
        if self.state == State.BLOCKED and self.blocked_by is not None:
            return self._braking_line(racing)
        if self.state == State.NORMAL or self.spline is None:
            return racing
        return self.spline.waypoints

    def stop_s(self) -> Optional[float]:
        """Arc length where the kart's front should come to rest in BLOCKED, else None."""
        if self.blocked_by is None:
            return None
        return wrap_s(self.line, self.blocked_by.s_start - self.params.stop_margin_m)

    def speed_limit_at(self, s: float) -> float:
        """
        BLOCKED speed cap at arc length s: v = sqrt(2 a * dist_to_stop), 0 at/after the stop
        point. Returns +inf when not blocked so callers can min() it with the line speed.
        """
        s_stop = self.stop_s()
        if s_stop is None:
            return float("inf")
        dist = wrap_s(self.line, s_stop - s)
        if dist > self.line.length / 2:      # stop point is behind us -> already passed it
            return 0.0
        return float(np.sqrt(2.0 * self.params.brake_decel_mps2 * dist))

    def _braking_line(self, racing: np.ndarray) -> np.ndarray:
        out = racing.copy()
        out[:, 5] = np.minimum(out[:, 5], [self.speed_limit_at(s) for s in out[:, 0]])
        return out

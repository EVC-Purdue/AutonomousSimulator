"""
Minimal "fake kart" simulation to exercise the state machine.

The kart has no dynamics: each step it moves v*dt metres along the line it is
told to follow, and its lateral offset d is read from that line. This is NOT a
vehicle model -- it only checks that the state machine switches at the right
moments and that the spline hands the kart back to the racing line.
"""

from dataclasses import dataclass, field
from typing import List

import numpy as np

from frenet import RacingLine, sd_to_xy, wrap_s
from obstacle import Obstacle
from state_machine import EgoState, OvertakeStateMachine, State


@dataclass
class SimLog:
    s: List[float] = field(default_factory=list)
    d: List[float] = field(default_factory=list)
    v: List[float] = field(default_factory=list)
    x: List[float] = field(default_factory=list)
    y: List[float] = field(default_factory=list)
    state: List[State] = field(default_factory=list)


def _d_on_spline(sm: OvertakeStateMachine, s_ego: float) -> float:
    """Lateral offset of the stored spline at the kart's current s."""
    wp = sm.spline.waypoints
    # Distances ahead from the spline's first point, so wrap-around is handled.
    s0 = float(wp[0, 0])
    rel = np.array([wrap_s(sm.line, s - s0) for s in wp[:, 0]])
    rel_ego = wrap_s(sm.line, s_ego - s0)
    if rel_ego > rel[-1]:
        return 0.0
    return float(np.interp(rel_ego, rel, sm.spline.d_profile))


def run_sim(sm: OvertakeStateMachine, obstacles: List[Obstacle],
            s_start: float, v: float, distance_m: float, dt: float = 0.05) -> SimLog:
    log = SimLog()
    s, d = s_start, 0.0
    v_cmd = v
    steps = int(distance_m / (v * dt))
    for _ in range(steps):
        state = sm.update(EgoState(s=s, d=d, v=v_cmd), obstacles)
        # Fake kart obeys the speed cap instantly (no dynamics). In BLOCKED this brakes it.
        v_cmd = min(v, sm.speed_limit_at(s))
        if v_cmd < 1e-3:
            # Stopped. Keep logging the same spot so the plot shows the stop, then finish.
            log.s.append(s); log.d.append(d); log.v.append(0.0)
            x, y = sd_to_xy(sm.line, s, d)
            log.x.append(x); log.y.append(y); log.state.append(sm.state)
            break
        # Move forward along whichever line is active; take d from it.
        s = wrap_s(sm.line, s + v_cmd * dt)
        d = _d_on_spline(sm, s) if (state != State.NORMAL and sm.spline is not None) else 0.0
        x, y = sd_to_xy(sm.line, s, d)
        log.s.append(s); log.d.append(d); log.v.append(v_cmd)
        log.x.append(x); log.y.append(y); log.state.append(sm.state)
    return log

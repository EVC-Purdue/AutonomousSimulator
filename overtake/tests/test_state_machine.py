import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from frenet import load_racing_line  # noqa: E402
from obstacle import box_at_sd  # noqa: E402
from sim import run_sim  # noqa: E402
from spliner import SplinerParams  # noqa: E402
from state_machine import EgoState, OvertakeStateMachine, State  # noqa: E402
from track import load_track_bounds  # noqa: E402

HERE = os.path.dirname(__file__)
LINE = load_racing_line(os.path.join(HERE, "..", "racing_line.csv"))
BOUNDS = load_track_bounds(os.path.join(HERE, "..", "track.csv"), LINE)


def make_sm():
    return OvertakeStateMachine(LINE, spliner_params=SplinerParams(bounds=BOUNDS))


def test_stays_normal_without_obstacles():
    sm = make_sm()
    log = run_sim(sm, [], s_start=0.0, v=8.0, distance_m=100.0)
    assert all(st == State.NORMAL for st in log.state)
    assert max(abs(d) for d in log.d) == 0.0


def test_full_cycle_single_box():
    sm = make_sm()
    obs = [box_at_sd(LINE, s=30.0, d=0.0, length=1.0, width=1.0)]
    log = run_sim(sm, obs, s_start=0.0, v=8.0, distance_m=80.0)
    seen = []
    for st in log.state:
        if not seen or seen[-1] != st:
            seen.append(st)
    assert seen == [State.NORMAL, State.INTO_OVERTAKE, State.OVERTAKING,
                    State.OUT_OF_OVERTAKE, State.NORMAL]
    # Kart actually moved off the line and came back.
    assert max(abs(d) for d in log.d) > 1.0
    assert log.d[-1] == 0.0


def test_spline_is_stored_not_recomputed():
    sm = make_sm()
    obs = [box_at_sd(LINE, s=30.0, d=0.0, length=1.0, width=1.0)]
    sm.update(EgoState(s=5.0, d=0.0, v=8.0), obs)
    assert sm.state == State.INTO_OVERTAKE
    stored = sm.spline
    sm.update(EgoState(s=10.0, d=0.5, v=8.0), obs)
    assert sm.spline is stored


def test_cycle_across_start_line():
    sm = make_sm()
    obs = [box_at_sd(LINE, s=LINE.length - 5.0, d=0.0, length=1.0, width=1.0)]
    log = run_sim(sm, obs, s_start=LINE.length - 40.0, v=8.0, distance_m=70.0)
    assert State.OVERTAKING in log.state
    assert log.state[-1] == State.NORMAL


def _wall_of_cones(s):
    """Boxes spanning the whole corridor at s: no way around."""
    dl, dr = BOUNDS.bounds_at(LINE, s)
    return [box_at_sd(LINE, s=s, d=(dl + dr) / 2, length=1.0, width=(dl - dr) - 0.2)]


def test_wall_blocks_and_kart_stops_before_it():
    sm = make_sm()
    wall = _wall_of_cones(230.0)
    log = run_sim(sm, wall, s_start=200.0, v=8.0, distance_m=60.0)
    assert State.BLOCKED in log.state
    assert log.v[-1] == 0.0                                  # came to rest
    stop_s = sm.stop_s()
    assert stop_s is not None
    # Stopped at the stop point (within one sim step), and that is before the box.
    assert abs(log.s[-1] - stop_s) < 0.5
    assert log.s[-1] < wall[0].s_start


def test_blocked_releases_when_box_removed():
    sm = make_sm()
    wall = _wall_of_cones(230.0)
    sm.update(EgoState(s=210.0, d=0.0, v=8.0), wall)
    assert sm.state == State.BLOCKED
    assert sm.speed_limit_at(210.0) < float("inf")           # a cap now exists
    # Box gone. The tracker holds a track through short dropouts (missed frames),
    # so release happens once it has been unseen for longer than max_unseen_s.
    sm.update(EgoState(s=211.0, d=0.0, v=5.0), [])
    assert sm.state == State.BLOCKED                         # one missed frame: still careful
    for _ in range(int(1.2 / sm.params.dt_s)):
        sm.update(EgoState(s=211.0, d=0.0, v=5.0), [])
    assert sm.state == State.NORMAL
    assert sm.speed_limit_at(211.0) == float("inf")


def test_blocked_speed_profile_reaches_zero_at_stop_point():
    sm = make_sm()
    sm.update(EgoState(s=210.0, d=0.0, v=8.0), _wall_of_cones(230.0))
    s_stop = sm.stop_s()
    assert sm.speed_limit_at(s_stop) == 0.0
    assert sm.speed_limit_at(s_stop - 10.0) > sm.speed_limit_at(s_stop - 2.0) > 0.0
    line = sm.active_line()
    assert line[:, 5].min() == 0.0                           # some waypoints carry v = 0

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from frenet import load_racing_line, xy_to_sd  # noqa: E402
from obstacle import box_at_sd  # noqa: E402
from spliner import SplinerParams, choose_side, plan  # noqa: E402
from track import load_track_bounds  # noqa: E402

LINE = load_racing_line(os.path.join(os.path.dirname(__file__), "..", "racing_line.csv"))
P = SplinerParams()


def test_no_obstacle_is_invalid():
    res = plan(LINE, [], s_ego=10.0, v_ego=5.0, p=P)
    assert not res.valid


def test_obstacle_too_far_is_ignored():
    obs = box_at_sd(LINE, s=100.0, d=0.0, length=1.0, width=1.0)
    res = plan(LINE, [obs], s_ego=10.0, v_ego=5.0, p=P)   # 90 m ahead > lookahead
    assert not res.valid


def test_obstacle_off_line_is_ignored():
    obs = box_at_sd(LINE, s=30.0, d=3.0, length=1.0, width=1.0)  # beside the track
    res = plan(LINE, [obs], s_ego=10.0, v_ego=5.0, p=P)
    assert not res.valid


def test_box_on_straight_gives_valid_spline():
    obs = box_at_sd(LINE, s=30.0, d=0.0, length=1.0, width=1.0)
    res = plan(LINE, [obs], s_ego=10.0, v_ego=5.0, p=P)
    assert res.valid, res.reason
    # starts and ends on the racing line, apex clears the box
    assert abs(res.d_profile[0]) < 1e-6 and abs(res.d_profile[-1]) < 1e-6
    assert abs(res.d_apex) >= 0.5 + P.obstacle_clearance_m - 1e-6
    # every waypoint is inside the corridor
    for x, y in res.waypoints[:, 1:3]:
        _, d, _ = xy_to_sd(LINE, x, y)
        assert abs(d) < P.track_half_width_m


def test_box_offset_left_goes_right():
    obs = box_at_sd(LINE, s=30.0, d=0.8, length=1.0, width=1.0)
    side, d_apex = choose_side(LINE, obs, P)
    assert side == "right" and d_apex < 0


def test_waypoint_format():
    obs = box_at_sd(LINE, s=30.0, d=0.0, length=1.0, width=1.0)
    res = plan(LINE, [obs], s_ego=10.0, v_ego=5.0, p=P)
    assert res.waypoints.shape[1] == 6            # s, x, y, psi, kappa, vx
    assert np.all(res.waypoints[:, 5] > 0)        # speeds positive


def test_real_bounds_corner_uses_wide_side():
    bounds = load_track_bounds(os.path.join(os.path.dirname(__file__), "..", "track.csv"), LINE)
    pr = SplinerParams(bounds=bounds)
    # In the s=150 corner the racing line hugs the left edge (~1.7 m left, ~3.5 m right).
    obs = box_at_sd(LINE, s=150.0, d=0.0, length=1.0, width=1.0)
    res = plan(LINE, [obs], s_ego=135.0, v_ego=6.0, p=pr)
    assert res.valid, res.reason
    assert res.side == "right"
    # Every waypoint inside the real corridor.
    for s, x, y in res.waypoints[:, 0:3]:
        _, d, _ = xy_to_sd(LINE, x, y)
        dl, dr = bounds.bounds_at(LINE, s)
        assert dr < d < dl


# ---------------------------------------------------------------------------
# Shay's squeeze rule. Use a constant +/-2 m corridor so the arithmetic is exact.
#   kart width 1.005, obstacle clearance 0.5, edge clearance 0.3 -> need 1.805 m
# ---------------------------------------------------------------------------
from spliner import evaluate_side  # noqa: E402

PC = SplinerParams(bounds=None, track_half_width_m=2.0)
NEED = 2 * PC.kart_half_width_m + PC.obstacle_clearance_m + PC.edge_clearance_m


def _box_with_room(room_left: float):
    """Box whose LEFT edge leaves exactly `room_left` m to the +2 m corridor edge."""
    d_left_edge = 2.0 - room_left
    width = 1.0
    return box_at_sd(LINE, s=30.0, d=d_left_edge - width / 2, length=1.0, width=width)


def test_plenty_of_room_no_squeeze():
    obs = _box_with_room(NEED + 0.5)
    o = evaluate_side(LINE, obs, "left", PC)
    assert o.feasible and o.squeeze == "none"
    # apex = box edge + half width + full obstacle clearance
    assert abs(o.d_apex - (obs.d_left + PC.kart_half_width_m + PC.obstacle_clearance_m)) < 0.05


def test_just_short_squeezes_toward_edge():
    obs = _box_with_room(NEED - 0.1)           # 0.1 m short  (< 0.2 threshold)
    o = evaluate_side(LINE, obs, "left", PC)
    assert o.feasible and o.squeeze == "edge"
    # obstacle clearance untouched; the 0.1 m comes out of the edge clearance
    assert abs(o.d_apex - (obs.d_left + PC.kart_half_width_m + PC.obstacle_clearance_m)) < 0.05


def test_well_short_squeezes_toward_obstacle():
    obs = _box_with_room(NEED - 0.4)           # 0.4 m short  (> 0.2 threshold)
    o = evaluate_side(LINE, obs, "left", PC)
    assert o.feasible and o.squeeze == "obstacle"
    # obstacle clearance reduced by 0.4 -> 0.1 m left
    assert abs(o.d_apex - (obs.d_left + PC.kart_half_width_m + 0.1)) < 0.05


def test_no_room_is_infeasible():
    obs = _box_with_room(NEED - 1.0)           # kart physically does not fit
    o = evaluate_side(LINE, obs, "left", PC)
    assert not o.feasible


def test_edge_overrun_capped():
    small = SplinerParams(bounds=None, track_half_width_m=2.0,
                          edge_clearance_m=0.0, max_edge_overrun_m=0.05)
    need = 2 * small.kart_half_width_m + small.obstacle_clearance_m
    obs = _box_with_room(need - 0.1)           # would need 0.1 m overrun > 0.05 cap
    o = evaluate_side(LINE, obs, "left", small)
    assert not o.feasible and "overrun" in o.reason

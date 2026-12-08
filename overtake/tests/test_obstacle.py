import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from frenet import load_racing_line  # noqa: E402
from obstacle import box_at_sd  # noqa: E402

LINE = load_racing_line(os.path.join(os.path.dirname(__file__), "..", "racing_line.csv"))
TOL = 0.1  # polyline approximation, waypoints ~2 m apart


def test_box_on_straight():
    # 2 m long, 1 m wide cone-ish box sitting right on the line at s = 30.
    obs = box_at_sd(LINE, s=30.0, d=0.0, length=2.0, width=1.0)
    assert abs(obs.s_start - 29.0) < TOL
    assert abs(obs.s_end - 31.0) < TOL
    assert abs(obs.s_center - 30.0) < TOL
    assert abs(obs.d_left - 0.5) < TOL
    assert abs(obs.d_right + 0.5) < TOL
    assert abs(obs.d_center) < TOL


def test_box_offset_left():
    obs = box_at_sd(LINE, s=100.0, d=1.2, length=1.0, width=0.6)
    assert abs(obs.d_center - 1.2) < TOL
    assert obs.d_right > 0.5  # whole box is left of the line


def test_box_across_start_line():
    # Centre 0.5 m before the start line: s_start near end of loop, s_end near 0.
    obs = box_at_sd(LINE, s=LINE.length - 0.5, d=0.0, length=2.0, width=1.0)
    assert obs.s_start > obs.s_end
    assert abs(obs.s_start - (LINE.length - 1.5)) < TOL
    assert abs(obs.s_end - 0.5) < TOL
    assert abs(obs.s_center - (LINE.length - 0.5)) < TOL


def test_dist_ahead_wraps():
    obs = box_at_sd(LINE, s=5.0, d=0.0, length=1.0, width=1.0)
    # Ego 10 m before the start line: box is 15 m ahead, not -408 m.
    assert abs(obs.dist_ahead(LINE.length - 10.0, LINE) - 15.0) < TOL

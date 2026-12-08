import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from frenet import load_racing_line, xy_to_sd, sd_to_xy  # noqa: E402

LINE = load_racing_line(os.path.join(os.path.dirname(__file__), "..", "racing_line.csv"))


def test_points_on_line_have_zero_d():
    for i in range(0, LINE.n, 20):
        s, d, _ = xy_to_sd(LINE, LINE.x[i], LINE.y[i])
        assert abs(d) < 1e-6
        assert abs(s - LINE.s[i]) < 1e-6


def test_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.uniform(0, LINE.length)
        d = rng.uniform(-1.5, 1.5)
        x, y = sd_to_xy(LINE, s, d)
        s2, d2, _ = xy_to_sd(LINE, x, y)
        # Waypoints are ~2 m apart, so the polyline approximation costs a few cm.
        assert abs(d2 - d) < 0.1, (s, d, s2, d2)
        assert min(abs(s2 - s), LINE.length - abs(s2 - s)) < 0.1


def test_left_is_positive():
    i = 10
    j = i + 1
    psi = np.arctan2(LINE.y[j] - LINE.y[i], LINE.x[j] - LINE.x[i])
    # Step 1 m to the left of the segment midpoint.
    mx, my = (LINE.x[i] + LINE.x[j]) / 2, (LINE.y[i] + LINE.y[j]) / 2
    px, py = mx - np.sin(psi), my + np.cos(psi)
    _, d, _ = xy_to_sd(LINE, px, py)
    assert abs(d - 1.0) < 1e-6

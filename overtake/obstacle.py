"""
Obstacle representation in the Frenet frame of the racing line.

Input from perception (per Shay): a top-down view with obstacles as boxes.
A box is 4 corners (x, y) in the map frame. We project every corner onto the
racing line and keep the extent in (s, d):

    s_start .. s_end   range along the line the box occupies (handles the
                       loop wrap: s_end < s_start means it straddles s = 0)
    s_center           midpoint along the line (apex goes here later)
    d_left, d_right    leftmost / rightmost lateral extent (left +, right -)
    d_center           lateral midpoint; |d_center| small => box is on the line

v1: static boxes only. A `velocity` field can be added later for karts.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from frenet import RacingLine, sd_to_xy, wrap_s, xy_to_sd


@dataclass
class Obstacle:
    s_start: float
    s_end: float
    s_center: float
    d_left: float
    d_right: float
    d_center: float
    corners_xy: np.ndarray = field(repr=False)   # [4, 2] original box, for plotting
    track_id: Optional[int] = None               # set by tracker.py; None = raw detection

    def dist_ahead(self, s_ego: float, line: RacingLine) -> float:
        """Distance from the ego kart forward along the line to the box center [m]."""
        return wrap_s(line, self.s_center - s_ego)

    @property
    def length_s(self) -> float:
        return self.s_end - self.s_start if self.s_end >= self.s_start else float("nan")


def obstacle_from_corners(line: RacingLine, corners_xy) -> Obstacle:
    """Build an Obstacle from 4 (or more) box corners given in map (x, y)."""
    corners_xy = np.asarray(corners_xy, dtype=float).reshape(-1, 2)
    if corners_xy.shape[0] < 3:
        raise ValueError("A box needs at least 3 corners")

    sd = np.array([xy_to_sd(line, x, y)[:2] for x, y in corners_xy])
    s_vals, d_vals = sd[:, 0], sd[:, 1]

    s_min, s_max = float(s_vals.min()), float(s_vals.max())
    if s_max - s_min > line.length / 2:
        # Box straddles the start/finish line: the "small" s values are really
        # just past the end of the loop.
        s_start = float(s_vals[s_vals > line.length / 2].min())
        s_end = float(s_vals[s_vals <= line.length / 2].max())
        s_center = wrap_s(line, (s_start + s_end + line.length) / 2)
    else:
        s_start, s_end = s_min, s_max
        s_center = (s_start + s_end) / 2

    d_left, d_right = float(d_vals.max()), float(d_vals.min())
    return Obstacle(
        s_start=s_start, s_end=s_end, s_center=s_center,
        d_left=d_left, d_right=d_right, d_center=(d_left + d_right) / 2,
        corners_xy=corners_xy,
    )


def box_at_sd(line: RacingLine, s: float, d: float, length: float, width: float) -> Obstacle:
    """
    Convenience for tests/plots: place a box centred at Frenet (s, d), aligned
    with the racing line, `length` along s and `width` across d.
    """
    half_l, half_w = length / 2, width / 2
    corners = [
        sd_to_xy(line, s - half_l, d + half_w),
        sd_to_xy(line, s + half_l, d + half_w),
        sd_to_xy(line, s + half_l, d - half_w),
        sd_to_xy(line, s - half_l, d - half_w),
    ]
    return obstacle_from_corners(line, corners)

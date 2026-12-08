"""
Real track corridor from the TUM-format track file (inputs/tracks/purdue_gp_track.csv):

    # x_m, y_m, w_tr_right_m, w_tr_left_m

Each row is a centreline point plus the drivable width to the right and left
of it. The widths are measured from the CENTRELINE, but our d is measured from
the RACING LINE, which hugs the inside of corners. So we:

    1. build the left/right boundary polylines in (x, y) from the centreline,
    2. project every boundary point into the racing line's Frenet frame,
    3. interpolate d_left(s) and d_right(s) from those.
"""

from dataclasses import dataclass

import numpy as np

from frenet import RacingLine, xy_to_sd


@dataclass
class TrackBounds:
    s: np.ndarray        # [M] sorted arc lengths on the racing line
    d_left: np.ndarray   # [M] d of the left edge at each s   (positive)
    d_right: np.ndarray  # [M] d of the right edge at each s  (negative)
    left_xy: np.ndarray  # [N, 2] boundary polylines, for plotting
    right_xy: np.ndarray
    center_xy: np.ndarray

    def bounds_at(self, line: RacingLine, s: float) -> tuple[float, float]:
        """(d_left, d_right) of the corridor at arc length s (wraps around the loop)."""
        s = s % line.length
        s_ext = np.append(self.s, self.s[0] + line.length)
        dl = np.interp(s, s_ext, np.append(self.d_left, self.d_left[0]))
        dr = np.interp(s, s_ext, np.append(self.d_right, self.d_right[0]))
        return float(dl), float(dr)


def load_track_bounds(path: str, line: RacingLine) -> TrackBounds:
    t = np.loadtxt(path, delimiter=",", comments="#")
    cx, cy, w_r, w_l = t[:, 0], t[:, 1], t[:, 2], t[:, 3]

    # Heading of the centreline (closed loop: last point connects to first).
    nx_, ny_ = np.roll(cx, -1) - cx, np.roll(cy, -1) - cy
    psi = np.arctan2(ny_, nx_)
    # Left normal = rotate heading by +90 degrees.
    ln = np.column_stack([-np.sin(psi), np.cos(psi)])
    left_xy = np.column_stack([cx, cy]) + w_l[:, None] * ln
    right_xy = np.column_stack([cx, cy]) - w_r[:, None] * ln

    # Project boundary points into the racing line's Frenet frame.
    sl = np.array([xy_to_sd(line, x, y)[:2] for x, y in left_xy])
    sr = np.array([xy_to_sd(line, x, y)[:2] for x, y in right_xy])

    # Sort by s so np.interp works; the two edges land at slightly different s,
    # so interpolate each onto a common grid.
    sl, sr = sl[np.argsort(sl[:, 0])], sr[np.argsort(sr[:, 0])]
    grid = np.linspace(0.0, line.length, 400, endpoint=False)

    def interp_wrapped(src):
        s_ext = np.concatenate([src[:, 0] - line.length, src[:, 0], src[:, 0] + line.length])
        v_ext = np.concatenate([src[:, 1], src[:, 1], src[:, 1]])
        return np.interp(grid, s_ext, v_ext)

    d_left = interp_wrapped(sl)
    d_right = interp_wrapped(sr)
    if np.any(d_left <= 0) or np.any(d_right >= 0):
        raise ValueError("Racing line leaves the track corridor somewhere; check inputs.")

    return TrackBounds(s=grid, d_left=d_left, d_right=d_right,
                       left_xy=left_xy, right_xy=right_xy,
                       center_xy=np.column_stack([cx, cy]))

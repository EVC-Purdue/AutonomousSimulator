"""
Frenet coordinate conversion against a closed racing line.

Frenet frame:
    s = distance travelled along the racing line [m], in [0, length)
    d = lateral offset from the line [m], left of travel direction is +, right is -

The racing line CSV has one header row and columns:
    s_m, x_m, y_m, psi_rad, kappa_radpm, vx_mps, ax_mps2
(same format as AutonomousKart/data/racing_line/*.csv)
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RacingLine:
    s: np.ndarray       # [N] arc length at each waypoint
    x: np.ndarray       # [N]
    y: np.ndarray       # [N]
    psi: np.ndarray     # [N] heading (rad)
    kappa: np.ndarray   # [N] curvature (1/m)
    vx: np.ndarray      # [N] target speed (m/s)
    length: float       # total loop length (closes back to point 0)

    @property
    def n(self) -> int:
        return len(self.s)


def load_racing_line(path: str) -> RacingLine:
    """Read the kart-repo CSV format into a RacingLine."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim != 2 or data.shape[1] < 6:
        raise ValueError(f"Expected >=6 columns, got shape {data.shape}")
    s, x, y, psi, kappa, vx = (data[:, i] for i in range(6))
    # Closed loop: the gap from the last point back to the first counts too.
    closing_gap = float(np.hypot(x[0] - x[-1], y[0] - y[-1]))
    length = float(s[-1] + closing_gap)
    return RacingLine(s=s, x=x, y=y, psi=psi, kappa=kappa, vx=vx, length=length)


def wrap_s(line: RacingLine, s: float) -> float:
    """Bring s into [0, length) so lookahead past the finish line still works."""
    return float(s % line.length)


def xy_to_sd(line: RacingLine, px: float, py: float) -> tuple[float, float, int]:
    """
    Project a point onto the racing line.

    Returns (s, d, seg_idx):
        s       arc length of the projected point
        d       signed lateral offset (+ left, - right)
        seg_idx index i of the segment [i, i+1] the point projects onto
    """
    # Segment start/end points, with the last segment closing back to point 0.
    ax, ay = line.x, line.y
    bx, by = np.roll(line.x, -1), np.roll(line.y, -1)
    # Arc length at segment start/end, taken from the CSV so s stays consistent
    # with the file (the CSV s follows the smooth curve, not the straight chord).
    seg_s_start = line.s
    seg_s_end = np.append(line.s[1:], line.length)
    seg_len = np.hypot(bx - ax, by - ay)

    # Fraction t along each segment of the foot of the perpendicular, clipped to [0, 1].
    dx, dy = bx - ax, by - ay
    t = ((px - ax) * dx + (py - ay) * dy) / np.maximum(seg_len**2, 1e-12)
    t = np.clip(t, 0.0, 1.0)

    # Closest point on each segment, pick the overall nearest.
    cx, cy = ax + t * dx, ay + t * dy
    dist2 = (px - cx) ** 2 + (py - cy) ** 2
    i = int(np.argmin(dist2))

    s = wrap_s(line, seg_s_start[i] + t[i] * (seg_s_end[i] - seg_s_start[i]))
    # Sign of d: cross product of segment direction and (point - foot).
    cross = dx[i] * (py - cy[i]) - dy[i] * (px - cx[i])
    d = float(np.sqrt(dist2[i])) * (1.0 if cross >= 0 else -1.0)
    return s, d, i


def sd_to_xy(line: RacingLine, s: float, d: float) -> tuple[float, float]:
    """Inverse of xy_to_sd: walk to s along the line, then step d sideways."""
    s = wrap_s(line, s)
    # Interpolate x, y, psi at s (handle wrap by appending point 0 at s=length).
    s_ext = np.append(line.s, line.length)
    x_ext = np.append(line.x, line.x[0])
    y_ext = np.append(line.y, line.y[0])
    x0 = float(np.interp(s, s_ext, x_ext))
    y0 = float(np.interp(s, s_ext, y_ext))
    # Heading: use the direction of the segment we land on (robust to psi wrap).
    i = int(np.searchsorted(s_ext, s, side="right") - 1)
    i = min(max(i, 0), line.n - 1)
    j = (i + 1) % line.n
    psi = float(np.arctan2(line.y[j] - line.y[i], line.x[j] - line.x[i]))
    # Left normal of the heading.
    nx, ny = -np.sin(psi), np.cos(psi)
    return x0 + d * nx, y0 + d * ny


def interp_along(line: RacingLine, s: float, values: np.ndarray) -> float:
    """Interpolate any per-waypoint column (vx, kappa, ...) at arc length s."""
    s = wrap_s(line, s)
    s_ext = np.append(line.s, line.length)
    v_ext = np.append(values, values[0])
    return float(np.interp(s, s_ext, v_ext))

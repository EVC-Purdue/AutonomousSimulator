"""
Spline-around-obstacle planner in the Frenet frame of the racing line.

Adapted from ForzaETH race_stack `spline_planner` (do_spline / _more_space),
rescaled for the kart. Everything is a function d(s): how far to offset from
the racing line at each arc length. Steps:

    1. filter_obstacles  keep boxes on the line and within lookahead, pick nearest
    2. choose_side       go to the side with more room, place the apex there
    3. build_spline      7 control points in (s, d) -> CubicSpline -> sample
    4. safety checks     corridor margin and curvature; any failure -> invalid

v1: static obstacles, constant corridor of +/- track_half_width.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.interpolate import CubicSpline

from frenet import RacingLine, interp_along, sd_to_xy, wrap_s
from obstacle import Obstacle
from track import TrackBounds


@dataclass
class SplinerParams:
    # --- what counts as an obstacle we must react to ---
    lookahead_m: float = 30.0          # only react to boxes within this distance ahead
    # A box blocks the line if its lateral extent overlaps the band the kart body sweeps
    # when following the line: |d| < kart_half_width + block_margin.
    block_margin_m: float = 0.3

    # --- geometry of the evasion (all clearances measured from the KART'S EDGE) ---
    kart_half_width_m: float = 0.5025     # from pathfinder.yaml; added internally everywhere
    obstacle_clearance_m: float = 0.5     # gap between kart edge and the box when room allows
    edge_clearance_m: float = 0.3         # gap between kart edge and the track edge when room allows
    # Shay's rule when there is not enough room for both clearances:
    #   shortfall <= squeeze_threshold  -> squeeze toward the track edge (may run over it)
    #   shortfall >  squeeze_threshold  -> squeeze toward the obstacle (wall of cones / no path)
    squeeze_threshold_m: float = 0.2
    max_edge_overrun_m: float = 0.2       # how far the kart edge may go past the track edge (TBC)
    apex_hold_m: float = 4.0              # metres before/after the box over which the kart is ~at the apex
    track_half_width_m: float = 2.0       # fallback constant corridor when no bounds given
    bounds: Optional[TrackBounds] = None  # real corridor from track.py, if loaded
    # control point offsets from the apex along s (ForzaETH values x3)
    pre_apex_m: tuple = (-12.0, -9.0, -4.5)
    post_apex_m: tuple = (6.0, 9.0, 12.0)
    outside_stretch: float = 1.75      # stretch spacing when evading on the outside of a corner
    curvature_stretches: tuple = (1.0, 1.5, 2.0)  # lengthen the spline if too sharp (like rejoin.py)
    side_lock_d_m: float = 0.3         # if |d_ego| > this, only evade on the side we are already on
    ds_m: float = 0.5                  # sampling resolution of the output

    # --- limits ---
    min_turning_radius_m: float = 3.0  # same default as RejoinStrategy
    inside_speed_scale: float = 0.9    # slow down a bit when passing on the inside


@dataclass
class SplineResult:
    valid: bool
    reason: str = ""
    side: str = ""                                   # "left" / "right"
    s_apex: float = float("nan")
    d_apex: float = float("nan")
    obstacle: Optional[Obstacle] = None
    squeeze: str = "none"                            # "none" / "edge" / "obstacle"
    # waypoints: columns (s, x, y, psi, kappa, vx) -- same layout as the racing line CSV
    waypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    d_profile: np.ndarray = field(default_factory=lambda: np.zeros(0))  # d at each waypoint


# ---------------------------------------------------------------------------
# 1. filtering
# ---------------------------------------------------------------------------
def filter_obstacles(line: RacingLine, obstacles: List[Obstacle], s_ego: float,
                     p: SplinerParams) -> List[Obstacle]:
    """Boxes whose extent overlaps the kart's band on the racing line, ahead within lookahead."""
    half_band = p.kart_half_width_m + p.block_margin_m
    out = []
    for obs in obstacles:
        # Overlap test on EDGES, not the centre: a wide box can have its centre far off the
        # line and still poke into the lane.
        if obs.d_right >= half_band or obs.d_left <= -half_band:
            continue
        if obs.dist_ahead(s_ego, line) < p.lookahead_m:
            out.append(obs)
    return out


def nearest_ahead(line: RacingLine, obstacles: List[Obstacle], s_ego: float) -> Optional[Obstacle]:
    if not obstacles:
        return None
    return min(obstacles, key=lambda o: o.dist_ahead(s_ego, line))


# ---------------------------------------------------------------------------
# 2. side selection  (ForzaETH _more_space, with a constant corridor)
# ---------------------------------------------------------------------------
def corridor_bounds(line: RacingLine, s: float, p: SplinerParams) -> tuple[float, float]:
    """(d_left, d_right) of the drivable corridor at s: real bounds if loaded, else constant."""
    if p.bounds is not None:
        return p.bounds.bounds_at(line, s)
    return p.track_half_width_m, -p.track_half_width_m


@dataclass
class SideOption:
    side: str
    feasible: bool
    d_apex: float = float("nan")
    shortfall_m: float = float("nan")   # how much room was missing (<= 0 means plenty)
    squeeze: str = "none"               # "none" / "edge" / "obstacle"
    reason: str = ""


def evaluate_side(line: RacingLine, obs: Obstacle, side: str, p: SplinerParams) -> SideOption:
    """
    Work out the apex for passing the box on `side`, applying Shay's squeeze rule.

    Everything is in lateral distance at the box's s. For the left side:
        room      = track_left_edge - box_left_edge
        need      = kart_width + obstacle_clearance + edge_clearance
        shortfall = need - room
    """
    # The kart sits near the apex offset for a few metres around the box, and the real
    # track edge moves along s, so use the TIGHTEST corridor over that stretch.
    s_end = obs.s_end if obs.s_end >= obs.s_start else obs.s_end + line.length   # box across s = 0
    span = np.arange(obs.s_start - p.apex_hold_m, s_end + p.apex_hold_m + 1e-9, 0.5)
    bl_br = [corridor_bounds(line, float(wrap_s(line, ss)), p) for ss in span]
    bound_l = min(b[0] for b in bl_br)
    bound_r = max(b[1] for b in bl_br)
    w = 2.0 * p.kart_half_width_m
    need = w + p.obstacle_clearance_m + p.edge_clearance_m

    if side == "left":
        room = bound_l - obs.d_left
    else:
        room = obs.d_right - bound_r
    shortfall = need - room

    obs_clear = p.obstacle_clearance_m
    edge_clear = p.edge_clearance_m
    squeeze = "none"

    if shortfall > 0:
        if shortfall <= p.squeeze_threshold_m:
            # Just short: give up edge clearance first, then run over the edge a bit.
            squeeze = "edge"
            edge_clear = p.edge_clearance_m - shortfall           # may go negative = overrun
            if -edge_clear > p.max_edge_overrun_m:
                return SideOption(side, False, shortfall_m=shortfall, squeeze=squeeze,
                                  reason=f"{side}: would overrun edge by {-edge_clear:.2f} m > max")
        else:
            # Well short: wall of cones / no real path. Favour the obstacle side.
            squeeze = "obstacle"
            obs_clear = p.obstacle_clearance_m - shortfall
            if obs_clear < 0:
                return SideOption(side, False, shortfall_m=shortfall, squeeze=squeeze,
                                  reason=f"{side}: room {room:.2f} m < kart width + edge clearance")

    # Apex = kart centre line, offset from the box edge by half width + obstacle clearance.
    if side == "left":
        d_apex = max(obs.d_left + p.kart_half_width_m + obs_clear, 0.0)
    else:
        d_apex = min(obs.d_right - p.kart_half_width_m - obs_clear, 0.0)
    return SideOption(side, True, d_apex=d_apex, shortfall_m=shortfall, squeeze=squeeze)


def choose_side(line: RacingLine, obs: Obstacle, p: SplinerParams) -> tuple[str, float]:
    """Pick the side with the most spare room; both infeasible -> still return the better one."""
    left = evaluate_side(line, obs, "left", p)
    right = evaluate_side(line, obs, "right", p)
    opts = [o for o in (left, right) if o.feasible] or [left, right]
    best = min(opts, key=lambda o: o.shortfall_m)
    return best.side, best.d_apex


# ---------------------------------------------------------------------------
# 3 + 4. spline + checks
# ---------------------------------------------------------------------------
def _outside_of_corner(line: RacingLine, s_apex: float, window_m: float = 6.0) -> str:
    """Which side is the outside of the corner around s_apex ('left' or 'right')."""
    ss = np.arange(s_apex - window_m, s_apex + window_m, 1.0)
    k = sum(interp_along(line, s, line.kappa) for s in ss)
    # kappa > 0 = turning left -> outside is the right.
    return "right" if k > 0 else "left"


def build_spline(line: RacingLine, obs: Obstacle, s_ego: float, v_ego: float,
                 p: SplinerParams, force_side: Optional[str] = None,
                 d_ego: float = 0.0) -> SplineResult:
    if force_side is None:
        side, _ = choose_side(line, obs, p)
    else:
        side = force_side
    opt = evaluate_side(line, obs, side, p)
    if not opt.feasible:
        return SplineResult(valid=False, side=side, obstacle=obs, squeeze=opt.squeeze,
                            reason=opt.reason)
    d_apex = opt.d_apex

    # Unwrapped apex position: keep s increasing through the start line.
    s_apex = s_ego + obs.dist_ahead(s_ego, line)

    # Control-point spacing: stretch with speed (1x..1.5x) and on the outside of a corner.
    v_max = float(line.vx.max()) if line.vx.max() > 0 else 1.0
    speed_scale = float(np.clip(1.0 + v_ego / v_max, 1.0, 1.5))
    outside = _outside_of_corner(line, s_apex)
    stretch = p.outside_stretch if outside == side else 1.0

    offsets = list(p.pre_apex_m) + [0.0] + list(p.post_apex_m)
    last = None
    for extra in p.curvature_stretches:
        res = _spline_once(line, obs, opt, s_apex, side, outside, d_apex,
                           speed_scale * stretch * extra, offsets, p, s_ego, d_ego)
        if res.valid or "curvature" not in res.reason:
            return res
        last = res
    return last


def _spline_once(line, obs, opt, s_apex, side, outside, d_apex, spacing, offsets, p,
                 s_ego: float = -1e9, d_ego: float = 0.0) -> SplineResult:
    s_ctrl = np.array([s_apex + o * spacing for o in offsets])
    d_ctrl = np.array([d_apex if o == 0.0 else 0.0 for o in offsets])

    # Kart already inside the spline window (re-plan during a manoeuvre, or a box that
    # appeared late): drop the control points behind the kart and start from where it is.
    if s_ego > s_ctrl[0]:
        keep = s_ctrl > s_ego + 0.5
        if not keep.any() or s_ctrl[keep][0] > s_apex:   # nothing left before the apex
            keep = s_ctrl >= s_apex
        s_kept, d_kept = s_ctrl[keep], d_ctrl[keep]
        # Points before the apex ramp smoothly from d_ego to d_apex instead of dipping to 0.
        pre = s_kept < s_apex
        if pre.any():
            frac = (s_kept[pre] - s_ego) / max(s_apex - s_ego, 1e-6)
            d_kept = d_kept.copy()
            d_kept[pre] = d_ego + (d_apex - d_ego) * frac
        s_ctrl = np.concatenate([[s_ego], s_kept])
        d_ctrl = np.concatenate([[d_ego], d_kept])
        if len(s_ctrl) < 3:
            return SplineResult(valid=False, side=side, obstacle=obs, squeeze=opt.squeeze,
                                reason="too close to the box to fit a spline")

    spline = CubicSpline(s_ctrl, d_ctrl)
    s_samp = np.arange(s_ctrl[0], s_ctrl[-1] + 1e-9, p.ds_m)
    d_samp = spline(s_samp)
    # Never overshoot past the apex or to the wrong side of the line.
    lo, hi = min(0.0, d_apex, d_ego), max(0.0, d_apex, d_ego)
    d_samp = np.clip(d_samp, lo, hi)

    # Convert to map frame.
    xy = np.array([sd_to_xy(line, s, d) for s, d in zip(s_samp, d_samp)])
    dx, dy = np.gradient(xy[:, 0]), np.gradient(xy[:, 1])
    psi = np.arctan2(dy, dx)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    denom = np.maximum((dx**2 + dy**2) ** 1.5, 1e-9)
    kappa = (dx * ddy - dy * ddx) / denom

    # Speed: racing line speed at the same s, a bit slower on the inside.
    vx = np.array([interp_along(line, s, line.vx) for s in s_samp])
    if outside != side:
        vx = vx * p.inside_speed_scale

    s_out = np.array([wrap_s(line, s) for s in s_samp])
    wps = np.column_stack([s_out, xy[:, 0], xy[:, 1], psi, kappa, vx])

    res = SplineResult(valid=True, side=side, s_apex=wrap_s(line, s_apex), d_apex=d_apex,
                       obstacle=obs, squeeze=opt.squeeze, waypoints=wps, d_profile=d_samp)

    # --- safety checks ---
    # Kart EDGE must stay inside the corridor, except up to max_edge_overrun when squeezing.
    allowed_overrun = p.max_edge_overrun_m if opt.squeeze == "edge" else 0.0
    for s, d in zip(s_samp, d_samp):
        if abs(d) < p.ds_m:          # still on the line, nothing to check
            continue
        bound_l, bound_r = corridor_bounds(line, s, p)
        limit = bound_l if side == "left" else -bound_r
        kart_edge = abs(d) + p.kart_half_width_m
        if kart_edge > limit + allowed_overrun + 1e-6:
            res.valid = False
            res.reason = (f"kart edge {kart_edge - limit:+.2f} m past {side} track edge "
                          f"at s={wrap_s(line, s):.1f}")
            return res

    k_max = float(np.abs(kappa[2:-2]).max()) if len(kappa) > 4 else 0.0
    if k_max > 1.0 / p.min_turning_radius_m:
        res.valid = False
        res.reason = f"curvature {k_max:.3f} exceeds 1/R_min = {1.0 / p.min_turning_radius_m:.3f}"
        return res

    return res


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------
def plan(line: RacingLine, obstacles: List[Obstacle], s_ego: float, v_ego: float,
         p: SplinerParams = SplinerParams(), d_ego: float = 0.0,
         lock_side: bool = True) -> SplineResult:
    """Return the evasion spline for the nearest blocking obstacle, or an invalid result."""
    relevant = filter_obstacles(line, obstacles, s_ego, p)
    obs = nearest_ahead(line, relevant, s_ego)
    if obs is None:
        return SplineResult(valid=False, reason="no obstacle on the line within lookahead")
    if lock_side and abs(d_ego) > p.side_lock_d_m:
        # Already committed to one side of the line: crossing back over would sweep through
        # whatever we are passing. Only that side is allowed.
        locked = "left" if d_ego > 0 else "right"
        res = build_spline(line, obs, s_ego, v_ego, p, force_side=locked, d_ego=d_ego)
        if not res.valid:
            res.reason = f"side locked to {locked} (d_ego={d_ego:+.2f}): {res.reason}"
        return res
    first = build_spline(line, obs, s_ego, v_ego, p, d_ego=d_ego)
    if first.valid:
        return first
    # Preferred side failed a check: try the other side once before giving up.
    other = "right" if first.side == "left" else "left"
    second = build_spline(line, obs, s_ego, v_ego, p, force_side=other, d_ego=d_ego)
    if second.valid:
        second.reason = f"{first.side} failed ({first.reason}); used {other}"
        return second
    first.reason = f"both sides fail: left/right -> {first.reason} | {second.reason}"
    return first

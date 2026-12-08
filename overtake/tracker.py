"""
Minimal obstacle tracker: turns jittery per-frame detections into stable boxes.

Why: the detector's error grows with range (AutonomousSimulator kart1.json:
range +15 % bias, +/-10 % noise, 0.5 deg bearing). At 15 m a single cone is
reported metres away from frame to frame. Without a tracker the planner treats
each jump as a new obstacle and redraws the path every frame.

What it does, per frame:
  1. ASSOCIATE  each detection with an existing track if it is inside a gate
                that grows with range (far away = large uncertainty = wide gate).
  2. FUSE       update the track as an inverse-variance weighted mean. A
                detection's variance grows with range^2, so close-up looks
                dominate and the estimate converges as the kart approaches.
  3. MANAGE     unmatched detections start new tracks; tracks behind the kart
                or unseen for too long are dropped. Missed frames (p_detect < 1)
                do not delete a track.

Outputs Obstacle objects with a stable `track_id` the state machine can use to
tell "same box, better estimate" from "a different box".

This is a planner-side safeguard. If the perception team ends up publishing
tracked objects, set use_tracker=False in the state machine.
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from frenet import RacingLine, wrap_s
from obstacle import Obstacle, box_at_sd


@dataclass
class TrackerParams:
    # measurement std grows with range: sigma = base + frac * range  (per axis)
    sigma_s_base_m: float = 0.10
    sigma_s_frac: float = 0.12       # along-track (range-dominated)
    sigma_d_base_m: float = 0.08
    sigma_d_frac: float = 0.06       # cross-track (bearing + range on curves)
    gate_sigmas: float = 3.0         # associate if within this many sigmas (each axis)
    gate_bias_frac: float = 0.20     # extra along-track gate for a range bias of up to 20 %
    max_unseen_s: float = 1.0        # drop a track not seen for this long
    forget_tau_s: float = 0.3        # old readings fade with this time constant, so the
                                     # estimate follows closer (more accurate) detections and
                                     # the detector's range bias is not frozen in from far away
    drop_behind_m: float = 3.0       # drop a track once its far end is this far behind the kart


@dataclass
class _Track:
    tid: int
    s: float
    d: float
    length: float
    width: float
    w_s: float          # accumulated inverse variance along s
    w_d: float          # accumulated inverse variance along d
    last_seen_t: float
    hits: int = 1


@dataclass
class ObstacleTracker:
    line: RacingLine
    params: TrackerParams = field(default_factory=TrackerParams)
    _tracks: Dict[int, _Track] = field(default_factory=dict)
    _next_id: int = 0
    _t: float = 0.0

    def _sigmas(self, rng: float):
        p = self.params
        return p.sigma_s_base_m + p.sigma_s_frac * rng, p.sigma_d_base_m + p.sigma_d_frac * rng

    def update(self, detections: List[Obstacle], s_ego: float, d_ego: float, dt: float) -> List[Obstacle]:
        self._t += dt
        p = self.params
        L = self.line.length
        fade = float(np.exp(-dt / p.forget_tau_s))
        for tr in self._tracks.values():
            tr.w_s *= fade
            tr.w_d *= fade

        used = set()
        for det in detections:
            ds = wrap_s(self.line, det.s_center - s_ego)
            if ds > L / 2:
                ds -= L
            rng = float(np.hypot(ds, det.d_center - d_ego))
            sig_s, sig_d = self._sigmas(rng)

            # nearest track inside the gate
            best, best_cost = None, np.inf
            for tr in self._tracks.values():
                if tr.tid in used:
                    continue
                e_s = wrap_s(self.line, det.s_center - tr.s)
                if e_s > L / 2:
                    e_s -= L
                e_d = det.d_center - tr.d
                gate_s = p.gate_sigmas * sig_s + p.gate_bias_frac * rng
                gate_d = p.gate_sigmas * sig_d
                if abs(e_s) > gate_s or abs(e_d) > gate_d:
                    continue
                cost = (e_s / gate_s) ** 2 + (e_d / gate_d) ** 2
                if cost < best_cost:
                    best, best_cost = tr, cost

            length = max(wrap_s(self.line, det.s_end - det.s_start), 0.05)
            width = max(det.d_left - det.d_right, 0.05)
            ws, wd = 1.0 / sig_s ** 2, 1.0 / sig_d ** 2

            if best is None:
                tr = _Track(self._next_id, det.s_center, det.d_center, length, width, ws, wd, self._t)
                self._tracks[tr.tid] = tr
                self._next_id += 1
                used.add(tr.tid)
                continue

            # inverse-variance fusion (wrap-safe along s)
            e_s = wrap_s(self.line, det.s_center - best.s)
            if e_s > L / 2:
                e_s -= L
            best.s = wrap_s(self.line, best.s + e_s * ws / (best.w_s + ws))
            best.d = best.d + (det.d_center - best.d) * wd / (best.w_d + wd)
            best.length = best.length + (length - best.length) * ws / (best.w_s + ws)
            best.width = best.width + (width - best.width) * wd / (best.w_d + wd)
            best.w_s += ws
            best.w_d += wd
            best.last_seen_t = self._t
            best.hits += 1
            used.add(best.tid)

        # track management
        for tid in list(self._tracks):
            tr = self._tracks[tid]
            behind = wrap_s(self.line, s_ego - (tr.s + tr.length / 2))
            if behind < L / 2 and behind > p.drop_behind_m:
                del self._tracks[tid]
            elif self._t - tr.last_seen_t > p.max_unseen_s:
                del self._tracks[tid]

        return self.tracked()

    def tracked(self) -> List[Obstacle]:
        out = []
        for tr in self._tracks.values():
            ob = box_at_sd(self.line, tr.s, tr.d, tr.length, tr.width)
            ob.track_id = tr.tid
            out.append(ob)
        return out

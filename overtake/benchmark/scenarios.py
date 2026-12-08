"""
Scenario generator for the clearance benchmark.

A scenario = where the ego kart starts + a list of TRUE obstacle boxes. All
scenarios are generated from a fixed seed so every parameter set is scored on
exactly the same cases.

Families (roughly equal counts):
    single      one box on or near the line, random size / offset / location
    pair        two boxes a few metres apart along s (tests "handle one at a time")
    staggered   two boxes offset to opposite sides (slalom)
    wall        a row spanning most of the track (should end in BLOCKED)
    edge        a box pushed against one track edge (squeeze rule territory)
"""

import sys
import os
from dataclasses import dataclass, field
from typing import List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from frenet import RacingLine  # noqa: E402
from obstacle import Obstacle, box_at_sd  # noqa: E402
from track import TrackBounds  # noqa: E402


@dataclass
class Scenario:
    sid: int
    family: str
    s_start: float               # ego start s
    obstacles: List[Obstacle]    # TRUE boxes
    run_m: float                 # how far to simulate
    note: str = ""
    meta: dict = field(default_factory=dict)


# Box sizes: cone-ish to kart-ish (length along s, width across d)
SIZES = {
    "cone": (0.3, 0.3),
    "small": (0.6, 0.6),
    "box": (1.0, 1.0),
    "kart": (1.5, 1.0),
}


def _corridor(line: RacingLine, bounds: TrackBounds, s: float):
    return bounds.bounds_at(line, s)


def generate(line: RacingLine, bounds: TrackBounds, n: int = 120, seed: int = 0) -> List[Scenario]:
    rng = np.random.default_rng(seed)
    out: List[Scenario] = []
    families = ["single", "single", "pair", "staggered", "wall", "edge"]  # single weighted x2
    approach = 35.0   # ego starts this far before the first box
    tail = 25.0       # and runs this far past the last one

    for sid in range(n):
        fam = families[sid % len(families)]
        s0 = float(rng.uniform(0.0, line.length))
        dl, dr = _corridor(line, bounds, s0)
        obs: List[Obstacle] = []
        note = ""

        if fam == "single":
            name = rng.choice(list(SIZES))
            L, W = SIZES[name]
            d = float(rng.uniform(-0.8, 0.8))
            obs = [box_at_sd(line, s0, d, L, W)]
            note = f"{name} at d={d:+.2f}"
            last_s = s0

        elif fam == "pair":
            name = rng.choice(["cone", "small", "box"])
            L, W = SIZES[name]
            gap = float(rng.uniform(4.0, 12.0))
            d = float(rng.uniform(-0.5, 0.5))
            obs = [box_at_sd(line, s0, d, L, W), box_at_sd(line, s0 + gap, d, L, W)]
            note = f"two {name}s {gap:.1f} m apart"
            last_s = s0 + gap

        elif fam == "staggered":
            L, W = SIZES["small"]
            gap = float(rng.uniform(6.0, 15.0))
            off = float(rng.uniform(0.4, 0.9))
            obs = [box_at_sd(line, s0, +off, L, W), box_at_sd(line, s0 + gap, -off, L, W)]
            note = f"slalom, {gap:.1f} m apart, ±{off:.2f}"
            last_s = s0 + gap

        elif fam == "wall":
            # leave a gap somewhere only 30% of the time; otherwise fully blocked
            width_total = (dl - dr)
            if rng.random() < 0.3:
                gap_w = float(rng.uniform(1.4, 2.2))
                gap_c = float(rng.uniform(dr + gap_w / 2 + 0.2, dl - gap_w / 2 - 0.2))
                left_w = dl - (gap_c + gap_w / 2)
                right_w = (gap_c - gap_w / 2) - dr
                obs = []
                if left_w > 0.2:
                    obs.append(box_at_sd(line, s0, dl - left_w / 2, 0.4, left_w))
                if right_w > 0.2:
                    obs.append(box_at_sd(line, s0, dr + right_w / 2, 0.4, right_w))
                note = f"wall with {gap_w:.1f} m gap at d={gap_c:+.2f}"
            else:
                obs = [box_at_sd(line, s0, (dl + dr) / 2, 0.4, width_total - 0.1)]
                note = "full wall (expect BLOCKED)"
            last_s = s0

        elif fam == "edge":
            name = rng.choice(["small", "box", "kart"])
            L, W = SIZES[name]
            side = rng.choice([-1, 1])
            # push the box so its outer edge sits 0..0.3 m inside the track edge
            inset = float(rng.uniform(0.0, 0.3))
            d = (dl - inset - W / 2) if side > 0 else (dr + inset + W / 2)
            obs = [box_at_sd(line, s0, d, L, W)]
            note = f"{name} against {'left' if side > 0 else 'right'} edge (inset {inset:.2f})"
            last_s = s0

        s_start = (s0 - approach) % line.length
        run_m = approach + (last_s - s0) + tail
        out.append(Scenario(sid=sid, family=fam, s_start=s_start, obstacles=obs,
                            run_m=run_m, note=note, meta={"s0": s0}))
    return out


if __name__ == "__main__":
    from frenet import load_racing_line
    from track import load_track_bounds
    here = os.path.join(os.path.dirname(__file__), "..")
    line = load_racing_line(os.path.join(here, "racing_line.csv"))
    bounds = load_track_bounds(os.path.join(here, "track.csv"), line)
    sc = generate(line, bounds)
    from collections import Counter
    print(Counter(s.family for s in sc))
    for s in sc[:8]:
        print(s.sid, s.family, f"s0={s.meta['s0']:.0f}", s.note)

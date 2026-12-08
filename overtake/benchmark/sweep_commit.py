"""
Mini benchmark: how close should the kart get before it commits to a plan?

The "commit distance" is SplinerParams.lookahead_m: the planner ignores boxes
further than this, so it keeps following the racing line while the tracker
gathers detections, and decides only once the box is inside this distance.

Too far  -> decides on inaccurate detections (perception error grows with range)
Too close -> accurate, but not enough room left to swerve or brake

Clearances are held fixed (edge 0.3, obstacle 0.7); only lookahead varies.

    python benchmark/sweep_commit.py
"""

import csv
import os
import sys
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from frenet import load_racing_line  # noqa: E402
from noisy_sim import NoiseParams, run_noisy  # noqa: E402
from scenarios import generate  # noqa: E402
from spliner import SplinerParams  # noqa: E402
from state_machine import OvertakeStateMachine  # noqa: E402
from track import load_track_bounds  # noqa: E402

COMMIT_M = [18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0]   # 18 m = detector max range
EDGE, OBS = 0.3, 0.7
SEEDS = 3
SPEED = 8.0


def main(tag="step1"):
    line = load_racing_line(os.path.join(ROOT, "racing_line.csv"))
    bounds = load_track_bounds(os.path.join(ROOT, "track.csv"), line)
    scenarios = generate(line, bounds)
    noise = NoiseParams()
    t0 = time.time()
    agg = []
    for la in COMMIT_M:
        sp = SplinerParams(bounds=bounds, lookahead_m=la, edge_clearance_m=EDGE, obstacle_clearance_m=OBS)
        n = col = off = blk = blk_pass = n_pass = 0
        fam_col = {}
        for sc in scenarios:
            for seed in range(SEEDS):
                sm = OvertakeStateMachine(line, spliner_params=sp)
                r = run_noisy(sm, bounds, sc.obstacles, sc.s_start, SPEED, sc.run_m, noise,
                              seed=1000 * sc.sid + seed)
                n += 1; col += r.collision; off += int(r.off_track); blk += r.blocked
                if sc.family != "wall":
                    n_pass += 1; blk_pass += r.blocked
                if r.collision:
                    fam_col[sc.family] = fam_col.get(sc.family, 0) + 1
        row = dict(commit_m=la, collision_pct=round(100 * col / n, 2), off_track_pct=round(100 * off / n, 2),
                   blocked_passable_pct=round(100 * blk_pass / n_pass, 2),
                   **{f"col_{k}": v for k, v in sorted(fam_col.items())})
        agg.append(row)
        print(f"  commit {la:4.0f} m | collide {row['collision_pct']:5.1f}%  off {row['off_track_pct']:4.1f}%  "
              f"stopped(passable) {row['blocked_passable_pct']:5.1f}%   by family {fam_col}   {time.time() - t0:4.0f}s",
              flush=True)

    keys = sorted({k for r in agg for k in r}, key=lambda k: (not k.startswith("commit"), k))
    with open(os.path.join(HERE, f"commit_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(agg)

    x = [r["commit_m"] for r in agg]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, [r["collision_pct"] for r in agg], "o-", color="tab:red", label="collision %")
    ax.plot(x, [r["blocked_passable_pct"] for r in agg], "s-", color="tab:blue", label="stopped on passable %")
    ax.plot(x, [r["off_track_pct"] for r in agg], "^-", color="tab:orange", label="off-track %")
    ax.invert_xaxis()
    ax.set_xlabel("commit distance (lookahead) [m]   ← decide earlier      decide later →")
    ax.set_ylabel("% of runs")
    ax.set_title(f"When to commit — edge {EDGE} m, obstacle {OBS} m, {len(scenarios)}×{SEEDS} runs per point")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    out = os.path.join(HERE, f"commit_{tag}.png")
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "step1")

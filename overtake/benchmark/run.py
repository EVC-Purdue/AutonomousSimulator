"""
Clearance benchmark: sweep edge_clearance x obstacle_clearance over all scenarios.

    python benchmark/run.py                 # full grid, writes benchmark/results.csv
    python benchmark/run.py --quick         # 3x3 grid, 1 seed, for a smoke test

Each (edge, obstacle, scenario, seed) run is one row in the per-run CSV; a second
CSV aggregates per parameter pair with the metric names used by
AutonomousSimulator harness/metrics.py (collision_rate, off_track_pct, ...).
"""

import argparse
import csv
import itertools
import os
import sys
import time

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

GRID = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
SPEED_MPS = 8.0
LOOKAHEAD_M = 15.0      # perception max_range is 18 m (kart1.json), so 30 m was unrealistic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--track-sigma", type=float, default=NoiseParams.track_sigma_m)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()

    grid = [0.1, 0.3, 0.7] if a.quick else GRID
    seeds = 1 if a.quick else a.seeds

    line = load_racing_line(os.path.join(ROOT, "racing_line.csv"))
    bounds = load_track_bounds(os.path.join(ROOT, "track.csv"), line)
    scenarios = generate(line, bounds, n=a.n)
    noise = NoiseParams(track_sigma_m=a.track_sigma, enabled=not a.no_noise)

    runs_path, agg_path = a.out + "_runs.csv", a.out + "_summary.csv"
    combos = list(itertools.product(grid, grid))
    total = len(combos) * len(scenarios) * seeds
    print(f"{len(combos)} parameter pairs x {len(scenarios)} scenarios x {seeds} seeds = {total} runs")
    print(f"noise: {'OFF' if a.no_noise else f'track sigma {noise.track_sigma_m} m, perception from kart1.json'}")

    t0 = time.time()
    rows = []
    for ci, (edge, obs_c) in enumerate(combos):
        sp = SplinerParams(bounds=bounds, lookahead_m=LOOKAHEAD_M,
                           edge_clearance_m=edge, obstacle_clearance_m=obs_c)
        for sc in scenarios:
            for seed in range(seeds):
                sm = OvertakeStateMachine(line, spliner_params=sp)
                r = run_noisy(sm, bounds, sc.obstacles, sc.s_start, SPEED_MPS, sc.run_m,
                              noise, seed=1000 * sc.sid + seed)
                rows.append(dict(edge=edge, obstacle=obs_c, sid=sc.sid, family=sc.family, seed=seed,
                                 collision=int(r.collision), off_track=int(r.off_track),
                                 blocked=int(r.blocked), min_clearance_m=r.min_clearance_m,
                                 max_overrun_m=r.max_overrun_m, extra_dist_m=r.extra_dist_m))
        done = (ci + 1) * len(scenarios) * seeds
        print(f"  [{ci + 1:2d}/{len(combos)}] edge={edge:.1f} obs={obs_c:.1f}  "
              f"{done}/{total}  {time.time() - t0:5.0f}s", flush=True)

    with open(runs_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---- aggregate per parameter pair ----
    agg = []
    for edge, obs_c in combos:
        sel = [r for r in rows if r["edge"] == edge and r["obstacle"] == obs_c]
        n = len(sel)
        clr = [r["min_clearance_m"] for r in sel if np.isfinite(r["min_clearance_m"])]
        # "passable" = scenarios that are not full walls; blocked there is a lost overtake
        passable = [r for r in sel if r["family"] != "wall"]
        agg.append(dict(
            edge=edge, obstacle=obs_c, n=n,
            collision_rate=round(sum(r["collision"] for r in sel) / n, 4),
            off_track_pct=round(100 * sum(r["off_track"] for r in sel) / n, 2),
            blocked_rate=round(sum(r["blocked"] for r in sel) / n, 4),
            blocked_rate_passable=round(sum(r["blocked"] for r in passable) / max(len(passable), 1), 4),
            min_clearance_p05=round(float(np.percentile(clr, 5)), 3) if clr else float("nan"),
            min_clearance_med=round(float(np.median(clr)), 3) if clr else float("nan"),
            extra_dist_mean=round(float(np.mean([r["extra_dist_m"] for r in sel])), 2),
        ))
    with open(agg_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader(); w.writerows(agg)

    print(f"\nwrote {runs_path}\nwrote {agg_path}\n")
    print(f"{'edge':>5} {'obs':>5} | {'collide':>7} {'offtrk%':>7} {'blocked':>7} {'blk_pass':>8} | {'clr_p05':>7} {'extra_m':>7}")
    for r in agg:
        print(f"{r['edge']:5.1f} {r['obstacle']:5.1f} | {r['collision_rate']:7.3f} {r['off_track_pct']:7.1f} "
              f"{r['blocked_rate']:7.3f} {r['blocked_rate_passable']:8.3f} | {r['min_clearance_p05']:7.2f} {r['extra_dist_mean']:7.1f}")


if __name__ == "__main__":
    main()

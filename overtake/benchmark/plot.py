"""
Heatmaps from benchmark/results_summary.csv.

    python benchmark/plot.py [--max-collision 0.0] [--max-offtrack 5.0]

Picks the "best" pair as: among pairs meeting the collision and off-track
constraints, the one with the lowest blocked rate on passable scenarios, then
the least extra distance. Prints the pick and marks it on the plots.
"""

import argparse
import csv
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def grid(rows, key):
    edges = sorted({r["edge"] for r in rows})
    obss = sorted({r["obstacle"] for r in rows})
    g = np.full((len(edges), len(obss)), np.nan)
    for r in rows:
        g[edges.index(r["edge"]), obss.index(r["obstacle"])] = r[key]
    return edges, obss, g


def heat(ax, edges, obss, g, title, fmt, cmap, vmin=None, vmax=None, pick=None):
    im = ax.imshow(g, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(obss))); ax.set_xticklabels([f"{v:.1f}" for v in obss])
    ax.set_yticks(range(len(edges))); ax.set_yticklabels([f"{v:.1f}" for v in edges])
    ax.set_xlabel("obstacle_clearance [m]  (kart edge → box)")
    ax.set_ylabel("edge_clearance [m]  (kart edge → track edge)")
    ax.set_title(title, fontsize=11)
    for i in range(len(edges)):
        for j in range(len(obss)):
            v = g[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt % v, ha="center", va="center", fontsize=8,
                        color="white" if (im.norm(v) > 0.55) else "black")
    if pick is not None:
        i, j = edges.index(pick["edge"]), obss.index(pick["obstacle"])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="lime", lw=3))
    plt.colorbar(im, ax=ax, fraction=0.046)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(HERE, "results_summary.csv"))
    ap.add_argument("--max-collision", type=float, default=0.0)
    ap.add_argument("--max-offtrack", type=float, default=5.0)
    ap.add_argument("--out", default=os.path.join(HERE, "clearance_heatmaps.png"))
    a = ap.parse_args()

    rows = load(a.summary)
    ok = [r for r in rows if r["collision_rate"] <= a.max_collision and r["off_track_pct"] <= a.max_offtrack]
    if not ok:
        # relax: smallest collision rate first
        best_col = min(r["collision_rate"] for r in rows)
        ok = [r for r in rows if r["collision_rate"] == best_col]
        print(f"no pair meets collision<={a.max_collision} & offtrack<={a.max_offtrack}%; "
              f"relaxing to the lowest collision rate seen: {best_col:.3f}")
    pick = min(ok, key=lambda r: (r["blocked_rate_passable"], r["extra_dist_mean"]))
    print("PICK: edge_clearance = %.1f m, obstacle_clearance = %.1f m" % (pick["edge"], pick["obstacle"]))
    print("      collision %.3f  off-track %.1f%%  blocked(passable) %.3f  extra %.1f m"
          % (pick["collision_rate"], pick["off_track_pct"], pick["blocked_rate_passable"], pick["extra_dist_mean"]))

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    e, o, g = grid(rows, "collision_rate")
    heat(axes[0, 0], e, o, 100 * g, "Collision rate [%]  (lower is better)", "%.0f", "Reds", 0, None, pick)
    e, o, g = grid(rows, "off_track_pct")
    heat(axes[0, 1], e, o, g, "Off-track [%]  (kart edge > 0.2 m past track edge)", "%.1f", "Oranges", 0, None, pick)
    e, o, g = grid(rows, "blocked_rate_passable")
    heat(axes[1, 0], e, o, 100 * g, "Stopped on passable scenarios [%]  (lost overtakes)", "%.0f", "Blues", 0, None, pick)
    e, o, g = grid(rows, "extra_dist_mean")
    heat(axes[1, 1], e, o, g, "Mean extra lateral distance [m]  (cost)", "%.1f", "Greys", None, None, pick)
    n = int(rows[0]["n"])
    fig.suptitle(f"Clearance benchmark — {len(rows)} parameter pairs × {n} runs each "
                 f"(120 scenarios × 3 noise seeds). Green box = pick.", fontsize=12)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

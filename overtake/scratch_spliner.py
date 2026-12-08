# %% Visual check of the spliner: three hand-placed boxes.
import matplotlib.pyplot as plt
import numpy as np

from frenet import load_racing_line, sd_to_xy
from obstacle import box_at_sd
from spliner import SplinerParams, plan
from track import load_track_bounds

line = load_racing_line("racing_line.csv")
bounds = load_track_bounds("track.csv", line)
p = SplinerParams(bounds=bounds)

# (name, box s, box d, ego s)  -- ego is 15 m behind each box
scenarios = [
    ("straight",            30.0,  0.0),
    ("corner, box on line", 150.0, 0.0),
    ("corner, box left",    260.0, 0.7),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, (name, s_box, d_box) in zip(axes, scenarios):
    s_ego = s_box - 15.0
    obs = box_at_sd(line, s=s_box, d=d_box, length=1.0, width=1.0)
    res = plan(line, [obs], s_ego=s_ego, v_ego=6.0, p=p)
    print(f"{name:22s} valid={res.valid} side={res.side} d_apex={res.d_apex:+.2f} {res.reason}")

    # local window of the track around the box
    ss = np.arange(s_box - 30, s_box + 30, 1.0)
    cl = np.array([sd_to_xy(line, s, 0) for s in ss])
    lb = np.array([sd_to_xy(line, s, bounds.bounds_at(line, s)[0]) for s in ss])
    rb = np.array([sd_to_xy(line, s, bounds.bounds_at(line, s)[1]) for s in ss])
    ax.plot(cl[:, 0], cl[:, 1], "b--", lw=1, label="racing line")
    ax.plot(lb[:, 0], lb[:, 1], "k-", lw=0.8)
    ax.plot(rb[:, 0], rb[:, 1], "k-", lw=0.8, label="track edges (real)")

    c = obs.corners_xy
    ax.fill(c[:, 0], c[:, 1], color="salmon", ec="darkred", label="box")

    ex, ey = sd_to_xy(line, s_ego, 0)
    ax.plot(ex, ey, "k^", ms=9, label="ego")

    if res.valid:
        w = res.waypoints
        ax.plot(w[:, 1], w[:, 2], "g-", lw=2.5, label=f"spline ({res.side})")
        ax_x, ax_y = sd_to_xy(line, res.s_apex, res.d_apex)
        ax.plot(ax_x, ax_y, "go", ms=6)
    ax.set_title(f"{name}\nvalid={res.valid} side={res.side} d_apex={res.d_apex:+.2f}")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

fig.tight_layout()
fig.savefig("spliner_check.png", dpi=130)
plt.show()

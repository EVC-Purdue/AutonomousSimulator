# %% Visual check of the Frenet conversion. Run with Shift+Enter cell by cell,
# or just run the whole file.
import matplotlib.pyplot as plt
import numpy as np

from frenet import load_racing_line, sd_to_xy, xy_to_sd

line = load_racing_line("racing_line.csv")
print(f"{line.n} waypoints, loop length {line.length:.1f} m")

# %% Figure 1: whole track. Racing line + a fake corridor of +/- 2 m
# (track_half_width_m from pathfinder.yaml; real bounds come later).
half_w = 2.0
left = np.array([sd_to_xy(line, s, +half_w) for s in line.s])
right = np.array([sd_to_xy(line, s, -half_w) for s in line.s])

fig, ax = plt.subplots(figsize=(9, 9))
ax.plot(line.x, line.y, "b--", lw=1, label="racing line (d = 0)")
ax.plot(left[:, 0], left[:, 1], "k-", lw=0.8, label="d = +2 m (left)")
ax.plot(right[:, 0], right[:, 1], "k-", lw=0.8, label="d = -2 m (right)")
ax.plot(line.x[0], line.y[0], "go", ms=8, label="s = 0 (start)")

# Mark s every 50 m so you can see how s runs along the loop.
for s_mark in np.arange(0, line.length, 50):
    x, y = sd_to_xy(line, s_mark, 0)
    ax.annotate(f"s={s_mark:.0f}", (x, y), fontsize=8, color="navy")

# Three hand-placed points -> project to (s, d) and draw the foot on the line.
pts = [(-5.0, -45.0), (20.0, 10.0), (-30.0, 30.0)]
for px, py in pts:
    s, d, _ = xy_to_sd(line, px, py)
    fx, fy = sd_to_xy(line, s, 0)
    ax.plot([px, fx], [py, fy], "r-", lw=1)
    ax.plot(px, py, "rs", ms=7)
    ax.annotate(f"s={s:.1f}\nd={d:+.1f}", (px, py), fontsize=9, color="darkred",
                xytext=(6, 6), textcoords="offset points")
    print(f"point ({px:6.1f}, {py:6.1f}) -> s = {s:6.1f} m, d = {d:+5.2f} m")

ax.set_aspect("equal")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Frenet frame on line1.csv: red squares projected onto the racing line")
ax.legend(loc="lower right", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("frenet_check.png", dpi=130)
plt.show()

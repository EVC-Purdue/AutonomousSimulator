# %% BLOCKED: a wall of cones across the track; the fake kart must brake and stop before it.
import matplotlib.pyplot as plt
import numpy as np

from frenet import load_racing_line, sd_to_xy
from obstacle import box_at_sd
from sim import run_sim
from spliner import SplinerParams
from state_machine import OvertakeStateMachine, State
from track import load_track_bounds

line = load_racing_line("racing_line.csv")
bounds = load_track_bounds("track.csv", line)
sm = OvertakeStateMachine(line, spliner_params=SplinerParams(bounds=bounds))

S_WALL = 230.0
dl, dr = bounds.bounds_at(line, S_WALL)
wall = [box_at_sd(line, s=S_WALL, d=(dl + dr) / 2, length=1.0, width=(dl - dr) - 0.2)]

log = run_sim(sm, wall, s_start=S_WALL - 40.0, v=8.0, distance_m=60.0)
print("\n".join(sm.log))
print(f"stop point s={sm.stop_s():.1f}, box starts at s={wall[0].s_start:.1f}, "
      f"kart stopped at s={log.s[-1]:.1f}, final v={log.v[-1]:.2f}")

colors = {State.NORMAL: "tab:blue", State.BLOCKED: "tab:red"}
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.2, 1]})

ss = np.arange(S_WALL - 45, S_WALL + 15, 0.5)
for dfun, lbl in [(lambda s: 0.0, "racing line"),
                  (lambda s: bounds.bounds_at(line, s)[0], None),
                  (lambda s: bounds.bounds_at(line, s)[1], "track edges")]:
    pts = np.array([sd_to_xy(line, s, dfun(s)) for s in ss])
    ax.plot(pts[:, 0], pts[:, 1], "k-" if lbl != "racing line" else "b--", lw=0.9, label=lbl)
c = wall[0].corners_xy
ax.fill(c[:, 0], c[:, 1], color="salmon", ec="darkred", label="wall of cones")
sts = np.array(log.state)
for st, col in colors.items():
    m = sts == st
    ax.scatter(np.array(log.x)[m], np.array(log.y)[m], s=8, color=col, label=st.value)
sx, sy = sd_to_xy(line, sm.stop_s(), 0.0)
ax.plot(sx, sy, "kx", ms=12, mew=2, label="stop point")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
ax.set_title("Wall across the track: NORMAL -> BLOCKED -> stops before the box")

ax2.plot(log.s, log.v, "k-", lw=2, label="fake-kart speed")
ax2.axvline(wall[0].s_start, color="darkred", ls="--", label="box front")
ax2.axvline(sm.stop_s(), color="gray", ls=":", label=f"stop point (box - {sm.params.stop_margin_m:.0f} m)")
for st, col in colors.items():
    m = sts == st
    ax2.scatter(np.array(log.s)[m], np.array(log.v)[m], s=10, color=col)
ax2.set_xlabel("s [m]"); ax2.set_ylabel("v [m/s]"); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
ax2.set_title(f"Speed cap v = sqrt(2·a·dist), a = {sm.params.brake_decel_mps2:.0f} m/s²")

fig.tight_layout()
fig.savefig("blocked_check.png", dpi=130)
plt.show()

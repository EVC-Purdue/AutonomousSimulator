# %% Fake-kart lap with three boxes: watch the state machine switch.
import matplotlib.pyplot as plt
import numpy as np

from frenet import load_racing_line
from obstacle import box_at_sd
from sim import run_sim
from spliner import SplinerParams
from state_machine import OvertakeStateMachine, State
from track import load_track_bounds

line = load_racing_line("racing_line.csv")
bounds = load_track_bounds("track.csv", line)
sm = OvertakeStateMachine(line, spliner_params=SplinerParams(bounds=bounds))

obstacles = [
    box_at_sd(line, s=30.0, d=0.0, length=1.0, width=1.0),    # straight
    box_at_sd(line, s=150.0, d=0.0, length=1.0, width=1.0),   # hairpin
    box_at_sd(line, s=415.0, d=0.5, length=1.0, width=1.0),   # just before the start line
]

log = run_sim(sm, obstacles, s_start=0.0, v=8.0, distance_m=line.length)
print("\n".join(sm.log))

colors = {
    State.NORMAL: "tab:blue",
    State.INTO_OVERTAKE: "tab:orange",
    State.OVERTAKING: "tab:red",
    State.OUT_OF_OVERTAKE: "tab:green",
}

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 13), gridspec_kw={"height_ratios": [4, 1]})
ax.plot(bounds.left_xy[:, 0], bounds.left_xy[:, 1], "k-", lw=0.8)
ax.plot(bounds.right_xy[:, 0], bounds.right_xy[:, 1], "k-", lw=0.8)
ax.plot(line.x, line.y, "--", color="gray", lw=0.8, label="racing line")
for o in obstacles:
    ax.fill(o.corners_xy[:, 0], o.corners_xy[:, 1], color="salmon", ec="darkred")

xs, ys, sts = np.array(log.x), np.array(log.y), np.array(log.state)
for st, c in colors.items():
    m = sts == st
    ax.scatter(xs[m], ys[m], s=6, color=c, label=st.value)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Fake kart, one lap at 8 m/s: colour = state")
ax.grid(alpha=0.3)

# State vs s timeline
s_arr = np.array(log.s)
state_idx = np.array([list(colors).index(st) for st in sts])
ax2.scatter(s_arr, state_idx, s=4, c=[colors[st] for st in sts])
ax2.set_yticks(range(len(colors)))
ax2.set_yticklabels([st.value for st in colors], fontsize=8)
ax2.set_xlabel("s along racing line [m]")
ax2.grid(alpha=0.3)
for o in obstacles:
    ax2.axvspan(o.s_start, o.s_end, color="salmon", alpha=0.5)

fig.tight_layout()
fig.savefig("sim_check.png", dpi=130)
plt.show()

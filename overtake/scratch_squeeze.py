# %% Shay's squeeze rule same box, three different amounts of room.
# Uses the real track bounds; room is varied by sliding the box toward the left edge.
import matplotlib.pyplot as plt
import numpy as np

from frenet import load_racing_line, sd_to_xy
from obstacle import box_at_sd
from spliner import SplinerParams, evaluate_side, plan
from track import load_track_bounds

line = load_racing_line("racing_line.csv")
bounds = load_track_bounds("track.csv", line)
p = SplinerParams(bounds=bounds)

S_BOX = 230.0                      # steady corridor here (wide sweeping corner)
# Use the tightest left edge over the stretch the kart will hold the apex (same as evaluate_side).
span = np.arange(S_BOX - 0.5 - p.apex_hold_m, S_BOX + 0.5 + p.apex_hold_m + 1e-9, 0.5)
d_l = min(bounds.bounds_at(line, s)[0] for s in span)
d_r = max(bounds.bounds_at(line, s)[1] for s in span)
need = 2 * p.kart_half_width_m + p.obstacle_clearance_m + p.edge_clearance_m
print(f"corridor at s={S_BOX}: left {d_l:+.2f}, right {d_r:+.2f};  need per side = {need:.2f} m")

# Pin the box's RIGHT edge at d = -1.0 so the right side never fits (only ~1.05 m of room);
# the box width then varies with how much room we leave on the LEFT.
BOX_RIGHT_EDGE = -1.2
scenarios = [
    ("plenty of room",            need + 0.4),
    ("just short -> squeeze edge", need - 0.1),
    ("well short -> squeeze box",  need - 0.5),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
for ax, (name, room_left) in zip(axes, scenarios):
    box_left_edge = d_l - room_left
    box_w = box_left_edge - BOX_RIGHT_EDGE
    obs = box_at_sd(line, s=S_BOX, d=(box_left_edge + BOX_RIGHT_EDGE) / 2, length=1.0, width=box_w)
    res = plan(line, [obs], s_ego=S_BOX - 15.0, v_ego=6.0, p=p)
    o = evaluate_side(line, obs, "left", p)
    print(f"{name:28s} room={room_left:.2f} shortfall={o.shortfall_m:+.2f} "
          f"squeeze={res.squeeze:8s} valid={res.valid} side={res.side} d_apex={res.d_apex:+.2f} {res.reason}")

    ss = np.arange(S_BOX - 25, S_BOX + 25, 0.5)
    cl = np.array([sd_to_xy(line, s, 0) for s in ss])
    lb = np.array([sd_to_xy(line, s, bounds.bounds_at(line, s)[0]) for s in ss])
    rb = np.array([sd_to_xy(line, s, bounds.bounds_at(line, s)[1]) for s in ss])
    ax.plot(cl[:, 0], cl[:, 1], "b--", lw=1, label="racing line")
    ax.plot(lb[:, 0], lb[:, 1], "k-", lw=1.2, label="track edge")
    ax.plot(rb[:, 0], rb[:, 1], "k-", lw=1.2)
    c = obs.corners_xy
    ax.fill(c[:, 0], c[:, 1], color="salmon", ec="darkred", label="box")

    if res.valid:
        w = res.waypoints
        ax.plot(w[:, 1], w[:, 2], "g-", lw=2, label="kart centre")
        # Draw the kart's left and right EDGES to show the width being respected.
        hw = p.kart_half_width_m
        le = np.array([sd_to_xy(line, s, d + hw) for s, d in zip(w[:, 0], res.d_profile)])
        re = np.array([sd_to_xy(line, s, d - hw) for s, d in zip(w[:, 0], res.d_profile)])
        ax.fill(np.concatenate([le[:, 0], re[::-1, 0]]), np.concatenate([le[:, 1], re[::-1, 1]]),
                color="green", alpha=0.18, label="kart body")
    ax.set_title(f"{name}\nshortfall={o.shortfall_m:+.2f} m  squeeze={res.squeeze}  valid={res.valid}",
                 fontsize=10)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")

fig.suptitle("Squeeze rule (threshold 0.2 m, max edge overrun 0.2 m): green band = full kart width", fontsize=11)
fig.tight_layout()
fig.savefig("squeeze_check.png", dpi=130)
plt.show()

# Overtake / obstacle-avoidance planner (prototype)

Standalone Python prototype of the static-obstacle avoidance planner for the
EVC autonomous kart, plus a benchmark for tuning its parameters. Not wired into
ROS yet; the new kart stack will consume it once it exists.

Approach: spline around the obstacle in the racing line's Frenet frame and
rejoin the line, driven by a state machine
`NORMAL -> INTO_OVERTAKE -> OVERTAKING -> OUT_OF_OVERTAKE -> NORMAL`
(+ `BLOCKED` when there is no path). Based on ForzaETH race_stack's
`spline_planner` and `state_machine`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

## Files

| file | what it does |
|---|---|
| `frenet.py` | (x, y) <-> (s, d) against the racing line |
| `obstacle.py` | obstacle box -> Frenet extent (s_start/s_end, d_left/d_right) |
| `track.py` | real track edges from the TUM track file, as d_left(s), d_right(s) on the racing line |
| `spliner.py` | side selection (with the squeeze rule), cubic spline around the box, safety checks |
| `state_machine.py` | the overtake state machine, BLOCKED braking profile, re-planning |
| `tracker.py` | fuses jittery detections into stable boxes (stand-in for perception's per-obstacle EKF) |
| `sim.py` | perfect fake kart, for the visual checks |
| `scratch_*.py` | plots used while developing each step |
| `benchmark/` | scenario generator, noisy sim, parameter sweeps, plots |

Inputs: `racing_line.csv` (AutonomousKart `data/racing_line/line1.csv`) and
`track.csv` (global_racetrajectory_optimization `inputs/tracks/purdue_gp_track.csv`).

## Key parameters (`SplinerParams`)

| name | default | meaning |
|---|---|---|
| `edge_clearance_m` | 0.3 | gap from kart EDGE to track edge |
| `obstacle_clearance_m` | 0.5 | gap from kart EDGE to the box (benchmark suggests ~0.7) |
| `squeeze_threshold_m` | 0.2 | short by <= this: squeeze toward the edge; more: toward the box |
| `max_edge_overrun_m` | 0.2 | how far the kart edge may go past the track edge when squeezing |
| `lookahead_m` | 15 | distance at which the planner commits to a plan (see below) |
| `kart_half_width_m` | 0.5025 | from AutonomousKart `params/pathfinder.yaml` |

## Benchmark

120 scenarios (single box, pairs, slalom, walls, boxes against the edge),
fixed seed. The noisy sim adds:

- tracking error: lateral Gauss-Markov offset, `track_sigma_m` (currently 0.15 m;
  Shay suggests 0.1 m as a starting point)
- perception error: from AutonomousSimulator `configs/karts/kart1.json`
  `sensors.opponents` (range +15 % bias, 10 % sigma, 0.5 deg bearing, p_detect 0.9,
  18 m range). This is the camera model; the real stack also has an angled-down
  lidar that is more accurate at range, so these numbers are pessimistic.
- braking / acceleration limits from `pathfinder.yaml` (a_min -3, a_max 5.3 m/s^2)

```bash
python benchmark/run.py --quick          # 3x3 clearance grid, ~1 min
python benchmark/run.py                  # 6x6 grid x 120 scenarios x 3 seeds
python benchmark/plot.py                 # heatmaps -> benchmark/clearance_heatmaps.png
python benchmark/sweep_commit.py         # commit-distance sweep -> benchmark/commit_*.png
```

Metric names follow AutonomousSimulator `harness/metrics.py`
(collision_rate, off_track_pct, min_clearance).

## Findings so far

- obstacle_clearance drives collisions (0.1 m: ~42 %, 0.7 m: ~5 %); edge_clearance
  trades off-track rate against giving up passable overtakes.
- Committing at ~6 m works best for going around single boxes; committing too
  far away acts on inaccurate detections, too close leaves no room to swerve.
- A fully blocked track needs ~14 m to stop from 8 m/s at -3 m/s^2, which is
  further than the camera model is reliable. Next step agreed with Shay: slow
  down early when something is on the line, decide at ~6 m (option 2).

## Known limitations / TODO

- Spline holds the apex at one point; should hold it over the kart's length.
- Fake kart has no steering dynamics (lateral motion is instant).
- Slow-down-early behaviour (option 2) not implemented yet.
- Dynamic obstacles (other karts) not handled yet.

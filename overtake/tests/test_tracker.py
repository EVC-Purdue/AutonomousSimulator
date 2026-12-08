import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmark"))
from frenet import load_racing_line, sd_to_xy, wrap_s  # noqa: E402
from noisy_sim import NoiseParams, perceive  # noqa: E402
from obstacle import box_at_sd  # noqa: E402
from tracker import ObstacleTracker  # noqa: E402

HERE = os.path.dirname(__file__)
LINE = load_racing_line(os.path.join(HERE, "..", "racing_line.csv"))


def _approach(true_box, start_gap=15.0, end_gap=2.0, step=0.4, seed=0):
    """Drive toward a box with noisy perception; return (tracker, outputs per frame)."""
    rng = np.random.default_rng(seed)
    trk = ObstacleTracker(LINE)
    outs = []
    gap = start_gap
    while gap > end_gap:
        s_ego = wrap_s(LINE, true_box.s_center - gap)
        ex, ey = sd_to_xy(LINE, s_ego, 0.0)
        det = perceive(LINE, [true_box], (ex, ey), 0.0, NoiseParams(), rng)
        outs.append(trk.update(det, s_ego, 0.0, 0.05))
        gap -= step
    return trk, outs


def test_one_box_stays_one_track():
    box = box_at_sd(LINE, s=100.0, d=0.2, length=0.6, width=0.6)
    for seed in range(5):
        _, outs = _approach(box, seed=seed)
        ids = {o.track_id for frame in outs for o in frame}
        assert len(ids) == 1, f"seed {seed}: one cone became {len(ids)} tracks"


def test_estimate_converges_when_close():
    box = box_at_sd(LINE, s=100.0, d=0.2, length=0.6, width=0.6)
    errs = []
    for seed in range(5):
        _, outs = _approach(box, seed=seed)
        last = outs[-1][0]
        errs.append((abs(last.s_center - box.s_center), abs(last.d_center - box.d_center)))
    es, ed = np.mean(errs, axis=0)
    # raw detections at 15 m are off by ~2 m along s; fused estimate near the box is much better
    assert es < 0.6 and ed < 0.2, (es, ed)


def test_two_boxes_two_tracks():
    a = box_at_sd(LINE, s=100.0, d=0.0, length=0.6, width=0.6)
    b = box_at_sd(LINE, s=110.0, d=0.0, length=0.6, width=0.6)
    rng = np.random.default_rng(1)
    trk = ObstacleTracker(LINE)
    for k in range(40):
        s_ego = 90.0 + 0.2 * k
        ex, ey = sd_to_xy(LINE, s_ego, 0.0)
        out = trk.update(perceive(LINE, [a, b], (ex, ey), 0.0, NoiseParams(), rng), s_ego, 0.0, 0.05)
    assert len({o.track_id for o in out}) == 2

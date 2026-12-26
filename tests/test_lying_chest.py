"""The lying chest measurement (chest detection/breathing_lying.py) when the casualty moves a
limb over its torso, and when the spectrum shows no rhythm; and ChestRecorder's ground
re-measure, which neither of those should trigger."""
import json

import numpy as np
import pytest

from pipeline import chest as chest_mod
from pipeline.chest import ChestRecorder

bl = chest_mod.bl
FPS, F = 15.0, 225                    # a 15 s window, as the pipeline keeps it


def tracker(rows, n_torso):
    """A LyingRateTracker that has been given `rows` (block displacements from frame 0,
    [F, blocks, 2]): the first n_torso blocks are the torso, the rest around it; across
    the body is +y."""
    tr = bl.LyingRateTracker.__new__(bl.LyingRateTracker)
    n = rows.shape[1]
    tr.fail, tr.checks, tr.band, tr.s, tr.method = None, False, bl.BAND, 1.0, "lying-legs"
    tr.rows, tr.n, tr.good = list(rows), len(rows), len(rows) - 1
    tr.sel = np.arange(n) < n_torso
    tr.sur = ~tr.sel
    tr.v = np.array([0.0, 1.0])
    return tr


def breathing(bpm, amp=0.8, n_torso=40, n_sur=40, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(F) / FPS
    rows = rng.normal(0, 0.05, (F, n_torso + n_sur, 2))
    gain = rng.uniform(0.5, 1.0, n_torso)
    rows[:, :n_torso, 1] += amp * gain * np.sin(2 * np.pi * bpm / 60 * t)[:, None]
    return rows, t


def arm_over_chest(rows, t, t0=12.8, t1=15.0, px=20.0, blocks=6):
    """A few torso blocks swept by an arm at the end of the window (rd_lying, 13.5-15 s)."""
    on = (t >= t0) & (t < t1)
    rows[on, :blocks, :] += px * np.sin(np.pi * (t[on] - t0) / (t1 - t0))[:, None, None] ** 2
    return rows


def test_rapid_breathing_is_counted():
    rows, _ = breathing(75)
    r = tracker(rows, 40).finish(FPS)
    assert abs(r["rate_bpm"] - 75) < 4 and r["bursts_s"] == [] and r["measured_s"] == 14.9


def test_arm_over_the_chest_is_cut_out(monkeypatch):
    rows, t = breathing(75)
    rows = arm_over_chest(rows, t)
    monkeypatch.setattr(bl, "BURST_REL", 1e9)                 # without the cut: not 75
    monkeypatch.setattr(bl, "BURST_REL_DOUBT", 1e9)
    r = tracker(rows, 40).finish(FPS)
    assert r["rate_bpm"] is None or abs(r["rate_bpm"] - 75) > 10
    monkeypatch.undo()
    r = tracker(rows, 40).finish(FPS)
    assert abs(r["rate_bpm"] - 75) < 4 and r["moved"]
    json.dumps(r)                     # chest.py writes it into <id>_resp.json
    assert type(r["measured_s"]) is float and type(r["still_from_s"]) is float
    assert r["bursts_s"][-1][1] >= 14.0 and 11 <= r["measured_s"] < 13   # the window up to the arm


def test_too_little_still_time_gives_no_rate_but_keeps_moving():
    rows, t = breathing(75)
    rows = arm_over_chest(rows, t, t0=6.0, t1=8.0)            # longest still stretch ~6 s
    r = tracker(rows, 40).finish(FPS)
    assert r["rate_bpm"] is None and r["moved"] and "casualty moved" in r["reason"]
    json.dumps(r)
    assert r["motion_p90_px"] is not None                     # "moving" still decided


def test_peak_at_the_band_floor_is_no_rate():
    rng = np.random.default_rng(1)
    rows = rng.normal(0, 0.02, (F, 80, 2))
    rows[:, :40, 1] += np.linspace(0, 3, F)[:, None]          # a slow drift, no rhythm
    r = tracker(rows, 40).finish(FPS)
    assert r["rate_bpm"] is None and r["spectral_at_edge"] and "band edge" in r["reason"]


# ------------------------------------------------------------- ChestRecorder, lying
class Person:                         # shoulders, hips, knees confidently visible
    kp = np.array([[100, 100, 0.9]] * 17, float)
    box = (0, 0, 200, 200)


class Feed:
    fps = 15.0

    def tap(self, seconds, from_t=None):
        for i in range(int(seconds * 15)):
            yield i / 15, np.zeros((64, 64, 3), np.uint8)


class Tracker:
    def __init__(self, *a, **k):
        pass

    def add(self, g):
        pass


def run(monkeypatch, legs, ground=None):
    """ChestRecorder(LYING).result() with the legs measurement returning `legs`; returns
    the result and the anchors that were measured."""
    calls = []
    ground = ground or {"rate_bpm": 12.0, "motion_p90_px": 0.6, "stab_fit": 1.0, "method": "lying-ground"}

    def est(*a, anchor="legs", **k):
        calls.append(anchor)
        return dict(ground) if anchor == "ground" else {"method": "lying-legs", "stab_fit": 1.0, **legs}
    monkeypatch.setattr(bl, "LyingRateTracker", Tracker)
    monkeypatch.setattr(bl, "estimate_rate", est)
    r = ChestRecorder(Feed(), Person(), (64, 64, 3), seconds=15.0, min_s=9.0, posture="lying").result()
    return r, calls


def test_moved_with_the_legs_held_is_not_measured_again(monkeypatch):
    r, calls = run(monkeypatch, {"rate_bpm": None, "motion_p90_px": 0.7, "moved": True,
                                 "bursts_s": [[5.0, 9.0]], "reason": "casualty moved at [[5.0, 9.0]] s"})
    assert calls == ["legs"]
    assert r["rate_bpm"] is None and r["valid"] is False and r["moving"] is True
    assert r["moved_s"] == [[5.0, 9.0]] and "casualty moved" in r["reason"]


def test_no_rhythm_with_the_legs_held_is_not_measured_again(monkeypatch):
    r, calls = run(monkeypatch, {"rate_bpm": None, "motion_p90_px": 0.1, "spectral_at_edge": True,
                                 "reason": "no breathing rhythm: the spectrum rises to the band edge"})
    assert calls == ["legs"] and r["moving"] is False and r["valid"] is False


@pytest.mark.parametrize("legs", [{"stab_fit": 0.6, "rate_bpm": 50.0, "motion_p90_px": 0.9},
                                  {"rate_bpm": None, "reason": "too few anchor features to stabilise"}])
def test_legs_lost_is_measured_on_the_ground(monkeypatch, legs):
    r, calls = run(monkeypatch, legs)
    assert calls == ["legs", "ground"] and r["rate_bpm"] == 12.0


def test_cut_window_is_indicative(monkeypatch):
    r, _ = run(monkeypatch, {"rate_bpm": 75.0, "low_confidence": False, "motion_p90_px": 0.6, "moved": True,
                             "bursts_s": [[12.2, 14.9]], "measured_s": 12.1})
    assert r["rapid"] and r["indicative"] and r["measured_s"] == 12.1

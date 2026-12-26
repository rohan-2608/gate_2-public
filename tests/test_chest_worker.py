"""The chest worker process gives the same numbers as the in-process trackers, and a dead worker means "unknown"."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "chest detection"))
import breathing_lying as bl  # noqa: E402
import breathing_rate as br  # noqa: E402

from pipeline import chest_worker as cw  # noqa: E402

H, W, FPS = 360, 480, 15.0


def kp():
    k = np.zeros((17, 3))
    for i, (x, y) in {5: (200, 90), 6: (280, 90), 11: (200, 200), 12: (280, 200), 13: (200, 280), 14: (280, 280),
                      15: (200, 340), 16: (280, 340)}.items():
        k[i] = (x, y, 0.9)
    return k


def frames(n=60):
    """A textured scene; the chest area breathes (a small vertical swing, 0.4 Hz); everything else is still."""
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.integers(0, 255, (H, W)).astype(np.float32), (0, 0), 2.0)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = []
    for i in range(n):
        f = base.copy()
        dy = int(round(3 * np.sin(2 * np.pi * 0.4 * i / FPS)))
        f[100:200, 190:290] = np.roll(base[100:200, 190:290], dy, axis=0)
        out.append(f)
    return out


def run_local(lying, fs):
    box = (170, 70, 310, 360)
    t = bl.LyingRateTracker(kp(), (H, W), box) if lying else br.RateTracker(kp(), (H, W))
    for f in fs:
        t.add(f)
    return t.finish(FPS)


@pytest.mark.parametrize("lying", [False, True])
def test_worker_matches_the_in_process_tracker(lying):
    fs, box = frames(), (170, 70, 310, 360)
    local = run_local(lying, fs)
    t = cw.RemoteTracker(lying, kp(), (H, W), box)
    for f in fs:
        t.add(f)
    remote = t.finish(FPS)
    assert local.get("rate_bpm") == remote.get("rate_bpm")
    assert local.get("motion_p90_px") == remote.get("motion_p90_px") and local.get("stab_fit") == remote.get("stab_fit")
    t.close()


def test_ground_measure_runs_in_the_worker():
    fs, box = frames(), (170, 70, 310, 360)
    t = cw.RemoteTracker(True, kp(), (H, W), box)
    for f in fs:
        t.add(f)
    local = bl.estimate_rate(fs, None, FPS, kp=kp(), box=box, anchor="ground")
    remote = cw.ground(FPS, kp(), box)
    assert local.get("rate_bpm") == remote.get("rate_bpm") and local.get("method") == remote.get("method") == "lying-ground"


def test_a_dead_worker_is_an_error_not_a_crash():
    t = cw.RemoteTracker(False, kp(), (H, W), (170, 70, 310, 360))
    t.w.p.kill()
    t.w.p.wait()
    with pytest.raises(cw.ChestWorkerError):
        t.finish(FPS)
    assert cw.get().alive()                     # the next casualty gets a fresh worker


class Person:
    box = (170, 70, 310, 360)

    def __init__(self):
        self.kp = kp()


class SynthFeed:
    fps = FPS

    def tap(self, seconds, from_t=None):
        for i, f in enumerate(frames(60)):
            yield i / FPS, cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("posture", ["sitting", "lying"])
def test_chest_recorder_gives_the_same_result_with_the_worker(monkeypatch, posture):
    from pipeline import chest as chest_mod
    res = {}
    for mode in (False, True):
        monkeypatch.setattr(chest_mod, "CHEST_PROCESS", mode)
        rec = chest_mod.ChestRecorder(SynthFeed(), Person(), (H, W, 3), seconds=4.0, min_s=2.0, posture=posture)
        res[mode] = rec.result()
        rec.cancel()
    a, b = res[False], res[True]
    assert a["rate_bpm"] == b["rate_bpm"] and a["motion_px"] == b["motion_px"] and a["moving"] == b["moving"]
    assert a.get("reason") == b.get("reason")

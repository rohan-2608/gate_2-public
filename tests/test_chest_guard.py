"""The chest result goes "unknown" when the window was shaken (legs not tracked, or too much motion)."""
import numpy as np
import pytest

from pipeline import chest as chest_mod
from pipeline.chest import ChestRecorder


class Person:                         # shoulders, hips, knees confidently visible
    kp = np.array([[100, 100, 0.9]] * 17, float)
    box = (0, 0, 200, 200)


class Feed:
    fps = 15.0

    def flush(self):
        pass

    def frames_for(self, seconds):
        for i in range(int(seconds * 15)):
            yield i / 15, np.zeros((64, 64, 3), np.uint8)

    def tap(self, seconds, from_t=None):          # the chest window's own reader
        return self.frames_for(seconds)


def run(monkeypatch, ground=None, **est):
    """est: what the seated (legs) measurement returns; ground: what the ground-anchored one returns
    when the legs were lost (default: the same)."""
    base = {"rate_bpm": 30.0, "low_confidence": False, "motion_p90_px": 3.0, "motion_px": 3.0, "stab_fit": 1.0}
    monkeypatch.setattr(chest_mod.br, "estimate_rate", lambda *a, **k: {**base, **est})
    monkeypatch.setattr(chest_mod.bl, "estimate_rate",
                        lambda *a, **k: {**base, **(est if ground is None else ground), "method": "lying-ground"})
    return ChestRecorder(Feed(), Person(), (64, 64, 3), seconds=15.0, min_s=9.0).result()


def test_good_window_is_rapid(monkeypatch):
    r = run(monkeypatch)
    assert r["valid"] and r["moving"] and r["rapid"]


@pytest.mark.parametrize("est", [{"stab_fit": 0.0}, {"stab_fit": 0.48}, {"motion_p90_px": 21.8}])
def test_shaken_window_is_unknown(monkeypatch, est):
    r = run(monkeypatch, **est)
    assert r["valid"] is False and r["moving"] is None and r["rapid"] is False
    assert "unreliable" in r["reason"]


def test_limits_are_inclusive_of_good(monkeypatch):
    assert run(monkeypatch, stab_fit=0.5, motion_p90_px=10.0)["rapid"]


def test_seated_legs_lost_falls_back_to_the_ground(monkeypatch):
    r = run(monkeypatch, ground={"stab_fit": 1.0, "motion_p90_px": 0.9}, stab_fit=0.3)
    assert r["valid"] and r["moving"] and r["rapid"]               # 0.9 px >= LYING_MOVING_PX
    assert r["detail"]["legs_stab_fit"] == 0.3
    assert r["moving_px_needed"] == chest_mod.LYING_MOVING_PX


def test_seated_legs_and_ground_both_lost_is_unknown(monkeypatch):
    r = run(monkeypatch, ground={"stab_fit": 0.2}, stab_fit=0.3)
    assert r["moving"] is None and "ground around the body" in r["reason"]

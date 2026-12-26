"""The whole-body motion fallback (RAFT) around the chest result, without models.

Run with pytest, or directly: python tests/test_motion_fallback.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config as C  # noqa: E402
from pipeline.triage import (DECEASED, HEMORRHAGE, STATIONARY, Gate2Triage,  # noqa: E402
                             decide_lying, decide_sitting)

NO_BLOOD = {"any": False, "severe": False}
SOME_BLOOD = {"any": True, "severe": False}
LOTS = {"any": True, "severe": True}
STILL = {"moving": False, "rapid": False}
UNMEASURED = {"moving": None, "rapid": False, "valid": False}
NORMAL = {"moving": True, "rapid": False}


class FakeRecorder:
    def __init__(self):
        self.asked = 0

    def frames(self, seconds=None):
        self.asked += 1
        return "frames", 15.0, (0, 0, 10, 10)


class FakeMotion:
    def __init__(self, score):
        self.s, self.calls = score, 0

    def score(self, frames, fps, box, stop=None):
        self.calls += 1
        return {"score": self.s, "moving": self.s >= C.RAFT_MOVING, "threshold": C.RAFT_MOVING}


def run(score, mannequin, chest):
    g = Gate2Triage.__new__(Gate2Triage)                  # no models loaded
    g.motion, rec, ev = FakeMotion(score), FakeRecorder(), {}
    c = g._motion_fallback(rec, mannequin, chest, ev, "t")
    return c, g.motion.calls, ev


def test_moving_body_rescues_a_still_mannequin():
    c, calls, ev = run(3.0, True, STILL)
    assert calls == 1 and c["moving"] and c["moving_source"] == "raft"
    assert decide_lying(True, NO_BLOOD, c) == STATIONARY           # not Deceased
    assert decide_lying(True, SOME_BLOOD, c) == STATIONARY         # one blood region is not "a lot"
    assert decide_lying(True, LOTS, c) == HEMORRHAGE
    assert decide_sitting(True, NO_BLOOD, c) == STATIONARY
    assert ev["motion_fallback"]["score"] == 3.0


def test_unmeasurable_chest_uses_raft():
    c, calls, _ = run(2.0, True, UNMEASURED)
    assert calls == 1 and c["moving"]
    assert decide_lying(True, NO_BLOOD, c) == STATIONARY


def test_low_score_changes_nothing():
    for chest in (STILL, UNMEASURED):
        c, calls, _ = run(0.6, True, chest)
        assert calls == 1 and c == chest                         # one-sided
        assert decide_lying(True, NO_BLOOD, c) == DECEASED


def test_skipped_when_not_needed():
    assert run(3.0, True, NORMAL)[1] == 0                        # chest already moving
    assert run(3.0, False, STILL)[1] == 0                        # humans: no effect possible
    old = C.MOTION_FALLBACK
    C.MOTION_FALLBACK = False
    try:
        assert run(3.0, True, STILL)[1] == 0
    finally:
        C.MOTION_FALLBACK = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

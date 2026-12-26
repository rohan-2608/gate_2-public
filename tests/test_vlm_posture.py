"""Posture by the VLM (config.POSTURE_SOURCE = "vlm"), without any model:
reply parsing, which frames get asked, and the stand-up decision.

Run with pytest, or directly: python tests/test_vlm_posture.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config as C  # noqa: E402
from pipeline.pose import LYING, SITTING, STANDING, TRIPOD, UNKNOWN, Person  # noqa: E402
from pipeline.triage import Gate2Triage, Sample, _spread  # noqa: E402
from pipeline.vlm import parse_posture  # noqa: E402


class FakeVLM:
    """Answers from a list, in order; records how many times it was asked."""
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def posture(self, img):
        self.calls += 1
        return self.answers.pop(0), "fake"


class FakeFeed:
    def flush(self):
        pass


def sample(t, sharp=1.0):
    rng = np.random.default_rng(int(t * 100))
    frame = (128 + sharp * rng.standard_normal((120, 120, 3)) * 20).clip(0, 255).astype(np.uint8)
    kp = np.full((17, 3), 0.9)
    return Sample(t, frame, Person(np.array([10.0, 10.0, 110.0, 110.0]), 0.9, kp), None)


def triage(answers, samples):
    g = Gate2Triage.__new__(Gate2Triage)          # no models loaded
    g._frames_dir, g.vlm = None, FakeVLM(answers)
    g._watch = lambda feed, seconds, prev=None, stop=None: samples
    return g


def test_parse():
    assert parse_posture("Sitting") == "sitting"
    assert parse_posture("lying.") == "lying"
    assert parse_posture("all fours") == "all_fours"
    assert parse_posture("None") == "none"
    assert parse_posture("The person is standing") == "standing"
    assert parse_posture("<think>maybe lying</think>tripod") == "tripod"
    assert parse_posture("Walking") == "standing"           # offered under standing
    assert parse_posture("kneeling") == "unknown"


def test_spread_takes_the_sharpest_of_each_third():
    s = [sample(i * 0.2, sharp=3.0 if i in (1, 5, 7) else 0.5) for i in range(9)]
    assert [x.t for x in _spread(s, 3)] == [s[1].t, s[5].t, s[7].t]
    assert len(_spread(s[:2], 3)) == 2                   # fewer samples than frames


def test_three_frames_are_read_at_once_and_the_majority_wins():
    g = triage(["lying", "lying", "sitting"], [sample(i * 0.2) for i in range(12)])
    asked, (posture, _, _) = g._posture(FakeFeed())
    assert posture == LYING and g.vlm.calls == 3 and len(asked) == 3


def test_disagreement_asks_a_third_frame():
    g = triage(["lying", "sitting", "sitting"], [sample(i * 0.2) for i in range(12)])
    _, (posture, _, _) = g._posture(FakeFeed())
    assert posture == SITTING and g.vlm.calls == 3


def test_none_is_not_a_vote():
    g = triage(["none", "tripod", "none"], [sample(i * 0.2) for i in range(12)])
    _, (posture, _, _) = g._posture(FakeFeed())
    assert posture == TRIPOD
    g = triage(["none", "none", "none"], [sample(i * 0.2) for i in range(12)])
    assert g._posture(FakeFeed())[1][0] == UNKNOWN       # -> no report


def test_stand_up_needs_two_standing_frames():
    def window():                                        # ~3 s at 5 Hz, nothing read yet
        return [sample(i * 0.2) for i in range(16)]
    w = window()
    g = triage(["standing", "standing"], w)
    ok, asked = g._stood_vlm(w)
    assert ok and g.vlm.calls == 2
    assert asked[1].t - asked[0].t >= C.STAND_VLM_GAP_S

    w = window()
    g = triage(["sitting"], w)                           # still down: one question
    ok, asked = g._stood_vlm(w)
    assert not ok and asked == [w[-1]] and g.vlm.calls == 1

    w = window()
    g = triage(["standing", "sitting"], w)               # caught mid-rise: not yet
    assert not g._stood_vlm(w)[0]

    w = window()[-1:]
    g = triage(["standing"], w)                          # nothing older to confirm with
    assert not g._stood_vlm(w)[0]
    assert g._stood_vlm([]) == (False, [])


def test_vlm_is_the_configured_source():
    assert C.POSTURE_SOURCE in ("vlm", "rules")
    assert STANDING == "standing"                        # the VLM's words are pose.py's labels


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

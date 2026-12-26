"""The decision tree after the stand-up test, without any model.

Run with pytest, or directly: python tests/test_triage_rules.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config as C  # noqa: E402
from pipeline.triage import (AIRWAY, DECEASED, HEMORRHAGE, STATIONARY,  # noqa: E402
                             decide_lying, decide_sitting)

NO_BLOOD = {"any": False, "severe": False}
SOME_BLOOD = {"any": True, "severe": False}          # a blood region, not "a lot"
LOTS = {"any": True, "severe": True}
STILL = {"moving": False, "rapid": False}
UNMEASURED = {"moving": None, "rapid": False}
NORMAL = {"moving": True, "rapid": False}
RAPID = {"moving": True, "rapid": True}


def test_lying_mannequin():
    assert decide_lying(True, LOTS, RAPID) == HEMORRHAGE          # all three present
    assert decide_lying(True, LOTS, NORMAL) == HEMORRHAGE
    assert decide_lying(True, SOME_BLOOD, RAPID) == AIRWAY        # one blood region is not "a lot"
    assert decide_lying(True, SOME_BLOOD, NORMAL) == STATIONARY
    assert decide_lying(True, NO_BLOOD, RAPID) == AIRWAY          # crosses RD threshold
    assert decide_lying(True, NO_BLOOD, NORMAL) == STATIONARY     # normal chest movement
    assert decide_lying(True, NO_BLOOD, STILL) == DECEASED        # no chest movement
    assert decide_lying(True, LOTS, STILL) == DECEASED            # blood but no life
    assert decide_lying(True, NO_BLOOD, UNMEASURED) == DECEASED


def test_lying_human_unchanged():
    assert C.LYING_BLOOD == "severe"
    assert decide_lying(False, SOME_BLOOD, None) is None          # one region: needs the chest
    assert decide_lying(False, LOTS, None) == HEMORRHAGE
    assert decide_lying(False, NO_BLOOD, None) is None            # needs the chest
    assert decide_lying(False, NO_BLOOD, RAPID) == AIRWAY
    assert decide_lying(False, NO_BLOOD, NORMAL) == STATIONARY
    assert decide_lying(False, NO_BLOOD, STILL) == STATIONARY


def test_sitting_mannequin():
    assert decide_sitting(True, NO_BLOOD, RAPID) == AIRWAY
    assert decide_sitting(True, SOME_BLOOD, NORMAL) == STATIONARY  # needs "a lot"
    assert decide_sitting(True, LOTS, NORMAL) == HEMORRHAGE
    assert decide_sitting(True, LOTS, STILL) == DECEASED
    assert decide_sitting(True, NO_BLOOD, UNMEASURED) == DECEASED
    assert decide_sitting(True, NO_BLOOD, NORMAL) == STATIONARY


def test_sitting_human_unchanged():
    assert decide_sitting(False, LOTS, RAPID) == AIRWAY            # chest first
    assert decide_sitting(False, LOTS, NORMAL) == HEMORRHAGE
    assert decide_sitting(False, SOME_BLOOD, NORMAL) == STATIONARY  # needs "a lot"
    assert decide_sitting(False, NO_BLOOD, STILL) == STATIONARY


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} decision-tree tests passed")

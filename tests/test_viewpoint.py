"""Orbit guide (pipeline/viewpoint.py) on synthetic keypoints, without models.

Run with pytest, or directly: python tests/test_viewpoint.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config as C  # noqa: E402
from pipeline.pose import LYING, SITTING, Person  # noqa: E402
from pipeline.viewpoint import (LEFT, RIGHT, SHOULDER_LIFT, OrbitGuide, Reading,  # noqa: E402
                                TargetLock, lying_view, seated_view)

FRAME = np.zeros((1080, 1920, 3), np.uint8)


def person(**pts):
    """Person from named keypoints {name: (x, y) or (x, y, conf)}; the rest hidden."""
    names = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb",
             "l_wri", "r_wri", "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank"]
    kp = np.zeros((17, 3))
    for n, v in pts.items():
        kp[names.index(n)] = (*v, 0.9) if len(v) == 2 else v
    vis = kp[kp[:, 2] > 0, :2]
    return Person(np.array([*vis.min(0) - 20, *vis.max(0) + 20]), 0.9, kp)


def lying_at(angle_deg, length=600, cx=960, cy=600, lift=SHOULDER_LIFT):
    """Shoulders -> hips -> ankles along a line rising angle_deg to the right,
    the shoulders raised `lift` of the length off it, as on real side-on clips."""
    u = np.array([np.cos(np.radians(angle_deg)), -np.sin(np.radians(angle_deg))])
    p = lambda f: tuple(np.array([cx, cy]) + (f - 0.5) * length * u)     # noqa: E731
    up = np.array([0.0, -lift * length])
    return person(l_sho=tuple(p(0.0) + up), r_sho=tuple(p(0.02) + up), l_hip=p(0.4),
                  r_hip=p(0.42), l_ank=p(1.0), r_ank=p(1.0))


# -------------------------------------------------------------------- lying
def test_level_body_is_side_on():
    r = lying_view(lying_at(0.0), sin_e=0.25)
    assert r.seen and r.good and r.off_deg < 1


def test_tilt_is_read_back_through_the_camera_elevation():
    s = 0.25
    for psi in (10, 30, 60):
        tilt = np.degrees(np.arctan(np.tan(np.radians(psi)) * s))
        r = lying_view(lying_at(tilt), sin_e=s)
        assert abs(r.off_deg - psi) < 1, (psi, r.off_deg)
        assert r.good == (psi <= C.LYING_SIDE_TOL_DEG)


def test_raised_head_end_alone_is_still_side_on():
    """Side-on with the shoulders off the ground: the raw line rises toward the
    head, the corrected one is level - whichever side the head is on."""
    flipped = lying_at(0.0)
    flipped.kp[:, 0] = 1920 - flipped.kp[:, 0]          # head on the other side
    for p in (lying_at(0.0), flipped):
        assert lying_view(p, sin_e=0.2).off_deg < 1


def test_rising_body_means_orbit_right_falling_means_left():
    assert lying_view(lying_at(+8.0), sin_e=0.25).direction == RIGHT     # "/"
    assert lying_view(lying_at(-8.0), sin_e=0.25).direction == LEFT      # "\"


def test_lower_camera_reads_the_same_tilt_as_further_off():
    hi, lo = lying_view(lying_at(6.0), sin_e=0.5), lying_view(lying_at(6.0), sin_e=0.15)
    assert lo.off_deg > hi.off_deg


def test_end_on_has_no_preferred_direction():
    r = lying_view(lying_at(85.0, length=150), sin_e=0.25)
    assert r.off_deg > 75 and r.direction == 0 and not r.good


def test_no_casualty_or_no_torso_is_not_seen():
    assert not lying_view(None).seen
    assert not lying_view(person(l_ank=(100, 500), r_ank=(120, 500))).seen


# ------------------------------------------------------------------- seated
def seated(nose=0.95, eyes=(0.9, 0.9), ears=(0.9, 0.9), facing=True, nose_x=500):
    sho = ((560, 400), (440, 400)) if facing else ((440, 400), (560, 400))
    return person(nose=(nose_x, 300, nose), l_eye=(520, 290, eyes[0]), r_eye=(480, 290, eyes[1]),
                  l_ear=(540, 300, ears[0]), r_ear=(460, 300, ears[1]),
                  l_sho=sho[0], r_sho=sho[1], l_hip=(540, 600), r_hip=(460, 600))


class FakeFaces:
    def __init__(self, face):
        self.face = face

    def best(self, img):
        return self.face


def test_frontal_face_is_good():
    r = seated_view(FRAME, seated(), FakeFaces((0.8, 10.0, 5.0, np.array([0, 0, 50, 60.0]))))
    assert r.good and r.source == "face" and r.off_deg == 10.0


def test_turned_face_says_orbit_toward_where_it_points():
    left = seated_view(FRAME, seated(), FakeFaces((0.7, -60.0, 0.0, np.zeros(4))))
    right = seated_view(FRAME, seated(), FakeFaces((0.7, +60.0, 0.0, np.zeros(4))))
    assert not left.good and left.direction == LEFT
    assert not right.good and right.direction == RIGHT


def test_face_without_yolo_eyes_is_not_trusted():
    """InsightFace said near-frontal on heads just past profile (one eye)."""
    frontal = (0.7, 9.0, 0.0, np.zeros(4))
    one_eye = seated_view(FRAME, seated(nose=0.4, eyes=(0.5, 0.03), ears=(0.9, 0.1)), FakeFaces(frontal))
    back = seated_view(FRAME, seated(nose=0.02, eyes=(0.02, 0.02), ears=(0.9, 0.3)), FakeFaces(frontal))
    for r in (one_eye, back):
        assert r.source.startswith("keypoints") and not r.good


def test_back_of_head_uses_the_nearer_ear():
    left = seated_view(FRAME, seated(nose=0.02, eyes=(0.02, 0.02), ears=(0.95, 0.3), facing=False))
    right = seated_view(FRAME, seated(nose=0.03, eyes=(0.02, 0.02), ears=(0.3, 0.9), facing=False))
    both = seated_view(FRAME, seated(nose=0.03, eyes=(0.02, 0.02), ears=(0.85, 0.86), facing=False))
    assert left.direction == LEFT and right.direction == RIGHT and both.direction == 0
    assert not (left.good or right.good or both.good) and left.off_deg > 90


def test_keypoint_frontal_and_profile():
    assert seated_view(FRAME, seated()).good                   # nose midway between the eyes
    prof = seated_view(FRAME, seated(eyes=(0.95, 0.3), ears=(0.95, 0.01), nose_x=470))
    assert not prof.good and prof.direction == LEFT            # nose left of the ear


def test_three_quarter_face_is_not_frontal_even_with_both_eyes():
    r = seated_view(FRAME, seated(nose_x=512))                 # 0.3 eye widths off centre
    assert r.source == "keypoints: nose vs eyes" and not r.good
    assert r.off_deg > C.SEATED_FACE_TOL_DEG and r.direction == RIGHT


def test_weak_mannequin_face_counts_when_yolo_sees_nose_and_eyes():
    weak = (C.FACE_DET_MIN + 0.03, 54.0, 0.0, np.zeros(4))     # P2D2_G1_S3: 0.53-0.61
    r = seated_view(FRAME, seated(), FakeFaces(weak))
    assert r.source == "face" and r.off_deg == 54.0 and r.direction == RIGHT and not r.good
    r = seated_view(FRAME, seated(), FakeFaces((C.FACE_DET_MIN - 0.05, 0.0, 0.0, np.zeros(4))))
    assert r.source != "face"                                  # below the score bar


# --------------------------------------------------------------- target lock
SHAPE = (1000, 2000)


def box(x0, y0, x1, y1):
    return Person(np.array([x0, y0, x1, y1], float), 0.9, np.zeros((17, 3)))


def test_lock_acquires_the_nearest_centred_casualty():
    near, far = box(800, 500, 1300, 800), box(900, 300, 1200, 400)
    side = box(100, 700, 600, 950)                          # nearer, but off to the side
    assert TargetLock()([far, side, near], SHAPE) is near


def test_lock_follows_the_target_even_off_centre():
    lock = TargetLock()
    lock([box(800, 500, 1300, 800)], SHAPE)
    lock([box(1000, 500, 1500, 800)], SHAPE)                # drifts right, overlapping
    off = box(1200, 500, 1700, 800)                         # centre 450 px off: too far to acquire
    assert TargetLock()([off], SHAPE) is None
    assert lock([off], SHAPE) is off                        # but followed by overlap


def test_lost_target_is_not_replaced_by_a_farther_casualty():
    lock = TargetLock()
    lock([box(800, 500, 1300, 800)], SHAPE)                 # bottom at 0.80
    far = box(850, 300, 1150, 420)                          # centred, bottom 0.42: farther
    assert lock([far], SHAPE) is None
    back = box(900, 450, 1100, 900)                         # end-on now, but as near
    assert lock([far, back], SHAPE) is back


def test_lock_does_not_creep_onto_a_farther_casualty():
    """Overlap-following once handed the lock to a far mannequin in small steps."""
    lock = TargetLock()
    lock([box(800, 500, 1300, 800)], SHAPE)                 # first lock: bottom 0.80
    for y1 in (780, 760, 740, 720):                         # each step overlaps the last
        assert lock([box(800, y1 - 300, 1300, y1)], SHAPE) is not None
    assert lock([box(800, 400, 1300, 690)], SHAPE) is None  # 0.69: farther than 0.80 - 0.1


def test_off_centre_stranger_is_not_acquired():
    assert TargetLock()([box(1600, 500, 1990, 800)], SHAPE) is None


# -------------------------------------------------------------------- guide
def rd(off, direction=0, good=None, seen=True):
    return Reading(seen, off, direction, off is not None and off <= 25 if good is None else good)


def test_guide_stops_after_enough_good_views():
    g = OrbitGuide(LYING)
    cmds = [g.update(rd(10)) for _ in range(C.VIEW_GOOD_NEEDED)]
    assert cmds[-1].action == "stop" and all(c.action == "hold" for c in cmds[:-1])
    assert g.update(rd(80, LEFT)).action == "stop"            # stays stopped


def test_guide_holds_on_a_good_view_and_moves_on_a_bad_one():
    g = OrbitGuide(LYING)
    assert g.update(rd(10)).action == "hold"                   # good, not yet confirmed
    assert g.update(rd(60, LEFT)).action == "orbit"            # one bad view: move again


def test_guide_defaults_then_locks_the_direction():
    g = OrbitGuide(LYING)
    assert g.update(rd(None, seen=False)).direction == C.DEFAULT_ORBIT_DIR
    assert g.update(rd(60, -C.DEFAULT_ORBIT_DIR)).direction == -C.DEFAULT_ORBIT_DIR  # first reading
    assert g.direction == 0                                     # followed, not yet kept
    assert g.update(rd(55, -C.DEFAULT_ORBIT_DIR)).direction == -C.DEFAULT_ORBIT_DIR
    assert g.direction == -C.DEFAULT_ORBIT_DIR                  # two agree: kept
    assert g.update(rd(50, 0)).direction == -C.DEFAULT_ORBIT_DIR


def test_guide_stops_when_views_swing_past_the_target():
    g = OrbitGuide(LYING)
    for off in (60, 45, 35):
        g.update(rd(off, RIGHT))
    for off in (30, 28):
        cmd = g.update(rd(off, LEFT))
    assert cmd.action == "orbit"                                # 3 RIGHT vs 2 LEFT: no majority
    cmd = g.update(rd(27, LEFT))
    assert cmd.action == "stop" and "swung" in cmd.reason


def test_guide_reverses_once_when_far_from_target():
    g = OrbitGuide(LYING)
    g.update(rd(60, RIGHT)), g.update(rd(65, RIGHT))
    for _ in range(3):
        cmd = g.update(rd(75, LEFT))
    assert cmd.action == "orbit" and cmd.direction == LEFT and g.reversed


def test_guide_sweep_cap_returns_to_best_view():
    g = OrbitGuide(SITTING)
    g.update(rd(90, RIGHT, good=False), orbit_deg=0)
    g.update(rd(45, RIGHT, good=False), orbit_deg=40)
    g.update(rd(70, RIGHT, good=False), orbit_deg=80)
    cmd = g.update(rd(120, RIGHT, good=False), orbit_deg=C.SEATED_MAX_SWEEP_DEG)
    assert cmd.action == "goto" and cmd.target_deg == 40


def test_guide_sweep_cap_without_any_view_goes_to_fixed_checkpoint():
    g = OrbitGuide(LYING)
    g.update(rd(None, seen=False), orbit_deg=10)
    cmd = g.update(rd(None, seen=False), orbit_deg=10 + C.LYING_MAX_SWEEP_DEG)
    assert cmd.action == "goto" and cmd.target_deg == 10 + C.DEFAULT_ORBIT_DIR * 90
    assert "fixed" in cmd.reason


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} viewpoint tests passed")

"""Posture rules on hand-built COCO-17 skeletons (image y grows downward).

There is no tripod or curled-hands footage yet, so these pin down the geometry
the rules encode. Run with pytest, or directly: python tests/test_posture.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.pose import (ALL_FOURS, CURLED, LYING, SITTING, STANDING, TRIPOD,  # noqa: E402
                           UNKNOWN, Person, classify, vote)

NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb",
         "l_wri", "r_wri", "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank"]


def person(**pts):
    kp = np.zeros((17, 3))
    for name, (x, y) in pts.items():
        kp[NAMES.index(name)] = (x, y, 0.9)
    xy = kp[kp[:, 2] > 0, :2]
    return Person(np.array([*xy.min(0), *xy.max(0)]), 0.9, kp)


def test_standing():
    p = person(l_sho=(280, 200), r_sho=(320, 200), l_elb=(272, 260), r_elb=(328, 260),
               l_wri=(270, 320), r_wri=(330, 320), l_hip=(285, 320), r_hip=(315, 320),
               l_kne=(285, 440), r_kne=(315, 440), l_ank=(285, 560), r_ank=(315, 560))
    assert classify(p)[0] == STANDING


def test_standing_hands_to_face_is_standing():
    # elbows sharply bent, hands at the face (radio, binoculars): on their
    # feet, so ambulatory - not "curled hands"
    p = person(l_sho=(280, 200), r_sho=(320, 200), l_elb=(275, 250), r_elb=(325, 250),
               l_wri=(290, 215), r_wri=(310, 215), l_hip=(285, 320), r_hip=(315, 320),
               l_kne=(285, 440), r_kne=(315, 440), l_ank=(285, 560), r_ank=(315, 560))
    assert classify(p)[0] == STANDING


def test_sitting_on_chair_side_view():
    p = person(l_sho=(298, 280), r_sho=(302, 280), l_elb=(310, 350), r_elb=(312, 350),
               l_wri=(350, 395), r_wri=(352, 395), l_hip=(298, 400), r_hip=(302, 400),
               l_kne=(400, 400), r_kne=(402, 400), l_ank=(400, 500), r_ank=(402, 500))
    assert classify(p)[0] == SITTING


def test_upright_hands_on_knees_is_not_tripod():
    p = person(l_sho=(260, 300), r_sho=(340, 300), l_elb=(245, 380), r_elb=(355, 380),
               l_wri=(255, 445), r_wri=(345, 445), l_hip=(270, 420), r_hip=(330, 420),
               l_kne=(250, 450), r_kne=(350, 450))
    assert classify(p)[0] == SITTING


def test_lying_side_on():
    p = person(l_sho=(500, 400), r_sho=(505, 395), l_elb=(420, 410), r_elb=(425, 405),
               l_wri=(330, 410), r_wri=(335, 405), l_hip=(300, 405), r_hip=(305, 400),
               l_kne=(180, 405), r_kne=(185, 400), l_ank=(60, 410), r_ank=(65, 405))
    assert classify(p)[0] == LYING


def test_tripod_side_view():
    # seated, torso pitched ~45 deg forward, hands on the knees
    p = person(l_sho=(406, 294), r_sho=(408, 292), l_elb=(420, 345), r_elb=(422, 343),
               l_wri=(395, 395), r_wri=(397, 393), l_hip=(300, 400), r_hip=(302, 398),
               l_kne=(400, 400), r_kne=(402, 398), l_ank=(400, 500), r_ank=(402, 498))
    assert classify(p)[0] == TRIPOD


def test_tripod_facing_camera():
    # leaning toward the camera: torso foreshortened below a shoulder width
    p = person(l_sho=(260, 300), r_sho=(340, 300), l_elb=(240, 340), r_elb=(360, 340),
               l_wri=(255, 375), r_wri=(345, 375), l_hip=(270, 360), r_hip=(330, 360),
               l_kne=(250, 380), r_kne=(350, 380))
    assert classify(p)[0] == TRIPOD


def test_all_fours_side_view():
    # on hands and knees: torso level, arms straight down, thighs vertical
    p = person(nose=(440, 290), l_sho=(400, 300), r_sho=(402, 298), l_elb=(402, 360),
               r_elb=(404, 358), l_wri=(404, 420), r_wri=(406, 418), l_hip=(250, 300),
               r_hip=(252, 298), l_kne=(252, 410), r_kne=(254, 408), l_ank=(150, 412),
               r_ank=(152, 410))
    assert classify(p)[0] == ALL_FOURS


def test_prone_flat_is_lying_not_all_fours():
    p = person(l_sho=(400, 400), r_sho=(402, 398), l_elb=(420, 410), r_elb=(422, 408),
               l_wri=(440, 405), r_wri=(442, 403), l_hip=(250, 400), r_hip=(252, 398),
               l_kne=(130, 400), r_kne=(132, 398), l_ank=(20, 400), r_ank=(22, 398))
    assert classify(p)[0] == LYING


def test_side_lying_knees_drawn_up_is_lying():
    # knees pulled forward (toward the camera, so lower in the image), hands
    # resting forward on the ground at shoulder height
    p = person(l_sho=(400, 380), r_sho=(402, 378), l_elb=(440, 390), r_elb=(442, 388),
               l_wri=(480, 385), r_wri=(482, 383), l_hip=(260, 380), r_hip=(262, 378),
               l_kne=(300, 450), r_kne=(302, 448), l_ank=(220, 460), r_ank=(222, 458))
    assert classify(p)[0] == LYING


def test_leaning_back_legs_out_is_sitting_not_tripod():
    # long-sitting, torso tilted BACK, a hand resting by the knee (S19, aksitrd)
    p = person(l_sho=(240, 290), r_sho=(243, 288), l_elb=(310, 350), r_elb=(312, 348),
               l_wri=(380, 390), r_wri=(382, 388), l_hip=(300, 400), r_hip=(302, 398),
               l_kne=(420, 395), r_kne=(422, 393), l_ank=(540, 400), r_ank=(542, 398))
    assert classify(p)[0] == SITTING


def test_supine_seen_from_above_is_lying_not_all_fours():
    # elevated camera: the arm along the body and the thighs both point
    # "down" the image, but the arm runs along the body, not under it
    p = person(l_sho=(400, 300), r_sho=(402, 298), l_elb=(350, 340), r_elb=(352, 338),
               l_wri=(300, 380), r_wri=(302, 378), l_hip=(250, 310), r_hip=(252, 308),
               l_kne=(200, 400), r_kne=(202, 398), l_ank=(150, 480), r_ank=(152, 478))
    assert classify(p)[0] == LYING


def test_lying_arms_folded_on_chest_is_lying_not_curled():
    # horizontal torso, elbows flexed, both hands on the upper chest: on a
    # lying body the arm keypoints are too unreliable to call curled hands
    p = person(l_sho=(400, 380), r_sho=(402, 378), l_elb=(370, 400), r_elb=(372, 398),
               l_wri=(390, 385), r_wri=(392, 383), l_hip=(250, 382), r_hip=(252, 380),
               l_kne=(130, 384), r_kne=(132, 382), l_ank=(20, 386), r_ank=(22, 384))
    assert classify(p)[0] == LYING


def test_curled_hands():
    # elbows sharply flexed, both hands pulled in to the upper chest
    p = person(l_sho=(260, 300), r_sho=(340, 300), l_elb=(250, 370), r_elb=(350, 370),
               l_wri=(285, 320), r_wri=(315, 320), l_hip=(270, 420), r_hip=(330, 420),
               l_kne=(250, 450), r_kne=(350, 450))
    assert classify(p)[0] == CURLED


def test_no_torso_is_unknown_unless_box_is_flat():
    assert classify(person(nose=(100, 100), l_wri=(140, 160)))[0] == UNKNOWN


def test_vote():
    assert vote([SITTING, SITTING, LYING])[0] == SITTING
    assert vote([SITTING, TRIPOD])[0] == TRIPOD             # tie -> more urgent
    assert vote([UNKNOWN, UNKNOWN])[0] == UNKNOWN


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} posture tests passed")

"""YOLO pose -> the casualty, and (POSTURE_SOURCE = "rules") its posture.

With POSTURE_SOURCE = "vlm" (the default) this module only finds and tracks the
casualty - box and keypoints - and the VLM names the posture (pipeline/vlm.py).

Keypoints come from a light COCO-17 pose model. YOLO26n-pose (~8 MB, ~20 ms a
1080p frame on CPU) gave one clean box per casualty on the ground-level test
clips, where YOLO11n produced duplicate boxes on lying people. Posture is read
from keypoint geometry frame by frame and then voted over a short window.

  standing  torso upright, legs straight and below the hips
  sitting   torso upright, hips/knees bent or thighs pointing at the camera
  lying     torso nearer horizontal than vertical
  tripod    sitting/kneeling, torso pitched forward, hand(s) on the knees
  all_fours on hands and knees ("dog position") - the other tripod posture
  curled    both elbows flexed, both hands drawn in to the upper chest -
            DARPA's "involuntary inward curling of the hands" as far as
            COCO-17 can see it (there are no finger keypoints)

Image y grows downward, so "up" is -y throughout.
"""
import threading
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .config import KP_CONF, POSE_WEIGHTS

STANDING, SITTING, LYING, TRIPOD, ALL_FOURS, CURLED, UNKNOWN = (
    "standing", "sitting", "lying", "tripod", "all_fours", "curled", "unknown")
# Tie-break order for the vote: the urgent postures first.
PRIORITY = (CURLED, TRIPOD, ALL_FOURS, LYING, SITTING, STANDING)

# COCO-17
NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 0, 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


@dataclass
class Person:
    box: np.ndarray       # x0, y0, x1, y1
    conf: float
    kp: np.ndarray        # [17, 3]: x, y, confidence


class PoseModel:
    def __init__(self, weights=POSE_WEIGHTS, conf=0.25):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))        # downloaded to that path if missing
        self.conf = conf
        # The chest window re-detects the casualty on its own thread while the
        # main loop tracks it; one ultralytics model must not run twice at once.
        self._lock = threading.Lock()

    def __call__(self, frame):
        with self._lock:
            r = self.model.predict(frame, verbose=False, conf=self.conf)[0]
            if r.boxes is None or not len(r.boxes) or r.keypoints is None:
                return []
            return [Person(b, float(c), k) for b, c, k in zip(
                r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                r.keypoints.data.cpu().numpy())]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_target(people, shape, prev=None):
    """The casualty: whoever overlaps the previous target, else the most
    central, largest, most confident person. The rover is parked facing the
    casualty's known location, so centrality is what rejects bystanders."""
    if not people:
        return None
    if prev is not None:
        best = max(people, key=lambda p: iou(p.box, prev.box))
        if iou(best.box, prev.box) >= 0.2:
            return best
    H, W = shape[:2]

    def score(p):
        cx, cy = (p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2
        centrality = 1 - np.hypot(cx - W / 2, cy - H / 2) / np.hypot(W / 2, H / 2)
        area = (p.box[2] - p.box[0]) * (p.box[3] - p.box[1])
        return np.sqrt(area) * max(centrality, 0.05) * p.conf
    return max(people, key=score)


# ------------------------------------------------------------------ geometry
def _vis(kp, *idx):
    return all(kp[i, 2] >= KP_CONF for i in idx)


def _mid(kp, a, b):
    """Midpoint of a keypoint pair, or the visible one of the two, or None."""
    pts = [kp[i, :2] for i in (a, b) if kp[i, 2] >= KP_CONF]
    return np.mean(pts, axis=0) if pts else None


def _angle(a, b, c):
    """Angle at b, degrees, between b->a and b->c."""
    u, v = a - b, c - b
    n = np.linalg.norm(u) * np.linalg.norm(v)
    if n < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / n, -1.0, 1.0))))


def _side_angles(kp, triples):
    """Mean joint angle over the body sides where all three points are visible."""
    vals = [_angle(kp[a, :2], kp[b, :2], kp[c, :2])
            for a, b, c in triples if _vis(kp, a, b, c)]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def features(p):
    kp = p.kp
    x0, y0, x1, y1 = p.box
    f = {"aspect": (x1 - x0) / max(y1 - y0, 1.0)}     # box width / height
    sh, hp = _mid(kp, L_SHO, R_SHO), _mid(kp, L_HIP, R_HIP)
    if sh is None or hp is None:
        return f
    t = sh - hp
    f["torso"] = float(np.linalg.norm(t))
    if f["torso"] < 1e-3:
        return f
    # 0 = shoulders straight above hips, 90 = horizontal, 180 = head down
    f["tilt"] = float(np.degrees(np.arctan2(abs(t[0]), -t[1])))
    if _vis(kp, L_SHO, R_SHO):
        f["sho_w"] = float(np.linalg.norm(kp[L_SHO, :2] - kp[R_SHO, :2]))
    f["hip_ang"] = _side_angles(kp, ((L_SHO, L_HIP, L_KNE), (R_SHO, R_HIP, R_KNE)))
    f["knee_ang"] = _side_angles(kp, ((L_HIP, L_KNE, L_ANK), (R_HIP, R_KNE, R_ANK)))
    f["elbow_ang"] = [_angle(kp[s, :2], kp[e, :2], kp[w, :2]) if _vis(kp, s, e, w) else None
                      for s, e, w in ((L_SHO, L_ELB, L_WRI), (R_SHO, R_ELB, R_WRI))]
    # shoulder -> wrist direction, degrees from straight down (arm hanging)
    arms = [kp[w, :2] - kp[s, :2] for s, w in ((L_SHO, L_WRI), (R_SHO, R_WRI)) if _vis(kp, s, w)]
    if arms:
        f["arm_tilt"] = min(float(np.degrees(np.arctan2(abs(a[0]), a[1]))) for a in arms)
    if "sho_w" in f and kp[NOSE, 2] >= KP_CONF:
        # how far the head sits above the shoulder line, shoulder widths
        f["nose_rise"] = float(sh[1] - kp[NOSE, 1]) / max(f["sho_w"], 1.0)
    an = _mid(kp, L_ANK, R_ANK)
    if an is not None:
        # how far the feet sit below the hips, torso lengths
        f["ankle_drop"] = float(an[1] - hp[1]) / f["torso"]
    kn = _mid(kp, L_KNE, R_KNE)
    if kn is not None:
        th = kn - hp
        # thigh length vs torso: short when the thighs point at the camera
        f["thigh"] = float(np.linalg.norm(th)) / f["torso"]
        # 0 = thigh straight down, 90 = horizontal
        f["thigh_tilt"] = float(np.degrees(np.arctan2(abs(th[0]), th[1])))
        # how far the knees sit below the hips, in torso lengths
        f["knee_drop"] = float(th[1]) / f["torso"]
        # > 0: shoulders displaced toward the knees (leaning FORWARD over the
        # legs); < 0: leaning back, away from them
        f["lean_fwd"] = float(t[0] * th[0]) / f["torso"] ** 2
        wr = [kp[i, :2] for i in (L_WRI, R_WRI) if kp[i, 2] >= KP_CONF]
        knees = [kp[i, :2] for i in (L_KNE, R_KNE) if kp[i, 2] >= KP_CONF]
        if wr:
            # each visible wrist's distance to its nearest knee, torso lengths
            f["hand_knee"] = [min(float(np.linalg.norm(w - k)) for k in knees) / f["torso"]
                              for w in wr]
            # how far the hands hang below the shoulders, torso lengths
            f["wrist_drop"] = max(float(w[1] - sh[1]) for w in wr) / f["torso"]
    if _vis(kp, L_WRI, R_WRI):
        # distance of each hand from the base of the neck, and whether it is
        # nearer the shoulders than the hips (i.e. on the upper chest)
        f["hand_chest"] = [float(np.linalg.norm(kp[i, :2] - sh)) / f["torso"]
                           for i in (L_WRI, R_WRI)]
        f["hand_upper"] = all(np.linalg.norm(kp[i, :2] - sh) < np.linalg.norm(kp[i, :2] - hp)
                              for i in (L_WRI, R_WRI))
    return f


# ------------------------------------------------------------------ posture
# Standing also needs the feet this far below the hips (torso lengths), when
# the ankles are visible. 0 = off.
ANKLE_MIN = 1.30


def _bent(f):
    """Hips/knees bent, or thighs pointing at the camera (needs knee keypoints)."""
    hip, knee = f.get("hip_ang"), f.get("knee_ang")
    return ((hip is not None and hip < 130) or (knee is not None and knee < 130)
            or f["thigh_tilt"] > 50 or f["thigh"] < 0.55 or f["knee_drop"] < 0.45)


def _standing(f):
    """On their feet: upright torso over straight legs that reach well below
    the hips. Without knee keypoints, a tall narrow box."""
    if f["tilt"] >= 30:
        return False
    if "thigh" in f:
        return not _bent(f) and f.get("ankle_drop", 9.0) >= ANKLE_MIN
    return f["aspect"] < 0.45


def classify(p):
    """Posture of one detection: (label, features)."""
    f = features(p)
    if "tilt" not in f:
        # no torso keypoints: only a very wide box says anything (lying)
        return (LYING if f["aspect"] > 1.6 else UNKNOWN), f
    tilt = f["tilt"]

    # Someone on their feet is ambulatory whatever their hands do - measured:
    # standing people holding a hand to the face read as "curled" before this.
    if _standing(f):
        return STANDING, f

    # Curled hands: both elbows sharply flexed, both hands on the upper chest -
    # judged on UPRIGHT (seated, kneeling) torsos only. Measured on the test
    # videos: all 56 false "curled" calls were lying bodies (tilt 61-102 deg),
    # where the arm keypoints collapse onto each other (elbow angles of 0-30
    # deg, both wrists on one spot) - mannequins and a person with an arm over
    # the face. Curled hands on a LYING casualty is therefore not detected.
    el = f.get("elbow_ang", [None, None])
    if (tilt < 45 and None not in el and max(el) < 80 and f.get("hand_upper")
            and max(f["hand_chest"]) < 0.5):
        return CURLED, f

    # All fours: the torso is as near horizontal as when lying, but held UP -
    # hands well below the shoulders on a straight arm, knees well below the
    # hips on a near-vertical thigh. Lying flat, hands and knees stay near the
    # body line. Checked before lying for that reason.
    straight_arm = any(a is not None and a > 140 for a in el)
    if (50 <= tilt <= 130 and straight_arm and f.get("arm_tilt", 90) < 30
            and f.get("wrist_drop", 0) > 0.35 and f.get("knee_drop", 0) > 0.35
            and f.get("thigh_tilt", 90) < 30):
        return ALL_FOURS, f

    if tilt > 60 or (tilt > 45 and f["aspect"] > 1.5):
        return LYING, f

    if "thigh" in f:
        # Tripod: seated or kneeling, pitched FORWARD over the legs, a hand
        # resting on a knee. Side-on: the shoulders move toward the knees
        # (leaning back on the hands, legs out, also tilts the torso - it is
        # not tripod). Head-on: the torso foreshortens to under a shoulder
        # width and the head drops toward the shoulder line.
        side_fwd = 20 <= tilt <= 75 and f.get("lean_fwd", 0.0) > 0.05
        front_fwd = ("sho_w" in f and f["torso"] < 0.9 * f["sho_w"]
                     and f.get("nose_rise", 0.0) < 0.3)
        if _bent(f) and (side_fwd or front_fwd) and min(f.get("hand_knee", [9.0])) < 0.45:
            return TRIPOD, f
        if tilt < 45:
            return SITTING, f
        return (LYING if f["aspect"] > 1.2 else SITTING), f

    # Torso visible, knees not (cut off or occluded): judge by the box.
    if tilt < 45:
        return SITTING, f
    return (LYING if f["aspect"] > 1.2 else UNKNOWN), f


def vote(labels):
    """(posture, share of usable samples, counts). Plurality; ties go to the
    more urgent posture."""
    counts = Counter(l for l in labels if l != UNKNOWN)
    if not counts:
        return UNKNOWN, 0.0, counts
    top = max(counts.values())
    label = next(l for l in PRIORITY if counts.get(l) == top)
    return label, top / sum(counts.values()), counts

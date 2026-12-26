"""Where to stop the rover's orbit around a casualty.

The rover parks ORBIT_RADIUS_M from the casualty and orbits it until the view
suits the chest measurement: a LYING casualty seen side-on (the chest rises
across the image, the legs anchor the stabilisation), a SEATED one facing the
camera. Each frame gives a reading - how far the view is from that, and which
way round is shorter - and OrbitGuide turns readings into rover commands.

"Right" means the rover drives to its own right round the casualty, keeping it
in front (counter-clockwise seen from above); "left" the other way.

Lying - the tilt of the body axis in the image. Seen exactly side-on the body
line is parallel to the image plane, so it lies level in the image. Turned psi
from side-on it tilts by atan(tan(psi) * sin(e)), e = the camera's elevation
over the casualty (atan(CAM_HEIGHT_M / ORBIT_RADIUS_M)), so psi is read back
from the tilt. A body rising to the right ("/") is side-on sooner by orbiting
right, one falling to the right ("\\") by orbiting left. Measured on the test
clips (handheld, camera ~1.5 m up): side-on views tilt -12..+10 deg (keypoint
heights, pose, camera roll), oblique ones 16..41 deg. A low camera shrinks the
tilt by sin(e), so the camera height sets how precisely the rover can stop.
Two cues that did NOT work: shoulder/hip width (YOLO puts the hidden far
shoulder next to the near one, so every view looks side-on) and MediaPipe's 3D
landmarks (a side-on view read 24 deg, an end-on one 2 deg). Close end-on, the
casualty is often not detected at all (yolo26n missed P1_C1_jk 60-102 s and
P1_C2_e 87-114 s); no detection is read as "not this view, keep going".

Seated - InsightFace on the head region: a face with |yaw| <= SEATED_FACE_TOL_DEG
is the stop. Its yaw sign says where the face points, and orbiting toward it
reaches the front. Without a face, YOLO's head keypoints: on a 360 deg walk
round a person (Downloads/2.mp4) the nose confidence was >= 0.84 whenever the
face showed and < 0.15 from behind, and the visible ear tells which side the
rover is on (left ear -> orbit left).
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .pose import LYING, SITTING, iou

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 11, 12, 15, 16
RIGHT, LEFT = +1, -1
NAMES = {RIGHT: "right", LEFT: "left", 0: "either"}
SHOULDER_LIFT = 0.06       # see lying_view
NOSE_OFFSET_DEG = 150.0    # deg of yaw per eye width the nose sits off centre (seated_view)


@dataclass
class Reading:
    seen: bool                 # the casualty (and what the reading needs) was found
    off_deg: float | None      # lying: 0 = side-on, 90 = end-on; seated: 0 = facing, 180 = back
    direction: int             # RIGHT / LEFT: the shorter way round; 0 = no preference
    good: bool                 # this view will do
    source: str = ""           # what the reading came from
    detail: dict = field(default_factory=dict)


def _mid(kp, a, b):
    pts = [kp[i, :2] for i in (a, b) if kp[i, 2] >= C.KP_CONF]
    return np.mean(pts, axis=0) if pts else None


class TargetLock:
    """The casualty the rover is orbiting, and nobody else.

    The rover parks facing the casualty and keeps it centred, so the target is
    acquired as the NEAREST centred person (lowest box bottom - on flat ground
    the nearer a body, the lower it reaches in the image). After that it is
    followed by box overlap. When it is lost (close end-on it often goes
    undetected) it is taken back only from a centred box. Whether followed or
    taken back, the box must reach at least as low in the image as the target
    did when first locked, less TARGET_FARTHER_FRAC: a casualty further away,
    higher in the image, is ignored and the reading is "not detected". The
    limit is anchored at the first lock because box overlap alone walked the
    lock from the near mannequin to a far one in small steps (P1_C1_jk 53-59 s,
    bottom 0.99 -> 0.42 of the frame). Without the lock a far casualty lying
    side-on gave false STOPs. Orbiting at a fixed radius on flat ground, the
    casualty's nearest point never sits higher than when side-on."""

    def __init__(self):
        self.box = None           # last target box
        self.ref = None           # bottom row at the first lock, fraction of the frame height

    def __call__(self, people, shape):
        H, W = shape[:2]
        near = [p for p in people
                if self.ref is None or p.box[3] / H >= self.ref - C.TARGET_FARTHER_FRAC]
        if self.box is not None and near:
            best = max(near, key=lambda p: iou(p.box, self.box))
            if iou(best.box, self.box) >= C.TARGET_IOU:
                self.box = best.box
                return best
        ok = [p for p in near
              if abs((p.box[0] + p.box[2]) / 2 - W / 2) <= C.TARGET_CENTER_FRAC * W]
        if not ok:
            return None
        p = max(ok, key=lambda p: p.box[3])
        self.box = p.box
        self.ref = p.box[3] / H if self.ref is None else self.ref
        return p


def sin_elevation(height=None, radius=None):
    h = C.CAM_HEIGHT_M if height is None else height
    r = C.ORBIT_RADIUS_M if radius is None else radius
    return h / np.hypot(h, r)


# -------------------------------------------------------------------- lying
def lying_view(person, sin_e=None):
    """How far from side-on the camera sees a lying casualty, from the tilt of
    the line through its shoulder, hip and ankle midpoints."""
    if person is None:
        return Reading(False, None, 0, False, "no casualty detected")
    kp = person.kp
    sho, hip, ank = _mid(kp, L_SHO, R_SHO), _mid(kp, L_HIP, R_HIP), _mid(kp, L_ANK, R_ANK)
    if sho is None or hip is None:
        return Reading(False, None, 0, False, "no shoulder/hip keypoints")
    # The head end lies higher off the ground than the feet, so side-on the
    # shoulder-hip-ankle line rose toward the head by 2-12 deg on every test
    # clip (head right: +, head left: -). Lowering the shoulder point by
    # SHOULDER_LIFT of the shoulder-ankle length (ankles hidden: ~2.6 torso
    # lengths) brought the clean side-on clips within 4 deg of level and left
    # the oblique ones (17-45 deg) as they were.
    length = np.linalg.norm(ank - sho) if ank is not None else 2.6 * np.linalg.norm(hip - sho)
    sho = sho + (0.0, SHOULDER_LIFT * length)
    pts = np.array([p for p in (sho, hip, ank) if p is not None])
    # total-least-squares line through the midpoints (knees left out: raised
    # knees sit well off the body line)
    d = np.linalg.svd(pts - pts.mean(axis=0))[2][0]
    if d[0] < 0:
        d = -d
    tilt = float(np.degrees(np.arctan2(-d[1], d[0])))    # > 0: rises to the right, "/"
    s = sin_elevation() if sin_e is None else sin_e
    off = float(np.degrees(np.arctan(np.tan(np.radians(abs(tilt))) / s)))
    # end-on the line is short and its tilt sign means nothing: either way round
    direction = 0 if off > 75 else (RIGHT if tilt > 0 else LEFT)
    return Reading(True, round(off, 1), direction, off <= C.LYING_SIDE_TOL_DEG, "body tilt",
                   {"tilt_deg": round(tilt, 1), "points": len(pts)})


# ------------------------------------------------------------------- seated
class FaceModel:
    """InsightFace detection + 3D landmarks (head pose). Needs `insightface`
    and `onnxruntime`; the buffalo_l models download on first use."""

    def __init__(self, det_size=640):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(allowed_modules=["detection", "landmark_3d_68"],
                                providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))

    def best(self, img):
        """(det_score, yaw, pitch, box) of the most confident face, or None."""
        faces = self.app.get(img) if img is not None and img.size else []
        if not faces:
            return None
        f = max(faces, key=lambda f: f.det_score)
        pitch, yaw, _ = f.pose
        return float(f.det_score), float(yaw), float(pitch), f.bbox


def head_region(frame, person):
    """Square crop round the head (any head keypoint YOLO places, even at low
    confidence - from behind it still places them) and its top-left corner."""
    kp, (x0, y0, x1, y1) = person.kp, person.box
    head = [kp[i, :2] for i in range(5) if kp[i, 2] >= 0.2]
    c = (np.mean(head, axis=0) if head
         else np.array([(x0 + x1) / 2, y0 + 0.15 * (y1 - y0)]))
    sho_w = np.linalg.norm(kp[L_SHO, :2] - kp[R_SHO, :2])
    half = max(80.0, 1.5 * sho_w, 0.18 * max(x1 - x0, y1 - y0))
    H, W = frame.shape[:2]
    a0, b0 = int(max(0, c[0] - half)), int(max(0, c[1] - half))
    a1, b1 = int(min(W, c[0] + half)), int(min(H, c[1] + half))
    return frame[b0:b1, a0:a1], (a0, b0)


def seated_view(frame, person, faces=None):
    """How far the casualty's face is turned from the camera: InsightFace on
    the head region if `faces` is given, else (or when it finds no face) YOLO's
    nose, eye and ear keypoints."""
    if person is None:
        return Reading(False, None, 0, False, "no casualty detected")
    kp, tol = person.kp, C.SEATED_FACE_TOL_DEG
    nose, eyes = kp[NOSE, 2], kp[[L_EYE, R_EYE], 2]
    # InsightFace is trusted only where YOLO also sees the nose and both eyes.
    # On the 360 deg walk-round it returned near-frontal yaws (-9..+14 deg,
    # score 0.61-0.74) for heads just past profile, where YOLO saw one eye at
    # most, and back-of-head hits (0.56-0.59) with YOLO's nose at 0.14-0.21.
    # With that check the score bar can drop to fit mannequins (P2D2_G1_S3:
    # 0.53-0.61 on every frame).
    if faces is not None and nose >= C.FACE_KP_CONF and min(eyes) >= C.FACE_KP_CONF:
        crop, (ox, oy) = head_region(frame, person)
        f = faces.best(crop)
        if f is not None and f[0] >= C.FACE_DET_MIN:
            det, yaw, pitch, box = f
            # negative yaw = the face points to image-left; orbit toward it
            direction = 0 if abs(yaw) <= tol / 2 else (LEFT if yaw < 0 else RIGHT)
            return Reading(True, round(abs(yaw), 1), direction, abs(yaw) <= tol, "face",
                           {"det": round(det, 2), "yaw": round(yaw, 1), "pitch": round(pitch, 1),
                            "face_box": [round(float(v)) for v in box + [ox, oy, ox, oy]]})
    ears = kp[[L_EAR, R_EAR], 2]
    detail = {"nose": round(float(nose), 2), "eyes": [round(float(c), 2) for c in eyes],
              "ears": [round(float(c), 2) for c in ears]}
    if nose < 0.3 and min(eyes) < 0.3:
        # from behind: the nearer ear says which side the rover is on
        gap = ears[0] - ears[1]
        direction = LEFT if gap > 0.2 else RIGHT if gap < -0.2 else 0
        return Reading(True, 160.0, direction, False, "keypoints: back of the head", detail)
    eye_w = abs(kp[L_EYE, 0] - kp[R_EYE, 0])
    if nose >= C.KP_CONF and min(eyes) >= C.KP_CONF and eye_w >= 3:
        # How far the nose sits off the midpoint between the eyes, in eye
        # widths, tracks InsightFace's yaw on upright heads (r = 0.95, 70
        # frames): ~0 frontal, 0.13-0.18 at 10-40 deg, >= 0.5 past 40 deg.
        # "Both eyes visible" alone was not enough: a three-quarter face
        # (P2D2_G1_S3, 54 deg) shows both eyes too.
        ratio = (kp[NOSE, 0] - (kp[L_EYE, 0] + kp[R_EYE, 0]) / 2) / eye_w
        yaw = float(np.clip(NOSE_OFFSET_DEG * ratio, -90, 90))
        facing = kp[L_SHO, 0] > kp[R_SHO, 0]      # person's left shoulder on image right
        good = abs(yaw) <= tol and facing
        direction = 0 if abs(yaw) <= tol / 2 else (LEFT if yaw < 0 else RIGHT)
        return Reading(True, round(abs(yaw), 1), direction, good, "keypoints: nose vs eyes",
                       dict(detail, yaw=round(yaw, 1)))
    # a profile: the face points the side the nose is on, relative to the ears
    ear_x = [kp[i, 0] for i in (L_EAR, R_EAR) if kp[i, 2] >= C.KP_CONF]
    direction = 0
    if ear_x and nose >= C.KP_CONF:
        direction = LEFT if kp[NOSE, 0] < np.mean(ear_x) else RIGHT
    return Reading(True, 90.0, direction, False, "keypoints: profile", detail)


# -------------------------------------------------------------------- guide
@dataclass
class Command:
    action: str                # "stop" | "orbit" | "hold" (stay, confirming) | "goto"
    direction: int = 0         # orbit: RIGHT / LEFT
    target_deg: float | None = None   # goto: orbit angle to return to
    reason: str = ""

    def __str__(self):
        if self.action == "orbit":
            return f"ORBIT {NAMES[self.direction].upper()} ({self.reason})"
        if self.action == "goto":
            return f"GOTO {self.target_deg:.0f} deg ({self.reason})"
        if self.action == "hold":
            return f"HOLD ({self.reason})"
        return f"STOP ({self.reason})"


class OrbitGuide:
    """Readings in, rover commands out.

    Stops when VIEW_GOOD_NEEDED of the last VIEW_WINDOW readings are good, or
    when the readings swing to the other direction close to the target (the
    best view lies between here and a moment ago). The first direction the
    readings agree on is kept; a swing far from the target reverses it once (it
    was wrong). Before any evidence the rover orbits DEFAULT_ORBIT_DIR.

    orbit_deg (optional) is the rover's own orbit angle from odometry. With it
    the sweep is capped - side-on is never more than 90 deg away, the face
    never more than 180 - and the rover is sent back to the best view it saw,
    or, if it never saw a usable one, to the fixed checkpoint (90 deg lying,
    180 deg seated)."""

    def __init__(self, posture):
        lying = posture == LYING
        if not lying and posture != SITTING:
            raise ValueError(f"orbit guide is for lying or sitting casualties, not {posture!r}")
        self.posture = posture
        self.tol = C.LYING_SIDE_TOL_DEG if lying else C.SEATED_FACE_TOL_DEG
        self.max_sweep = C.LYING_MAX_SWEEP_DEG if lying else C.SEATED_MAX_SWEEP_DEG
        self.recent = deque(maxlen=C.VIEW_WINDOW)
        self.direction, self.reversed = 0, False
        self.start_deg, self.best = None, None       # best: (off_deg, orbit_deg)
        self.done = None

    def _want(self):
        """Direction most recent readings agree on (at least 2, a strict majority)."""
        votes = [r.direction for r in self.recent if r.seen and r.direction]
        for d in (RIGHT, LEFT):
            if votes.count(d) >= 2 and votes.count(d) > votes.count(-d):
                return d
        return 0

    def update(self, reading, orbit_deg=None):
        if self.done is not None:
            return self.done
        self.recent.append(reading)
        if orbit_deg is not None:
            self.start_deg = orbit_deg if self.start_deg is None else self.start_deg
            if reading.seen and reading.off_deg is not None and (
                    self.best is None or reading.off_deg < self.best[0]):
                self.best = (reading.off_deg, orbit_deg)

        good = sum(r.good for r in self.recent)
        if good >= C.VIEW_GOOD_NEEDED:
            self.done = Command("stop", reason=f"{good} of the last {len(self.recent)} views good")
            return self.done
        if reading.good:
            # never drive away from a view that looks right while confirming it
            return Command("hold", reason=f"view {reading.off_deg:.0f} deg off looks good, "
                                          f"confirming ({good}/{C.VIEW_GOOD_NEEDED})")

        want = self._want()
        if want and not self.direction:
            self.direction = want
        elif want and want == -self.direction:
            offs = [r.off_deg for r in self.recent if r.seen and r.off_deg is not None]
            if offs and np.median(offs) <= 2 * self.tol:
                self.done = Command("stop", reason="views swung the other way: passed the best one")
                return self.done
            if not self.reversed:
                self.direction, self.reversed = want, True

        if orbit_deg is not None and abs(orbit_deg - self.start_deg) >= self.max_sweep:
            if self.best is not None and self.best[0] <= 2 * self.tol:
                self.done = Command("goto", target_deg=self.best[1],
                                    reason=f"swept {self.max_sweep} deg; best view {self.best[0]:.0f} deg off")
            else:
                d = self.direction or C.DEFAULT_ORBIT_DIR
                self.done = Command("goto", target_deg=self.start_deg + d * self.max_sweep,
                                    reason="no usable view seen: fixed checkpoint")
            return self.done

        # until two readings agree, follow the latest one (not kept); the
        # default only when no reading has said anything yet
        latest = reading.direction if reading.seen else 0
        d = self.direction or latest or C.DEFAULT_ORBIT_DIR
        off = (f"view {reading.off_deg:.0f} deg off"
               if reading.seen and reading.off_deg is not None else reading.source)
        why = (off if self.direction else f"{off}, first reading" if latest
               else "no evidence yet, default")
        return Command("orbit", d, reason=why)

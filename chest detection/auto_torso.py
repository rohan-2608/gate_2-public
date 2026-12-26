"""
Automatic torso/chest ROI for an overhead hover - no hand-placed boxes.

WHY NOT POSE AS THE PRIMARY METHOD (measured on our 5 hover clips):
torchvision Keypoint R-CNN is trained on upright people in ordinary photos. A
casualty lying flat, seen from directly ABOVE, is out of distribution:
  dead1        4/4 torso keypoints   OK
  testMeDaddy  4/4 torso keypoints   OK
  dead2        ZERO people detected, at 1x, 2x AND 3x upscaling
  rd1          casualty never found; it locked onto a standing BYSTANDER in the
               frame corner instead
So pose is used only as an optional REFINEMENT when it is confident, and the
primary detector is appearance-based.

HOW THE PRIMARY DETECTOR WORKS
  1. The scene is overwhelmingly grass, so grass is the ROBUST BACKGROUND MODE.
     Per-pixel Lab colour is converted to a robust z-distance from the frame
     median (scaled by MAD, so a few bright objects cannot inflate the spread).
     A casualty's clothing and skin sit far out in that distance; grass does not.
  2. Pick the casualty blob: plausible area, elongated (a lying body is), near
     the frame centre (the drone hovers ON the casualty), and penalised for
     hugging the frame border - which is exactly what rejects rd1's bystander.
  3. The TRUNK is found with a DISTANCE TRANSFORM rather than by cutting the
     body in half: arms and legs are THIN so their distance-to-background is
     small, while the torso is the thick core. Thresholding the distance
     transform therefore drops the limbs automatically, whatever the pose.
  4. Output a MASK, not just a box. Bodies lie at arbitrary angles, so an
     axis-aligned box around a diagonal casualty is mostly grass - and grass is
     textured, so amplitude weighting will NOT suppress it. The mask keeps the
     measurement on the body.

CHEST vs WHOLE TRUNK: when pose gives shoulders and hips we keep the half of
the trunk nearer the shoulders (the thorax). Otherwise we keep the whole trunk,
which is the safe choice - lying supine, both chest and abdomen move with
breathing, and more body pixels means a better-conditioned average.
"""
import os
import numpy as np
import cv2

EPS = 1e-9


# --------------------------------------------------------------- body finding
def valid_region(color, dark=45, flat_std=6.0):
    """Drop LETTERBOX bars before anything else.

    Measured failure: alive_degraded carries a black bar at the top of frame,
    and black is maximally far from grass in Lab, so the bar won the
    'most unlike the background' contest and became the detected 'body'.
    Letterbox rows/columns are both very DARK and almost perfectly UNIFORM
    across their whole span, which no real scene content is.
    """
    g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    ok = np.ones((H, W), np.uint8)
    rows = (g.mean(1) < dark) & (g.std(1) < flat_std)
    cols = (g.mean(0) < dark) & (g.std(0) < flat_std)
    ok[rows, :] = 0
    ok[:, cols] = 0
    return ok


def body_mask(color, min_frac=3e-4, max_frac=0.30):
    """Robust foreground (casualty) mask against a grass background."""
    H, W = color.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(color, (0, 0), 1.5),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    keep = valid_region(color)
    flat = lab[keep > 0].reshape(-1, 3)
    if len(flat) < 100:
        return None
    med = np.median(flat, axis=0)
    mad = np.median(np.abs(flat - med), axis=0) * 1.4826 + 1e-3
    z = np.linalg.norm((lab - med) / mad, axis=2)
    thr = max(3.0, float(np.percentile(z[keep > 0], 98.0)))
    m = ((z > thr) & (keep > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    n, lab_im, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best, best_s = None, -1.0
    diag = np.hypot(W / 2.0, H / 2.0)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_frac * H * W or a > max_frac * H * W:
            continue
        elong = max(w, h) / max(1.0, min(w, h))
        if elong > 8.0:                            # no human is a 8:1 sliver
            continue
        if float(gray[lab_im == i].std()) < 4.0:   # uniform => bar/artifact
            continue
        cx, cy = cen[i]
        centrality = 1.0 - np.hypot(cx - W / 2.0, cy - H / 2.0) / diag
        border = (x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1)
        s = a * max(centrality, 0.05)
        s *= 1.25 if elong > 1.4 else 0.8          # a lying body is elongated
        s *= 0.25 if border else 1.0               # reject edge bystanders
        if s > best_s:
            best_s, best = s, i
    if best is None:
        return None
    return (lab_im == best).astype(np.uint8)


def torso_band(body, core, frac=0.42):
    """Fallback when pose is unavailable: the thick core, limited in LENGTH.

    Deliberately does NOT try to guess which end is the head. A width-profile
    heuristic ("the widest point is nearer the head") was implemented and TESTED
    and it mis-oriented dead1 onto the legs, because outstretched arms and
    together-thighs both create width peaks. Guessing wrong puts the ROI on the
    legs, which is worse than not guessing.

    Instead keep the central `frac` of the body length around the core's own
    centroid. Lying supine, chest AND abdomen both move with breathing, so a
    central torso band is a safe target; the length limit is what keeps the legs
    out (thighs pressed together are as thick as the torso, so the distance
    transform alone cannot drop them - measured on dead2).
    """
    ys, xs = np.nonzero(core if int(core.sum()) > 40 else body)
    if len(xs) < 40:
        return core
    pts = np.stack([xs, ys], 1).astype(np.float64)
    by, bx = np.nonzero(body)
    bp = np.stack([bx, by], 1).astype(np.float64)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(bp - bp.mean(0), full_matrices=False)
    axis = vt[0]
    tb = (bp - bp.mean(0)) @ axis
    L = float(tb.max() - tb.min()) + EPS
    t = (pts - c) @ axis
    sel = np.abs(t) <= 0.5 * frac * L
    if sel.sum() < 30:
        return core
    out = np.zeros_like(body)
    out[ys[sel], xs[sel]] = 1
    return out


def _pose_chest(body, core, pt, shoulder_frac=0.42):
    """Thorax from COCO-17 shoulder/hip midpoints; None if too few pixels."""
    sh, hp = pt
    axis = np.asarray(sh, float) - np.asarray(hp, float)
    nrm = float(np.linalg.norm(axis))
    if nrm < 4:
        return None
    axis = axis / nrm
    src = core if int(core.sum()) > 60 else body
    ys, xs = np.nonzero(src)
    proj = (xs - hp[0]) * axis[0] + (ys - hp[1]) * axis[1]
    keep = (proj > shoulder_frac * nrm) & (proj < 1.35 * nrm)
    if keep.sum() < 40:
        return None
    out = np.zeros_like(body)
    out[ys[keep], xs[keep]] = 1
    return out


def trunk_mask(body):
    """Thick core of the body = torso; thin limbs fall away automatically.

    A distance transform measures how deep each pixel sits inside the silhouette.
    Arms and legs are narrow so their depth is small; the torso is the widest
    part. Thresholding depth removes limbs without needing to know the pose.
    """
    dt = cv2.distanceTransform(body, cv2.DIST_L2, 5)
    peak = float(dt.max())
    if peak <= 0:
        return body
    core = (dt > 0.55 * peak).astype(np.uint8)
    n, lab_im, st, _ = cv2.connectedComponentsWithStats(core, 8)
    if n > 1:
        core = (lab_im == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    k = max(3, int(round(peak)) * 2 | 1)
    core = cv2.dilate(core, np.ones((k, k), np.uint8))
    return (core.astype(bool) & body.astype(bool)).astype(np.uint8)


# Searched in order. Set CHEST_POSE_WEIGHTS to override on a new machine
# (the Jetson will not have the workstation paths below).
YOLO_POSE_PATHS = [p for p in [
    os.environ.get("CHEST_POSE_WEIGHTS"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n-pose.pt"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8x-pose.pt"),
    "yolov8n-pose.pt",
    "yolov8x-pose.pt",
    os.path.expanduser("~/yolov8x-pose.pt"),
] if p]
_YOLO = {}


def yolo_pose(color, conf=0.25):
    """COCO-17 keypoints from YOLOv8x-pose. This is the PRIMARY detector.

    MEASURED, and the reason it replaced torchvision Keypoint R-CNN: on our five
    overhead hover clips R-CNN got 4/4 torso keypoints on only two of them, found
    ZERO people on dead2 (at 1x, 2x and 3x upscale) and on rd1 locked onto a
    standing BYSTANDER instead of the casualty. YOLOv8x-pose finds the correct
    casualty on ALL FIVE with shoulder/hip confidences of 0.93-0.99, and returns
    only the casualty on rd1.

    Returns (Lsho, Rsho, Lhip, Rhip) as xy pairs, or None.
    """
    path = next((p for p in YOLO_POSE_PATHS if os.path.exists(p)), None)
    if path is None:
        return None
    try:
        if path not in _YOLO:
            os.environ.setdefault("YOLO_VERBOSE", "0")
            from ultralytics import YOLO
            _YOLO[path] = YOLO(path)
        res = _YOLO[path].predict(color, verbose=False, conf=conf)[0]
    except Exception:
        return None
    if res.keypoints is None or len(res.keypoints) == 0:
        return None
    kp = res.keypoints.data.cpu().numpy()          # [n,17,3] x,y,conf
    H, W = color.shape[:2]
    best, bs = None, -1.0
    for i in range(len(kp)):
        k = kp[i]
        need = [5, 6, 11, 12]
        if float(np.min(k[need, 2])) < 0.35:
            continue
        cx, cy = k[need, 0].mean(), k[need, 1].mean()
        centrality = 1.0 - np.hypot(cx - W / 2, cy - H / 2) / np.hypot(W / 2, H / 2)
        s = float(np.mean(k[need, 2])) * max(centrality, 0.05)
        if s > bs:
            bs, best = s, k
    if best is None:
        return None
    return best[5, :2], best[6, :2], best[11, :2], best[12, :2]


def chest_box_from_pose(pose, shape, along=0.90, across=1.15, centre=0.55):
    """Axis-aligned chest box from shoulder/hip keypoints.

    Deliberately a BOX, not a body-shaped mask. The divergence channel cancels
    camera translation only when the amplitude weights are roughly radially
    SYMMETRIC; a body-silhouette mask is maximally asymmetric, which lets drift
    leak in. (A/B measured: mask 0.47x vs box 0.52x - the mask was not the main
    problem, but it does not help either, and a box keeps the symmetry argument
    intact.)
    """
    Ls, Rs, Lh, Rh = [np.asarray(p, float) for p in pose]
    sh, hp = (Ls + Rs) / 2.0, (Lh + Rh) / 2.0
    axis = sh - hp
    nrm = float(np.linalg.norm(axis))
    if nrm < 5:
        return None
    u = axis / nrm
    v = np.array([-u[1], u[0]])
    width = max(float(np.linalg.norm(Ls - Rs)), 0.45 * nrm)
    c = hp + centre * axis
    hl, hw = 0.5 * along * nrm, 0.5 * across * width
    corners = np.stack([c + a * hl * u + b * hw * v
                        for a in (-1, 1) for b in (-1, 1)])
    H, W = shape[:2]
    x0 = int(max(0, np.floor(corners[:, 0].min())))
    x1 = int(min(W, np.ceil(corners[:, 0].max())))
    y0 = int(max(0, np.floor(corners[:, 1].min())))
    y1 = int(min(H, np.ceil(corners[:, 1].max())))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    return (x0, y0, x1, y1)


def _pose_torso(color, min_kp=3):
    """Shoulder/hip midpoints from COCO-17, or None. Optional refinement only."""
    try:
        from PIL import Image
        from pose_motion import PoseExtractor, KP_SCORE_MIN
    except Exception:
        return None
    try:
        ext = _pose_torso._ext
    except AttributeError:
        try:
            ext = _pose_torso._ext = PoseExtractor(device="cpu", verbose=False)
        except Exception:
            return None
    try:
        ppl = ext.persons(Image.fromarray(cv2.cvtColor(color, cv2.COLOR_BGR2RGB)))
    except Exception:
        return None
    H, W = color.shape[:2]
    best, bd = None, 1e18
    for p in ppl:
        k = p["kp"]
        if sum(1 for i in (5, 6, 11, 12) if k[i] > KP_SCORE_MIN) < min_kp:
            continue
        b = p["box"]
        d = np.hypot((b[0] + b[2]) / 2 - W / 2, (b[1] + b[3]) / 2 - H / 2)
        if d < bd:
            bd, best = d, p
    if best is None:
        return None
    xy = best["xy"]
    sh = (xy[5] + xy[6]) / 2.0
    hp = (xy[11] + xy[12]) / 2.0
    return sh, hp


def detect_torso(color, use_pose=True, chest_only=True):
    """Return dict(box, mask, method). `mask` is full-frame uint8, 1 on torso."""
    # 1. YOLOv8x-pose: the only method that knows real anatomy, and the only one
    #    that worked on all five clips. Geometry alone gives the chest box.
    if use_pose:
        pose = yolo_pose(color)
        if pose is not None:
            box = chest_box_from_pose(pose, color.shape)
            if box is not None:
                m = np.zeros(color.shape[:2], np.uint8)
                m[box[1]:box[3], box[0]:box[2]] = 1
                return {"box": box, "mask": m, "method": "yolo-pose-chest",
                        "area": int(m.sum())}

    # 2. Appearance fallback if no pose model / no detection.
    body = body_mask(color)
    if body is None or int(body.sum()) < 30:
        return None
    core = trunk_mask(body)
    trunk, method = None, None
    if use_pose and chest_only:
        pt = _pose_torso(color)                    # torchvision, last resort
        if pt is not None:
            trunk = _pose_chest(body, core, pt)
            if trunk is not None:
                method = "rcnn-pose-chest"
    if trunk is None:
        trunk, method = torso_band(body, core), "segmentation-band"

    ys, xs = np.nonzero(trunk)
    if len(xs) < 20:
        return None
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return {"box": box, "mask": trunk, "method": method,
            "area": int(trunk.sum())}

"""Alive vs dead from body motion - for when the chest cannot be measured.

Ground truth: human = alive, mannequin = dead (the mannequins in these clips
are assumed to have no simulated breathing).

Per video, two 8 s windows (15 fps) with the LEAST camera motion are used -
a parked rover is a steady camera. The casualty is found with the pipeline's
yolo26n + pick_target on the window's first frame. Every frame is then
stabilised onto the first one with a similarity transform fitted to LK
tracks on a RING of ground around the body (the ground next to a casualty is
at its depth; far background has parallax). Each method measures motion in
the body box and in the ring; score = body / ring (how much more the body
moves than stabilised ground).

  fd         frame differencing
  farneback  dense flow (OpenCV), frame 0 -> t
  dis        dense flow (OpenCV DIS), frame 0 -> t
  raft       dense flow (torchvision RAFT-large), frame 0 -> t
  lk         sparse Lucas-Kanade tracks, frame 0 -> t
  cotracker  CoTracker3 point tracks on the raw (unstabilised) crops at 7.5 fps;
             camera motion removed with a similarity fitted to its ring tracks
  pose_kp    YOLO26n keypoint jitter (px / torso length; no ring reference)
  chest      the pipeline's chest module (breathing_rate.py) motion_px -
             needs shoulders, hips and knees

    model_eval/.venv/bin/python model_eval/eval_motion.py
Writes results/motion_windows.csv.
"""
import csv
import sys
import time

import cv2
import numpy as np
import torch

from common import HERE, RESULTS, classify, decodable_frames, labels, pick_target
from eval_pose import yolo

sys.path.insert(0, str(HERE.parent / "chest detection"))
import breathing_rate as br  # noqa: E402
from pipeline.chest import casualty_keypoints  # noqa: E402

FPS = 15.0
WIN_S = 8.0
FLOW_EVERY = 3                  # dense flow to every 3rd frame
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
METHODS = ("fd", "farneback", "dis", "raft", "lk", "cotracker", "pose_kp", "chest")


# ----------------------------------------------------------- window choice
def camera_motion(path, n_dec, fps):
    """[(t, px moved since the previous 2-fps sample)] at 480 px width."""
    c = cv2.VideoCapture(str(path))
    step = max(1, int(round(fps / 2)))
    prev, out = None, []
    for i in range(n_dec):
        if not c.grab():
            break
        if i % step:
            continue
        ok, f = c.retrieve()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (480, int(480 * f.shape[0] / f.shape[1]))),
                         cv2.COLOR_BGR2GRAY)
        if prev is not None:
            p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 8)
            d = 50.0
            if p0 is not None:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, **LK)
                ok_ = st.ravel() == 1
                if ok_.sum() >= 10:
                    d = float(np.median(np.linalg.norm((p1 - p0)[ok_].reshape(-1, 2), axis=1)))
            out.append((i / fps, d))
        prev = g
    return out


def pick_windows(motion, dur):
    if dur <= WIN_S + 0.5:
        return [0.0]
    starts = np.arange(0.0, dur - WIN_S + 1e-6, WIN_S / 2)
    cost = [sum(d for t, d in motion if s <= t < s + WIN_S) for s in starts]
    order = [starts[i] for i in np.argsort(cost)]
    chosen = [order[0]]
    for s in order[1:]:
        if all(abs(s - c) >= WIN_S / 2 for c in chosen):
            chosen.append(s)
            break
    return [float(s) for s in chosen]


def load_window(path, start, fps_src, dur):
    c = cv2.VideoCapture(str(path))
    c.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps_src)))
    step = max(1, int(round(fps_src / FPS)))
    frames = []
    for i in range(int(min(WIN_S, dur) * fps_src)):
        ok, f = c.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
    return frames, fps_src / step


# ------------------------------------------------------------ stabilisation
def ring_and_body(shape, box_local):
    H, W = shape
    x0, y0, x1, y1 = (int(round(v)) for v in box_local)
    body = np.zeros((H, W), np.uint8)
    body[max(0, y0):y1, max(0, x0):x1] = 1
    ring = 1 - body
    return body.astype(bool), ring.astype(bool)


def stabilise(gray, ring):
    """Warp every frame onto frame 0 using LK tracks on the ring.
    Returns (stabilised frames, valid-pixel mask, fit rate, per-frame 2x3)."""
    T = len(gray)
    H, W = gray[0].shape
    Ms = [np.eye(2, 3)] * T
    p0 = cv2.goodFeaturesToTrack(gray[0], 500, 0.005, 6, mask=ring.astype(np.uint8) * 255)
    out = np.empty_like(gray)
    valid = np.ones((H, W), bool)
    out[0] = gray[0]
    if p0 is None or len(p0) < 12:
        return gray.copy(), valid, 0.0, Ms
    cur, alive, prev, good = p0.copy(), np.ones(len(p0), bool), np.eye(2, 3), 0
    for t in range(1, T):
        cur, st, _ = cv2.calcOpticalFlowPyrLK(gray[t - 1], gray[t], cur, None, **LK)
        alive &= st.ravel() == 1
        M = None
        if alive.sum() >= 12:
            M, inl = cv2.estimateAffinePartial2D(cur[alive], p0[alive], method=cv2.RANSAC,
                                                 ransacReprojThreshold=1.0)
        if M is None:
            M = prev
        else:
            good += 1
        prev = Ms[t] = M
        out[t] = cv2.warpAffine(gray[t], M, (W, H), flags=cv2.INTER_LINEAR)
        valid &= cv2.warpAffine(np.ones((H, W), np.uint8), M, (W, H)) > 0
    return out, valid, good / max(1, T - 1), Ms


# ---------------------------------------------------------------- methods
def _ratio(a_body, a_ring):
    return float(a_body / max(a_ring, 1e-6))


def m_fd(S, body, ring):
    d = np.abs(np.diff(S.astype(np.float32), axis=0)).mean(0)
    return _ratio(np.median(d[body]), np.median(d[ring]))


def _flow_std(flows):
    D = np.stack(flows)                                  # [n, H, W, 2]
    return np.sqrt(D[..., 0].std(0) ** 2 + D[..., 1].std(0) ** 2)


def m_dense(S, body, ring, kind):
    idx = list(range(FLOW_EVERY, len(S), FLOW_EVERY))
    if kind == "farneback":
        flows = [cv2.calcOpticalFlowFarneback(S[0], S[t], None, 0.5, 4, 21, 3, 5, 1.1, 0)
                 for t in idx]
    else:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flows = [dis.calc(S[0], S[t], None) for t in idx]
    a = _flow_std(flows)
    return _ratio(np.median(a[body]), np.median(a[ring]))


_RAFT = {}


def _free_gpu():
    """MPS caches freed buffers as wired memory; on a 16 GB Mac that starved
    the run into swap (RAFT 8 s -> 252 s per window). Hand them back."""
    if DEV == "mps":
        torch.mps.empty_cache()


def m_raft(S, body, ring):
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    if "m" not in _RAFT:
        _RAFT["m"] = raft_large(weights=Raft_Large_Weights.DEFAULT).to(DEV).eval()
    H, W = S[0].shape
    # long side <= 512 for speed, but short side >= 256: RAFT's correlation
    # pyramid needs it (a side-on lying body gives a wide, short crop)
    sc = max(min(1.0, 512 / max(H, W)), 256 / min(H, W))
    h8, w8 = max(8, int(H * sc) // 8 * 8), max(8, int(W * sc) // 8 * 8)

    def ten(g):
        x = cv2.resize(g, (w8, h8)).astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(np.repeat(x[None], 3, 0)).to(DEV)
    idx = list(range(FLOW_EVERY, len(S), FLOW_EVERY))
    ref = ten(S[0])
    flows = []
    with torch.no_grad():
        for i in range(0, len(idx), 4):
            batch = [ten(S[t]) for t in idx[i:i + 4]]
            f = _RAFT["m"](ref.expand(len(batch), -1, -1, -1), torch.stack(batch))[-1]
            flows += [x.permute(1, 2, 0).cpu().numpy() for x in f]
    _free_gpu()
    a = _flow_std(flows)
    b = cv2.resize(body.astype(np.uint8), (w8, h8), interpolation=cv2.INTER_NEAREST) > 0
    r = cv2.resize(ring.astype(np.uint8), (w8, h8), interpolation=cv2.INTER_NEAREST) > 0
    return _ratio(np.median(a[b]), np.median(a[r]))


def m_lk(S, body, ring):
    def amp(mask):
        p0 = cv2.goodFeaturesToTrack(S[0], 300, 0.005, 5, mask=mask.astype(np.uint8) * 255)
        if p0 is None or len(p0) < 5:
            return np.nan
        pos, ok = [], np.ones(len(p0), bool)
        for t in range(1, len(S)):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(S[0], S[t], p0, p0.copy(), **LK,
                                                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            ok &= st.ravel() == 1
            pos.append(p1.reshape(-1, 2))
        P = np.stack(pos)[:, ok]
        return float(np.median(np.sqrt(P[..., 0].std(0) ** 2 + P[..., 1].std(0) ** 2))) if ok.sum() else np.nan
    return _ratio(amp(body), amp(ring))


_CT = {}


def m_cotracker(color, body, ring):
    if "m" not in _CT:
        _CT["m"] = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline",
                                  trust_repo=True, verbose=False).to(DEV)
    H, W = color[0].shape[:2]
    sc = min(1.0, 512 / max(H, W))
    h, w = int(H * sc), int(W * sc)
    # every 2nd frame (7.5 fps) - plenty to see motion over 8 s; CoTracker's
    # cost grows with frames x points and was ~47 s per window at full rate
    vid = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (w, h)) for f in color[::2]])
    video = torch.from_numpy(vid).permute(0, 3, 1, 2)[None].float().to(DEV)

    def grid(mask, n=12):
        ys, xs = np.nonzero(cv2.resize(mask.astype(np.uint8), (w, h),
                                       interpolation=cv2.INTER_NEAREST))
        if len(xs) < n:
            return np.empty((0, 2))
        gx = np.linspace(xs.min(), xs.max(), n)
        gy = np.linspace(ys.min(), ys.max(), n)
        pts = np.array([[x, y] for y in gy for x in gx])
        m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        return pts[m[pts[:, 1].astype(int).clip(0, h - 1), pts[:, 0].astype(int).clip(0, w - 1)] > 0]
    pb, pr = grid(body, 10), grid(ring, 14)
    q = np.concatenate([pb, pr])
    queries = torch.from_numpy(np.concatenate([np.zeros((len(q), 1)), q], 1)).float()[None].to(DEV)
    with torch.no_grad():
        tracks, vis = _CT["m"](video, queries=queries)
    tr = tracks[0].cpu().numpy()                         # [T, N, 2]
    del video, tracks, vis
    _free_gpu()
    tb, trr = tr[:, :len(pb)], tr[:, len(pb):]
    res_b, res_r = [], []
    for t in range(len(tr)):
        M, _ = cv2.estimateAffinePartial2D(trr[t].astype(np.float32), trr[0].astype(np.float32),
                                           method=cv2.RANSAC, ransacReprojThreshold=1.0)
        if M is None:
            M = np.eye(2, 3)
        res_b.append(tb[t] @ M[:, :2].T + M[:, 2])
        res_r.append(trr[t] @ M[:, :2].T + M[:, 2])
    B, R = np.stack(res_b), np.stack(res_r)
    a = lambda P: float(np.median(np.sqrt(P[..., 0].std(0) ** 2 + P[..., 1].std(0) ** 2)))
    return _ratio(a(B), a(R))


def m_pose_kp(det, frames, person0, Ms, offset):
    """Keypoints on the full frames, mapped through the same stabilisation
    (crop coordinates) as the pixels, so camera motion does not count."""
    ox, oy = offset
    prev, kps = person0, []
    for f, M in zip(frames, Ms):
        p = pick_target(det(f), f.shape, prev)
        if p is None:
            continue
        prev = p
        k = p.kp.copy()
        xy = k[:, :2] - (ox, oy)
        k[:, :2] = xy @ np.asarray(M)[:, :2].T + np.asarray(M)[:, 2] + (ox, oy)
        kps.append(k)
    if len(kps) < 5:
        return np.nan
    K = np.stack(kps)                                    # [T, 17, 3]
    good = (K[..., 2] > 0.5).mean(0) > 0.8
    if good.sum() < 4:
        return np.nan
    sd = np.sqrt(K[:, good, 0].std(0) ** 2 + K[:, good, 1].std(0) ** 2)
    sh, hp = K[0, 5:7, :2].mean(0), K[0, 11:13, :2].mean(0)
    torso = max(float(np.linalg.norm(sh - hp)), 1.0)
    return float(np.median(sd) / torso)


def m_chest(full_gray, color0, fps, person):
    kp = casualty_keypoints(person)
    if kp is None:
        return np.nan, "no shoulder/hip/knee keypoints"
    r = br.estimate_rate(full_gray, color0, fps, kp=kp)
    if r.get("rate_bpm") is None:
        return np.nan, r.get("reason", "")
    return float(r["motion_px"]), f"rate {r['rate_bpm']}"


# -------------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated video stems (smoke tests, own CSV)")
    ap.add_argument("--videos", help="comma-separated video stems to add to the main "
                                     "results (one process per video keeps MPS memory bounded)")
    ap.add_argument("--set", default="test", choices=["test", "val"])
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    subset = set(a.videos.split(",")) if a.videos else None
    det = yolo("yolo26n-pose.pt")
    RESULTS.mkdir(exist_ok=True)
    name = ("motion_smoke.csv" if only is not None else
            "motion_windows.csv" if a.set == "test" else "motion_windows_val.csv")
    path_out = RESULTS / name
    done = set()
    if only is None and path_out.exists():          # resume after an interruption
        done = {(r["video"], float(r["start"])) for r in csv.DictReader(open(path_out))}
    with open(path_out, "a" if done else "w", newline="") as fh:
        w = csv.writer(fh)
        if not done:
            w.writerow(["video", "label", "start", "frames", "posture", "stab_fit"]
                       + list(METHODS) + [f"{m}_s" for m in METHODS] + ["chest_note"])
        for r in labels(a.set):
            if only is not None and r["stem"] not in only:
                continue
            if subset is not None and r["stem"] not in subset:
                continue
            path = r["path"]
            n = decodable_frames(path)
            fps_src = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS)
            dur = n / fps_src
            for start in pick_windows(camera_motion(path, n, fps_src), dur):
                if (r["stem"], float(start)) in done:
                    continue
                frames, fps = load_window(path, start, fps_src, dur - start)
                person = pick_target(det(frames[0]), frames[0].shape)
                if person is None or len(frames) < 20:
                    w.writerow([r["stem"], r["label"], start, len(frames), "no-person", ""]
                               + [""] * (2 * len(METHODS)) + [""])
                    continue
                H, W = frames[0].shape[:2]
                x0, y0, x1, y1 = person.box
                bw, bh = x1 - x0, y1 - y0
                rx0, ry0 = int(max(0, x0 - 0.6 * bw)), int(max(0, y0 - 0.6 * bh))
                rx1, ry1 = int(min(W, x1 + 0.6 * bw)), int(min(H, y1 + 0.6 * bh))
                color = np.stack([f[ry0:ry1, rx0:rx1] for f in frames])
                gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in color])
                body, ring = ring_and_body(gray[0].shape, (x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0))
                S, valid, fit, Ms = stabilise(gray, ring)
                body &= valid
                ring &= valid
                scores, secs, note, errors = {}, {}, "", []
                for m in METHODS:
                    t0 = time.perf_counter()
                    try:
                        if m == "fd":
                            scores[m] = m_fd(S, body, ring)
                        elif m in ("farneback", "dis"):
                            scores[m] = m_dense(S, body, ring, m)
                        elif m == "raft":
                            scores[m] = m_raft(S, body, ring)
                        elif m == "lk":
                            scores[m] = m_lk(S, body, ring)
                        elif m == "cotracker":
                            scores[m] = m_cotracker(color, body, ring)
                        elif m == "pose_kp":
                            scores[m] = m_pose_kp(det, frames, person, Ms, (rx0, ry0))
                        else:
                            full = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
                            scores[m], note = m_chest(full, frames[0], fps, person)
                    except Exception as e:                    # keep going; record why
                        scores[m] = np.nan
                        errors.append(f"{m}: {type(e).__name__}: {e}"[:200])
                        print(f"  ERROR {r['stem']} @{start}: {errors[-1]}", flush=True)
                    secs[m] = time.perf_counter() - t0
                w.writerow([r["stem"], r["label"], start, len(frames),
                            classify(person)[0], round(fit, 3)]
                           + [round(scores[m], 4) if np.isfinite(scores[m]) else "" for m in METHODS]
                           + [round(secs[m], 2) for m in METHODS] + ["; ".join([note] + errors)])
                fh.flush()
                print(f"{r['stem']:14s} @{start:5.1f}s " + " ".join(
                    f"{m}={scores[m]:.2f}" for m in METHODS if np.isfinite(scores[m])), flush=True)


if __name__ == "__main__":
    main()

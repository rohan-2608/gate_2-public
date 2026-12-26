"""Whole-body motion with RAFT - the fallback for "is the casualty moving?".

The chest measure (chest.py, CHEST_MOVING_PX) is the alive/dead signal, but it
needs shoulder, hip and knee keypoints and sees only the torso. This looks at
the whole body:

  1. the first RAFT_WINDOW_S of the chest window (15 fps, grey) - the
     pipeline starts it as soon as those seconds are recorded, alongside the
     VLM checks; given a longer clip, the steadiest stretch of it
  2. body = the casualty's box; ring = the ground around it (0.6 box widths
     each side); every frame warped onto the first, fitted to Lucas-Kanade
     tracks on the ring, so camera shake does not count as motion
  3. RAFT (torchvision raft_large) dense flow from the first frame to every
     3rd frame; each pixel's wobble = std of its displacement over the window
  4. score = median wobble in the body / median wobble in the ring
     (1 = the body moves as much as the ground next to it)

ONE-SIDED: score >= RAFT_MOVING means visibly moving, so alive. Below it means
unknown, never "dead": a person lying still and breathing quietly scores
0.54-1.05, the same as a mannequin (0.44-0.78 on a static camera). Measured on
the 25 test + 16 held-out clips (model_eval/RESULTS.md section 3). A moving
camera defeats it - a handheld mannequin clip scored 2.44 - so it is meant for
a parked rover.
"""
import cv2
import numpy as np

from .config import RAFT_MOVING, RAFT_WINDOW_S

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
FLOW_EVERY = 3                  # flow from frame 0 to every 3rd frame
MIN_FRAMES = 20


def _ring_and_body(shape, box):
    H, W = shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    body = np.zeros((H, W), bool)
    body[max(0, y0):y1, max(0, x0):x1] = True
    return body, ~body


def _stabilise(gray, ring):
    """Warp every frame onto frame 0 with similarity fits to LK tracks on the
    ring. (stabilised frames, valid-pixel mask, per-frame 2x3 transforms)."""
    T, (H, W) = len(gray), gray[0].shape
    Ms = [np.eye(2, 3)] * T
    out, valid = np.empty_like(gray), np.ones((H, W), bool)
    out[0] = gray[0]
    p0 = cv2.goodFeaturesToTrack(gray[0], 500, 0.005, 6, mask=ring.astype(np.uint8) * 255)
    if p0 is None or len(p0) < 12:
        return gray.copy(), valid, Ms
    cur, alive, prev = p0.copy(), np.ones(len(p0), bool), np.eye(2, 3)
    for t in range(1, T):
        cur, st, _ = cv2.calcOpticalFlowPyrLK(gray[t - 1], gray[t], cur, None, **LK)
        alive &= st.ravel() == 1
        M = None
        if alive.sum() >= 12:
            M, _ = cv2.estimateAffinePartial2D(cur[alive], p0[alive], method=cv2.RANSAC,
                                               ransacReprojThreshold=1.0)
        prev = Ms[t] = prev if M is None else M
        out[t] = cv2.warpAffine(gray[t], prev, (W, H), flags=cv2.INTER_LINEAR)
        valid &= cv2.warpAffine(np.ones((H, W), np.uint8), prev, (W, H)) > 0
    return out, valid, Ms


def _steadiest(Ms, n):
    """Start index of the n-frame stretch with the least camera movement."""
    shift = [0.0] + [float(np.linalg.norm(Ms[t][:, 2] - Ms[t - 1][:, 2]))
                     for t in range(1, len(Ms))]
    if len(Ms) <= n:
        return 0, shift
    # frames s..s+n-1 are joined by the n-1 shifts shift[s+1..s+n-1]
    cost = np.convolve(shift[1:], np.ones(n - 1), "valid")
    return int(np.argmin(cost)), shift


class RaftMotion:
    """Loads RAFT on first use (~1 s); ~6 s per 8 s window on an M4 (MPS)."""

    def __init__(self):
        self.model, self.dev = None, None

    def _load(self):
        import torch
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.dev = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available()
                    else "cpu")
        self.model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(self.dev).eval()

    def score(self, frames, fps, box, stop=None):
        """frames: grey whole frames (T, H, W) at `fps`; box: the casualty in
        frame 0. Returns {"score", "moving", ...} or {"moving": None, "reason"}.
        stop: a threading.Event that abandons the score between RAFT batches
        (the triage no longer needs it)."""
        import torch
        if len(frames) < MIN_FRAMES:
            return {"moving": None, "reason": f"only {len(frames)} frames"}
        H, W = frames[0].shape
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        rx0, ry0 = int(max(0, x0 - 0.6 * bw)), int(max(0, y0 - 0.6 * bh))
        rx1, ry1 = int(min(W, x1 + 0.6 * bw)), int(min(H, y1 + 0.6 * bh))
        gray = np.ascontiguousarray(frames[:, ry0:ry1, rx0:rx1])
        body, ring = _ring_and_body(gray[0].shape, (x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0))
        S, valid, Ms = _stabilise(gray, ring)
        n = max(MIN_FRAMES, int(round(RAFT_WINDOW_S * fps)))
        s0, shift = _steadiest(Ms, n)
        S = S[s0:s0 + n]
        body, ring = body & valid, ring & valid
        if not body.any() or not ring.any():
            return {"moving": None, "reason": "no ground visible around the casualty"}
        if self.model is None:
            self._load()
        h, w = S[0].shape
        # long side <= 512 for speed, short side >= 256 (RAFT's correlation
        # pyramid needs it; a side-on lying body gives a wide, short crop)
        sc = max(min(1.0, 512 / max(h, w)), 256 / min(h, w))
        h8, w8 = max(8, int(h * sc) // 8 * 8), max(8, int(w * sc) // 8 * 8)

        def ten(g):
            x = cv2.resize(g, (w8, h8)).astype(np.float32) / 127.5 - 1.0
            return torch.from_numpy(np.repeat(x[None], 3, 0)).to(self.dev)
        idx = list(range(FLOW_EVERY, len(S), FLOW_EVERY))
        ref, flows = ten(S[0]), []
        with torch.no_grad():
            for i in range(0, len(idx), 4):
                if stop is not None and stop.is_set():
                    break
                batch = [ten(S[t]) for t in idx[i:i + 4]]
                f = self.model(ref.expand(len(batch), -1, -1, -1), torch.stack(batch))[-1]
                flows += [x.permute(1, 2, 0).cpu().numpy() for x in f]
        if self.dev == "mps":
            torch.mps.empty_cache()   # MPS keeps freed buffers wired otherwise
        if stop is not None and stop.is_set():
            return {"moving": None, "reason": "cancelled"}
        D = np.stack(flows)
        wobble = np.sqrt(D[..., 0].std(0) ** 2 + D[..., 1].std(0) ** 2)
        b = cv2.resize(body.astype(np.uint8), (w8, h8), interpolation=cv2.INTER_NEAREST) > 0
        r = cv2.resize(ring.astype(np.uint8), (w8, h8), interpolation=cv2.INTER_NEAREST) > 0
        score = float(np.median(wobble[b]) / max(float(np.median(wobble[r])), 1e-6))
        return {"score": round(score, 3), "moving": bool(score >= RAFT_MOVING),
                "threshold": RAFT_MOVING, "window_s": round(len(S) / fps, 1),
                "start_s": round(s0 / fps, 1),
                "camera_shift_px": round(float(np.median(shift[s0 + 1:s0 + n] or [0.0])), 2)}

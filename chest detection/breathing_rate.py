"""
Respiratory RATE + respiratory-distress call for the chest pipeline.

WHY THIS EXISTS - the rate breathing_sota printed was not a breathing rate.
On the three labelled ground-level clips (akrd = RD, aksitrd = RD,
aknormsit = normal) it reported div.raw 10.2 / 20.7 / 12.3 bpm, and the other
five channels disagreed with each other by up to 40 bpm. Two reasons:
  * It reads the period off an autocorrelation of an INTEGRATED (cumsum)
    signal. Integration gives drift a 1/f^2 spectrum, so on a 12-16 s clip the
    autocorrelation argmax slides toward the longest allowed lag - the bottom
    of the band (9 bpm). Every clip lands near 10 bpm whatever the person does.
  * `div` models an OVERHEAD camera (chest moves toward the lens). From the
    side the chest moves ACROSS the image, so `div` sees almost nothing.

WHAT THIS DOES INSTEAD
  1. STABILISE ON THE CASUALTY, NOT THE BACKGROUND. A handheld/ground camera
     has parallax: far trees and the near body move differently, so a
     background homography leaves pixels of fake motion on the chest
     (measured: it swamped the ~1-2 px breathing signal on aksitrd). The legs
     lie on the ground at the body's own depth and do not move with breathing,
     so we fit a similarity transform to LK tracks on hip->knee->ankle
     (YOLO-pose keypoints) and bring every frame into frame 0's coordinates.
  2. DISPLACEMENT FROM A REFERENCE FRAME, NOT INTEGRATED VELOCITY. DIS optical
     flow frame0 -> frame t on the stabilised torso crop. A one-frame
     stabilisation glitch then stays one frame (median-filtered away) instead
     of becoming a permanent step in a cumsum.
  3. BLOCK PCA. Different parts of the torso move with different signs and
     directions (belly edge up, shirt folds sideways, or - overhead -
     expansion in all directions). Averaging cancels them; PCA over
     16x16-block displacement series (both flow components) keeps the shared
     rhythm whatever its spatial pattern.
  4. COUNT BREATHS. Rate = 60 / median breath-to-breath interval of PC1.
     The spectral peak is kept as a cross-check and as the fallback when
     fewer than 3 intervals are found; it under-reads irregular, gasping
     breathing (aksitrd), which is exactly the distress case.

Measured (counted rate / spectral peak / interval CV):
    akrd       RD      30.0 / 30.1 / 0.03
    aksitrd    RD      37.5 / 22.6 / 0.38   bursts with pauses - irregular
    aknormsit  normal  16.4 / 16.9 / 0.08

THRESHOLD: RD_HIGH_BPM = 21, i.e. clinical tachypnea (adult RR > 20/min). It
also sits in the gap the data shows (normal 16.4 vs RD >= 30). PROVISIONAL -
3 clips, 1 subject; refit as labelled clips arrive. RD_LOW_BPM (bradypnoea) is
the clinical floor and has NOT been validated on any clip.

Usage:
  python3 breathing_rate.py VIDEO [--start-sec S]
"""
import os
import argparse
import numpy as np
import cv2

import breathing_common as bc

BAND = (0.10, 1.50)              # 6-90 bpm; RD can run well above 54
RD_HIGH_BPM = 21.0               # > 20/min = tachypnea
RD_LOW_BPM = 8.0                 # bradypnoea floor - UNVALIDATED
# Below this share of PC1 band power near the peak the spectrum has no single
# dominant rhythm; the rate is reported but flagged low-confidence.
MIN_PEAK_SHARE = 0.35
# A breath = a PC1 peak with prominence >= this * std(PC1). See estimate_rate.
PEAK_PROMINENCE = 0.5
BLOCK = 16
EPS = 1e-9


def _band_mask(H, W, pts, width):
    m = np.zeros((H, W), np.uint8)
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(m, tuple(int(v) for v in a), tuple(int(v) for v in b),
                 255, max(1, int(width)))
    return m


def _pose_full(color, weights=None):
    """All COCO-17 keypoints of the most confident, most central person."""
    import auto_torso
    path = weights or next((p for p in auto_torso.YOLO_POSE_PATHS
                            if os.path.exists(p)), None)
    if path is None:
        return None
    try:
        if path not in auto_torso._YOLO:
            os.environ.setdefault("YOLO_VERBOSE", "0")
            from ultralytics import YOLO
            auto_torso._YOLO[path] = YOLO(path)
        res = auto_torso._YOLO[path].predict(color, verbose=False, conf=0.25)[0]
    except Exception:
        return None
    if res.keypoints is None or len(res.keypoints) == 0:
        return None
    kp = res.keypoints.data.cpu().numpy()
    H, W = color.shape[:2]
    best, bs = None, -1.0
    for k in kp:
        need = [5, 6, 11, 12]
        if float(np.min(k[need, 2])) < 0.35:
            continue
        cx, cy = k[need, 0].mean(), k[need, 1].mean()
        cen = 1.0 - np.hypot(cx - W / 2, cy - H / 2) / np.hypot(W / 2, H / 2)
        s = float(np.mean(k[need, 2])) * max(cen, 0.05)
        if s > bs:
            bs, best = s, k
    return best


LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class RateTracker:
    """estimate_rate one frame at a time, so the measurement can run while the
    window is still being recorded (pipeline/chest.py): add() each grey uint8
    frame in order, frame 0 first, then finish(fps). It is estimate_rate's
    arithmetic in the same order, so both give the same numbers.

    kp: COCO-17 keypoints [17,3] of the casualty in frame 0; shape: (H, W).
    `fail` is set, and later frames are ignored, as soon as the clip is known
    to be unmeasurable."""

    def __init__(self, kp, shape, band=BAND):
        self.band, self.fail, self.n, self.good = band, None, 0, 0
        kp = np.asarray(kp, np.float64)
        sh = kp[[5, 6], :2].mean(0)
        hp = kp[[11, 12], :2].mean(0)
        L = float(np.linalg.norm(sh - hp))
        legs = [hp]
        for idx in ((13, 14), (15, 16)):              # knees, then ankles
            if float(kp[list(idx), 2].min()) < 0.3:
                break
            legs.append(kp[list(idx), :2].mean(0))
        if len(legs) < 2:
            self.fail = {"rate_bpm": None, "method": "none",
                         "reason": "knees not visible - no leg anchor to stabilise on"}
            return
        self.method = "pose-legs"
        H, W = shape
        self.anchor = _band_mask(H, W, legs, 0.35 * L)
        centre = hp + 0.55 * (sh - hp)
        self.torso = _band_mask(H, W, [hp + 0.1 * (sh - hp), sh], 0.75 * L)
        half = int(0.75 * L)
        x0 = int(max(0, centre[0] - half)); x1 = int(min(W, centre[0] + half))
        y0 = int(max(0, centre[1] - half)); y1 = int(min(H, centre[1] + half))
        self.x0, self.y0, self.cw, self.ch = x0, y0, x1 - x0, y1 - y0
        self.T = np.array([[0, 0, -x0], [0, 0, -y0]], np.float64)
        self.hh, self.ww = (self.ch // BLOCK) * BLOCK, (self.cw // BLOCK) * BLOCK
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.rows = []

    def add(self, g):
        """The next frame: stabilise it on the legs, then DIS flow from frame 0
        on the torso crop, averaged into 16x16 blocks."""
        if self.fail is not None:
            return
        if self.n == 0:
            p0 = cv2.goodFeaturesToTrack(g, 500, 0.003, 5, mask=self.anchor)
            if p0 is None or len(p0) < 12:
                self.fail = {"rate_bpm": None, "method": self.method,
                             "reason": "too few anchor features to stabilise"}
                return
            self.p0, self.cur, self.alive = p0, p0.copy(), np.ones(len(p0), bool)
            M = np.eye(2, 3)
        else:
            # Similarity mapping frame t -> frame 0, from LK tracks on the legs.
            self.cur, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.cur, None, **LK)
            self.alive &= st.ravel() == 1
            M = None
            if self.alive.sum() >= 12:
                M, inl = cv2.estimateAffinePartial2D(
                    self.cur[self.alive], self.p0[self.alive], method=cv2.RANSAC,
                    ransacReprojThreshold=1.0)
                if M is not None and (inl is None or int(inl.sum()) < 10):
                    M = None
            if M is None:
                M = self.M                         # hold last good fit
            else:
                self.good += 1
        self.prev, self.M = g, M
        stab = cv2.warpAffine(g, M + self.T, (self.cw, self.ch))
        if self.n == 0:
            self.ref = stab
            if not self._select_blocks():
                return
        hh, ww = self.hh, self.ww
        f = self.dis.calc(self.ref, stab, None)[:hh, :ww]
        blk = f.reshape(hh // BLOCK, BLOCK, ww // BLOCK, BLOCK, 2).mean((1, 3))
        self.rows.append(blk.reshape(-1, 2).T.ravel())       # [all dx..., all dy...]
        self.n += 1

    def _select_blocks(self):
        """The textured torso blocks. They depend on frame 0 alone, so an
        unusable torso is known before the window has filled."""
        hh, ww, x0, y0 = self.hh, self.ww, self.x0, self.y0
        rf = self.ref.astype(np.float32)
        tex = cv2.magnitude(cv2.Sobel(rf, cv2.CV_32F, 1, 0), cv2.Sobel(rf, cv2.CV_32F, 0, 1))
        tex = tex[:hh, :ww].reshape(hh // BLOCK, BLOCK, ww // BLOCK, BLOCK).mean((1, 3)).ravel()
        inm = (self.torso[y0:y0 + hh, x0:x0 + ww] > 0).reshape(
            hh // BLOCK, BLOCK, ww // BLOCK, BLOCK).mean((1, 3)).ravel() > 0.5
        if inm.sum() < 8:
            self.fail = {"rate_bpm": None, "method": self.method, "reason": "torso too small"}
            return False
        sel = inm & (tex > np.percentile(tex[inm], 30))    # untextured blocks = noise
        self.sel = np.concatenate([sel, sel])
        return True

    def finish(self, fps):
        """The rate and chest movement over the frames added (estimate_rate's dict)."""
        if self.fail is not None:
            return dict(self.fail)
        if self.n == 0:
            return {"rate_bpm": None, "method": self.method, "reason": "no frames"}
        band, F = self.band, self.n
        from scipy.signal import medfilt, find_peaks
        D = np.stack(self.rows)
        X = medfilt(D[:, self.sel], (5, 1))                # one-frame glitches
        X = np.stack([bc.bandpass(X[:, j], fps, band) for j in range(X.shape[1])], 1)

        U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        pc = U[:, 0] * S[0]
        # How far the chest actually moves - a still body (a mannequin) still
        # yields a "rate" from noise; this is what tells it apart. Two measures:
        #   motion_px      band-passed displacement (px, std over time) of the
        #                  block that loads most on PC1
        #   motion_p90_px  90th percentile over torso blocks of each block's own
        #                  band-passed displacement - one block of garbage flow on
        #                  an untextured patch cannot set it - taken in each THIRD
        #                  of the window, then the median of the three. Breathing
        #                  persists through the window; a gust, a bump or a cloud
        #                  moves one stretch. Measured on 15 s windows of still
        #                  mannequins: 6 of 31 read 0.63-1.5 px over the whole window.
        motion_px = float(np.std(pc) * np.max(np.abs(Vt[0])))
        half = X.shape[1] // 2                              # columns: all dx, then all dy

        def p90(seg):
            block = np.sqrt(seg[:, :half].std(0) ** 2 + seg[:, half:].std(0) ** 2)
            return float(np.percentile(block, 90))
        motion_p90_px = float(np.median([p90(s) for s in np.array_split(X, 3)])) if F >= 9 else p90(X)

        # Spectral rate: right for a steady rhythm, but it UNDER-reads gasping.
        nf = max(8192, 1 << int(np.ceil(np.log2(F * 8))))
        fr = np.fft.rfftfreq(nf, 1.0 / fps)
        P = np.abs(np.fft.rfft(pc * np.hanning(F), nf)) ** 2
        k = (fr >= band[0]) & (fr <= band[1])
        fpk = float(fr[k][np.argmax(P[k])])
        near = k & (np.abs(fr - fpk) <= 0.05)              # +-3 bpm
        share = float(P[near].sum() / (P[k].sum() + EPS))
        spec_rate = 60.0 * fpk

        # Counted rate: median breath-to-breath interval. PC1's sign is arbitrary,
        # so intervals from peaks AND troughs are pooled. aksitrd is bursts of fast
        # breaths with pauses between - the spectrum puts that at 22.6 bpm, right on
        # the threshold, while the breaths themselves come every ~1.6 s (37.5 bpm).
        # PROMINENCE: 0.25*std split aknormsit's double-humped breaths into extra
        # "breaths" (36.7 bpm); 0.4-0.6 gave 16.4-16.5 on it and 30.0 on akrd.
        iv = []
        for s in (1.0, -1.0):
            p, _ = find_peaks(s * pc, distance=max(1, int(fps / band[1])),
                              prominence=PEAK_PROMINENCE * np.std(pc))
            iv += list(np.diff(p) / fps)
        iv = np.asarray(iv)
        if len(iv) >= 3:
            rate, rate_src = 60.0 / float(np.median(iv)), "breath-count"
            irregular = float(iv.std() / (iv.mean() + EPS))
        else:                                  # too few breaths to count
            rate, rate_src, irregular = spec_rate, "spectral", None

        if rate > RD_HIGH_BPM:
            status = "RESPIRATORY DISTRESS (tachypnea)"
        elif rate < RD_LOW_BPM:
            status = "RESPIRATORY DISTRESS (bradypnoea)"
        else:
            status = "NORMAL"
        return {"rate_bpm": round(rate, 1), "status": status,
                "distress": status != "NORMAL", "rate_source": rate_src,
                "motion_px": round(motion_px, 3), "motion_p90_px": round(motion_p90_px, 3),
                "spectral_bpm": round(spec_rate, 1),
                "interval_cv": None if irregular is None else round(irregular, 2),
                "peak_share": round(share, 3),
                "low_confidence": bool(share < MIN_PEAK_SHARE and len(iv) < 3),
                "pc1_var": round(float(S[0] ** 2 / (np.sum(S ** 2) + EPS)), 3),
                "stab_fit": round(self.good / max(1, F - 1), 3), "method": self.method,
                "thresholds_bpm": [RD_LOW_BPM, RD_HIGH_BPM],
                "pc1": pc.tolist()}


def estimate_rate(gray, color0, fps, kp=None, weights=None, band=BAND, tracker=None):
    """Respiratory rate from a loaded clip (RateTracker over all its frames).

    gray: [F,H,W] float 0..1 (as from breathing_common.load_clip) or uint8.
    kp:   optional COCO-17 keypoints [17,3] (x, y, conf) of the casualty in
          frame 0, in `gray`'s pixel coordinates. If omitted, YOLO-pose is run
          on color0.
    tracker: a RateTracker that has already been given every frame of `gray`
          (pipeline/chest.py measures as it records): only the last step is left.

    Needs YOLO-pose shoulders, hips and at least the knees. There is
    deliberately NO fallback: stabilising on the background instead (with the
    segmentation ROI) was measured and called akrd NORMAL at 10.3 bpm and
    aknormsit RD at 25.2 bpm - wrong both ways. Refusing beats a wrong call.
    """
    if tracker is not None:
        return tracker.finish(fps)
    if kp is None:
        kp = _pose_full(color0, weights)
    if kp is None:
        return {"rate_bpm": None, "method": "none",
                "reason": "no YOLO-pose detection (is ultralytics installed / "
                          "CHEST_POSE_WEIGHTS set?)"}
    g8 = (gray if gray.dtype == np.uint8
          else np.clip(gray * 255.0, 0, 255).astype(np.uint8))
    tr = RateTracker(kp, g8.shape[1:], band)
    for g in g8:
        if tr.fail is not None:
            break
        tr.add(g)
    return tr.finish(fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--start-sec", type=float, default=0.0)
    a = ap.parse_args()
    gray, color, fps = bc.load_clip(a.path, fps=a.fps, start_sec=a.start_sec)
    r = estimate_rate(gray, color[0], fps)
    r.pop("pc1", None)
    print(r)


if __name__ == "__main__":
    main()

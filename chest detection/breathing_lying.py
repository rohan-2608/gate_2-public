"""
Breathing of a casualty LYING on the ground, seen side-on from the parked rover.

The seated measurement (breathing_rate.py) gets two of the three labelled
lying clips wrong:
    deceased2           no chest movement   still, 0.16 px                right
    rd_lying            rapid breathing     STILL, 0.9 px (counted 75)    wrong
    rlying_stationary   normal breathing    RAPID, 50 bpm                 wrong
  * rd_lying breathes fast and shallow: ~0.9 px in all directions, under the
    seated 1.0 px gate - and still mannequins on grass reach 1.15 px on that
    measure, so lowering the gate alone lets mannequins escape Deceased.
  * rlying_stationary raises a knee (20-35 px at 11-15 s and 17-20 s). The
    seated measurement stabilises on the LEGS, the leg lock drops to 36-76% of
    frames, the "stabilised" torso swings with the legs and the breath count
    reads the swings as breaths. Its breathing is slow (~10 bpm); counting
    peaks on slow breathing over-reads it (31 / 60 bpm on two normal breathers).

What this does instead (fitted on those 3 clips + 31 windows of 7 still lying
mannequins + 6 lying humans; numbers in config.py LYING_*):
  1. MOTION ACROSS THE BODY, RELATIVE TO ITS SURROUNDINGS. Lying side-on the
     chest and belly rise and fall across the body axis. Every 16x16 block's
     displacement has the median displacement of the non-torso blocks around
     it (ground beside the body, arms, neck, hips) subtracted - what is left of
     the camera's motion after stabilising is shared by them - and only the
     component across the body counts for "moving". Still mannequins: <= 0.57 px
     (seated measure: up to 1.15); rd_lying >= 0.67 px; deceased2 <= 0.06 px.
  2. LEGS, THEN GROUND. Stabilised on the legs (hip -> knee -> ankle), which lie
     at the body's depth - with the moving camera of the mannequin clips the
     ground ring around the body gave 0.82 px on still mannequins (parallax).
     When the casualty moves its legs the leg lock drops, and the window is
     measured again stabilised on the ground ring around the body instead
     (ChestRecorder does that, on the frames it keeps; LYING_LEG_LOCK).
  3. RATE: the breath count only when the spectrum confirms it, else the
     spectral peak. Counting is right on fast breathing (rd_lying 75, akrd 30)
     but over-reads slow breathing; the spectral peak is right on slow
     breathing but drift can pull it to the band floor on fast shallow breathing.
     A spectral peak AT a band edge (6 or 90 bpm) - the spectrum rises to the edge,
     no peak inside the band - is no rate at all (rate_bpm None, "moving" kept).
  4. ONE WORKING SIZE (from ~/1_pipeline/motion_alive): frames are shrunk to a
     long side of WORK_SIDE px before anything is measured, so a px threshold
     means the same on the 720x1280 phone clips and on 1080p frames (the
     mannequin clips, the rover's FCB). On the 1080p still mannequins the
     "moving" measure fell from <= 0.57 to <= 0.34 px; rd_lying (720x1280,
     unchanged) stays >= 0.67, and every 1080p lying human now reads moving
     (normal_breathing 0.43, was 0.50 at full size and still).
     Two more checks from motion_alive/motion.py were tried and are NOT used for
     "moving" (checks=True computes them, for evaluation): a frame-to-frame flow
     summed and kept only where it agrees with the direct one (the smaller of
     the two) under-read rd_lying (0.52 vs 0.67 px) and barely moved the
     mannequins (0.33 vs 0.34); subtracting the background blocks' own motion
     as a noise floor zeroed 5 of 6 lying humans on the handheld 1080p clips
     (their background, at another depth, moves 0.7-1.3 px after the leg
     stabilisation) and is ~0.01 px on a static camera, where it changes nothing.
  5. THE CASUALTY MOVED. rd_lying lifts an arm over his chest at ~13.5 and
     14.5-15 s. The window from 0 s ends on it: the arm, a few blocks moving tens
     of px, takes PC1 over, the spectrum peaks at the band floor (6 bpm) and the
     count is not confirmed (support 0.07) - it read 6 bpm (Orin NX, and system
     python3 on the Mac; 75 with support 0.36 in another venv: on a knife edge),
     and from 0.5 s 12.8 bpm with the count "confirmed" by the arm's own peak.
     Breathing keeps PC1 at a steady amplitude: its envelope peaked at <= 4.1x its
     median on the rd_lying windows that read right, 7.5-17x on the three the arm
     broke, and <= 5.6x on every other lying window (deceased2, 6 humans, 27
     mannequin windows; one mannequin window 10.5x). Where it exceeds BURST_REL,
     or BURST_REL_DOUBT when the rate is already in doubt (count not confirmed
     or the spectral peak on a band edge; in the other venv the arm reached only
     4.9x / 5.7x), is cut (+-BURST_PAD_S) and the rate measured again on the
     longest stretch left (up to BURST_PASSES times), if that lasts MIN_STILL_S:
     rd_lying from 0 s -> 0-12.9 s -> 75 bpm. Shorter -> no rate ("casualty
     moved"). "Moving" is always the whole window's (its median of thirds already
     shrugs off one burst), so a cut never turns a still body moving or back.
     The torso blocks' own speed (90th percentile) did not see the arm: it covers
     too few blocks.

    python breathing_lying.py VIDEO [--start-sec S]
"""
import argparse

import cv2
import numpy as np

import breathing_common as bc
from breathing_rate import BAND, BLOCK, EPS, LK, RD_HIGH_BPM, RD_LOW_BPM, PEAK_PROMINENCE, _band_mask, _pose_full

RING_OUT = 0.6       # ground ring: from this many torso lengths outside the body box ...
RING_IN = 0.1        # ... in to this many (the box edge itself is often body)
MIN_FEATURES = 12
# The breath count is used only when the spectrum has at least this share of its
# peak power within +-COUNT_TOL of the counted rate (a real breathing rhythm shows
# there); otherwise the spectral peak is the rate.
COUNT_SUPPORT = 0.25
COUNT_TOL = 0.15
WORK_SIDE = 1280     # long side (px) everything is measured at (motion_alive's MAX_SIDE)
# Movement bursts (5.): where PC1's envelope exceeds BURST_REL x its median the casualty
# is moving (a limb over the torso), not breathing; BURST_PAD_S either side is cut too,
# and the rate is measured again on the longest stretch left if it lasts MIN_STILL_S.
# rd_lying's arm lift: 7.5-17x on the windows it broke; every other lying window <= 5.6x
# (one mannequin window 10.5x - harmless: "moving" is always the whole window's).
# BURST_REL_DOUBT when the rate is already in doubt (count not confirmed, or the
# spectral peak on a band edge): with other OpenCV / YOLO builds the arm only half
# takes PC1 over (4.9x and 5.7x, the spectrum on the 6 bpm floor).
BURST_REL = 6.0
BURST_REL_DOUBT = 4.0
BURST_PAD_S = 0.5
BURST_PASSES = 2
MIN_STILL_S = 10.0
BG_MARGIN = 0.15     # checks=True noise floor: crop blocks outside the casualty's box grown by this much


class LyingRateTracker:
    """add() each grey uint8 frame in order (frame 0 first), then finish(fps).

    kp: COCO-17 keypoints [17,3] of the casualty in frame 0 (shoulders and hips
    needed); shape: (H, W); box: its box in frame 0 (x0, y0, x1, y1), for the
    ground ring. anchor: "legs" (falls back to "ground" when the knees are not
    visible) or "ground". checks: also compute motion_alive's consistency check
    and background noise floor (a second flow per frame; evaluation only, they
    do not decide "moving"). `fail` is set as soon as the clip is known to be
    unmeasurable."""

    def __init__(self, kp, shape, box, anchor="legs", band=BAND, checks=False):
        self.band, self.fail, self.n, self.good, self.checks = band, None, 0, 0, checks
        self.s = s = min(1.0, WORK_SIDE / max(shape))        # frames are shrunk by this in add()
        W, H = self.size = (int(round(shape[1] * s)), int(round(shape[0] * s)))
        kp = np.array(kp, np.float64)
        kp[:, :2] *= s
        self.box = box = [float(c) * s for c in box]
        sh, hp = kp[[5, 6], :2].mean(0), kp[[11, 12], :2].mean(0)
        L = float(np.linalg.norm(sh - hp))
        if L < 8:
            self.fail = {"rate_bpm": None, "method": "none", "reason": "torso too small"}
            return
        u = (sh - hp) / L
        self.v = np.array([-u[1], u[0]])                 # across the body
        legs = [hp]
        for idx in ((13, 14), (15, 16)):                 # knees, then ankles
            if float(kp[list(idx), 2].min()) < 0.3:
                break
            legs.append(kp[list(idx), :2].mean(0))
        if anchor == "legs" and len(legs) > 1:
            self.anchor, self.method = _band_mask(H, W, legs, 0.35 * L), "lying-legs"
        else:
            x0b, y0b, x1b, y1b = [float(c) for c in box]
            ring = np.zeros((H, W), np.uint8)
            o, i = RING_OUT * L, RING_IN * L
            cv2.rectangle(ring, (int(x0b - o), int(y0b - o)), (int(x1b + o), int(y1b + o)), 255, -1)
            cv2.rectangle(ring, (int(x0b - i), int(y0b - i)), (int(x1b + i), int(y1b + i)), 0, -1)
            self.anchor, self.method = ring, "lying-ground"
        self.torso = _band_mask(H, W, [hp + 0.1 * (sh - hp), sh], 0.75 * L)
        centre, half = hp + 0.5 * (sh - hp), int(0.9 * L)
        x0 = int(max(0, centre[0] - half)); x1 = int(min(W, centre[0] + half))
        y0 = int(max(0, centre[1] - half)); y1 = int(min(H, centre[1] + half))
        self.x0, self.y0, self.cw, self.ch = x0, y0, x1 - x0, y1 - y0
        self.T = np.array([[0, 0, -x0], [0, 0, -y0]], np.float64)
        self.hh, self.ww = (self.ch // BLOCK) * BLOCK, (self.cw // BLOCK) * BLOCK
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.dis1 = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)   # frame to frame
        self.rows, self.acc = [], []

    def _blocks(self, f):
        hh, ww = self.hh, self.ww
        return f[:hh, :ww].reshape(hh // BLOCK, BLOCK, ww // BLOCK, BLOCK, 2).mean((1, 3)).reshape(-1, 2)

    def add(self, g):
        """Shrink to the working size, stabilise on the anchor, then DIS flow on
        the crop around the torso, averaged into 16x16 blocks (both components)
        from frame 0 (and, with checks, frame to frame summed)."""
        if self.fail is not None:
            return
        if self.s < 1.0:
            g = cv2.resize(g, self.size, interpolation=cv2.INTER_AREA)
        if self.n == 0:
            p0 = cv2.goodFeaturesToTrack(g, 500, 0.003, 5, mask=self.anchor)
            if p0 is None or len(p0) < MIN_FEATURES:
                self.fail = {"rate_bpm": None, "method": self.method,
                             "reason": "too few anchor features to stabilise"}
                return
            self.p0, self.cur, self.alive = p0, p0.copy(), np.ones(len(p0), bool)
            M = np.eye(2, 3)
        else:
            self.cur, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.cur, None, **LK)
            self.alive &= st.ravel() == 1
            M = None
            if self.alive.sum() >= MIN_FEATURES:
                M, inl = cv2.estimateAffinePartial2D(
                    self.cur[self.alive], self.p0[self.alive], method=cv2.RANSAC,
                    ransacReprojThreshold=1.0)
                if M is not None and (inl is None or int(inl.sum()) < 10):
                    M = None
            if M is None:
                M = self.M                                 # hold the last good fit
            else:
                self.good += 1
        self.prev, self.M = g, M
        stab = cv2.warpAffine(g, M + self.T, (self.cw, self.ch))
        if self.n == 0:
            self.ref = stab
            if not self._select_blocks():
                return
            self.sum1 = np.zeros((len(self.sel), 2))
        elif self.checks:
            self.sum1 = self.sum1 + self._blocks(self.dis1.calc(self.prev_stab, stab, None))
        self.prev_stab = stab
        self.rows.append(self._blocks(self.dis.calc(self.ref, stab, None)))
        if self.checks:
            self.acc.append(self.sum1)
        self.n += 1

    def _select_blocks(self):
        """Textured torso blocks, and textured blocks around them (the local
        reference). Both depend on frame 0 alone."""
        hh, ww, x0, y0 = self.hh, self.ww, self.x0, self.y0
        rf = self.ref.astype(np.float32)
        tex = cv2.magnitude(cv2.Sobel(rf, cv2.CV_32F, 1, 0), cv2.Sobel(rf, cv2.CV_32F, 0, 1))
        tex = tex[:hh, :ww].reshape(hh // BLOCK, BLOCK, ww // BLOCK, BLOCK).mean((1, 3)).ravel()
        inm = (self.torso[y0:y0 + hh, x0:x0 + ww] > 0).reshape(
            hh // BLOCK, BLOCK, ww // BLOCK, BLOCK).mean((1, 3)).ravel() > 0.5
        if inm.sum() < 8 or (~inm).sum() < 8:
            self.fail = {"rate_bpm": None, "method": self.method, "reason": "torso too small"}
            return False
        self.sel = inm & (tex > np.percentile(tex[inm], 30))
        self.sur = ~inm & (tex > np.percentile(tex[~inm], 30))
        # checks=True noise floor: textured blocks outside the casualty's box (+BG_MARGIN)
        by, bx = np.mgrid[0:hh // BLOCK, 0:ww // BLOCK]
        cx, cy = (x0 + (bx.ravel() + 0.5) * BLOCK), (y0 + (by.ravel() + 0.5) * BLOCK)
        bx0, by0, bx1, by1 = self.box
        mx, my = BG_MARGIN * (bx1 - bx0), BG_MARGIN * (by1 - by0)
        out = (cx < bx0 - mx) | (cx > bx1 + mx) | (cy < by0 - my) | (cy > by1 + my)
        self.bg, self.bg_src = self.sur, "around-torso"
        if out.sum() >= 8:
            bg = out & (tex >= np.percentile(tex[out], 30))
            if bg.sum() >= 8:
                self.bg, self.bg_src = bg, "background"
        return True

    def _checks(self, D, F, fps):
        """motion_alive's two other checks (evaluation only). Consistent: motion across the
        body kept where the frame-to-frame flow summed agrees in sign with the direct one,
        and then the smaller of the two. Floor: the same on the background blocks."""
        A = np.stack(self.acc)

        def consistent(blocks):
            d = self._prep(D, blocks, fps).reshape(F, -1, 2) @ self.v
            a = self._prep(A, blocks, fps).reshape(F, -1, 2) @ self.v
            return np.where(d * a > 0, np.sign(d) * np.minimum(np.abs(d), np.abs(a)), 0.0)
        torso, back = self._thirds(consistent(self.sel)), self._thirds(consistent(self.bg))
        return {"motion_consistent_px": round(float(np.median(torso)), 3),
                "noise_floor_px": round(float(np.median(back)), 3),
                "motion_checked_px": round(float(np.median([max(0.0, t - b) for t, b in zip(torso, back)])), 3),
                "noise_from": self.bg_src}

    def _prep(self, Z, blocks, fps):
        """Relative to the blocks around the torso, one-frame glitches filtered,
        band-passed: [F, len(blocks) * 2] (dx, dy per block)."""
        from scipy.signal import medfilt
        F = len(Z)
        Z = Z[:, blocks] - np.median(Z[:, self.sur], axis=1, keepdims=True)
        return bc.bandpass(medfilt(Z.reshape(F, -1), (5, 1)).T, fps, self.band).T

    @staticmethod
    def _thirds(z):
        """90th percentile over blocks of each block's band-passed motion, in each
        third of the window (a bump or a gust moves one stretch; breathing persists)."""
        return [float(np.percentile(s.std(0), 90)) for s in np.array_split(z, 3)]

    def _moving(self, X):
        """Motion ACROSS the body, median of the three thirds."""
        return float(np.median(self._thirds(X.reshape(len(X), -1, 2) @ self.v)))

    @staticmethod
    def _pc1(X):
        U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        return U[:, 0] * S[0], S

    @staticmethod
    def _burst(pc, fps, rel):
        """Frames where PC1's envelope (1 s average) exceeds rel x its median,
        +-BURST_PAD_S. Breathing keeps PC1 at a steady amplitude; a limb moved over
        the torso takes PC1 over while it moves."""
        from scipy.signal import hilbert
        w = max(1, int(round(fps)))
        env = np.convolve(np.abs(hilbert(pc)), np.ones(w) / w, "same")
        bad = env > rel * np.median(env)
        pad = int(round(BURST_PAD_S * fps))
        if bad.any() and pad:
            bad = np.convolve(bad, np.ones(2 * pad + 1), "same") > 0
        return bad

    def _rate(self, X, fps):
        """Rate evidence from PC1 of the band-passed blocks (both components): the
        spectral peak (and whether it sits on a band edge), the breath count and how
        much of the spectrum's peak power is at the counted rate."""
        from scipy.signal import find_peaks
        band, F = self.band, len(X)
        pc, S = self._pc1(X)
        nf = max(8192, 1 << int(np.ceil(np.log2(F * 8))))
        fr = np.fft.rfftfreq(nf, 1.0 / fps)
        P = np.abs(np.fft.rfft(pc * np.hanning(F), nf)) ** 2
        k = (fr >= band[0]) & (fr <= band[1])
        j = int(np.argmax(P[k]))
        fpk = float(fr[k][j])
        iv = []
        for s in (1.0, -1.0):
            p, _ = find_peaks(s * pc, distance=max(1, int(fps / band[1])),
                              prominence=PEAK_PROMINENCE * np.std(pc))
            iv += list(np.diff(p) / fps)
        iv = np.asarray(iv)
        count = cv = support = None
        if len(iv) >= 3:
            count = 60.0 / float(np.median(iv))
            cv = float(iv.std() / (iv.mean() + EPS))
            near = k & (np.abs(fr * 60.0 - count) <= COUNT_TOL * count)
            support = float(P[near].max() / (P[k].max() + EPS)) if near.any() else 0.0
        return {"pc": pc, "spec": 60.0 * fpk,
                "edge": j in (0, int(k.sum()) - 1),     # no peak inside the band: it rises to an edge
                "share": float(P[k & (np.abs(fr - fpk) <= 0.05)].sum() / (P[k].sum() + EPS)),
                "count": count, "cv": cv, "support": support,
                "confirmed": count is not None and support >= COUNT_SUPPORT,
                "pc1_var": float(S[0] ** 2 / (np.sum(S ** 2) + EPS))}

    def finish(self, fps):
        """Chest movement, rate and the evidence behind them (estimate_rate's dict)."""
        if self.fail is not None:
            return dict(self.fail)
        if self.n < 9:
            return {"rate_bpm": None, "method": self.method, "reason": "too few frames"}
        D = np.stack(self.rows)                                    # [F, blocks, 2], displacement from frame 0
        F = len(D)

        # moving: motion ACROSS the body, over the whole window (median of its thirds)
        X = self._prep(D, self.sel, fps)                           # also the rate's input (both components)
        motion = self._moving(X)
        extra = self._checks(D, F, fps) if self.checks else {}
        q = self._rate(X, fps)

        # 5. Did the casualty move (a limb over the torso)? Then the rate is measured again on
        # the longest still stretch (and again: one cut can uncover another burst).
        a, b, bursts, short = 0, F, [], False
        for _ in range(BURST_PASSES):
            doubt = not q["confirmed"] or q["edge"]
            bad = self._burst(q["pc"], fps, BURST_REL_DOUBT if doubt else BURST_REL)
            if not bad.any():
                break
            e = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0])).reshape(-1, 2) + a
            bursts += [[round(float(i) / fps, 1), round(float(j - 1) / fps, 1)] for i, j in e]
            e = np.flatnonzero(np.diff(np.r_[0, (~bad).astype(int), 0])).reshape(-1, 2)
            i, j = max(e, key=lambda r: r[1] - r[0]) if len(e) else (0, 0)
            a, b = a + i, a + j
            if (b - a - 1) / fps < MIN_STILL_S:
                short = True
                break
            q = self._rate(self._prep(D[a:b], self.sel, fps), fps)
        bursts.sort()

        out = {"motion_p90_px": round(motion, 3), "scale": round(self.s, 3), **extra,
               "moved": bool(bursts), "bursts_s": bursts, "still_from_s": round(float(a) / fps, 1),
               "measured_s": round(float(max(0, b - a - 1)) / fps, 1),
               "stab_fit": round(self.good / max(1, F - 1), 3), "method": self.method,
               "thresholds_bpm": [RD_LOW_BPM, RD_HIGH_BPM]}
        if short:
            return {"rate_bpm": None, **out, "measured_s": None,
                    "reason": f"casualty moved at {bursts} s; longest still stretch "
                              f"{round(float(max(0, b - a - 1)) / fps, 1)} s, needs {MIN_STILL_S:g} s"}
        out.update({"spectral_bpm": round(q["spec"], 1), "spectral_at_edge": q["edge"],
                    "count_bpm": None if q["count"] is None else round(q["count"], 1),
                    "count_support": None if q["support"] is None else round(q["support"], 3),
                    "interval_cv": None if q["cv"] is None else round(q["cv"], 2),
                    "peak_share": round(q["share"], 3), "pc1_var": round(q["pc1_var"], 3)})
        if q["confirmed"]:
            rate, src = q["count"], "breath-count"
        elif not q["edge"]:
            rate, src = q["spec"], "spectral"
        else:   # a peak at the band edge is a one-off movement or drift, not a breathing rate
            return {"rate_bpm": None, **out,
                    "reason": f"no breathing rhythm: the spectrum rises to the band edge "
                              f"({q['spec']:.0f} bpm) and the breath count ({out['count_bpm']}) "
                              f"is not confirmed by it"}
        if rate > RD_HIGH_BPM:
            status = "RESPIRATORY DISTRESS (tachypnea)"
        elif rate < RD_LOW_BPM:
            status = "RESPIRATORY DISTRESS (bradypnoea)"
        else:
            status = "NORMAL"
        return {"rate_bpm": round(rate, 1), "status": status, "distress": status != "NORMAL",
                "rate_source": src, **out, "low_confidence": False, "pc1": q["pc"].tolist()}

def estimate_rate(gray, color0, fps, kp=None, box=None, anchor="legs", tracker=None, weights=None):
    """The lying measurement on a loaded clip (LyingRateTracker over all its frames).

    gray: [F,H,W] float 0..1 or uint8. kp / box: the casualty in frame 0 (YOLO
    pose on color0 when omitted). tracker: one that has already been given every
    frame of `gray` (pipeline/chest.py measures as it records)."""
    if tracker is not None:
        return tracker.finish(fps)
    if kp is None:
        kp = _pose_full(color0, weights)
    if kp is None:
        return {"rate_bpm": None, "method": "none", "reason": "no YOLO-pose detection"}
    g8 = [g if g.dtype == np.uint8 else np.clip(g * 255.0, 0, 255).astype(np.uint8) for g in gray]
    if box is None:
        pts = np.asarray(kp)[np.asarray(kp)[:, 2] >= 0.3, :2]
        box = (*pts.min(0), *pts.max(0))
    tr = LyingRateTracker(kp, g8[0].shape, box, anchor=anchor)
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
    ap.add_argument("--anchor", choices=("legs", "ground"), default="legs")
    a = ap.parse_args()
    gray, color, fps = bc.load_clip(a.path, fps=a.fps, start_sec=a.start_sec)
    r = estimate_rate(gray, color[0], fps, anchor=a.anchor)
    r.pop("pc1", None)
    print(r)


if __name__ == "__main__":
    main()

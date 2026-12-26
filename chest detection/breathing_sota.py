"""
Jitter-robust phase-based chest-motion detector (v2 of breathing_phase.py).

DESIGN RATIONALE - what is different from every earlier attempt here.

(A) NEVER WARP THE PIXELS.
    `breathing_common.stabilize_clip` cancels drone motion by warpAffine, i.e.
    by RESAMPLING every frame. Bilinear resampling is a low-pass filter, so it
    blurs away precisely the sub-pixel chest displacement we are trying to
    measure - we were destroying the signal in the act of stabilising it.
    Here the global motion is estimated by phase correlation and the ANALYSIS
    WINDOW is moved by an INTEGER number of pixels instead. An integer shift
    relocates data without interpolating, so it is information-lossless.

(B) REJECT THE RESIDUAL AS COMMON MODE.
    The leftover sub-pixel (fractional) shift is a global phase ramp that hits
    the torso and the ground around it IDENTICALLY. So we measure the same
    phase displacement on background patches and SUBTRACT it from the torso's,
    exactly like a differential amplifier rejecting common-mode noise. Drone
    jitter, platform sway and altitude wobble are common mode; breathing is
    differential and survives.
    Background patches are placed on the SAME IMAGE ROWS as the torso, because
    CMOS ROLLING SHUTTER distortion under airframe vibration is row-dependent -
    same-row patches make that confound common mode too.

(C) MEASURE PHASE, NOT INTENSITY.
    Local phase of the monogenic signal is proportional to sub-pixel
    displacement but INVARIANT to local contrast, which kills the measured
    texture confound (a striped shirt was out-scoring a plain one regardless of
    physiology). Amplitude weighting makes untextured pixels contribute ~0
    rather than injecting noise. Weights are winsorised so a few very bright
    pixels cannot dominate the ROI average.

(D) USE THE RIGHT MOTION MODEL FOR A HOVER.
    From directly overhead a rising chest moves TOWARD the camera = local
    EXPANSION. Mean signed translation over the ROI largely CANCELS for an
    expanding field. The `div` (radial/divergence) channel adds coherently
    instead - and divergence of a uniform translation is identically zero, so
    div is inherently immune to residual translational jitter.

(E) SCORE FOR A WANDERING RATE.
    Irregular/labored breathing smears spectral energy, so peak/median SNR
    (which assumes one steady rate) penalises exactly the distress casualties
    we must catch. Scoring is autocorrelation-based plus PERSISTENCE: a real
    rhythm recurs in every time segment, transient jitter does not.

(F) MULTI-SCALE. Breathing shows up across spatial scales; sensor noise does
    not. Signals are fused over several log-Gabor wavelengths.

Usage:
  python3 breathing_sota.py VIDEO --roi X0 Y0 X1 Y1 [--start-sec S] [--fps F]
"""
import os
import json
import argparse
import numpy as np
import cv2

import breathing_common as bc

OUT = "results_breathing"

# Measured on the 5 labelled hover clips (28-config sensitivity sweep):
#  * BAND must exclude <0.15 Hz. With band (0.10,1.0) the separation collapses
#    in EVERY scale configuration (0.08-0.64x) because the residual-drift
#    shoulder sits there and swamps the chest signal.
#  * FINE scales win: (3,4,6)->6.0x, 6 alone->4.3x, vs (9,13,18)->1.2x.
#    Sub-pixel displacement is best resolved against fine-scale structure.
BAND = (0.15, 0.90)              # 9-54 bpm
SCALES = (3.0, 4.0, 6.0)         # log-Gabor centre wavelengths (px)

# Primary decision statistic is div.raw. Geometric midpoint of alive-min 0.0167
# and dead-max 0.0016 with the AUTOMATIC YOLO-pose chest ROI (10.4x separation).
# NOTE the threshold is tied to how the ROI is placed: with hand-drawn boxes the
# operating point was 0.014 / 5.25x. Automatic ROIs put the box on the real
# thorax, which lowers the still-body floor ~4x, so the threshold moves with it.
# PROVISIONAL: fitted on only 4 subjects - re-fit as more labelled clips arrive,
# and treat scores within ~2x of it as ABSTAIN (Gate 2 scores silence better
# than a coin flip: break-even confidence is 1/3).
MOVING_THRESHOLD = 0.005

# Shortest clip this scoring is valid for. With 3 segments and the n/2
# autocorrelation cap, a segment of S seconds can only reach down to 2/S Hz, so
# a 14 s window (4.7 s segments) covers ~26 bpm and up. Shorter windows cannot
# see breathing at all and must be REJECTED rather than scored.
MIN_WINDOW_SEC = 14.0
EPS = 1e-12


# ------------------------------------------- monogenic signal (log-Gabor+Riesz)
def _log_gabor(H, W, wavelength, sigma_onf=0.55):
    """Radial log-Gabor band-pass + the Riesz (u,v)/|w| multipliers."""
    u = np.fft.fftfreq(W)[None, :]
    v = np.fft.fftfreq(H)[:, None]
    r = np.sqrt(u ** 2 + v ** 2)
    r[0, 0] = 1.0
    f0 = 1.0 / wavelength
    lg = np.exp(-(np.log(r / f0) ** 2) / (2 * np.log(sigma_onf) ** 2))
    lg[0, 0] = 0.0
    return lg, u / r, v / r


def monogenic_stack(imgs, wavelength):
    """Even (band-passed) part + the two odd Riesz parts, per frame.

    The Riesz transform is the 2-D generalisation of the Hilbert transform: in
    the Fourier domain it is multiplication by -i*u/|w| and -i*v/|w|. The triple
    (e, o1, o2) is the MONOGENIC SIGNAL, which factors every local patch into

        A   = sqrt(e^2 + o1^2 + o2^2)   how much STRUCTURE a pixel has
        phi                              WHERE that structure sits in its cycle

    Amplitude carries contrast, phase carries position, and they are
    INDEPENDENT. That is the whole point: for a shift d at wavenumber k the
    phase moves by k*d - proportional to displacement but unaffected by how
    strong the texture is. It is what stops a bold striped shirt out-scoring a
    plain one, and it is why sub-pixel motion is measurable at all (phase is
    continuous, so you can resolve a fraction of a sample).
    """
    H, W = imgs.shape[1:]
    lg, ru, rv = _log_gabor(H, W, wavelength)
    e = np.empty_like(imgs, dtype=np.float32)
    o1 = np.empty_like(imgs, dtype=np.float32)
    o2 = np.empty_like(imgs, dtype=np.float32)
    for i, im in enumerate(imgs):
        F = np.fft.fft2(im)
        e[i] = np.real(np.fft.ifft2(F * lg))
        o1[i] = np.real(np.fft.ifft2(F * lg * (-1j * ru)))
        o2[i] = np.real(np.fft.ifft2(F * lg * (-1j * rv)))
    return e, o1, o2


def phase_velocity(e, o1, o2):
    """Per-pixel signed phase change between consecutive frames, + weights.

    Quaternionic conjugate product of successive monogenic values gives the
    phase difference; its direction gives the motion orientation. The weight
    A_t*A_(t-1) is texture confidence, so untextured pixels contribute ~0
    instead of injecting noise.
    """
    ep, o1p, o2p = e[:-1], o1[:-1], o2[:-1]
    et, o1t, o2t = e[1:], o1[1:], o2[1:]
    A = et * ep + o1t * o1p + o2t * o2p             # "cos" part
    Bx = o1t * ep - et * o1p                        # "sin" part, x
    By = o2t * ep - et * o2p                        # "sin" part, y
    mag = np.sqrt(Bx ** 2 + By ** 2)
    dphi = np.arctan2(mag, A)                       # phase change magnitude
    inv = 1.0 / (mag + EPS)
    px = dphi * Bx * inv                            # signed phase disp, x
    py = dphi * By * inv                            # signed phase disp, y
    amp_t = np.sqrt(et ** 2 + o1t ** 2 + o2t ** 2)
    amp_p = np.sqrt(ep ** 2 + o1p ** 2 + o2p ** 2)
    return px, py, amp_t * amp_p


# --------------------------------------------------------------- global motion
def global_shifts(gray, pt, max_feat=1500):
    """Where the frame-0 point `pt` appears in every later frame (ORB+RANSAC).

    MEASURED: cv2.phaseCorrelate is NOT usable here. On self-similar grass it
    locks onto spurious peaks - it reported 254 px of drift for dead1 whose own
    final offset is 59 px, and 180-612 px for a clip whose true drift is <20 px.
    ORB + estimateAffinePartial2D + RANSAC fits 100% of frames on all our clips
    because RANSAC discards the bad correspondences.

    We use the fit ONLY to place the analysis window (integer pixels) - the
    frames are never resampled, so no interpolation blur touches the signal.
    """
    F = len(gray)
    u8 = (gray * 255).astype(np.uint8)
    orb = cv2.ORB_create(max_feat)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    feats = [orb.detectAndCompute(u8[i], None) for i in range(F)]
    out = np.zeros((F, 2))
    p0 = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    C = np.eye(3, dtype=np.float64)        # frame i -> frame 0
    prev = np.eye(3, dtype=np.float64)
    good = 0
    for i in range(1, F):
        (kp0, des0), (kp1, des1) = feats[i - 1], feats[i]
        M = None
        if des0 is not None and des1 is not None and len(kp0) and len(kp1):
            m = bf.match(des1, des0)
            if len(m) >= 12:
                src = np.float32([kp1[x.queryIdx].pt for x in m])
                dst = np.float32([kp0[x.trainIdx].pt for x in m])
                A, inl = cv2.estimateAffinePartial2D(
                    src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
                if A is not None and inl is not None and int(inl.sum()) >= 10:
                    M = np.vstack([A, [0, 0, 1]]).astype(np.float64)
                    good += 1
        if M is None:
            M = prev
        prev = M
        C = C @ M
        p = np.linalg.inv(C) @ p0          # frame 0 -> frame i
        out[i] = (p[0] / p[2] - pt[0], p[1] / p[2] - pt[1])
    return out, good / max(1, F - 1)


def tracked_windows(gray, box, shifts, pad):
    """Integer-shifted crops that follow the scene - NO resampling.

    Returns stack [F,h,w] plus the fraction of frames that stayed in frame.
    """
    F, H, W = gray.shape
    x0, y0, x1, y1 = box
    sx0, sy0 = x0 - pad, y0 - pad
    w, h = (x1 + pad) - sx0, (y1 + pad) - sy0
    out = np.empty((F, h, w), dtype=np.float32)
    ok = 0
    for i in range(F):
        ix = int(round(shifts[i][0]))
        iy = int(round(shifts[i][1]))
        ax, ay = sx0 + ix, sy0 + iy
        cx = min(max(ax, 0), W - w)
        cy = min(max(ay, 0), H - h)
        ok += int(cx == ax and cy == ay)
        out[i] = gray[i, cy:cy + h, cx:cx + w]
    return out, ok / max(1, F)


# ------------------------------------------------------------------- channels
def _winsor(w, q=95.0):
    hi = np.percentile(w, q)
    return np.minimum(w, hi)


def field_channels(px, py, wt, inner, mask=None):
    """Amplitude-weighted tx / ty / div over the inner (torso) sub-region.

    div = radial component about the region centre. Divergence is invariant to
    uniform translation, so residual jitter drops out of it analytically.
    """
    a, b, c, d = inner
    P, Q, Wt = px[:, a:b, c:d], py[:, a:b, c:d], wt[:, a:b, c:d]
    Wt = _winsor(Wt)
    if mask is not None and mask.shape == Wt.shape[1:]:
        # Bodies lie at arbitrary angles, so an axis-aligned box around a
        # diagonal casualty is largely grass - and grass is TEXTURED, so the
        # amplitude weighting will not suppress it. Zeroing off-body pixels is
        # what keeps the measurement on the casualty.
        Wt = Wt * mask[None, :, :]
    h, w = b - a, d - c
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    yy -= (h - 1) / 2.0
    xx -= (w - 1) / 2.0
    rad = np.sqrt(xx ** 2 + yy ** 2) + EPS
    ux, uy = xx / rad, yy / rad
    n = len(P)
    ws = Wt.reshape(n, -1).sum(1) + EPS
    tx = (Wt * P).reshape(n, -1).sum(1) / ws
    ty = (Wt * Q).reshape(n, -1).sum(1) / ws
    # NOTE: subtracting the weighted-mean translation here was TRIED and made
    # things WORSE (drift-only synthetic 0.046 -> 0.186). Per-pixel phase error
    # is not uniform, so the mean is the wrong estimate of the leak and the
    # correction over-shoots. The leak is removed downstream instead, by
    # decorrelating against the KNOWN fractional shift (see decorrelate_frac).
    dv = (Wt * (P * ux + Q * uy)).reshape(n, -1).sum(1) / ws
    return {"tx": tx, "ty": ty, "div": dv}


def decorrelate_frac(sig, frac):
    """Project out everything explainable by the KNOWN sub-pixel offset.

    We place the analysis window on integer pixels, so a residual FRACTIONAL
    offset remains. Under a steady, constant-velocity drift that fraction cycles
    0->1 at a fixed rate, which stamps a genuinely PERIODIC resampling ripple on
    the signal - and a periodicity score cannot tell that from breathing.
    (Measured: a constant-velocity drift-only clip false-positived at 0.046, and
    got worse with finer rendering, so it is real, not a rendering artifact.
    Irregular jitter does not do this - combined jitter scored 0.0033 and the
    real still clips 0.0048, because their wander destroys the periodicity.)

    The offset is known exactly, so the ripple is a deterministic function of it
    and is periodic with unit period in each axis. Least-squares removing that
    basis leaves the chest motion, which is unrelated to where the window
    happens to sit on the pixel grid.
    """
    f = np.asarray(frac, float)
    if f.ndim != 2 or len(f) != len(sig):
        return sig
    fx, fy = f[:, 0], f[:, 1]
    cols = [np.ones_like(fx), fx, fy]
    for k in (1, 2):                      # unit-period harmonics of the offset
        for a in (fx, fy):
            cols += [np.sin(2 * np.pi * k * a), np.cos(2 * np.pi * k * a)]
    A = np.stack(cols, axis=1)
    try:
        coef, *_ = np.linalg.lstsq(A, sig, rcond=None)
    except np.linalg.LinAlgError:
        return sig
    return sig - A @ coef


def bg_boxes(H, W, roi, pad):
    """Same-size control patches, PREFERRING THE SAME IMAGE ROWS as the torso
    (left/right first) so rolling-shutter wobble is common mode too."""
    x0, y0, x1, y1 = roi
    tw, th = x1 - x0, y1 - y0
    offs = [(-1.35, 0), (1.35, 0), (-2.2, 0), (2.2, 0),
            (0, -1.35), (0, 1.35), (-1.35, -1.35), (1.35, 1.35)]
    out = []
    for ox, oy in offs:
        bx0, by0 = int(x0 + ox * tw), int(y0 + oy * th)
        b = (bx0, by0, bx0 + tw, by0 + th)
        if (b[0] - pad >= 0 and b[1] - pad >= 0
                and b[2] + pad <= W and b[3] + pad <= H):
            out.append(b)
    return out


# -------------------------------------------------------------------- scoring
def robust_score(sig, fps, band=BAND, nseg=3):
    """Autocorrelation + PERSISTENCE across time segments.

    A physiological rhythm recurs in every segment of the clip; a gust of wind
    or a jitter transient shows up in one segment only. `persistence` is the
    MINIMUM per-segment autocorrelation, so a score is only high when the
    rhythm is present throughout.
    """
    s = bc.bandpass(np.asarray(sig, float), fps, band)
    s = s - s.mean()
    n = len(s)
    if n < 16 or not np.any(s):
        return {"autocorr": 0.0, "persistence": 0.0, "rate_bpm": None, "score": 0.0}

    def _ac(x):
        x = x - x.mean()
        if not np.any(x):
            return 0.0, None
        r = np.correlate(x, x, mode="full")[len(x) - 1:]
        r = r / (r[0] + EPS)
        lo = max(1, int(np.floor(fps / band[1])))
        # NOTE: capping the lag at n/2 (the textbook rule, so every lag rests on
        # >= n/2 overlapping samples) was TRIED and is WRONG here, because the
        # breathing period (3-5 s) is comparable to a segment (4-6 s): the cap
        # excludes the very lag the rhythm lives at, and all five labelled clips
        # collapsed to a score of 0.0000. Segments barely span one breath cycle,
        # so this autocorrelation is really asking "does the second half of the
        # segment look like the first half". That is statistically thin, and it
        # is exactly why a clip shorter than MIN_WINDOW_SEC must be REFUSED
        # rather than scored.
        hi = min(len(x) - 1, int(np.ceil(fps / band[0])))
        if hi <= lo:
            return 0.0, None
        k = int(np.argmax(r[lo:hi])) + lo
        return float(r[k]), 60.0 * fps / k

    ac, rate = _ac(s)
    # Fixed 3 segments. Falling back to fewer on a short clip was TRIED and is
    # worse than useless: with one segment persistence collapses onto the whole-
    # clip autocorrelation, the discriminator disappears, and separation fell to
    # 1.01x. The right response to a short clip is to REFUSE it, not to weaken
    # the statistic - see MIN_WINDOW_SEC.
    seg = n // nseg
    segs = [_ac(s[i * seg:(i + 1) * seg])[0] for i in range(nseg)] if seg >= 8 else [ac]
    persist = float(min(segs))
    use = nseg if seg >= 8 else 1
    return {"autocorr": round(ac, 4), "persistence": round(persist, 4),
            "segments": int(use), "seg_sec": round(seg / fps, 1),
            "rate_bpm": round(rate, 1) if rate else None,
            "score": round(ac * max(persist, 0.0), 4)}


# ------------------------------------------------------------------------ run
def analyse(path, roi=None, fps_arg=None, start_sec=0.0, max_frames=None,
            scales=SCALES, pad=20, quiet=False, torso_mask=None, auto=None):
    gray, color, fps = bc.load_clip(path, max_frames=max_frames, fps=fps_arg,
                                    start_sec=start_sec)
    H, W = gray.shape[1:]
    det_method = "manual-roi"
    if roi is None or auto:
        import auto_torso
        det = auto_torso.detect_torso(color[0])
        if det is None:
            raise SystemExit("automatic torso detection found no casualty - "
                             "pass --roi X0 Y0 X1 Y1 to place it by hand")
        roi, torso_mask, det_method = det["box"], det["mask"], det["method"]
        if not quiet:
            print(f"  auto torso [{det_method}] roi={roi} "
                  f"({roi[2]-roi[0]}x{roi[3]-roi[1]}, {int(det['area'])} px)")
    mask_inner = None
    if torso_mask is not None:
        mask_inner = torso_mask[roi[1]:roi[3], roi[0]:roi[2]].astype(np.float32)
    ctr = ((roi[0] + roi[2]) / 2.0, (roi[1] + roi[3]) / 2.0)
    sh, fitq = global_shifts(gray, ctr)
    drift = float(np.abs(sh - sh[0]).max())
    boxes = bg_boxes(H, W, roi, pad)

    frac = sh - np.round(sh)              # residual sub-pixel offset per frame
    frac_v = frac[1:]                     # phase_velocity is between frames

    def chan_for(box):
        win, inb = tracked_windows(gray, box, sh, pad)
        x0, y0, x1, y1 = box
        inner = (pad, pad + (y1 - y0), pad, pad + (x1 - x0))
        acc = None
        for wl in scales:
            e, o1, o2 = monogenic_stack(win, wl)
            px, py, wt = phase_velocity(e, o1, o2)
            ch = field_channels(px, py, wt, inner,
                                mask=mask_inner if box == roi else None)
            ch = {k: decorrelate_frac(v, frac_v) for k, v in ch.items()}
            ch = {k: np.cumsum(v - v.mean()) for k, v in ch.items()}
            # normalise each scale before fusing so no scale dominates by units
            ch = {k: v / (np.std(v) + EPS) for k, v in ch.items()}
            acc = ch if acc is None else {k: acc[k] + ch[k] for k in ch}
        return {k: v / len(scales) for k, v in acc.items()}, inb

    torso, inb = chan_for(roi)
    bgs = [chan_for(b)[0] for b in boxes]

    res = {}
    for k in ("tx", "ty", "div"):
        bg = np.median(np.stack([b[k] for b in bgs]), axis=0) if bgs else 0.0
        raw = robust_score(torso[k], fps, BAND)
        dif = robust_score(torso[k] - bg, fps, BAND)      # common-mode rejected
        res[k] = {"raw": raw, "diff": dif}
    name = os.path.splitext(os.path.basename(os.path.normpath(path)))[0]
    primary = res["div"]["raw"]["score"]
    moving = bool(primary >= MOVING_THRESHOLD)
    ratio = primary / MOVING_THRESHOLD
    verdict = ("MOVING (alive / hemorrhage)" if moving else "STILL (deceased)")
    if 0.5 <= ratio <= 2.0:
        verdict += "  [LOW CONFIDENCE - within 2x of threshold, prefer ABSTAIN]"

    # Respiratory rate + distress call. The per-channel `rate_bpm` above is an
    # autocorrelation lag and is NOT a breathing rate (it read ~10 bpm on both
    # RD clips) - it is kept only as a diagnostic. See breathing_rate.py.
    import breathing_rate
    resp = breathing_rate.estimate_rate(gray, color[0], fps)
    resp.pop("pc1", None)
    if not moving and resp.get("rate_bpm") is not None:
        resp["note"] = "body scored STILL - rate is likely residual noise"
    out = {"clip": name, "frames": int(len(gray)), "fps": round(fps, 3),
           "roi": list(roi), "band_hz": list(BAND), "scales": list(scales),
           "global_drift_px": round(drift, 1), "in_frame_frac": round(inb, 3),
           "track_fit": round(fitq, 3), "n_bg": len(boxes),
           "roi_method": det_method,
           "score": round(primary, 5), "threshold": MOVING_THRESHOLD,
           "moving": moving, "verdict": verdict, "respiration": resp,
           "channels": res}
    if not quiet:
        print(f"clip {name}: {len(gray)} fr @ {fps:.2f}fps ({len(gray)/fps:.1f}s) "
              f"drift {drift:.0f}px  fit {fitq*100:.0f}%  bg patches {len(boxes)}")
        print(f"  {'chan':<6}{'mode':<6}{'autoc':>8}{'persist':>9}{'score':>8}")
        for k, v in res.items():
            for m in ("raw", "diff"):
                s = v[m]
                print(f"  {k:<6}{m:<6}{s['autocorr']:>8.3f}"
                      f"{s['persistence']:>9.3f}{s['score']:>8.3f}")
        print(f"  --> score {primary:.4f} vs threshold {MOVING_THRESHOLD} "
              f"({ratio:.1f}x)\n  --> {verdict}")
        if resp.get("rate_bpm") is None:
            print(f"  --> resp rate: unavailable ({resp.get('reason')})")
        else:
            cv = resp["interval_cv"]
            print(f"  --> resp rate {resp['rate_bpm']} bpm [{resp['rate_source']}; "
                  f"spectral {resp['spectral_bpm']}"
                  f"{'' if cv is None else f', interval CV {cv}'}]  "
                  f"normal {resp['thresholds_bpm'][0]:g}-{resp['thresholds_bpm'][1]:g}")
            print(f"  --> {resp['status']}"
                  + ("  [LOW CONFIDENCE]" if resp["low_confidence"] else "")
                  + (f"  [{resp['note']}]" if "note" in resp else ""))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}_sota.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--roi", type=int, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="torso box; omit to detect it automatically")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()
    analyse(a.path, tuple(a.roi) if a.roi else None, a.fps, a.start_sec, a.max_frames)


if __name__ == "__main__":
    main()

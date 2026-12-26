"""What the chest measurement saw, for the debug page. Debug-only: nothing in pipeline/ imports this.

The pipeline is NOT touched. After the verdict (so the run's timing is unaffected) debug_run.py calls
`build()`, which re-runs the real `ChestRecorder.result()` once more on the frames the recorder still holds,
with three temporary probes attached to read what it computes internally:

  * `br.estimate_rate`          -> the keypoints and frame rate it was given
  * `scipy.signal.find_peaks`   -> the breathing signal (PC1) and the peaks / troughs it counted
  * `np.linalg.svd`             -> the band-passed block motion, for the motion amplitude per third

Probes are removed afterwards, and the re-run's rate is compared with the pipeline's own as a check.
The geometry (leg anchor, torso crop) and the spectrum are re-derived with the same formulas as
`estimate_rate`, for drawing only.
"""
import numpy as np
import cv2

from pipeline import config as C
from pipeline import chest as chest_mod
from pipeline.chest import casualty_keypoints
from pipeline.pose import SKELETON

KEY = {5: "L shoulder", 6: "R shoulder", 11: "L hip", 12: "R hip", 13: "L knee", 14: "R knee", 15: "L ankle", 16: "R ankle"}
PAIRS = (("shoulders", 5, 6), ("hips", 11, 12), ("knees", 13, 14))
GREEN, AMBER, RED, MAGENTA, CYAN, YELLOW, WHITE = (80, 200, 80), (0, 170, 255), (60, 60, 230), (255, 0, 255), (255, 220, 0), (0, 230, 255), (255, 255, 255)


class Probe:
    """Temporarily wraps three functions to record what a ChestRecorder.result() call computes, then undoes it."""

    def __init__(self):
        self.fps = self.kp = self.X = None
        self.peak_calls = []

    def __enter__(self):
        import scipy.signal as ss
        self._ss, self._br, self._bl = ss, chest_mod.br, chest_mod.bl
        self._fp, self._svd, self._er = ss.find_peaks, np.linalg.svd, chest_mod.br.estimate_rate
        self._erl = chest_mod.bl.estimate_rate
        me = self

        def probe(real):                           # the seated and the lying measurement alike
            def estimate_rate(gray, color0, fps, kp=None, *a, **k):
                me.fps, me.kp = fps, (None if kp is None else np.array(kp, np.float64))
                return real(gray, color0, fps, kp, *a, **k)
            return estimate_rate
        estimate_rate = probe(self._er)

        def find_peaks(x, *a, **k):
            out = me._fp(x, *a, **k)
            me.peak_calls.append((np.array(x), np.array(out[0])))
            return out

        def svd(a, *args, **k):
            if getattr(a, "ndim", 0) == 2 and a.shape[0] >= 8:
                me.X = np.array(a)
            return me._svd(a, *args, **k)
        chest_mod.br.estimate_rate, ss.find_peaks, np.linalg.svd = estimate_rate, find_peaks, svd
        chest_mod.bl.estimate_rate = probe(self._erl)
        return self

    def __exit__(self, *exc):
        self._br.estimate_rate, self._ss.find_peaks, np.linalg.svd = self._er, self._fp, self._svd
        self._bl.estimate_rate = self._erl


def joint_rows(kp):
    return [{"name": n, "x": round(float(kp[i, 0])), "y": round(float(kp[i, 1])), "conf": round(float(kp[i, 2]), 2),
             "ok": bool(kp[i, 2] >= C.KP_CONF)} for i, n in KEY.items()]


def pair_status(kp):
    """For each pair the gate (casualty_keypoints) needs: one side visible is enough; the other is then borrowed."""
    out = []
    for name, a, b in PAIRS:
        va, vb = kp[a, 2] >= C.KP_CONF, kp[b, 2] >= C.KP_CONF
        out.append({"name": name, "ok": bool(va or vb), "borrowed": bool(va != vb), "both": bool(va and vb)})
    return out


def geometry(kp, shape):
    """Leg anchor, torso line and flow crop, with the same formulas as estimate_rate (drawing only)."""
    H, W = shape[:2]
    sh, hp = kp[[5, 6], :2].mean(0), kp[[11, 12], :2].mean(0)
    L = float(np.linalg.norm(sh - hp))
    legs = [hp]
    for idx in ((13, 14), (15, 16)):
        if float(kp[list(idx), 2].min()) < 0.3:
            break
        legs.append(kp[list(idx), :2].mean(0))
    centre, half = hp + 0.55 * (sh - hp), int(0.75 * L)
    crop = [int(max(0, centre[0] - half)), int(max(0, centre[1] - half)), int(min(W, centre[0] + half)), int(min(H, centre[1] + half))]
    return {"hip": hp.tolist(), "shoulder": sh.tolist(), "L": L, "legs": [p.tolist() for p in legs], "crop": crop}


def draw(frame, kp, box, geom=None, title=""):
    """The full frame with the pose on it: joints coloured by confidence, the joints the chest code needs labelled,
    and (when known) the leg anchor, the torso line and the crop the flow was measured in."""
    im = frame.copy()
    H, W = im.shape[:2]
    t = max(2, round(W / 640))                                    # line width that survives the downscale
    if geom:
        ov = im.copy()
        pts = np.array([[int(x), int(y)] for x, y in geom["legs"]], np.int32)
        cv2.polylines(ov, [pts], False, YELLOW, int(max(6, 0.35 * geom["L"])))
        im = cv2.addWeighted(ov, 0.35, im, 0.65, 0)
        x0, y0, x1, y1 = geom["crop"]
        cv2.rectangle(im, (x0, y0), (x1, y1), CYAN, t)
        cv2.line(im, tuple(int(v) for v in geom["hip"]), tuple(int(v) for v in geom["shoulder"]), CYAN, t)
    if box is not None:
        x0, y0, x1, y1 = [int(v) for v in box]
        cv2.rectangle(im, (x0, y0), (x1, y1), WHITE, t)
    for a, b in SKELETON:
        ca, cb = kp[a, 2], kp[b, 2]
        if min(ca, cb) >= C.KP_CONF:
            cv2.line(im, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), MAGENTA, t)
        elif min(ca, cb) >= 0.15:
            cv2.line(im, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), (150, 150, 150), 1)
    for i in range(17):
        c = kp[i, 2]
        col = GREEN if c >= C.KP_CONF else AMBER if c >= 0.15 else RED
        cv2.circle(im, (int(kp[i, 0]), int(kp[i, 1])), 4 * t if i in KEY else 2 * t, col, -1)
        if i in KEY:
            cv2.putText(im, f"{KEY[i]} {c:.2f}", (int(kp[i, 0]) + 8 * t, int(kp[i, 1]) - 4 * t),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 0, 0), 3 * t // 2 + 1)
            cv2.putText(im, f"{KEY[i]} {c:.2f}", (int(kp[i, 0]) + 8 * t, int(kp[i, 1]) - 4 * t),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, col, t // 2 + 1)
    cv2.rectangle(im, (0, 0), (W, 30 * t // 2 + 12), (0, 0, 0), -1)
    cv2.putText(im, title, (10, 22 * t // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t / 1.5, WHITE, max(1, t // 2))
    if W > 1280:
        im = cv2.resize(im, (1280, round(H * 1280 / W)), interpolation=cv2.INTER_AREA)
    return im


def spectrum(pc, fps):
    """Power against breaths/min across the band, normalised to its peak, thinned to ~120 points (as estimate_rate)."""
    band = chest_mod.br.BAND
    F = len(pc)
    nf = max(8192, 1 << int(np.ceil(np.log2(F * 8))))
    fr = np.fft.rfftfreq(nf, 1.0 / fps)
    P = np.abs(np.fft.rfft(np.asarray(pc) * np.hanning(F), nf)) ** 2
    k = np.flatnonzero((fr >= band[0]) & (fr <= band[1]))
    sel = k[np.linspace(0, len(k) - 1, min(120, len(k))).astype(int)]
    return {"bpm": [round(float(60 * fr[i]), 2) for i in sel], "p": [round(float(P[i] / P[k].max()), 4) for i in sel],
            "peak_bpm": round(float(60 * fr[k][np.argmax(P[k])]), 1)}


def motion_thirds(X):
    half = X.shape[1] // 2

    def p90(seg):
        return float(np.percentile(np.sqrt(seg[:, :half].std(0) ** 2 + seg[:, half:].std(0) ** 2), 90))
    return [round(p90(s), 2) for s in np.array_split(X, 3)] if len(X) >= 9 else [round(p90(X), 2)]


def build(rec, sample, ev_chest, out, n_clip_s=None):
    """The chest section of the debug trace, plus images written to out/img. `rec` is the pipeline's ChestRecorder,
    `sample` the Sample it was started from, `ev_chest` the chest result the pipeline recorded in its report."""
    if ev_chest is None:
        return {"ran": False, "why": "The chest measurement was never needed: the verdict was reached before it."}
    times = list(rec._times)
    span = (times[-1] - times[0]) if len(times) > 1 else 0.0
    res = {"ran": True,
           "window": {"frames": len(rec._frames), "span_s": round(span, 2), "fps": round((len(times) - 1) / span, 2) if span > 0 else None,
                      "start_s": round(times[0], 2) if times else None, "end_s": round(times[-1], 2) if times else None,
                      "target_s": rec.seconds, "need_full_s": C.CHEST_FULL_WINDOW_S, "need_min_s": rec.min_s,
                      "indicative": bool(ev_chest.get("indicative")), "clip_s": n_clip_s},
           "posture": ev_chest.get("posture"),
           "thresholds": {"kp_conf": C.KP_CONF, "moving_px": ev_chest.get("moving_px_needed", C.CHEST_MOVING_PX),
                          "rapid_bpm": C.RESP_DISTRESS_BPM},
           "result": {k: ev_chest.get(k) for k in ("valid", "moving", "rapid", "rate_bpm", "rate_source", "spectral_bpm",
                                                   "motion_px", "motion_p90_px", "interval_cv", "keypoints_from", "reason",
                                                   "window_s", "indicative")}}
    d = ev_chest.get("detail") or {}
    res["result"].update(method=d.get("method"), legs_stab_fit=d.get("legs_stab_fit"), moved_s=ev_chest.get("moved_s"),
                         measured_s=ev_chest.get("measured_s"), still_from_s=d.get("still_from_s"),
                         count_bpm=d.get("count_bpm"), count_support=d.get("count_support"),
                         peak_share=d.get("peak_share"), low_confidence=d.get("low_confidence"), stab_fit=d.get("stab_fit"),
                         pc1_var=d.get("pc1_var"))
    # 1) the gate: what casualty_keypoints() judged, on the sample frame the chest recorder was started from
    lying = ev_chest.get("posture") == "lying"            # the lying measurement needs no knees, and has its own layout
    kp = np.array(sample.person.kp, np.float64)
    gate_ok = casualty_keypoints(sample.person, knees=not lying) is not None
    res["gate"] = {"clip_t": round(sample.t, 2), "passed": gate_ok, "rows": joint_rows(kp), "pairs": pair_status(kp), "image": "img/chest_gate.jpg"}
    cv2.imwrite(str(out / "img" / "chest_gate.jpg"),
                draw(sample.frame, kp, sample.person.box, None, f"what the chest gate judged (clip {sample.t:.1f} s): "
                     + ("PASSED" if gate_ok else "FAILED: shoulders and hips needed" if lying
                        else "FAILED: shoulders, hips and knees all needed")), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # 2) the signal, only when the rate was actually measured (the probe also hands back the keypoints it was given)
    used_kp, res["signal"] = None, None
    if gate_ok and span >= rec.min_s:
        # With the chest in its own process (GATE2_CHEST_PROCESS=1) the probes cannot see the worker's maths and the
        # worker has already dropped this casualty: re-measure the kept frames in THIS process instead (post-verdict,
        # debug only), with the same tracker class, so the card shows the signal and the re-run can be checked.
        remote = isinstance(rec._tracker, chest_mod.chest_worker.RemoteTracker)
        real_process = chest_mod.CHEST_PROCESS
        if remote:
            shape = rec._first.shape[:2]
            local = (chest_mod.bl.LyingRateTracker(rec._kp_used, shape, rec._box) if rec.posture == chest_mod.LYING
                     else chest_mod.br.RateTracker(rec._kp_used, shape))
            for g in rec._frames:
                local.add(g)
            rec._tracker, chest_mod.CHEST_PROCESS = local, False
        try:
            with Probe() as pr:
                again = rec.result()
        finally:
            chest_mod.CHEST_PROCESS = real_process
        res["recheck_matches_pipeline"] = bool(again.get("rate_bpm") == ev_chest.get("rate_bpm")
                                               and again.get("motion_p90_px") == ev_chest.get("motion_p90_px"))
        used_kp = pr.kp
        if len(pr.peak_calls) >= 2 and pr.fps:
            # the LAST peak search is the one the rate came from: after a cut (the still stretch only) or a
            # ground re-measure it is not the first one. offset_s = where that stretch starts in the window.
            up, down = pr.peak_calls[-2], pr.peak_calls[-1]
            pc = up[0]
            res["signal"] = {"pc1": [round(float(v), 4) for v in pc], "fps": round(float(pr.fps), 3),
                             "offset_s": float((ev_chest.get("detail") or {}).get("still_from_s") or 0.0),
                             "peaks": {"up": [int(i) for i in up[1]], "down": [int(i) for i in down[1]]},
                             "spectrum": spectrum(pc, pr.fps),
                             "motion_thirds": motion_thirds(pr.X) if pr.X is not None and d.get("method") == "pose-legs" else None}
    # 3) the first recorded frame: where the measurement itself puts its leg anchor and torso crop
    first = rec._first
    if first is not None and rec.pose is not None:
        p = rec._redetect()
        kp2 = np.array(p.kp, np.float64)
        g = geometry(used_kp, first.shape) if used_kp is not None and not lying else None   # seated layout only
        res["first"] = {"clip_t": round(times[0], 2) if times else None, "rows": joint_rows(kp2), "pairs": pair_status(kp2),
                        "redetected": p is not rec.person, "used": used_kp is not None, "geometry": g, "image": "img/chest_first.jpg"}
        cv2.imwrite(str(out / "img" / "chest_first.jpg"),
                    draw(first, kp2, p.box, g, f"first recorded frame (clip {times[0]:.1f} s)"
                         + ("" if used_kp is not None else ": NOT USED, the measurement stopped before this")), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return res

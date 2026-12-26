"""Breathing rate from a parked rover, using `chest detection/breathing_rate.py`.

This replaces the earlier rover mode of the drone detector (breathing_sota's
tn / ta / div channels, rate = median of their autocorrelation lags). That
rate was not a breathing rate: on the labelled clips it read akrd (RD) 10.2,
aksitrd (RD) ~13 and aknormsit (normal) ~12 bpm. Reading a period off the
autocorrelation of an integrated signal slides to the longest allowed lag, so
everything landed near the bottom of the band.

breathing_rate instead:
  * stabilises on the casualty's LEGS (hip -> knee -> ankle keypoints), which
    lie at the body's own depth and do not breathe - a background fit has
    parallax on a ground-level camera;
  * measures DIS optical flow from the first frame on the stabilised torso,
    in 16x16 blocks, and takes the first principal component;
  * counts breaths: rate = 60 / median breath-to-breath interval (spectral
    peak as fallback when fewer than 3 intervals are found).

Measured through this module (yolo26n keypoints, 15 fps), counted rate:
    akrd 30.0 (RD), aksitrd 26.5 (RD), aknormsit 17.3 (normal).
(With yolov8x keypoints in the standalone tool: 30.0 / 37.5 / 16.4.)
Rapid = rate > RESP_DISTRESS_BPM (config). PROVISIONAL - one subject.

The keypoints come from the pipeline's own pose model, so no second pose model
is loaded. Frames are kept WHOLE (grey, thinned to CHEST_FPS: ~470 MB for 15 s
of 1080p). A crop around the first-frame body box was tried and is wrong: the
handheld aknormsit clip pans ~290 px, the casualty slid out of the crop and the
normal-breathing rate went 17.3 -> 20.0 bpm, next to the threshold. Measured
at 30 / 15 / 10 fps the rates agree within 0.6 bpm, so 15 fps costs nothing.

ChestRecorder measures each frame as it is recorded (breathing_rate.RateTracker,
5-15 ms a frame on an M4 - the same numbers as estimate_rate on the whole
window), so the measurement is finished when the window is (or soon after, on
a slower CPU: it runs on its own thread and never makes the recording drop a
frame).

TWO MEASUREMENTS, chosen by the posture. The window starts recording before
the posture is known (when YOLO has the casualty); set_posture() - called the
moment the VLM names it - hands every frame recorded so far, then each new
one, to the seated measurement (breathing_rate, above) or the lying one
(breathing_lying: motion across the body relative to the blocks around the
torso, at a 1280 px working size; legs -> ground stabilisation; its own
threshold - see that module and config LYING_*).

    python -m pipeline.chest VIDEO [--start-sec S] [--seconds N] [--posture lying]
"""
import argparse
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from .config import (CHEST_FPS, CHEST_PROCESS, CHEST_FULL_WINDOW_S, CHEST_MAX_MOTION_PX, CHEST_MIN_STAB_FIT,
                     CHEST_MOVING_PX, CHEST_WINDOW_S,
                     KP_CONF, LYING_LEG_LOCK, LYING_MAX_MOTION_PX, LYING_MIN_STAB_FIT, LYING_MOVING_PX,
                     RESP_DISTRESS_BPM)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chest detection"))
import breathing_rate as br  # noqa: E402
import breathing_lying as bl  # noqa: E402

from . import chest_worker  # noqa: E402
from .pose import LYING, SITTING, pick_target  # noqa: E402

PAIRS = ((5, 6), (11, 12), (13, 14), (15, 16))   # shoulders, hips, knees, ankles


def casualty_keypoints(person, knees=True):
    """Keypoints with a hidden side borrowing the visible one, or None.

    Side-on, the far shoulder/hip/knee is often occluded and YOLO's guess for
    it is poor; the near one is a better estimate of the midpoint. breathing_rate
    needs shoulders, hips and knees (the legs are its stabilisation anchor);
    breathing_lying (knees=False) only shoulders and hips (it anchors on the ground)."""
    kp = np.array(person.kp, np.float64)
    vis = kp[:, 2] >= KP_CONF
    for a, b in PAIRS:
        if vis[a] != vis[b]:
            src, dst = (a, b) if vis[a] else (b, a)
            kp[dst] = kp[src]
    for a, b in PAIRS[:3 if knees else 2]:
        if not (vis[a] or vis[b]):
            return None
    return kp


class ChestRecorder:
    """Records the chest window and measures the breathing AS IT RECORDS, on
    threads of its own (one keeps the frames, one measures them) with its own
    reader of the feed (Feed.tap), so the
    window and its measurement run alongside the posture reads, the stand-up
    test and the VLM checks. result() then only waits for whatever of the
    window is left and does the last step (estimate_rate with the tracker);
    it can be called again - scripts/debug_chest.py re-runs it. cancel() stops
    the recording when the casualty has been decided without it (standing, a
    bleeding human...).

    from_t (files only) reads the clip from that time instead of from now, and
    min_s lowers the shortest accepted window - together they let a short test
    clip be measured whole. Windows under CHEST_FULL_WINDOW_S are marked
    "indicative".

    pose: the pipeline's PoseModel. When given, the casualty is re-detected on
    the FIRST RECORDED frame, because breathing_rate places its leg anchor and
    torso from frame-0 keypoints and `person` may come from another moment.

    The window is recorded even when the chest cannot be measured (no shoulder,
    hip and knee keypoints): frames() hands it to the whole-body motion
    fallback (motion.py).
    Measured: with --short-clip the seated branch re-reads aknormsit from 0 s
    using keypoints from after the stand-up test; the handheld camera had
    panned ~290 px by then and the normal clip read 31.6 bpm (RD) instead of
    17.5. `person` is only the fallback.

    posture: SITTING (the default) or LYING picks the measurement now; None
    records without measuring until set_posture() - the triage passes None and
    calls set_posture() the moment the VLM names the posture, and every frame
    recorded until then is measured first (none is lost).
    """

    def __init__(self, feed, person, shape, name="chest", out_dir=None,
                 seconds=CHEST_WINDOW_S, from_t=None, min_s=None, pose=None, posture=SITTING,
                 on_recorded=None):
        self.feed, self.name, self.out_dir, self.seconds = feed, name, out_dir, seconds
        self.from_t = from_t
        self.min_s = CHEST_FULL_WINDOW_S if min_s is None else min_s
        self.person, self.pose = person, pose
        self.posture, self.kp = None, None   # set_posture()
        self._on_recorded = on_recorded       # called once the window is recorded (or cancelled)
        self._stop = threading.Event()
        self._cond = threading.Condition()   # a frame was recorded / the recording ended
        self._frames, self._times, self._first = [], [], None
        self._box, self._tracker, self._kp_used, self._kp_src = None, None, None, None
        self._recorded, self._cut, self._error = False, False, None
        self._frames_in = feed.tap(seconds, from_t)       # where the window starts: now
        self._threads = [threading.Thread(target=self._record, daemon=True),
                         threading.Thread(target=self._measure, daemon=True)]
        for th in self._threads:
            th.start()
        if posture is not None:
            self.set_posture(posture)

    def set_posture(self, posture):
        """LYING -> the lying measurement, anything else -> the seated one. The
        measuring thread then works through the frames recorded so far and
        carries on with the new ones. Only the first call counts."""
        with self._cond:
            if self.posture is not None:
                return
            lying = posture == LYING
            self.kp = casualty_keypoints(self.person, knees=not lying)
            self.posture = LYING if lying else SITTING
            self._cond.notify_all()

    @property
    def recorded(self):
        """Frames kept so far."""
        return len(self._frames)

    def _record(self):
        """Keep the window's frames (grey, CHEST_FPS). Nothing slow happens here,
        so a live feed's tap never overflows whatever the measurement does."""
        step = max(1, round(self.feed.fps / CHEST_FPS))
        try:
            for i, (t, frame) in enumerate(self._frames_in):
                if self._stop.is_set():
                    self._cut = True              # cancelled before the window was full
                    return
                if i % step:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                with self._cond:
                    if self._first is None:
                        self._first = frame.copy()
                    self._frames.append(gray)
                    self._times.append(t)
                    self._cond.notify_all()
        except Exception as e:                    # re-raised by result()
            self._error = e
        finally:
            self._frames_in.close()
            with self._cond:
                self._recorded = True
                self._cond.notify_all()
            if self._on_recorded is not None:
                self._on_recorded()

    def _measure(self):
        """The breathing measurement, frame by frame as they are kept (5-15 ms a
        frame on an M4). On a thread of its own: slower than the frames come in
        (an Orin's CPU), it falls behind and finishes after the window, but it
        loses no frame. It waits for the posture first (set_posture), then
        catches up on the frames recorded meanwhile."""
        with self._cond:
            self._cond.wait_for(lambda: self.posture is not None or self._stop.is_set())
        if self.kp is None or self._stop.is_set():    # result() says why
            return
        try:
            done = 0
            while not self._stop.is_set():
                with self._cond:
                    self._cond.wait_for(lambda: len(self._frames) > done or self._recorded
                                        or self._stop.is_set())
                    new, last = self._frames[done:], self._recorded
                if new and self._tracker is None:
                    self._start_measuring()
                for g in new:
                    if self._stop.is_set():
                        return
                    self._tracker.add(g)
                done += len(new)
                if last:
                    return
        except Exception as e:                    # re-raised by result()
            self._error = self._error or e

    def _start_measuring(self):
        """At the first kept frame: the casualty's keypoints there, and the
        breathing measurement that every later frame is added to."""
        lying = self.posture == LYING
        kp, self._kp_src, box = self.kp, "assess-frame", self.person.box
        if self.pose is not None:
            p = self._redetect()
            box = p.box
            k = casualty_keypoints(p, knees=not lying) if p is not self.person else None
            if k is not None:
                kp, self._kp_src = k, "first-recorded-frame"
        self._kp_used, self._box = kp, box
        shape = self._first.shape[:2]
        if CHEST_PROCESS:                         # the same trackers, in the chest worker process
            self._tracker = chest_worker.RemoteTracker(lying, kp, shape, box)
        else:
            self._tracker = bl.LyingRateTracker(kp, shape, box) if lying else br.RateTracker(kp, shape)

    def cancel(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for th in self._threads:
            th.join()
        if self._tracker is not None and hasattr(self._tracker, "close"):
            self._tracker.close()                 # the worker forgets this casualty

    def _redetect(self):
        """The casualty on the first recorded frame (falls back to `person`)."""
        if self.pose is not None and self._first is not None:
            p = pick_target(self.pose(self._first), self._first.shape, self.person)
            if p is not None:
                return p
        return self.person

    def frames(self, seconds=None):
        """(grey frames, fps, casualty box in frame 0) once the window - or its
        first `seconds` - has been recorded, or None if that is too short to use."""
        def enough():
            return (self._recorded or self._stop.is_set() or
                    (seconds is not None and len(self._times) > 1
                     and self._times[-1] - self._times[0] >= seconds))
        with self._cond:
            self._cond.wait_for(enough)
            frames, times = list(self._frames), list(self._times)
        if seconds is not None and times:
            k = sum(t - times[0] < seconds for t in times)
            frames, times = frames[:k], times[:k]
        n = len(frames)
        span = times[-1] - times[0] if n > 1 else 0.0
        if span <= 0:
            return None
        if self._box is None:
            self._box = self._redetect().box
        return np.stack(frames), (n - 1) / span, self._box

    def _ground(self, fps):
        """The lying measurement stabilised on the ground, over every kept frame."""
        if CHEST_PROCESS:
            return chest_worker.ground(fps, self._kp_used, self._box)
        return bl.estimate_rate(self._frames, self._first, fps, kp=self._kp_used, box=self._box, anchor="ground")

    def result(self):
        """The measurement, once the window has been recorded. A chest worker that failed makes it
        "unknown", like any other chest that could not be measured."""
        try:
            return self._result()
        except chest_worker.ChestWorkerError as e:
            return {"valid": False, "rapid": False, "moving": None, "posture": self.posture,
                    "reason": f"chest measurement failed ({e})"}

    def _result(self):
        if self.posture is None:         # nobody named the posture: the seated measurement, as before
            self.set_posture(SITTING)
        lying = self.posture == LYING
        if self.kp is None:              # no need to wait for the window
            return {"valid": False, "rapid": False, "moving": None, "posture": self.posture,
                    "reason": "shoulder and hip keypoints are needed" if lying else
                              "shoulder, hip and knee keypoints are needed "
                              "(the legs anchor the stabilisation)"}
        for th in self._threads:
            th.join()
        if self._error is not None:
            raise self._error
        if self._cut:
            return {"valid": False, "rapid": False, "moving": None, "posture": self.posture, "reason": "cancelled"}
        n = len(self._frames)
        span = self._times[-1] - self._times[0] if n > 1 else 0.0
        if span < self.min_s:
            return {"valid": False, "rapid": False, "moving": None, "posture": self.posture,
                    "reason": f"only {span:.1f} s of video; the measurement needs "
                              f"{self.min_s:.0f} s"}
        fps = (n - 1) / span
        if lying:
            r = bl.estimate_rate(self._frames, self._first, fps, kp=self._kp_used, box=self._box,
                                 tracker=self._tracker)   # every frame is in already
            legs_failed = r.get("motion_p90_px") is None and not r.get("moved")
            if r.get("method") == "lying-legs" and (legs_failed or r.get("stab_fit", 0.0) < LYING_LEG_LOCK):
                # The casualty moved its legs (or they could not be tracked): measure the
                # kept frames again, stabilised on the ground around the body instead.
                # Not when the legs held and the casualty moved an arm over its torso
                # ("moved"), or the spectrum showed no rhythm: the ground would not help,
                # and on the mannequin clips' moving camera it reads still bodies as moving.
                legs_fit = r.get("stab_fit")
                r = self._ground(fps)
                r["legs_stab_fit"] = legs_fit
            moving_px, max_px, min_fit = LYING_MOVING_PX, LYING_MAX_MOTION_PX, LYING_MIN_STAB_FIT
        else:
            r = br.estimate_rate(self._frames, self._first, fps, kp=self._kp_used,
                                 tracker=self._tracker)   # every frame is in already
            moving_px, max_px, min_fit = CHEST_MOVING_PX, CHEST_MAX_MOTION_PX, CHEST_MIN_STAB_FIT
            if r.get("stab_fit", 1.0) < CHEST_MIN_STAB_FIT:
                # Legs folded or hidden: the seated stabilisation lost them. Measure the kept
                # frames again as the lying casualty does, stabilised on the ground around the
                # body, with that measurement's thresholds. PROVISIONAL: tried on two seated clips.
                legs_fit = r.get("stab_fit")
                r = self._ground(fps)
                r["legs_stab_fit"] = legs_fit
                moving_px, max_px, min_fit = LYING_MOVING_PX, LYING_MAX_MOTION_PX, LYING_MIN_STAB_FIT
        r["keypoints_from"] = self._kp_src
        r.pop("pc1", None)
        rate = r.get("rate_bpm")
        valid = rate is not None and not r.get("low_confidence", True)
        # moving: True / False when measured, None when it could not be. A still
        # chest still yields a "rate" from noise, so rapid needs movement too.
        # motion_p90_px, not motion_px: on still mannequins the max-loading
        # block was often garbage flow (2.9 px on one), the 90th percentile not.
        # Lying, it is the motion ACROSS the body relative to the blocks around
        # the torso (breathing_lying), against its own threshold.
        motion = r.get("motion_p90_px")
        moving = None if motion is None else bool(motion >= moving_px)
        stab = r.get("stab_fit")
        shaken = (stab is not None and stab < min_fit) or (motion is not None and motion > max_px)
        if shaken:                                       # not breathing: the casualty or the camera moved
            valid = moving = None
        out = {"valid": bool(valid), "rapid": bool(valid and moving and rate > RESP_DISTRESS_BPM),
               "moving": moving, "motion_px": motion, "motion_max_px": r.get("motion_px"),
               "moving_px_needed": moving_px, "posture": self.posture,
               "rate_bpm": rate, "rate_source": r.get("rate_source"),
               "spectral_bpm": r.get("spectral_bpm"),
               "interval_cv": r.get("interval_cv"),
               "indicative": bool(min(span, r.get("measured_s") or span) < CHEST_FULL_WINDOW_S),
               "window_s": round(span, 1), "fps": round(fps, 2), "frames": n,
               "moved_s": r.get("bursts_s") or None, "measured_s": r.get("measured_s"),
               "detail": r}
        if shaken:
            anchor = "ground around the body" if r.get("method") == "lying-ground" else "legs"
            out["reason"] = (f"window unreliable: {anchor} tracked in {stab:.0%} of frames (needs {min_fit:.0%}), "
                             f"motion {motion} px (limit {max_px:g})")
        elif rate is None:
            out["reason"] = r.get("reason")
        elif not valid:
            out["reason"] = "no dominant breathing rhythm (low confidence)"
        if self.out_dir is not None:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(self.out_dir) / f"{self.name}_resp.json", "w") as fh:
                json.dump(out, fh, indent=2)
        return out


def main():
    ap = argparse.ArgumentParser(description="Rover breathing-rate measurement on a clip")
    ap.add_argument("video")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=CHEST_WINDOW_S)
    ap.add_argument("--min-s", type=float, default=None,
                    help=f"shortest window accepted (default {CHEST_FULL_WINDOW_S:g} s)")
    ap.add_argument("--posture", choices=(SITTING, LYING), default=SITTING,
                    help="which measurement: seated (breathing_rate) or lying (breathing_lying)")
    a = ap.parse_args()
    from .feed import Feed
    from .pose import PoseModel
    feed = Feed(a.video, a.start_sec)
    _, frame = feed.read()
    pose = PoseModel()
    person = pick_target(pose(frame), frame.shape)
    if person is None:
        raise SystemExit("no person in the first frame")
    r = ChestRecorder(feed, person, frame.shape, Path(a.video).stem, seconds=a.seconds,
                      from_t=None if feed.live else a.start_sec, min_s=a.min_s,
                      pose=pose, posture=a.posture).result()
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()

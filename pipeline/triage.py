"""Gate 2 first-pass triage of one casualty from the rover's video feed.

  posture (Qwen3.5-4B on 2-3 frames of the casualty YOLO tracks over ~2 s;
           config.POSTURE_SOURCE = "rules" reads it from YOLO keypoints instead)
    standing                                  -> Non-Urgent / Ambulatory
    tripod, all fours, or hands curled inward -> Urgent / Airway (resp. distress)
    lying or sitting: spoken "stand up"; stands within ~8 s (STAND_WAIT_S) -> Ambulatory
      lying, human      blood (VLM)                 -> Urgent / Hemorrhage
                        breathing above threshold   -> Urgent / Airway
                        otherwise                   -> Non-Urgent / Stationary
      lying, mannequin  no chest movement           -> Deceased
                        blood + chest movement      -> Urgent / Hemorrhage
                        breathing above threshold   -> Urgent / Airway
                        otherwise (normal breathing)-> Non-Urgent / Stationary
      sitting, human    breathing above threshold   -> Urgent / Airway
                        a lot of blood (VLM)        -> Urgent / Hemorrhage
                        otherwise                   -> Non-Urgent / Stationary
      sitting, mannequin (propped against a wall, car...)
                        no chest movement           -> Deceased
                        breathing above threshold   -> Urgent / Airway
                        blood (VLM)                 -> Urgent / Hemorrhage
                        otherwise                   -> Non-Urgent / Stationary

"No chest movement" includes a chest that could not be measured; for a
mannequin that is the likely case, so it reads Deceased - unless the whole-body
motion fallback (RAFT, motion.py) sees the body visibly moving, which counts as
chest movement (MOTION_FALLBACK).

Gate 2 accepts one report per casualty and it cannot be revised, so each
casualty gets exactly one decision. If no casualty is seen there is no report:
a wrong report costs half a correct one, so a guess is worse than silence.
With --audio, one prompt does the stand-up command AND asks about injuries; the
mic starts the moment it ends and records for as long as the stand-up watch plus
a chest window, so the robot never talks while recording (pipeline/audio.py). Audio is for humans
only: wheeze / gasp / snore count as rapid breathing (Airway), and a human is Deceased only
when chest, breathing sounds, speech and RAFT all positively show no life. A mannequin is
Deceased when its chest and RAFT whole-body motion both show no life (or could not be measured).

Everything runs at once, and the first answers that decide the category win:
  * the chest window (15 s) starts recording on its own thread the moment YOLO
    has the casualty - while the VLM reads the posture. The moment the VLM
    names it, every frame recorded so far and each new one go to that
    posture's chest measurement: lying -> breathing_lying (motion across the
    body, legs -> ground stabilisation, its own threshold), sitting ->
    breathing_rate. Standing / tripod /
    all fours / curled are reported at once and the chest window is dropped;
  * lying or seated: the VLM checks mannequin and blood while the stand-up
    prompt plays (the mic, with --audio, starts when it ends), and RAFT starts
    as soon as the VLM says mannequin. By the end of the stand-up test the
    chest window is usually measured already;
  * a bleeding human lying down is reported without waiting for the chest.
Whatever is still running when the report goes out is cancelled.
"""
import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from .audio import AudioRecorder, warm as warm_audio
from . import chest_worker
from .chest import ChestRecorder
from .motion import RaftMotion
from .pose import (ALL_FOURS, CURLED, LYING, SITTING, SKELETON, STANDING, TRIPOD, UNKNOWN, Person,
                   PoseModel, classify, pick_target, vote)
from .vlm import VLM, blood_crop, body_crop, head_crop, posture_crop
from .voice import Prompt

HEMORRHAGE, AIRWAY, AMBULATORY, STATIONARY, DECEASED = (
    "severe_hemorrhage", "respiratory_distress", "ambulatory", "stationary", "deceased")
LABELS = {HEMORRHAGE: "Urgent / Hemorrhage", AIRWAY: "Urgent / Airway",
          AMBULATORY: "Non-Urgent / Ambulatory", STATIONARY: "Non-Urgent / Stationary",
          DECEASED: "Deceased"}


def decide_lying(mannequin, blood, chest):
    """Category for a lying casualty that did not stand up. chest=None means
    'not measured yet'; returns None if the answer depends on it."""
    bleeding = blood[C.LYING_BLOOD]                     # "severe" unless config says "any"
    if not mannequin and bleeding:
        return HEMORRHAGE                               # bleeding human
    if chest is None:
        return None
    if mannequin:
        if not chest.get("moving"):                     # still, or not measurable
            return DECEASED
        if bleeding:                                    # mannequin + a lot of blood + chest movement
            return HEMORRHAGE
    return AIRWAY if chest["rapid"] else STATIONARY


def decide_sitting(mannequin, blood, chest):
    """Category for a seated casualty (incl. propped up) that did not stand up."""
    if mannequin and not chest.get("moving"):
        return DECEASED
    if chest["rapid"]:
        return AIRWAY
    if blood["severe"]:                                  # a lot of blood, human or mannequin
        return HEMORRHAGE
    return STATIONARY


def life_summary(chest, ev):
    """Per source: "present" (it shows life), "absent" (usable, shows none), "unknown"
    (its gate failed) or "not run". `chest` is the chest result BEFORE audio / RAFT
    were folded in. Also names the first source that rules Deceased out, in the order
    the cascade asks: chest, breathing sounds, speech, body motion (RAFT)."""
    state = {True: "present", False: "absent", None: "unknown"}
    a = ev.get("audio")
    usable = bool(a and a.get("tested"))
    life = {"chest": state[chest.get("moving")],
            "breathing_sounds": ("present" if a.get("vocal") or a.get("distress") else "absent") if usable
            else ("unknown" if a else "not run"),
            "speech": ("present" if a.get("speech") else "absent") if usable else ("unknown" if a else "not run"),
            "body_motion": state[ev["motion_fallback"].get("moving")] if "motion_fallback" in ev else "not run"}
    life["ruled_out_by"] = next((k for k in ("chest", "breathing_sounds", "speech", "body_motion")
                                 if life[k] == "present"), None)
    return life


def human_deceased(life):
    """A HUMAN is called Deceased only on positive evidence: respiration absent, a usable
    recording with no breathing sounds and no speech, and no body motion. Respiration is read
    from the chest; when the chest is not visible / unusable ("unknown"), RAFT whole-body motion
    must have been measured and be still instead. "unknown" everywhere never makes a human
    Deceased (a mannequin's does): a living person with nothing measurable must not be written off."""
    respiration_absent = life["chest"] == "absent" or (life["chest"] == "unknown"
                                                       and life["body_motion"] == "absent")
    return (respiration_absent and life["breathing_sounds"] == "absent"
            and life["speech"] == "absent" and life["body_motion"] != "present")


@dataclass
class Sample:
    t: float
    frame: np.ndarray
    person: Person
    posture: str | None             # None: not read yet (POSTURE_SOURCE "vlm")
    raw: str = ""                   # the VLM's reply


def _quality(s):
    """Keyframe score: sharp (rover vibration blurs) and confidently posed."""
    x0, y0, x1, y1 = s.person.box.astype(int)
    crop = s.frame[max(0, y0):y1, max(0, x0):x1]
    if not crop.size:
        return 0.0
    sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    return float(sharp) * float(np.mean(s.person.kp[:, 2]))


def _spread(samples, k):
    """Up to k samples: the best keyframe of each of k equal runs of samples."""
    runs = [r for r in np.array_split(np.arange(len(samples)), k) if len(r)]
    return [max((samples[i] for i in r), key=_quality) for r in runs]


def annotate(frame, person, text):
    im = frame.copy()
    x0, y0, x1, y1 = person.box.astype(int)
    cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 0), 2)
    kp = person.kp
    for a, b in SKELETON:
        if min(kp[a, 2], kp[b, 2]) >= C.KP_CONF:
            cv2.line(im, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)),
                     (255, 0, 255), 2)
    cv2.putText(im, text, (x0, max(24, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 255), 2)
    return im


def _log(cid, msg):
    print(f"[{cid}] {msg}", flush=True)


class _Capture:
    """The events of one casualty, for whoever drives the rover: on_event(name, casualty, seconds, info) with
        capture_start  the assessment begins: the rover must be parked and still from here;
        capture_done   the camera is no longer needed (below): the rover can drive on;
        report         the report has been written (info = the report).
    seconds counts from capture_start. capture_done fires once:
      * at once when the posture decides alone (standing, tripod, all fours, curled) or no casualty was seen:
        the frames the VLM reads were captured before;
      * for a lying or seated casualty when the stand-up watch has seen its last frame AND the chest window has
        been recorded (or cancelled): from then on only frames already in memory are used."""

    def __init__(self, cb, t0, ev, cid):
        self.cb, self.t0, self.ev, self.cid = cb, t0, ev, cid
        self.lock, self.fired = threading.Lock(), False
        self.decided = None                          # None until the posture is known: "alone" or "down"
        self.watch = self.chest = False

    def mark(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)
            ready = not self.fired and (self.decided == "alone" or
                                        (self.decided == "down" and self.watch and self.chest))
            self.fired = self.fired or ready
        if ready:
            t = round(time.monotonic() - self.t0, 1)
            self.ev["capture_done_s"] = t
            _log(self.cid, f"capture done at {t:.1f} s: no more camera frames are needed, the rover can "
                           "move on; only processing is left and the report follows")
            self.emit("capture_done")

    def emit(self, name, info=None):
        if self.cb is None:
            return
        try:
            self.cb(name, self.cid, round(time.monotonic() - self.t0, 1), info or {})
        except Exception as e:                       # a broken listener must not stop a triage
            _log(self.cid, f"WARNING: the {name} event handler failed: {e!r}")


class Gate2Triage:
    """Models load once; call assess() for each casualty as the rover reaches it.

    The VLM, the chest window and RAFT look at the casualty at the same time;
    each answer is used as soon as it decides the category and whatever is
    still running is then cancelled (module docstring)."""

    _rec = None             # the chest window of the casualty being assessed
    _raft = None            # (Future, stop Event): its whole-body motion check
    _arec = None            # its audio recording (--audio)
    _prompt = None          # the stand-up prompt being spoken
    _standing = None        # Future of its stand-up watch (_stand_watch): True / False / None (cancelled)
    _stand_stop = None      # Event that stops that watch
    _cap = None             # the _Capture of the casualty being assessed

    def __init__(self, out_dir="runs", speak_cmd=None, mute=False,
                 short_clip=False, save_frames=False, audio=None):
        """short_clip: recorded test clips under ~20 s - the chest is measured
        over the whole clip and windows down to SHORT_CLIP_MIN_S are accepted
        (as "indicative"). save_frames: write every extracted frame, annotated,
        to runs/<id>/frames/. audio: "pico" or an 8-channel wav (replay) to record
        / read casualty audio beside the chest window; None = no audio."""
        self.pose = PoseModel()
        self.vlm = VLM()
        self.motion = RaftMotion()          # RAFT loads on first use
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="raft")
        self.out_dir = Path(out_dir)
        self.speak_cmd, self.mute = speak_cmd, mute
        self.short_clip, self.save_frames = short_clip, save_frames
        self.audio = audio
        if C.CHEST_PROCESS:
            chest_worker.get()          # the chest worker starts now (it imports its libraries in the background)
        if audio:
            warm_audio()                # load the audio models now, not at the first casualty
        self._frames_dir = None

    # ------------------------------------------------------------ watching
    def _watch(self, feed, seconds, prev=None, stop=None):
        """YOLO samples of the casualty at POSE_RATE_HZ over the next `seconds`
        of feed. With POSTURE_SOURCE "rules" each gets its posture from the
        keypoints here; with "vlm" it stays None until _read() asks the VLM.
        stop(samples, t0, t) is checked on every sampled frame."""
        rules = C.POSTURE_SOURCE == "rules"
        step = max(1, round(feed.fps / C.POSE_RATE_HZ))
        samples, t0 = [], None
        for i, (t, frame) in enumerate(feed.frames_for(seconds)):
            t0 = t if t0 is None else t0
            if i % step:
                continue
            person = pick_target(self.pose(frame), frame.shape, prev)
            label = "no-person" if person is None else classify(person)[0] if rules else None
            if person is not None:
                prev = person
                samples.append(Sample(t, frame, person, label))
            if self._frames_dir is not None:
                tag = label or "tracked"
                im = annotate(frame, person, tag) if person is not None else frame
                cv2.imwrite(str(self._frames_dir / f"{t:07.2f}s_{tag}.jpg"), im)
            if stop and stop(samples, t0, t):
                break
        return samples

    def _read(self, s):
        """The VLM's posture for sample s (asked once; "none" counts as unknown)."""
        if s.posture is None:
            word, s.raw = self.vlm.posture(posture_crop(s.frame, s.person))
            s.posture = UNKNOWN if word in ("none", UNKNOWN) else word
            if self._frames_dir is not None:
                cv2.imwrite(str(self._frames_dir / f"{s.t:07.2f}s_vlm_{s.posture}.jpg"),
                            annotate(s.frame, s.person, f"VLM: {s.posture}"))
        return s.posture

    def _posture(self, feed, found=None, after_window=None):
        """(samples behind the vote, vote). YOLO tracks the casualty for
        POSE_WINDOW_S, then found(samples) (it starts the chest window) and
        after_window(samples) (it starts the stand-up prompt) are called before
        the VLM reads: the frames are already taken, so the casualty rising to
        the prompt cannot change the posture they show. "rules" votes every
        sample; "vlm" reads the best frame of each third of that window, all at
        once on the server's slots."""
        def enough(samples, t0, t):
            ok = [s for s in samples if s.posture != UNKNOWN]
            return len(ok) >= C.POSE_MIN_SAMPLES and ok[-1].t - ok[0].t >= C.POSE_WINDOW_S
        feed.flush()
        samples = self._watch(feed, C.POSE_MAX_WAIT_S, stop=enough)
        if samples and found is not None:
            found(samples)
        if samples and after_window is not None:
            after_window(samples)
        if C.POSTURE_SOURCE == "rules":
            return samples, vote([s.posture for s in samples])
        asked = _spread(samples, C.POSE_VLM_FRAMES)
        with ThreadPoolExecutor(max(1, len(asked))) as ex:
            list(ex.map(self._read, asked))
        return asked, vote([s.posture for s in asked])

    # ------------------------------------------------- running alongside
    def _start_chest(self, feed, samples, cid):
        """The chest window starts as soon as YOLO has the casualty, before the
        posture is known: it records on its own thread through the VLM reads,
        the stand-up test and the mannequin/blood checks, is measured by the
        lying or seated chest measurement once the VLM names the posture
        (_chest_posture), and is cancelled if the posture alone decides. From
        now on the casualty as YOLO saw it last; with --short-clip from the
        start of the clip, on the casualty as YOLO first saw it."""
        short = self.short_clip and not feed.live
        s = samples[0] if short else samples[-1]
        self._rec = self._chest(feed, s, cid)
        _log(cid, f"chest window: {C.CHEST_WINDOW_S:.0f} s from {feed.start if short else s.t:.1f} s, "
                  "recording alongside the posture and stand-up checks")

    def _chest(self, feed, s, cid):
        """A chest window on sample s's casualty: from now, or with --short-clip
        from the start of the clip. It records only, until _chest_posture."""
        short = self.short_clip and not feed.live
        return ChestRecorder(feed, s.person, s.frame.shape, f"{cid}_chest", self._dir(cid),
                             from_t=feed.start if short else None,
                             min_s=C.SHORT_CLIP_MIN_S if short else None,
                             pose=self.pose, posture=None,
                             on_recorded=lambda: self._capture_mark(chest=True))

    def _chest_posture(self, posture, cid):
        """The VLM has named the posture: the frames recorded so far, then the new
        ones, go to the lying or the seated chest measurement."""
        if self._rec is None or posture not in (LYING, SITTING):
            return
        self._rec.set_posture(posture)
        _log(cid, f"chest: {posture} -> {'lying (breathing_lying)' if posture == LYING else 'seated (breathing_rate)'}"
                  f" measurement, {self._rec.recorded} frames recorded so far handed to it")

    def _capture_mark(self, **kw):
        if self._cap is not None:
            self._cap.mark(**kw)

    def _start_prompt(self, feed, samples, ev, cid):
        """Speak the stand-up command now, right after the posture frames were taken, so the
        wait for the casualty overlaps the VLM reads and checks. With --audio the mic is readied
        first and starts the moment the prompt has played. The stand-up watch starts on a thread
        of its own the moment the prompt ends (_stand_watch), not when the posture reads are
        done. Cancelled (_cancel_prompt) when the posture alone decides the casualty."""
        self._arec = self._audio_start()
        text = C.AUDIO_STAND_PROMPT if self._arec else C.STAND_PROMPT
        _log(cid, f'saying: "{text}"')
        self._prompt = Prompt(text, self.speak_cmd, self.mute,
                              on_done=self._arec.go if self._arec else None)
        self._stand_stop, self._standing = threading.Event(), Future()

        def run(prompt, prev, stop, fut):
            try:
                fut.set_result(self._stand_watch(feed, prompt, prev, stop, ev, cid))
            except BaseException as e:             # raised where the result is asked for
                fut.set_exception(e)
        threading.Thread(target=run, args=(self._prompt, samples[-1].person, self._stand_stop, self._standing),
                         daemon=True, name="stand-watch").start()

    def _cancel_prompt(self):
        if self._stand_stop is not None:
            self._stand_stop.set()                 # the watch has nothing left to decide
        if self._prompt is not None:
            self._prompt.cancel()
            self._prompt = None
        if self._arec is not None:
            self._arec.cancel()
            self._arec = None

    def _start_raft(self, cid):
        """The VLM said mannequin: RAFT starts now, alongside the blood check,
        the stand-up test and the chest measurement. Its answer counts only if
        the chest shows no movement. (Humans never need it, and running it
        for them would slow the VLM, which shares the GPU.)"""
        if C.MOTION_FALLBACK and self._raft is None and self._rec is not None:
            stop = threading.Event()
            self._raft = (self._pool.submit(self._raft_job, self._rec, stop), stop)
            _log(cid, "whole-body motion (RAFT) started alongside the VLM checks")

    def _raft_job(self, rec, stop):
        """RAFT on the first RAFT_WINDOW_S of the chest window."""
        got = rec.frames(C.RAFT_WINDOW_S)
        if stop.is_set():
            return {"moving": None, "reason": "cancelled"}
        if got is None:
            return {"moving": None, "reason": "no recorded window"}
        return self.motion.score(*got, stop=stop)

    def _stop_side_jobs(self):
        """Cancel what is still running for the casualty just decided."""
        if self._raft is not None:
            self._raft[1].set()
            self._raft = None
        if self._rec is not None:
            self._rec.cancel()
            self._rec = None
        if self._arec is not None:
            self._arec.cancel()             # no-op once the recording is over
            self._arec = None
        if self._stand_stop is not None:
            self._stand_stop.set()          # a stand-up watch still running stops at its next frame

    # ------------------------------------------------------------ branches
    def _measure(self, rec, ev, cid):
        t0 = time.monotonic()
        ev["chest"] = c = rec.result()
        waited = time.monotonic() - t0
        note = c.get("reason") or "; ".join(
            ([f"casualty moved at {c['moved_s']} s, measured the still {c.get('measured_s')} s"]
             if c.get("moved_s") else []) +
            (["indicative: under 14 s measured"] if c.get("indicative") else []))
        moving = {True: "moving", False: "NOT moving", None: "movement unknown"}[c.get("moving")]
        # A still chest still yields a "rate" (from noise); say that it is not used.
        rate = (f"{c.get('rate_bpm')} breaths/min" if c.get("moving") else
                f"rate {c.get('rate_bpm')} not used - no movement to breathe with" if c.get("moving") is False else
                f"rate {c.get('rate_bpm')} not used")
        _log(cid, f"chest ({c.get('posture')}) {moving} ({c.get('motion_px')} px, "
                  f"needs >= {c.get('moving_px_needed', C.CHEST_MOVING_PX)}), "
                  f"{rate}, valid {c['valid']}" + (f" ({note})" if note else "")
                  + f" - waited {waited:.1f} s for it")
        return c

    def _audio_start(self):
        """Get the mic ready (the Pico loads while the prompt plays); the prompt
        calls go() the moment it has played. None: audio off."""
        return AudioRecorder(self.audio) if self.audio else None

    def _audio(self, arec, c, ev, cid):
        """Humans only. Fold the casualty's sounds into the chest result c: wheeze / gasp /
        snore count as rapid breathing (Airway); speech or any vocalisation marks the casualty
        alive. Silence changes nothing by itself - an unconscious casualty is silent too."""
        if arec is None:
            return c
        ev["audio"] = a = arec.result()
        if not a["tested"]:
            _log(cid, f"audio not tested: {a['reason']}")
            return c
        _log(cid, f"audio: speech {a['speech']} ({a.get('transcript', '')!r}), vocal {a['vocal']}, "
                  f"distress sounds {a['distress']} ({a.get('distress_windows')} windows), "
                  f"input {a.get('input')}, analysis {a.get('timing_s')}")
        if a["alive"] and not c.get("moving"):
            src = "breathing_sounds" if a["vocal"] or a["distress"] else "speech"
            c = dict(c, moving=True, moving_source=src)
        if a["distress"]:
            c = dict(c, rapid=True, rapid_source="audio")
        return c

    def _life(self, rec, arec, mannequin, c0, ev, cid):
        """The life cascade. Returns (chest result with whatever showed life folded in,
        True when a HUMAN is Deceased; a mannequin's Deceased still comes from decide_*).
        Mannequin: chest, then RAFT - it neither speaks nor makes breathing sounds, so audio is
        not checked. Human: chest, then audio (breathing sounds -> Airway, speech), then RAFT."""
        c = c0 if mannequin else self._audio(arec, c0, ev, cid)
        usable_audio = not mannequin and bool((ev.get("audio") or {}).get("tested"))
        c = self._motion_fallback(rec, mannequin or usable_audio, c, ev, cid)
        ev["life"] = life = life_summary(c0, ev)
        _log(cid, f"life evidence: {life}")
        return c, (not mannequin and human_deceased(life))

    def _motion_fallback(self, rec, mannequin, c, ev, cid):
        """A casualty is Deceased only if nothing moves. When the chest did not show movement
        (still, or not measurable) and no sound showed life, RAFT checks the whole body - the
        check started when the VLM said mannequin, or now (a human); visibly moving counts as
        moving. One-sided: it never takes "moving" away. `mannequin` is True for a mannequin,
        and for a human whose audio was usable (without audio a human can never be called
        Deceased, so RAFT would be wasted)."""
        if not (C.MOTION_FALLBACK and mannequin) or c.get("moving"):
            return c
        t0 = time.monotonic()
        m = (self._raft[0].result() if self._raft is not None
             else self._raft_job(rec, threading.Event()))
        waited = time.monotonic() - t0
        ev["motion_fallback"] = m
        if "score" in m:
            _log(cid, f"whole-body motion (RAFT) {m['score']} - "
                      f"{'MOVING' if m['moving'] else 'not visibly moving'} "
                      f"(>= {m['threshold']} counts) - waited {waited:.1f} s for it")
        else:
            _log(cid, f"whole-body motion (RAFT) not measured: {m.get('reason')}")
        if m.get("moving"):
            c = dict(c, moving=True, moving_source="raft")
        return c

    def _chest_result(self, mannequin, ev, cid):
        """The chest window's answer (recording since YOLO found the casualty) through
        the life cascade: (chest result, True when a HUMAN is Deceased)."""
        c0 = self._measure(self._rec, ev, cid)
        return self._life(self._rec, self._arec, mannequin, c0, ev, cid)

    def _down(self, feed, key, ev, cid):
        """A lying or seated casualty: (stood up?, mannequin?, blood). The prompt
        has been playing since the posture frames were taken (_start_prompt).
        The VLM checks mannequin and blood on the posture keyframe in a worker
        while this thread waits for the casualty and watches (the stand-up
        test); the blood check is skipped if the casualty stands."""
        abort, got = threading.Event(), {}

        def checks():
            got["mannequin"] = self._is_mannequin(key, ev, cid)
            if got["mannequin"]:
                if self._arec:
                    self._arec.cancel()         # no audio check for mannequins: free the mic
                self._start_raft(cid)
            if not abort.is_set():
                got["blood"] = self._blood(key, ev, cid)
        with ThreadPoolExecutor(1, thread_name_prefix="checks") as pool:
            job = pool.submit(checks)           # the VLM works while the casualty gets time to stand
            stood = self._stand_test(feed, self._prompt, key, ev, cid)
            if stood:
                abort.set()                     # skip what has not started
                return True, None, None
            job.result()
        return False, got["mannequin"], got["blood"]

    def _stand_test(self, feed, prompt, key, ev, cid):
        """Has the casualty stood up? The watch has been running on its own thread since the
        prompt ended (_stand_watch); this waits for its answer."""
        return bool(self._standing.result())

    def _stand_watch(self, feed, prompt, prev, stop, ev, cid):
        """The stand-up watch: starts the moment `prompt` has played - whatever the posture
        reads are doing - watches STAND_WAIT_S, then asks whether the casualty stood. None when
        `stop` was set (the casualty was decided without it)."""
        t0 = time.monotonic()
        prompt.wait()
        if stop.is_set():
            return None
        # Live, the casualty already had the prompt's duration to react; a
        # file did not advance while it played, so it gets that time back.
        feed.flush()
        window = C.STAND_WAIT_S + (0.0 if feed.live else prompt.duration)

        def stood(samples):
            run = 0
            for s in reversed(samples):
                if s.posture != STANDING:
                    break
                run += 1
            return run >= C.STAND_MIN_SAMPLES
        if C.POSTURE_SOURCE == "rules":
            samples = self._watch(feed, window, prev=prev, stop=lambda s, t0, t: stop.is_set() or stood(s))
            self._capture_mark(watch=True)
            ok, seen = stood(samples), [s.posture for s in samples]
        else:
            samples = self._watch(feed, window, prev=prev, stop=lambda s, t0, t: stop.is_set())
            self._capture_mark(watch=True)          # the last frame of the watch is in
            if stop.is_set():
                return None
            ok, asked = self._stood_vlm(samples)
            seen = [(round(s.t, 2), s.posture) for s in asked]
        ev["stand_test"] = {"stood": ok, "prompt_s": round(prompt.duration, 1), "postures": seen}
        _log(cid, f"stand-up test ({window:.1f} s of video): "
                  f"{'stood up' if ok else 'did not stand'} ({time.monotonic() - t0:.1f} s)")
        return ok

    def _stood_vlm(self, samples):
        """(stood?, samples asked). At the end of the window the VLM must read
        the newest frame AND one at least STAND_VLM_GAP_S older as standing;
        the second is only asked when the first says standing."""
        if not samples:
            return False, []
        last = samples[-1]
        if self._read(last) != STANDING:
            return False, [last]
        older = [s for s in samples if s.t <= last.t - C.STAND_VLM_GAP_S]
        if not older:
            return False, [last]
        return self._read(older[-1]) == STANDING, [older[-1], last]

    def _is_mannequin(self, s, ev, cid):
        t0 = time.monotonic()
        p = self.vlm.p_mannequin(body_crop(s.frame, s.person), head_crop(s.frame, s.person))
        ev["mannequin_p"] = round(p, 3)
        _log(cid, f"P(mannequin) = {p:.2f} ({time.monotonic() - t0:.1f} s)")
        return p >= C.MANNEQUIN_P

    def _blood(self, s, ev, cid):
        t0 = time.monotonic()
        ev["blood"] = b = self.vlm.blood(blood_crop(s.frame, s.person))
        _log(cid, f"blood regions {b['regions']} pooling {b['pooling']} "
                  f"({time.monotonic() - t0:.1f} s)")
        return b

    def _lying(self, feed, key, ev, cid):
        stood, mannequin, b = self._down(feed, key, ev, cid)
        if stood:
            return AMBULATORY
        early = decide_lying(mannequin, b, None)    # a bleeding human: no need to wait
        if early is not None:
            return early
        c, dead = self._chest_result(mannequin, ev, cid)
        return DECEASED if dead else decide_lying(mannequin, b, c)

    def _sitting(self, feed, key, ev, cid):
        stood, mannequin, b = self._down(feed, key, ev, cid)
        if stood:
            return AMBULATORY
        c, dead = self._chest_result(mannequin, ev, cid)
        return DECEASED if dead else decide_sitting(mannequin, b, c)

    # ------------------------------------------------------------- assess
    def assess(self, feed, casualty_id, location=None, on_event=None):
        """Triage one casualty; writes runs/<id>/report.json (+ images). on_event(name, casualty, seconds, info)
        is called for capture_start (now: the rover must be parked and still), capture_done (the last camera
        frame the case needs has been captured: the rover can drive on, the report follows a moment later; also
        in evidence.capture_done_s and the log) and report (info = the report)."""
        cid = str(casualty_id)
        t_wall, ev = time.monotonic(), {}
        self._cap = _Capture(on_event, t_wall, ev, cid)
        _log(cid, "capture start: the rover must stay parked and still until capture done")
        self._cap.emit("capture_start")
        self._frames_dir = None
        if self.save_frames:
            self._frames_dir = self._dir(cid) / "frames"
            self._frames_dir.mkdir(exist_ok=True)
        try:
            t_pose = time.monotonic()
            samples, (posture, share, counts) = self._posture(
                feed, found=lambda s: self._start_chest(feed, s, cid),
                after_window=lambda s: self._start_prompt(feed, s, ev, cid))
            ev["posture"] = {"label": posture, "share": round(share, 2), "votes": dict(counts),
                             "source": C.POSTURE_SOURCE}
            if C.POSTURE_SOURCE != "rules":
                ev["posture"]["answers"] = [(round(s.t, 2), s.raw) for s in samples]
            _log(cid, f"posture {posture} ({dict(counts)}, {C.POSTURE_SOURCE}, "
                      f"{time.monotonic() - t_pose:.1f} s)")
            self._chest_posture(posture, cid)
            if posture not in (LYING, SITTING):
                self._cancel_prompt()           # decided by the posture alone: no stand-up test
            self._capture_mark(decided="down" if posture in (LYING, SITTING) else "alone")
            if posture == UNKNOWN:
                return self._report(cid, location, None, None, ev, t_wall,
                                    reason=f"no casualty seen in {C.POSE_MAX_WAIT_S:.0f} s")
            key = max((s for s in samples if s.posture == posture), key=_quality)
            if posture in (TRIPOD, ALL_FOURS, CURLED):
                category = AIRWAY
            elif posture == STANDING:
                category = AMBULATORY
            elif posture == LYING:
                category = self._lying(feed, key, ev, cid)
            else:
                category = self._sitting(feed, key, ev, cid)
            return self._report(cid, location, category, key, ev, t_wall)
        finally:
            self._stop_side_jobs()

    def _dir(self, cid):
        d = self.out_dir / cid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _report(self, cid, location, category, key, ev, t_wall, reason=None):
        d = self._dir(cid)
        rep = {"casualty_id": cid, "location": location, "triage": category,
               "triage_label": LABELS.get(category), "reported": category is not None,
               "reason": reason, "elapsed_s": round(time.monotonic() - t_wall, 1),
               "evidence": ev}
        if key is not None:
            cv2.imwrite(str(d / "image.jpg"), key.frame)
            cv2.imwrite(str(d / "annotated.jpg"),
                        annotate(key.frame, key.person, f"{cid}: {LABELS[category]}"))
            rep["image"] = str(d / "image.jpg")
        (d / "report.json").write_text(json.dumps(rep, indent=2, default=str))
        _log(cid, f"=> {rep['triage_label'] or 'NO REPORT'}  ({rep['elapsed_s']} s)")
        if self._cap is not None:
            self._cap.mark(decided="alone")             # the report is out: no frame is needed any more (no-op if it fired)
            self._cap.emit("report", {k: rep.get(k) for k in ("triage", "triage_label", "reason", "elapsed_s")})
        return rep

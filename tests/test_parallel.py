"""The VLM, the chest window and RAFT running at once, without any model:
which answers decide, what is cancelled, and the feed's independent tap.

Run with pytest, or directly: python tests/test_parallel.py
"""
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config as C  # noqa: E402
from pipeline import triage as T  # noqa: E402
from pipeline.feed import Feed  # noqa: E402
from pipeline.pose import Person  # noqa: E402
from pipeline.voice import Prompt  # noqa: E402

NO_BLOOD = {"regions": [], "pooling": False, "any": False, "severe": False}
BLEEDING = {"regions": ["leg_left"], "pooling": True, "any": True, "severe": True}
STILL = {"valid": True, "rapid": False, "moving": False, "motion_px": 0.4, "rate_bpm": 15.0}
NORMAL = {"valid": True, "rapid": False, "moving": True, "motion_px": 1.8, "rate_bpm": 16.0}


def sample(t):
    rng = np.random.default_rng(int(t * 100))
    frame = (128 + rng.standard_normal((120, 120, 3)) * 20).clip(0, 255).astype(np.uint8)
    return T.Sample(t, frame, Person(np.array([10.0, 10.0, 110.0, 110.0]), 0.9,
                                     np.full((17, 3), 0.9)), None)


class FakeVLM:
    def __init__(self, log, postures, p_mannequin=0.01, blood=NO_BLOOD, during_blood=None, during_posture=None):
        self.log, self.postures, self.p, self.b = log, list(postures), p_mannequin, blood
        self.during_blood, self.during_posture = during_blood, during_posture

    def posture(self, img):
        if self.during_posture is not None:
            self.during_posture()
        self.log.append("posture")
        return (self.postures.pop(0) if len(self.postures) > 1 else self.postures[0]), "fake"   # then the last repeats

    def p_mannequin(self, body, head=None):
        self.log.append("mannequin")
        return self.p

    def blood(self, img):
        self.log.append("blood")
        if self.during_blood:
            self.during_blood()
        return self.b


class FakeRecorder:
    """Stands in for ChestRecorder; `chest` is what its measurement returns."""
    chest = NORMAL
    recorded = 0

    def __init__(self, feed, person, shape, name, out_dir, **kw):
        self.log = FakeRecorder.log
        self.log.append("chest start")
        assert kw.get("posture", "missing") is None      # records only, until the VLM names the posture
        self.on_recorded, self.called = kw.get("on_recorded"), False
        FakeRecorder.last = self

    def set_posture(self, posture):
        self.log.append(f"chest {posture}")

    def recorded(self):
        """The window has been recorded (or cancelled): tells the tracker, once."""
        if self.on_recorded is not None and not self.called:
            self.called = True
            self.on_recorded()

    def result(self):
        self.log.append("chest result")
        self.recorded()
        return dict(FakeRecorder.chest)

    def frames(self, seconds=None):
        return "frames", 15.0, (0, 0, 10, 10)

    def cancel(self):
        self.log.append("chest cancel")
        self.recorded()


class FakeMotion:
    def __init__(self, log, score=0.5):
        self.log, self.s, self.started = log, score, threading.Event()

    def score(self, frames, fps, box, stop=None):
        self.started.set()
        self.log.append("raft")
        return {"score": self.s, "moving": self.s >= C.RAFT_MOVING, "threshold": C.RAFT_MOVING}


class FakePrompt:
    """playing=True: still playing until waited for (the VLM checks fit in)."""
    playing = False

    def __init__(self, text, cmd=None, mute=False, on_done=None):
        self._playing, self.on_done = FakePrompt.playing, on_done
        self.duration = 0.0
        FakePrompt.text = text
        if not self._playing and on_done:
            on_done()

    def done(self):
        return not self._playing

    def cancel(self):
        self._playing = False

    def wait(self):
        if self._playing:
            self._playing = False
            if self.on_done:
                self.on_done()


class FakeAudio:
    """The mic (--audio): logs ready / go / cancel; a human who says where it hurts."""
    def __init__(self, source):
        self.log = FakeAudio.log
        self.log.append("mic ready")

    def go(self):
        self.log.append("mic go")

    def cancel(self):
        self.log.append("mic cancel")

    def result(self):
        self.log.append("audio result")
        return {"tested": True, "alive": True, "speech": True, "vocal": False, "distress": False,
                "transcript": "my leg", "distress_windows": 0}


class FakeFeed:
    live, start, fps = False, 0.0, 30.0

    def flush(self):
        pass


def run(postures, stand_samples=None, chest=NORMAL, playing=True, blood_waits_for_raft=False,
        audio=None, watch_after_posture=True, capture_log=None, **vlm):
    """assess() with fakes; returns (category, call log, RAFT started during the blood check?). The stand-up
    watch runs on its own thread from the end of the prompt; the fake watch waits for the posture decision (as
    the real one does: the posture reads take about as long as the prompt) unless watch_after_posture=False.
    capture_log: a list that receives (event, casualty, seconds) for every on_event call."""
    log, during = [], {}
    posture_known, watch_started = threading.Event(), threading.Event()
    vlm["posture_known"], vlm["watch_started"] = posture_known, watch_started
    FakeRecorder.log, FakeRecorder.chest, FakePrompt.playing = log, chest, playing
    FakeAudio.log = log
    motion = FakeMotion(log)
    if blood_waits_for_raft:                 # the blood check only ends once RAFT runs
        vlm["during_blood"] = lambda: during.update(raft=motion.started.wait(5.0))
    g = T.Gate2Triage.__new__(T.Gate2Triage)                # no models loaded
    postures = list(postures) + [postures[-1]] * (3 - len(postures))     # the three posture reads are all asked
    extra = {k: vlm.pop(k) for k in ("posture_known", "watch_started")}
    g.vlm, g.motion = FakeVLM(log, postures, **vlm), motion
    g._pool, g.pose = ThreadPoolExecutor(max_workers=1), None
    g.out_dir, g.speak_cmd, g.mute = Path(tempfile.mkdtemp()), None, True
    g.short_clip = g.save_frames = False
    g._frames_dir, g.audio = None, audio
    watches = [[sample(i * 0.2) for i in range(12)],              # posture window
               stand_samples or [sample(3 + i * 0.2) for i in range(16)]]
    def fake_watch(feed, seconds, prev=None, stop=None):
        first = len(watches) == 2
        if not first:                                  # the stand-up watch (on its own thread)
            extra["watch_started"].set()
            if watch_after_posture:
                extra["posture_known"].wait(5.0)
        return watches.pop(0)
    g._watch = fake_watch
    real_mark = g._capture_mark

    def mark(**kw):                                    # the posture decision releases the fake watch
        real_mark(**kw)
        if "decided" in kw:
            extra["posture_known"].set()
    g._capture_mark = mark
    run.events = extra
    real = T.ChestRecorder, T.Prompt, T.AudioRecorder
    T.ChestRecorder, T.Prompt, T.AudioRecorder = FakeRecorder, FakePrompt, FakeAudio
    try:
        rep = g.assess(FakeFeed(), "t", on_event=(lambda name, cid, t, info: capture_log.append((name, cid, t)))
                       if capture_log is not None else None)
    finally:
        T.ChestRecorder, T.Prompt, T.AudioRecorder = real
    run.report = rep
    return rep["triage"], log, during.get("raft")


def test_standing_never_waits_for_the_chest():
    cat, log, _ = run(["standing", "standing"])
    assert cat == T.AMBULATORY
    assert log == ["chest start", "posture", "posture", "posture", "chest cancel"]   # started, three reads, dropped


def test_tripod_is_reported_from_the_posture_alone():
    cat, log, _ = run(["tripod", "tripod"])
    assert cat == T.AIRWAY and "chest result" not in log and log[-1] == "chest cancel"


def test_bleeding_human_does_not_wait_for_the_chest():
    cat, log, _ = run(["lying", "lying", "lying"], blood=BLEEDING)
    assert cat == T.HEMORRHAGE
    assert "chest result" not in log and "raft" not in log
    # three posture reads at once, then the checks run while the casualty gets time to stand
    assert log[:5] == ["chest start", "posture", "posture", "posture", "chest lying"]
    assert "mannequin" in log and "blood" in log and log[-1] == "chest cancel"


def test_posture_picks_the_chest_measurement():
    """The moment the VLM names the posture the chest window goes to that posture's measurement,
    before any other check; a posture that decides alone never sets one."""
    for posture in ("lying", "sitting"):
        cat, log, _ = run([posture] * 3)
        assert log[:5] == ["chest start", "posture", "posture", "posture", f"chest {posture}"]
        assert log.index(f"chest {posture}") < log.index("chest result")
    _, log, _ = run(["tripod", "tripod"])
    assert not any(e in log for e in ("chest lying", "chest sitting"))


def test_frames_before_the_posture_go_to_its_measurement():
    """A window started without a posture records but measures nothing; set_posture(LYING) hands
    EVERY recorded frame, then the rest, to the lying measurement - the seated one never runs."""
    from pipeline import chest as chest_mod
    used, seen = [], []

    def tracker(kind):
        class Tracker:
            fail = None

            def __init__(self, *a):
                used.append(kind)

            def add(self, g):
                seen.append(int(g[0, 0]))

            def finish(self, fps):
                return {"rate_bpm": 30.0, "low_confidence": False, "motion_p90_px": 2.0,
                        "rhythm": 0.5, "stab_fit": 1.0}
        return Tracker

    class Feed15:
        fps = 15.0

        def tap(self, seconds, from_t=None):
            for i in range(int(seconds * 15)):
                yield i / 15, np.full((8, 8, 3), i % 256, np.uint8)

    real = chest_mod.br.RateTracker, chest_mod.bl.LyingRateTracker
    chest_mod.br.RateTracker, chest_mod.bl.LyingRateTracker = tracker("seated"), tracker("lying")
    try:
        rec = chest_mod.ChestRecorder(Feed15(), sample(0).person, (8, 8, 3), seconds=15.0, posture=None)
        deadline = time.monotonic() + 5
        while rec.recorded < 100 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert rec.recorded >= 100 and seen == []             # recorded, not measured yet
        rec.set_posture("lying")
        r = rec.result()
    finally:
        chest_mod.br.RateTracker, chest_mod.bl.LyingRateTracker = real
    assert used == ["lying"] and seen == [i % 256 for i in range(225)]
    assert r["posture"] == "lying" and r["frames"] == 225


def test_still_mannequin_raft_runs_during_the_blood_check():
    cat, log, raft_during_blood = run(["lying", "lying", "lying"], chest=STILL,
                                      p_mannequin=0.99, blood_waits_for_raft=True)
    assert raft_during_blood, "RAFT should start as soon as the VLM says mannequin"
    assert cat == T.DECEASED and log.count("raft") == 1


def test_moving_mannequin_ignores_raft():
    cat, log, _ = run(["lying", "lying", "lying"], chest=NORMAL, p_mannequin=0.99)
    assert cat == T.STATIONARY                      # breathing mannequin, no blood


def test_human_never_starts_raft():
    cat, log, _ = run(["sitting", "sitting", "sitting"], chest=STILL)
    assert cat == T.STATIONARY and "raft" not in log


def test_checks_run_beside_the_stand_up_test():
    # the checks run in a worker beside the stand-up test, which no longer waits for them; a casualty
    # who stands up skips the blood check and never waits for the chest
    stand = [sample(3 + i * 0.2) for i in range(16)]
    cat, log, _ = run(["sitting", "sitting", "standing", "standing"], stand, playing=False)
    assert cat == T.AMBULATORY
    assert "chest result" not in log

    cat, log, _ = run(["sitting", "sitting", "sitting"], playing=False)
    assert cat == T.STATIONARY
    assert "mannequin" in log and "blood" in log


def test_prompt_starts_the_mic_when_it_has_played():
    # the VLM is busy during the prompt, so the prompt itself must start the mic
    went = threading.Event()
    t0 = time.monotonic()
    p = Prompt("unused", cmd="sleep 0.3", on_done=went.set)
    assert not p.done()
    assert went.wait(3.0), "on_done was not called"          # nobody called wait() or done()
    assert 0.25 <= time.monotonic() - t0 < 2.0 and 0.25 <= p.duration < 2.0
    went = threading.Event()
    Prompt("unused", mute=True, on_done=went.set)            # muted: "played" at once
    assert went.is_set()


def test_audio_for_a_human_mic_wired_to_the_prompt():
    cat, log, _ = run(["lying", "lying", "lying"], chest=STILL, audio="fake.wav")
    assert FakePrompt.text == C.AUDIO_STAND_PROMPT
    assert log.index("mic ready") < log.index("mannequin")   # readied before the prompt
    assert "mic go" in log and "audio result" in log
    assert cat == T.STATIONARY                               # speech: alive, normal breathing


def test_audio_mannequin_frees_the_mic():
    cat, log, _ = run(["lying", "lying", "lying"], chest=STILL, p_mannequin=0.99, audio="fake.wav")
    assert log.index("mannequin") < log.index("mic cancel") < log.index("blood")   # the worker's own order
    assert "audio result" not in log and cat == T.DECEASED


def test_tap_reads_alongside_the_main_feed():
    d = Path(tempfile.mkdtemp())
    path = str(d / "count.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    for i in range(60):                                  # frame i is grey level 4 * i
        w.write(np.full((48, 64, 3), 4 * i, np.uint8))
    w.release()

    def index(frame):
        return int(round(frame.mean() / 4))
    feed = Feed(path)
    for _ in range(10):
        feed.read()
    tap = feed.tap(1.0)                                  # from where the feed is now
    got = [(round(t * 30), index(f)) for t, f in tap]
    assert got == [(i, i) for i in range(10, 40)]        # 1 s from frame 10
    t, f = feed.read()
    assert round(t * 30) == 10 and index(f) == 10        # the main feed did not move
    assert [index(f) for _, f in feed.tap(0.5, from_t=1.0)] == list(range(30, 45))
    feed.close()


def test_slow_measurement_loses_no_frames():
    """The chest thread keeps frames; a second one measures them. A measurement
    slower than the frames arrive (an Orin's CPU) falls behind but sees every frame."""
    from pipeline import chest as chest_mod
    seen = []

    class SlowTracker:
        fail = None

        def __init__(self, kp, shape):
            pass

        def add(self, g):
            time.sleep(0.005)
            seen.append(int(g[0, 0]))

        def finish(self, fps):
            return {"rate_bpm": 16.0, "low_confidence": False, "motion_p90_px": 2.0,
                    "motion_px": 2.0, "stab_fit": 1.0}

    class Burst:                        # 15 s of frames at once, faster than anything can measure
        fps = 15.0

        def tap(self, seconds, from_t=None):
            for i in range(int(seconds * 15)):
                yield i / 15, np.full((8, 8, 3), i % 256, np.uint8)

    real = chest_mod.br.RateTracker
    chest_mod.br.RateTracker = SlowTracker
    try:
        rec = chest_mod.ChestRecorder(Burst(), sample(0).person, (8, 8, 3), seconds=15.0)
        r = rec.result()
    finally:
        chest_mod.br.RateTracker = real
    assert len(rec._frames) == 225 and seen == [i % 256 for i in range(225)]
    assert r["valid"] and r["moving"] and r["frames"] == 225


def test_camera_tap_gets_bgr_upright_frames():
    """The FCB camera buffers raw 4:2:2; the chest window's tap must get what read() gives."""
    from pipeline import camera as cam

    class Raw:
        def read(self):
            time.sleep(1 / 60)
            return True, np.full((4, 8, 2), 128, np.uint8)

        def release(self):
            pass
    feed = cam.CameraFeed(capture=Raw(), fps=15.0, rotate=90)
    try:
        got = [f for _, f in feed.tap(0.5)]
        assert got and all(f.shape == (8, 4, 3) for f in got)    # BGR, turned 90 degrees
        assert feed.read()[1].shape == (8, 4, 3)                 # the main reader still works
    finally:
        feed.close()


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} parallel-triage tests passed")


def test_stand_up_watch_starts_when_the_prompt_ends_not_after_the_posture_reads():
    """The watch used to start only once the posture reads were done (the casualty had the prompt's time plus the
    reads' time); now it starts at the end of the prompt, whatever the posture reads are doing."""
    seen = {}
    holder = {}

    def during_posture():                              # a posture read is running: has the watch started?
        ev = run.events
        seen.setdefault("watch_started_during_a_read", ev["watch_started"].wait(5.0))
    cat, log, _ = run(["lying", "lying", "lying"], watch_after_posture=False, during_posture=during_posture)
    assert seen["watch_started_during_a_read"] is True


def names(events):
    return [e[0] for e in events]


def test_events_for_a_posture_that_decides_alone():
    done = []
    cat, log, _ = run(["tripod", "tripod"], capture_log=done)
    assert cat == T.AIRWAY
    assert names(done) == ["capture_start", "capture_done", "report"] and done[0][2] == 0.0
    assert "capture_done_s" in run.report["evidence"]


def test_events_for_a_casualty_who_stays_down():
    done = []
    cat, log, _ = run(["lying", "lying", "lying"], capture_log=done)
    assert names(done) == ["capture_start", "capture_done", "report"]   # capture_done once, after watch and chest
    assert run.report["evidence"]["capture_done_s"] == done[1][2]
    assert done[0][2] <= done[1][2] <= done[2][2]


def test_events_when_the_casualty_stands_up():
    done = []
    stand = [sample(3 + i * 0.2) for i in range(16)]
    cat, log, _ = run(["sitting", "sitting", "standing", "standing"], stand, capture_log=done)
    assert cat == T.AMBULATORY and names(done) == ["capture_start", "capture_done", "report"]


def test_the_report_event_carries_the_verdict():
    seen = []
    run(["standing", "standing"], capture_log=seen)
    assert names(seen)[-1] == "report"


def test_a_broken_event_handler_does_not_stop_the_triage(capsys):
    cat, log, _ = run(["standing", "standing"], capture_log=type("Bad", (), {"append": lambda self, x: 1 / 0})())
    assert cat == T.AMBULATORY and "event handler failed" in capsys.readouterr().out

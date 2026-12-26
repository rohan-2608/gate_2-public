"""Audio timing and decision logic, without any model or mic.

Run with pytest, or directly: python tests/test_audio.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config as C  # noqa: E402
from pipeline import audio  # noqa: E402
from pipeline.audio import SR, aggregate, analyse, load_audio, windows  # noqa: E402
from pipeline.triage import AIRWAY, DECEASED, STATIONARY, decide_lying, human_deceased, life_summary  # noqa: E402

NO_BLOOD = {"any": False, "severe": False}


def test_recording_covers_stand_watch_and_chest_window():
    assert C.AUDIO_RECORD_S >= C.STAND_WAIT_S + C.CHEST_WINDOW_S
    assert C.AUDIO_STAND_PROMPT.startswith(C.STAND_PROMPT.split(".")[0])      # rescue robot ...
    assert "stand up" in C.AUDIO_STAND_PROMPT


def test_windows_cover_the_clip():
    for n in (SR, 3 * SR, 10 * SR + 123):
        w = windows(n)
        assert w[0][0] == 0 and w[-1][1] == n and all(b > a for a, b in w)


def test_aggregate():
    quiet, wheeze = {"Wheeze": 0.02}, {"Wheeze": 0.6}
    assert not aggregate([quiet, quiet], False)["alive"]
    one = aggregate([quiet, wheeze], False)
    assert one["alive"] and not one["distress"]            # one hit is not enough
    assert aggregate([wheeze, wheeze], False)["distress"]
    faint = {"Wheeze": 0.27}                               # over the RD bar, under the vocal bar
    assert aggregate([faint, faint], False)["alive"]       # distress implies alive
    cough = aggregate([{"Cough": 0.8}], False)
    assert cough["alive"] and not cough["distress"]        # a cough is life, not distress
    assert aggregate([quiet], True)["alive"]               # speech alone


def test_audio_changes_the_call():
    still = {"moving": False, "rapid": False}
    assert decide_lying(True, NO_BLOOD, still) == DECEASED
    heard = dict(still, moving=True, moving_source="audio")
    assert decide_lying(True, NO_BLOOD, heard) == STATIONARY
    assert decide_lying(True, NO_BLOOD, dict(heard, rapid=True)) == AIRWAY


def test_life_cascade_summary():
    still, nothing = {"moving": False}, {"tested": True, "speech": False, "vocal": False, "distress": False}
    # everything absent or unknown -> nobody rules Deceased out
    assert life_summary(still, {})["ruled_out_by"] is None
    ev = {"audio": nothing, "motion_fallback": {"moving": False}}
    assert life_summary(still, ev) == {"chest": "absent", "breathing_sounds": "absent", "speech": "absent",
                                       "body_motion": "absent", "ruled_out_by": None}
    # breathing sounds come before speech; an unusable recording is "unknown", never "absent"
    assert life_summary(still, {"audio": dict(nothing, vocal=True, speech=True)})["ruled_out_by"] == "breathing_sounds"
    assert life_summary(still, {"audio": dict(nothing, speech=True)})["ruled_out_by"] == "speech"
    bad = life_summary({"moving": None}, {"audio": {"tested": False}})
    assert (bad["chest"], bad["breathing_sounds"], bad["speech"]) == ("unknown",) * 3
    assert life_summary({"moving": True}, {})["ruled_out_by"] == "chest"
    assert life_summary(still, {"motion_fallback": {"moving": True}})["ruled_out_by"] == "body_motion"


def test_human_deceased_needs_positive_evidence():
    still = {"moving": False}
    quiet = {"tested": True, "speech": False, "vocal": False, "distress": False}
    dead = life_summary(still, {"audio": quiet, "motion_fallback": {"moving": False}})
    assert human_deceased(dead)                                       # chest still, silent, RAFT still
    assert not human_deceased(life_summary(still, {"audio": dict(quiet, speech=True)}))        # speaks
    assert not human_deceased(life_summary(still, {"audio": dict(quiet, vocal=True)}))         # breathing sounds
    assert not human_deceased(life_summary({"moving": True}, {"audio": quiet}))                # chest moves
    assert not human_deceased(life_summary(still, {"audio": quiet, "motion_fallback": {"moving": True}}))  # RAFT
    # chest not visible / unusable: RAFT stands in, but only if it was measured and is still
    assert human_deceased(life_summary({"moving": None}, {"audio": quiet, "motion_fallback": {"moving": False}}))
    assert not human_deceased(life_summary({"moving": None}, {"audio": quiet, "motion_fallback": {"moving": None}}))
    assert not human_deceased(life_summary({"moving": None}, {"audio": quiet, "motion_fallback": {"moving": True}}))
    # unknown never kills a human: unmeasurable chest, unusable or missing audio
    assert not human_deceased(life_summary({"moving": None}, {"audio": quiet}))
    assert not human_deceased(life_summary(still, {"audio": {"tested": False}}))
    assert not human_deceased(life_summary(still, {}))


def test_plain_recording_loads_as_mono_16k():
    import tempfile
    import wave

    import numpy as np
    t = np.arange(48000 * 2) / 48000.0                          # 2 s stereo at 48 kHz, a 440 Hz tone
    tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    with tempfile.TemporaryDirectory() as d:
        with wave.open(f"{d}/plain.wav", "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000)
            w.writeframes(np.stack([tone, tone], 1).tobytes())
        x = load_audio(f"{d}/plain.wav")
    assert x.shape[0] == 1 and abs(x.shape[1] - 2 * SR) < 400   # one channel, 16 kHz, ~2 s
    assert 0.2 < np.abs(x).max() < 0.5      # level survives (ffmpeg's downmix is up to 1.4x louder than a mean)


def test_sepformer_chunking_is_seamless():
    import numpy as np
    rng = np.random.default_rng(0)
    for seconds in (3, 5.4, 5.6, 12.3, 20, 47.7):             # on both sides of one chunk, odd tails
        x = rng.standard_normal(int(seconds * SR))
        assert np.allclose(audio._sep(lambda c: c, x), x), seconds       # identity model: nothing changes
    short = rng.standard_normal(SR)                                       # under one chunk: untouched call
    calls = []
    audio._sep(lambda c: calls.append(len(c)) or c, short)
    assert calls == [SR]


def test_persistent_worker_is_reused_and_restarted():
    import numpy as np
    stub = Path(__file__).with_name("audio_worker_stub.py")
    old = (C.AUDIO_PYTHON, audio._WORKER_CMD, C.AUDIO_WORKER_LOG)
    C.AUDIO_PYTHON, audio._WORKER_CMD, C.AUDIO_WORKER_LOG = "stub", [sys.executable, str(stub)], "/tmp/gate2_stub_worker.log"
    try:
        a = analyse(np.zeros((1, 16000)))
        b = analyse(np.zeros((8, 32000)))
        assert a["pid"] == b["pid"] and b["shape"] == [8, 32000]    # one process: models load once
        audio._worker.p.kill()
        audio._worker.p.wait()
        c = analyse(np.zeros((1, 16000)))
        assert c["pid"] != a["pid"]                                 # a dead worker is restarted
    finally:
        if audio._worker is not None:
            audio._worker.close()
        audio._worker = None
        C.AUDIO_PYTHON, audio._WORKER_CMD, C.AUDIO_WORKER_LOG = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

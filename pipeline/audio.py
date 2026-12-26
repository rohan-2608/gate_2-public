"""Casualty audio: is anyone there (speech or a vocalisation) and are there
breathing-distress sounds (wheeze, gasp, snore).

One spoken prompt covers the stand-up test and the audio ("... stand up now. If
you can't, tell me where you are hurt."). The mic starts the moment that prompt
has finished and keeps running through the 3 s stand-up watch and the whole
chest window, so the robot never speaks while it records - the recording is
only the casualty and the room (AUDIO_GUARD_S skips the speaker's last echo).
The Pico is made ready while the prompt is still playing.

  speech path : WPE -> GSC -> SepFormer -> RTF-MVDR -> Whisper (verbal_alertness_for_gate_2)
  sound path  : the raw channel average, NO WPE / GSC / SepFormer (they would strip breathing) -> AudioSet tagger

The stages come from the verbal-alertness repo (config.AUDIO_REPO); Qwen is not
used: Gate 2 only needs "heard something / heard nothing".
Everything heavy is imported lazily, so a run without --audio needs none of it.

    python -m pipeline.audio recording.wav        # analyse a recording: an 8-channel array wav, or any
                                                  # plain audio / video file (mono path, no mic array needed)
"""
import atexit
import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

from . import config as C

SR = 16000
RD_LABELS = ("Wheeze", "Gasp", "Snoring")            # Table 10: wheezing, gasping, snoring
VOCAL_LABELS = RD_LABELS + ("Cough", "Groan", "Wail, moan", "Whimper", "Crying, sobbing",
                            "Screaming", "Throat clearing")   # "speech and vocalizations"
_pico_lock = threading.Lock()    # one stream at a time: a cancelled recording keeps running
_models = {}


def windows(n, sr=SR, win_s=None, hop_s=None):
    """(start, end) sample ranges covering n samples."""
    win, hop = int((win_s or C.AUDIO_TAG_WIN_S) * sr), int((hop_s or C.AUDIO_TAG_HOP_S) * sr)
    if n <= win:
        return [(0, n)]
    starts = list(range(0, n - win + 1, hop))
    if starts[-1] + win < n:
        starts.append(n - win)
    return [(s, s + win) for s in starts]


def aggregate(scores, speech):
    """scores: one {AudioSet label: probability} per window. Pure; see config."""
    best = lambda labels: [max((w.get(l, 0.0) for l in labels), default=0.0) for w in scores]
    rd = best(RD_LABELS)
    vocal = best(VOCAL_LABELS)
    n_rd = sum(s >= C.AUDIO_RD_SCORE for s in rd)
    is_vocal = any(s >= C.AUDIO_VOCAL_SCORE for s in vocal)
    distress = n_rd >= C.AUDIO_RD_MIN_WINDOWS
    return {"speech": bool(speech), "vocal": is_vocal,
            "distress": distress, "distress_windows": n_rd,
            "alive": bool(speech) or is_vocal or distress,       # breathing sounds are life
            "peak": {l: round(max((w.get(l, 0.0) for w in scores), default=0.0), 3)
                     for l in RD_LABELS + VOCAL_LABELS[3:] + ("Breathing",)}}


def _load_with_av(path):
    """(1, N) mono float64 at SR via PyAV. The Jetson's system ffmpeg has no AAC decoder."""
    import av
    chunks = []
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray() for f in resampler.resample(frame)]
        chunks += [f.to_ndarray() for f in resampler.resample(None)]
    return (np.concatenate(chunks, axis=1)[0].astype(np.float64) / 32768.0)[None, :]


def load_audio(path):
    """Any audio file -> float array at SR: (8, N) when it is an 8-channel array recording
    (the Pico mic), otherwise (1, N) mono. wav / flac / ogg go through soundfile; anything
    else (mp3, m4a, a video file with sound) through PyAV, or ffmpeg when that is installed."""
    try:
        import soundfile
        x, sr = soundfile.read(str(path), dtype="float32", always_2d=True)       # (N, channels)
    except Exception as err:
        try:                                                 # PyAV bundles its own decoders (AAC etc.)
            return _load_with_av(path)
        except ImportError:
            pass
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError(f"cannot read {path} ({err}); install soundfile or ffmpeg")
        with tempfile.TemporaryDirectory() as d:        # a wav in a temp file: every ffmpeg build has it
            subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                            "-c:a", "pcm_s16le", f"{d}/a.wav"], capture_output=True, check=True)
            with wave.open(f"{d}/a.wav", "rb") as w:
                pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        return (pcm.astype(np.float64) / 32768.0)[None, :]
    x = x.T                                                  # (channels, N)
    if x.shape[0] != 8:
        x = x.mean(axis=0, keepdims=True)                    # a plain recording: one channel
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g, axis=1)
    return x.astype(np.float64)


def _model(name, make):
    """Build a model on first use and keep it (setdefault(name, make()) rebuilt it every call)."""
    if name not in _models:
        _models[name] = make()
    return _models[name]


def _make_sepformer():
    _repo()
    from sepformer import Sepformer
    return Sepformer()


def _make_whisper():
    _repo()
    from whisper_transcriber import WhisperTranscriber
    return WhisperTranscriber(C.AUDIO_WHISPER)


def _make_tagger():
    """STUB for breathing-sound detection: an off-the-shelf AudioSet tagger (AST). A purpose-built
    wheeze / gasp / snore model (being made by a teammate) replaces this and _tag() below; the
    contract is in _tag's docstring. No tuning of this stand-in is planned."""
    import torch
    from transformers import pipeline
    tagger = pipeline("audio-classification", model=C.AUDIO_TAGGER, device=0 if torch.cuda.is_available() else -1)
    miss = [l for l in RD_LABELS + VOCAL_LABELS if l not in set(tagger.model.config.label2id)]
    if miss:
        print(f"WARNING: audio tagger has no label {miss}", file=sys.stderr, flush=True)
    return tagger


def _preload():
    """Load every model now (the persistent worker does this once, at start-up)."""
    _model("sep", _make_sepformer)
    _model("whisper", _make_whisper)
    _model("tagger", _make_tagger)


def _repo():
    p = str(C.AUDIO_REPO)
    if p not in sys.path:
        sys.path.append(p)        # last: its top-level config.py must not shadow ours


def _sep(sep, x):
    """SepFormer on a 1-D signal, in overlapping chunks (memory grows steeply with length: 20 s of
    audio took +5 GB on the Orin). Chunks of AUDIO_SEP_CHUNK_S overlap by AUDIO_SEP_OVERLAP_S and
    are joined with a linear crossfade, so no hard seam. Anything that fits in one chunk goes
    straight through, unchanged. With an identity `sep` the output equals the input."""
    n, o = int(C.AUDIO_SEP_CHUNK_S * SR), int(C.AUDIO_SEP_OVERLAP_S * SR)
    L = x.shape[-1]
    if L <= n + o:
        return sep(x)
    k = int(np.ceil((L - o) / n))                    # chunk i = [i*n, i*n+n+o); the last one runs to L
    ramp = (np.arange(o) + 0.5) / o
    out = np.zeros(L, np.float64)
    for i in range(k):
        s0, e0 = i * n, (L if i == k - 1 else i * n + n + o)
        y = sep(x[..., s0:e0])
        y = (y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y)).astype(np.float64)
        w = np.ones(e0 - s0)
        if i > 0:
            w[:o] = ramp
        if i < k - 1:
            w[-o:] = ramp[::-1]
        out[s0:e0] += y * w
    if hasattr(x, "detach"):                         # a torch tensor in, a torch tensor out
        import torch
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)
    return out.astype(x.dtype)


def _enhance(x):
    """x (8, N) float -> (signal for the sound branch, speech for Whisper), both mono.
    Two branches off the same recording: the SPEECH branch is WPE -> GSC -> SepFormer -> MVDR (all
    tuned for speech; SepFormer deliberately removes everything that is not speech). The SOUND
    branch (cough, wheeze, gasp, snore) must keep exactly those non-speech sounds, so it gets the
    plain average of the active mic channels - no WPE (it would treat noise-like breathing as
    reverb), no GSC noise canceller, no SepFormer."""
    import torch
    _repo()
    from config import DEVICE, istft, stft
    from gsc import gsc
    from mic_array import active_channels, reference_index, steering_vector
    from mvdr import rtf_mvdr, target_rtf
    from sepformer import Sepformer, speech_mask
    from wpe import dereverb
    channels = active_channels(C.AUDIO_IGNORE_MICS)
    ref = reference_index(channels)
    x = torch.from_numpy(x[channels]).float().to(DEVICE)
    n = x.shape[1]
    raw = x.mean(dim=0)                              # the sound branch's input, before any processing
    Y = dereverb(stft(x))
    steer = steering_vector(channels)
    _, mask = gsc(Y, steer, adapt=False)
    rtf, _ = target_rtf(Y, mask, steer, ref)
    gsc_out, mask = gsc(Y, rtf)
    beam = istft(gsc_out, n)
    sep = _model("sep", _make_sepformer)
    s_hat = _sep(sep, istft(gsc_out * mask, n))
    mask = speech_mask(stft(s_hat), stft(beam))
    speech = istft(rtf_mvdr(Y, mask, steer, ref), n)
    if not torch.isfinite(speech).all():
        raise RuntimeError("MVDR output is not finite")
    return raw.cpu().numpy(), speech


def _enhance_mono(x):
    """x (1, N): a plain recording has no array geometry, so skip WPE / GSC / MVDR.
    Returns (the raw recording for the sound tagger, SepFormer-enhanced speech for Whisper)."""
    import torch
    _repo()
    from config import DEVICE
    sep = _model("sep", _make_sepformer)
    beam = x[0].astype(np.float32)
    return beam, _sep(sep, torch.from_numpy(beam).to(DEVICE))


def _has_speech(speech):
    _repo()
    from config import EPS
    w = _model("whisper", _make_whisper)
    x = (speech * (0.9 / (speech.abs().max() + EPS))).float().to(w.model.device)
    r = w.model.transcribe(x, language="en", fp16=w.model.device.type == "cuda")
    segs = [s for s in r["segments"] if s["no_speech_prob"] < C.AUDIO_NO_SPEECH_P
            and s["avg_logprob"] > C.AUDIO_MIN_LOGPROB and any(c.isalnum() for c in s["text"])]
    return bool(segs), r["text"].strip()


def _tag(beam):
    """STUB - the plug-in point for the breathing-sound model.
    In : mono float32 signal at SR (16 kHz): the raw recording (channel average for the array).
    Out: None when there is no signal (peak under AUDIO_MIN_PEAK), else one dict per window
         ({label: probability}) over windows() of AUDIO_TAG_WIN_S / AUDIO_TAG_HOP_S, using at
         least the labels in RD_LABELS (Wheeze, Gasp, Snoring) and VOCAL_LABELS. aggregate() does
         the rest (thresholds in config)."""
    peak = float(np.abs(beam).max())
    if peak < C.AUDIO_MIN_PEAK:
        return None
    beam = (beam * (0.9 / peak)).astype(np.float32)   # ONE gain: silence stays quiet
    chunks = [beam[a:b] for a, b in windows(len(beam))]
    out = _model("tagger", _make_tagger)(chunks, top_k=None, batch_size=8)
    return [{d["label"]: d["score"] for d in w} for w in out]


def _analyse_here(x):
    """x (8, N) at SR -> evidence dict, in THIS process (needs torch + torchaudio + the verbal repo)."""
    t0 = time.monotonic()
    beam, speech = _enhance(x) if x.shape[0] == 8 else _enhance_mono(x)
    t1 = time.monotonic()
    scores = _tag(beam)
    t2 = time.monotonic()
    if scores is None:
        return {"tested": True, "alive": False, "speech": False, "vocal": False,
                "distress": False, "reason": "no signal (mic level under AUDIO_MIN_PEAK)"}
    heard, text = _has_speech(speech)
    t3 = time.monotonic()
    return dict(aggregate(scores, heard), tested=True, transcript=text,
                timing_s={"enhance": round(t1 - t0, 1), "tagger": round(t2 - t1, 1), "whisper": round(t3 - t2, 1)})


ROOT = Path(__file__).resolve().parents[1]
_WORKER_CMD = None            # tests swap in a stub; default is the audio venv's `-m pipeline.audio --serve`
_worker = None
_worker_lock = threading.Lock()


class _AudioWorker:
    """One long-lived interpreter in the audio venv (the Jetson's system torch 2.14 has no matching
    torchaudio). It loads SepFormer, Whisper and the tagger ONCE, then answers a request per line:
    in = path of a .npy (8, N) or (1, N) float32 at 16 kHz, out = one JSON line (the evidence dict)."""

    def __init__(self, cmd=None):
        self.cmd = cmd or [C.AUDIO_PYTHON, "-m", "pipeline.audio", "--serve"]
        self.lines = queue.Queue()
        self.p = subprocess.Popen(self.cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(C.AUDIO_WORKER_LOG, "ab"), text=True, bufsize=1)
        threading.Thread(target=self._pump, daemon=True).start()
        if not self._next(C.AUDIO_WORKER_START_S).get("ready"):
            raise RuntimeError("audio worker did not report ready")

    def _pump(self):
        for line in self.p.stdout:
            if line.startswith("{"):
                try:
                    self.lines.put(json.loads(line))
                except ValueError:
                    pass
        self.lines.put(None)                         # EOF: the worker is gone

    def _next(self, timeout):
        try:
            r = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError(f"audio worker silent for {timeout} s")
        if r is None:
            raise RuntimeError(f"audio worker exited (see {C.AUDIO_WORKER_LOG})")
        return r

    def analyse(self, x):
        with tempfile.TemporaryDirectory() as d:
            np.save(f"{d}/x.npy", x.astype(np.float32))
            self.p.stdin.write(f"{d}/x.npy\n")
            self.p.stdin.flush()
            return self._next(C.AUDIO_WORKER_TIMEOUT_S)

    def alive(self):
        return self.p.poll() is None

    def close(self):
        if self.alive():
            self.p.terminate()


def _get_worker():
    """The shared worker; started (models loaded) on first use, restarted if it died."""
    global _worker
    with _worker_lock:
        if _worker is None or not _worker.alive():
            _worker = _AudioWorker(_WORKER_CMD)
            atexit.register(_worker.close)
        return _worker


def warm():
    """Start the persistent worker in the background so its models are loaded before the first
    casualty needs them (no-op when the audio chain runs in this process)."""
    if C.AUDIO_PYTHON:
        threading.Thread(target=_get_worker, daemon=True).start()


def analyse(x):
    """x (8, N) or (1, N) at SR, robot voice already cut -> evidence dict. With AUDIO_PYTHON set
    (GATE2_AUDIO_PYTHON) it runs in the persistent worker, otherwise in this process."""
    if not C.AUDIO_PYTHON:
        return _analyse_here(x)
    try:
        return _get_worker().analyse(x)
    except (RuntimeError, TimeoutError, OSError):    # died or hung: one restart, then give up
        return _get_worker().analyse(x)


class _Cancelled(Exception):
    pass


class AudioRecorder:
    """Records on a thread; result() analyses what was heard.

    The robot is silent for the whole recording: the thread first gets the Pico
    ready (port, firmware - this happens WHILE the prompt is being spoken), then
    waits for go(), which the pipeline calls the moment the prompt has finished.
    So the recording holds only the casualty (and the room); AUDIO_GUARD_S skips
    the speaker's last echo. source: "pico" or an 8-channel wav (replay: the wav
    starts when go() is called, i.e. right after the prompt)."""

    def __init__(self, source):
        self.source, self.x, self.error = source, None, None
        self._go, self._cancel = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._record, daemon=True)
        self._thread.start()

    def go(self):
        """The prompt has finished: start streaming."""
        self._go.set()

    def cancel(self):
        """Stop (casualty decided early, or stood up); frees the Pico."""
        self._cancel.set()
        self._go.set()

    def _record(self):
        try:
            self._pico() if self.source == "pico" else self._wav()
        except _Cancelled:
            self.error = "cancelled"
        except BaseException as e:           # pico_driver raises SystemExit
            self.error = f"{type(e).__name__}: {e}"

    def _wait_go(self):
        self._go.wait()
        if self._cancel.is_set():
            raise _Cancelled

    def _wav(self):
        self.x = load_audio(self.source)             # 8-channel array recording, or any plain file
        self._wait_go()

    def _pico(self):
        _repo()
        import pico_driver as pd

        def block(b):
            if self._cancel.is_set():
                raise _Cancelled
            blocks.append(b)
        blocks = []
        with _pico_lock, pd.open_port(pd.find_port()) as ser:
            try:
                pd.repl_enter(ser)
                pd.load_firmware(ser)            # ready; now wait for the prompt to end
                self._wait_go()
                pd.capture(ser, int(C.AUDIO_RECORD_S), block)
                self.x = np.concatenate(blocks).astype(np.float64).T / pd.FULL_SCALE
            finally:
                ser.write(b"\r\x03\x03\r\x02")   # also stops a cancelled stream

    def result(self):
        self._thread.join()
        if self.error or self.x is None:
            return {"tested": False, "alive": False, "reason": self.error or "no recording"}
        x = self.x[:, int(C.AUDIO_GUARD_S * SR):]
        if x.shape[1] < C.AUDIO_MIN_LISTEN_S * SR:
            return {"tested": False, "alive": False,
                    "reason": f"only {x.shape[1] / SR:.1f} s of audio after the guard"}
        try:
            r = analyse(x)
        except Exception as e:                      # a missing model must not sink the triage
            return {"tested": False, "alive": False, "reason": f"{type(e).__name__}: {e}"}
        r["listen_s"] = round(x.shape[1] / SR, 1)
        r["input"] = "8-mic array" if x.shape[0] == 8 else "plain recording (mono)"
        return r


def _serve():
    """The worker loop (run in the audio venv)."""
    out, sys.stdout = sys.stdout, sys.stderr       # library prints must not corrupt the protocol
    _preload()
    print(json.dumps({"ready": True}), file=out, flush=True)
    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        try:
            r = _analyse_here(np.load(path).astype(np.float64))
        except Exception as e:                      # one bad clip must not kill the worker
            r = {"tested": False, "alive": False, "reason": f"{type(e).__name__}: {e}"}
        try:                                        # hand the GPU/shared memory back BEFORE replying
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        print(json.dumps(r), file=out, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--serve":                    # python -m pipeline.audio --serve
        _serve()
        sys.exit(0)
    print(json.dumps((lambda r: (r.go(), r.result())[1])(AudioRecorder(sys.argv[1])), indent=2))

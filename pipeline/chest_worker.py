"""The chest measurement in a process of its own (GATE2_CHEST_PROCESS=1).

The per-frame work (LK point tracking, DIS optical flow, the breathing rate) is the biggest CPU load of a run, and
as threads of the pipeline's own process it shares one Python interpreter lock with the VLM client, the pose model and
everything else. Here ChestRecorder keeps recording (grey frames, for RAFT and the debug page) but hands each frame to
a worker process that runs the same two trackers (breathing_rate.RateTracker, breathing_lying.LyingRateTracker), so
the measurement runs on another core and finishes soon after the window.

The worker is a child started once (like the audio worker: `python -m pipeline.chest_worker`, not multiprocessing's
spawn, which would re-import the main script and with it torch). Messages are pickles on its stdin / stdout:

    ("init", lying, kp, shape, box)   new casualty: build the tracker, forget the old frames
    ("frame", gray)                   one grey frame (the tracker adds it, the worker keeps it for "ground")
    ("finish", fps)       -> tracker.finish(fps)
    ("ground", fps, kp, box) -> the lying measurement stabilised on the ground, over every kept frame
    ("reset",)                        drop the casualty (cancelled)

GATE2_CHEST_CORES="4-7" pins the worker to those cores (scripts/gate2.sh sets it). A worker that dies makes the
chest "unknown" (ChestWorkerError), never a crash of the assessment.
"""
import os
import pickle
import signal
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ChestWorkerError(RuntimeError):
    pass


def _cores(spec):
    """"4-7" or "0,2,4-5" -> {4, 5, 6, 7}."""
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def _serve():
    """The worker's loop: runs until stdin closes."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C reaches the whole process group; the parent ends this worker
    inp, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    sys.stdout = sys.stderr                    # a stray print must not corrupt the reply stream
    if os.environ.get("GATE2_CHEST_CORES"):
        os.sched_setaffinity(0, _cores(os.environ["GATE2_CHEST_CORES"]))
    sys.path.insert(0, str(ROOT / "chest detection"))
    import breathing_lying as bl
    import breathing_rate as br
    tracker, frames, err = None, [], None

    def reply(kind, value):
        pickle.dump((kind, value), out, protocol=5)
        out.flush()
    while True:
        try:
            msg = pickle.load(inp)
        except EOFError:
            return
        op = msg[0]
        try:
            if op == "init":
                _, lying, kp, shape, box = msg
                frames, err = [], None
                tracker = bl.LyingRateTracker(kp, shape, box) if lying else br.RateTracker(kp, shape)
            elif op == "frame":
                frames.append(msg[1])
                if tracker is not None and err is None:
                    tracker.add(msg[1])
            elif op == "reset":
                tracker, frames, err = None, [], None
            elif op == "finish":
                reply("ok", tracker.finish(msg[1]))
            elif op == "ground":
                _, fps, kp, box = msg
                reply("ok", bl.estimate_rate(frames, None, fps, kp=kp, box=box, anchor="ground"))
        except Exception as e:                 # a frame / init error is reported at the next question
            err = repr(e)
            if op in ("finish", "ground"):
                reply("err", err)


class _Client:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-m", "pipeline.chest_worker"], cwd=ROOT,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._send, self._ask = threading.Lock(), threading.Lock()

    def alive(self):
        return self.p.poll() is None

    def send(self, *msg):
        with self._send:
            try:
                pickle.dump(msg, self.p.stdin, protocol=5)
                self.p.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as e:
                raise ChestWorkerError(f"the chest worker is gone ({e})") from e

    def ask(self, *msg):
        with self._ask:
            self.send(*msg)
            try:
                kind, value = pickle.load(self.p.stdout)
            except (EOFError, OSError) as e:
                raise ChestWorkerError("the chest worker died while measuring") from e
        if kind == "err":
            raise ChestWorkerError(value)
        return value


_client, _lock = None, threading.Lock()


def get():
    """The one worker (started on first use, restarted if it died)."""
    global _client
    with _lock:
        if _client is None or not _client.alive():
            _client = _Client()
        return _client


class RemoteTracker:
    """Quacks like RateTracker / LyingRateTracker: add(frame), finish(fps)."""

    def __init__(self, lying, kp, shape, box):
        self.w = get()
        self.w.send("init", lying, kp, tuple(shape), tuple(float(v) for v in box))

    def add(self, g):
        self.w.send("frame", g)

    def finish(self, fps):
        return self.w.ask("finish", fps)

    def close(self):
        try:
            self.w.send("reset")
        except ChestWorkerError:
            pass


def ground(fps, kp, box):
    return get().ask("ground", fps, kp, tuple(float(v) for v in box))


if __name__ == "__main__":
    _serve()

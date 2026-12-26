"""Smoke run on a Jetson: where does the time go and how much memory does a triage take?

    scripts/vlm_server.sh &            # the VLM (its memory is counted too)
    python scripts/smoke.py CLIP [CLIP ...] [--posture rules] [--audio WAV]

Reads tegrastats (RAM is shared with the GPU on a Jetson, so "RAM used" is the
number to watch) and times each stage of Gate2Triage on each clip.
"""
import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
from pipeline import config as C  # noqa: E402
from pipeline.chest import ChestRecorder  # noqa: E402
from pipeline.feed import Feed  # noqa: E402
from pipeline.pose import PoseModel  # noqa: E402
from pipeline.triage import Gate2Triage  # noqa: E402


class Tegra:
    """tegrastats every 250 ms: (time, RAM used MB, GPU load %)."""

    def __init__(self):
        self.samples, self.total = [], 0
        self.p = subprocess.Popen(["tegrastats", "--interval", "250"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            m, g = re.search(r"RAM (\d+)/(\d+)MB", line), re.search(r"GR3D_FREQ (\d+)%", line)
            if m:
                self.total = int(m.group(2))
                self.samples.append((time.monotonic(), int(m.group(1)), int(g.group(1)) if g else 0))

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1] or self.samples[-1:]
        return max(x[1] for x in s), max(x[2] for x in s), sum(x[2] for x in s) / len(s)

    def stop(self):
        self.p.terminate()


STAGES = []


def timed(obj, name):
    f = getattr(obj, name)

    def wrapper(*a, **k):
        t = time.monotonic()
        try:
            return f(*a, **k)
        finally:
            STAGES.append((name, t, time.monotonic()))
    setattr(obj, name, wrapper)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--posture", choices=["vlm", "rules"])
    ap.add_argument("--audio", help="a recording file, a folder holding <clip name>.wav per clip, or \"self\" = each clip's own sound")
    ap.add_argument("--out", default="runs_smoke")
    ap.add_argument("--lying-blood", choices=["any", "severe"],
                    help="config.LYING_BLOOD for this run ('severe' lets lightly bleeding humans reach the life cascade)")
    a = ap.parse_args()
    if a.posture:
        C.POSTURE_SOURCE = a.posture
    if a.lying_blood:
        C.LYING_BLOOD = a.lying_blood
    try:
        import torch
        print(f"cpus {os.cpu_count()}, torch threads {torch.get_num_threads()}, "
              f"cv2 threads {cv2.getNumThreads()}, cuda {torch.cuda.is_available()}")
    except ImportError:
        pass
    tg = Tegra()
    time.sleep(1)
    base = tg.samples[-1][1]
    t0 = time.monotonic()
    g = Gate2Triage(a.out, None, True, True, False, a.audio)       # mute, short-clip
    g.vlm_name = type(g.vlm).__name__
    load_s = time.monotonic() - t0
    time.sleep(0.5)
    print(f"RAM before models {base} MB of {tg.total}; after loading {g.vlm_name} + YOLO "
          f"{tg.samples[-1][1]} MB ({load_s:.1f} s)")
    for name in ("_posture", "_stand_test", "_is_mannequin", "_blood", "_measure",
                 "_motion_fallback", "_audio", "_life"):
        timed(g, name)
    for name in ("posture", "p_mannequin", "blood"):
        timed(g.vlm, name)
    timed(g.motion, "score")
    PoseModel.__call__ = (lambda f: lambda self, fr: (lambda t: (f(self, fr), STAGES.append(
        ("yolo", t, time.monotonic())))[0])(time.monotonic()))(PoseModel.__call__)
    ChestRecorder.result = (lambda f: lambda self: (lambda t: (f(self), STAGES.append(
        ("chest.result (wait+measure)", t, time.monotonic())))[0])(time.monotonic()))(ChestRecorder.result)

    for clip in a.clips:
        STAGES.clear()
        feed = Feed(clip)
        if a.audio == "self":                       # each clip's own sound track
            g.audio = clip
        elif a.audio and Path(a.audio).is_dir():
            g.audio = str(Path(a.audio) / (Path(clip).stem + ".wav"))
        g.short_clip = feed.cap.get(cv2.CAP_PROP_FRAME_COUNT) / feed.fps < 22   # whole short clips, as in the README
        t_start = time.monotonic()
        rep = g.assess(feed, Path(clip).stem)
        t_end = time.monotonic()
        feed.close()
        peak, gpu_peak, gpu_avg = tg.window(t_start, t_end)
        print(f"\n=== {Path(clip).name}: {rep['triage_label'] or 'NO REPORT'}  "
              f"{t_end - t_start:.1f} s   RAM peak {peak} MB (+{peak - base} over idle)   "
              f"GPU avg {gpu_avg:.0f}% peak {gpu_peak}%")
        agg = {}
        for n, s, e in STAGES:
            c = agg.setdefault(n, [0, 0.0, 0.0])
            c[0] += 1
            c[1] += e - s
            c[2] = max(c[2], e - s)
        for n, (k, tot, mx) in agg.items():
            print(f"    {n:30s} x{k:<3d} total {tot:6.2f} s   longest {mx:6.2f} s")
    tg.stop()


if __name__ == "__main__":
    main()

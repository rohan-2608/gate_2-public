"""Memory sampler for the debug page. Debug-only: nothing in pipeline/ imports this.

On a Jetson the GPU has no memory of its own: CPU and GPU share one pool ("unified memory"), so the
"VRAM" a part uses is part of the board's RAM. `tegrastats` reports that pool (RAM used of total) and the
GPU load every sample; /proc gives each process's own resident size. So per part we report:

  * board RAM at the start, the peak during the part, and the growth (peak - start)  [tegrastats]
  * GPU load average / peak                                                           [tegrastats]
  * this process's RSS peak, llama-server's RSS and the audio worker's RSS            [/proc]

Concurrent steps overlap (the chest recorder runs while the mannequin and blood checks do), so the
growth of a step is "what the board's memory did while it ran", not a private bill for that step.
Without tegrastats (a laptop) the sampler simply reports nothing.
"""
import os
import re
import shutil
import subprocess
import threading
import time


def _rss_mb(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def _pid_of(pattern):
    r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    pids = [int(p) for p in r.stdout.split() if int(p) != os.getpid()]
    return pids[0] if pids else None


class MemSampler:
    """sample every ~250 ms: (seconds since t0, board RAM MB, GPU %, this process MB, llama-server MB, audio worker MB)."""

    def __init__(self, t0):
        self.t0, self.samples, self.total_mb = t0, [], None
        self.available = bool(shutil.which("tegrastats"))
        self._stop = threading.Event()
        self._p = None
        self._last = {"gpu": None, "ram": None}
        self._pids = {"llama": None, "audio": None}
        self._pids_at = 0.0

    def start(self):
        if not self.available:
            return self
        self._p = subprocess.Popen(["tegrastats", "--interval", "250"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self._p.stdout:
            if self._stop.is_set():
                break
            m, g = re.search(r"RAM (\d+)/(\d+)MB", line), re.search(r"GR3D_FREQ (\d+)%", line)
            if not m:
                continue
            now = time.monotonic()
            if now - self._pids_at > 1.0:                       # the servers can start or restart mid-run
                self._pids = {"llama": _pid_of("llama-serve[r]"), "audio": _pid_of("pipeline.audio --serv[e]")}
                self._pids_at = now
            self.total_mb = int(m.group(2))
            self.samples.append([round(now - self.t0, 2), int(m.group(1)), int(g.group(1)) if g else None,
                                 _rss_mb(os.getpid()), _rss_mb(self._pids["llama"]) if self._pids["llama"] else None,
                                 _rss_mb(self._pids["audio"]) if self._pids["audio"] else None])

    def stop(self):
        self._stop.set()
        if self._p:
            self._p.terminate()

    def window(self, a, b):
        """Memory facts for the span [a, b] (seconds since t0), or None when nothing was sampled in it."""
        s = [x for x in self.samples if a - 0.3 <= x[0] <= b + 0.3] or []
        if not s:
            return None
        ram = [x[1] for x in s]
        gpu = [x[2] for x in s if x[2] is not None]
        col = lambda i: [x[i] for x in s if x[i] is not None]
        return {"ram_start": ram[0], "ram_peak": max(ram), "ram_growth": max(ram) - ram[0],
                "gpu_avg": round(sum(gpu) / len(gpu)) if gpu else None, "gpu_peak": max(gpu) if gpu else None,
                "self_peak": max(col(3)) if col(3) else None, "llama": max(col(4)) if col(4) else None,
                "audio": max(col(5)) if col(5) else None}

    def summary(self, stages):
        """Whole-run facts: the board's total, the level before anything ran, the peak and which step it fell in."""
        if not self.samples:
            return None
        peak = max(self.samples, key=lambda x: x[1])
        owner = next((e["name"] for e in stages if e["t0"] - 0.3 <= peak[0] <= e["t1"] + 0.3), None)
        return {"total_mb": self.total_mb, "baseline_mb": self.samples[0][1], "peak_mb": peak[1],
                "peak_t": peak[0], "peak_step": owner, "headroom_mb": self.total_mb - peak[1],
                "samples": self.samples}

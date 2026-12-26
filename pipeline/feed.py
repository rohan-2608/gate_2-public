"""Rover camera feed: a video file, a camera index, or a stream URL.

Every frame comes with a timestamp in seconds. A file is read in order and
stamped from its frame index, so a recorded clip replays deterministically:
each step consumes exactly the stretch of video it would have watched live,
however long the VLM takes. A live source is drained by a background thread so
OpenCV's internal buffer never goes stale while the VLM is busy, and `flush()`
drops whatever queued up during a slow step.

`tap()` gives a second consumer (the chest window) a reader of its own, so it
records alongside the main loop instead of taking its frames.
"""
import collections
import threading
import time
from pathlib import Path

import cv2


def open_feed(source, start_sec=0.0, record=None, rotate=None):
    """Feed(source), except "fcb" / "neohd" = the FCB camera board (pipeline/camera.py).
    `record` (camera only): also save the frames the pipeline reads to this video file."""
    if isinstance(source, str) and source.lower() in ("fcb", "neohd"):
        from .camera import CameraFeed          # lazy: camera.py imports this module
        return CameraFeed(record=record, rotate=rotate)
    return Feed(source, start_sec)


class Feed:
    def __init__(self, source, start_sec=0.0):
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self.source = source
        self.live = not (isinstance(source, str) and Path(source).is_file())
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 240 else 30.0
        self._idx = 0
        self.start = start_sec          # files: where reading began
        if not self.live:
            self.seek(start_sec)
            return
        # ~2 s of frames: enough to ride out a slow consumer, small enough
        # that a 1080p feed does not pile up gigabytes behind a VLM call.
        self._buf = collections.deque(maxlen=max(4, int(2 * self.fps)))
        self._taps = []                 # tap() queues, filled alongside _buf
        self._cond = threading.Condition()
        self._done = False
        self._thread = threading.Thread(target=self._grab, daemon=True)
        self._thread.start()

    def _grab(self):
        t0 = time.monotonic()
        while not self._done:
            ok, frame = self.cap.read()
            with self._cond:
                if not ok:
                    self._done = True
                else:
                    item = (time.monotonic() - t0, frame)
                    self._buf.append(item)
                    for q in self._taps:
                        q.append(item)
                self._cond.notify_all()

    def read(self, timeout=5.0):
        """Next frame as (t, frame), or None when the feed has ended."""
        if not self.live:
            ok, frame = self.cap.read()
            if not ok:
                return None
            self._idx += 1
            return (self._idx - 1) / self.fps, frame
        with self._cond:
            if not self._cond.wait_for(lambda: self._buf or self._done, timeout):
                return None
            return self._buf.popleft() if self._buf else None

    def frames_for(self, seconds):
        """Yield (t, frame) for the next `seconds` of feed time."""
        t_end = None
        while (item := self.read()) is not None:
            if t_end is None:
                t_end = item[0] + seconds
            if item[0] >= t_end:
                return
            yield item

    def tap(self, seconds, from_t=None):
        """(t, frame) for `seconds` of feed time on a reader of its own, so a
        consumer can run alongside the main loop without taking its frames or
        moving it. A file is opened a second time and read from `from_t`
        (default: where this feed is now); a live source hands the tap every
        frame grabbed from its first read on. Frames are shared: read only."""
        if self.live:
            return self._live_tap(seconds)
        return self._file_tap(seconds, self._idx if from_t is None
                              else int(round(from_t * self.fps)))

    def _file_tap(self, seconds, idx):
        cap = cv2.VideoCapture(self.source)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            t_end = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                t, idx = idx / self.fps, idx + 1
                if t_end is None:
                    t_end = t + seconds
                if t >= t_end:
                    return
                yield t, frame
        finally:
            cap.release()

    def _live_tap(self, seconds):
        q = collections.deque(maxlen=self._buf.maxlen)
        with self._cond:
            self._taps.append(q)
        try:
            t_end = None
            while True:
                with self._cond:
                    if not self._cond.wait_for(lambda: q or self._done, 5.0) or not q:
                        return
                    t, frame = q.popleft()
                if t_end is None:
                    t_end = t + seconds
                if t >= t_end:
                    return
                yield t, self._decode(frame)
        finally:
            with self._cond:
                self._taps.remove(q)

    def _decode(self, frame):
        """A grabbed frame as the pipeline sees it (CameraFeed: raw 4:2:2 -> BGR, upright)."""
        return frame

    def seek(self, t):
        """Files only: carry on reading from `t` seconds."""
        self._idx = int(round(t * self.fps))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self._idx)

    def flush(self):
        """Drop frames queued on a live feed (no-op for a file)."""
        if self.live:
            with self._cond:
                self._buf.clear()

    def close(self):
        if self.live:
            self._done = True
            self._thread.join(timeout=2.0)   # never release mid-read
        self.cap.release()

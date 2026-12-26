"""Write browser-playable H.264 video from Python.

The Jetson's OpenCV (pip build) cannot write H.264 (`avc1` / `H264` fail to open) and has no GStreamer
support, so `cv2.VideoWriter` can only make MPEG-4 Part 2 ("mp4v"), which Chrome and Firefox cannot decode.
GStreamer's `x264enc` is installed system-wide and fast (58 fps on 720x1280, ~4 Mb/s), so the frames are
piped to a `gst-launch-1.0` process. If GStreamer or x264enc is missing it falls back to `mp4v` and says so.
"""
import shutil
import subprocess
import sys

import cv2

_gst = None


def h264_available() -> bool:
    """True when gst-launch-1.0 and the x264enc element exist (checked once)."""
    global _gst
    if _gst is None:
        _gst = bool(shutil.which("gst-launch-1.0") and shutil.which("gst-inspect-1.0")
                    and subprocess.run(["gst-inspect-1.0", "x264enc"], capture_output=True).returncode == 0)
    return _gst


class H264Writer:
    """write(frame) / release(), like cv2.VideoWriter. Frames are BGR uint8 of exactly `size` = (width, height)."""

    def __init__(self, path, fps, size, bitrate_kbps=4000):
        w, h = size
        self.size, self.path = size, str(path)
        cmd = ["gst-launch-1.0", "-q", "fdsrc", "fd=0", f"blocksize={w * h * 3}", "!",
               "rawvideoparse", f"width={w}", f"height={h}", "format=bgr", f"framerate={max(1, round(fps))}/1", "!",
               "videoconvert", "!", "x264enc", "speed-preset=ultrafast", "tune=zerolatency",
               f"bitrate={bitrate_kbps}", "!", "h264parse", "!", "qtmux", "!", "filesink", f"location={self.path}"]
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame):
        try:
            self._p.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError):
            raise RuntimeError(f"H.264 encoder stopped: {self._p.stderr.read().decode(errors='replace')[-300:]}")

    def release(self):
        try:
            self._p.stdin.close()
        except OSError:
            pass
        try:
            self._p.wait(timeout=60)                    # the MP4 index is written when the stream ends
        except subprocess.TimeoutExpired:
            self._p.kill()
        if self._p.returncode:
            print(f"WARNING: H.264 encoder exited with {self._p.returncode} for {self.path}", file=sys.stderr)


class _Mp4vWriter:
    """The OpenCV fallback: plays in VLC and ffmpeg, NOT in Chrome or Firefox."""

    def __init__(self, path, fps, size):
        self._w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame):
        self._w.write(frame)

    def release(self):
        self._w.release()


def open_writer(path, fps, size):
    """H.264 when possible, else mp4v with a warning."""
    if h264_available():
        return H264Writer(path, fps, size)
    print("WARNING: no GStreamer x264enc: writing MPEG-4 Part 2, which browsers cannot play "
          "(convert with: ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4)", file=sys.stderr)
    return _Mp4vWriter(path, fps, size)


def is_browser_playable(path) -> bool:
    """Whether the first video stream is H.264 / VP9 / AV1 (what Chrome and Firefox decode in an MP4/WebM)."""
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    tag = code.to_bytes(4, "little", signed=False).decode("ascii", "replace").lower() if code > 0 else ""
    return tag in ("avc1", "h264", "x264", "vp09", "vp90", "av01")


def make_browser_playable(src, dst) -> bool:
    """Copy src to dst; if src is not browser-playable, re-encode it to H.264. Returns True if dst plays in a browser."""
    if is_browser_playable(src) or not h264_available():
        shutil.copy(src, dst)
        return is_browser_playable(dst)
    cap = cv2.VideoCapture(str(src))
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    out = H264Writer(dst, fps if fps > 0 else 15, (w, h))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
    out.release()
    cap.release()
    return True

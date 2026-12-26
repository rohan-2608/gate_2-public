"""H.264 output for browsers. Needs cv2 + numpy; the H.264 tests need GStreamer's x264enc (the Orin has it).

Run with pytest, or directly: python tests/test_video_out.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
from pipeline import video_out as vo  # noqa: E402


def clip(path, writer_factory, n=24, size=(320, 240)):
    w = writer_factory(path, 15, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), (i * 10) % 255, np.uint8))
    w.release()


def info(path):
    c = cv2.VideoCapture(str(path))
    r = (int(c.get(cv2.CAP_PROP_FRAME_COUNT)), int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    c.release()
    return r


def test_h264_round_trip_is_browser_playable():
    if not vo.h264_available():
        print("  (skipped: no GStreamer x264enc here)")
        return
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.mp4"
        clip(p, vo.H264Writer, n=24, size=(320, 240))
        assert info(p) == (24, 320, 240)
        assert vo.is_browser_playable(p)
        q = Path(d) / "portrait.mp4"                                    # a rotated (portrait) recording
        clip(q, vo.H264Writer, n=10, size=(240, 320))
        assert info(q) == (10, 240, 320) and vo.is_browser_playable(q)


def test_mp4v_is_not_playable_and_gets_converted():
    if not vo.h264_available():
        print("  (skipped: no GStreamer x264enc here)")
        return
    with tempfile.TemporaryDirectory() as d:
        old = Path(d) / "old.mp4"
        clip(old, vo._Mp4vWriter, n=20)
        assert not vo.is_browser_playable(old)                           # what --record used to write
        new = Path(d) / "new.mp4"
        assert vo.make_browser_playable(old, new)
        assert vo.is_browser_playable(new) and info(new)[0] == 20


def test_playable_clip_is_just_copied():
    if not vo.h264_available():
        print("  (skipped: no GStreamer x264enc here)")
        return
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.mp4", Path(d) / "b.mp4"
        clip(a, vo.H264Writer)
        assert vo.make_browser_playable(a, b) and a.read_bytes() == b.read_bytes()


def test_falls_back_to_mp4v_without_gstreamer():
    old = vo._gst
    vo._gst = False                                                      # pretend GStreamer is missing
    try:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.mp4"
            w = vo.open_writer(p, 15, (160, 120))
            assert isinstance(w, vo._Mp4vWriter)
            for _ in range(5):
                w.write(np.zeros((120, 160, 3), np.uint8))
            w.release()
            assert info(p)[0] == 5
    finally:
        vo._gst = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

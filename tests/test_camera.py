"""The FCB camera adapter, without a camera: board detection, colour packing, and decimation.

Run with pytest, or directly: python tests/test_camera.py   (needs cv2 + numpy)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
from pipeline import camera as cam  # noqa: E402

LISTING = """USB3 NeoHD: USB3Neo 012099 (usb-3610000.usb-2.1):
\t/dev/video0
\t/dev/video1
\t/dev/media0

NVIDIA Tegra Video Input Device (platform:tegra-camrtc-capture-vi):
\t/dev/media1
"""


def test_parse_and_find_camera():
    g = cam.parse_v4l2_list(LISTING)
    assert g == {"USB3 NeoHD: USB3Neo 012099": ["/dev/video0", "/dev/video1"],
                 "NVIDIA Tegra Video Input Device": []}
    dev, board, uid = cam.find_camera(g, uid_of=lambda n: "04b4:00f9", capable=lambda n: n == "/dev/video0")
    assert (dev, board, uid) == ("/dev/video0", "NeoHD", "04b4:00f9")
    # by name when the USB id is unknown; never another camera in its place
    assert cam.find_camera({"Some FCB board": ["/dev/video4"]}, uid_of=lambda n: None, capable=lambda n: True)[0] == "/dev/video4"
    for bad in ({}, {"Integrated Webcam": ["/dev/video0"]}):
        try:
            cam.find_camera(bad, uid_of=lambda n: None, capable=lambda n: True)
            assert False
        except RuntimeError as e:
            assert "no FCB camera" in str(e)


def test_usb2_fallback_is_refused():
    assert cam.USB2_FALLBACK_ID == "04b4:00f8" and "USB 2" in cam.CAMERA_BOARD_USB_IDS[cam.USB2_FALLBACK_ID]
    assert cam.find_camera({"x NeoHD": ["/dev/video0"]}, uid_of=lambda n: "04b4:00f8", capable=lambda n: True)[2] == cam.USB2_FALLBACK_ID


def test_colour_packing():
    # a YUYV frame of mid-grey with a strong red tint (V high): BGR must come out red-dominant
    yuyv = np.zeros((4, 4, 2), np.uint8)
    yuyv[..., 0], yuyv[..., 1] = 128, 255                      # Y=128, V (odd bytes) / U (even) = 255 for YUYV: U,V alternate
    yuyv[:, :, 1] = np.tile([128, 255], (4, 2))                # U=128, V=255 -> red
    bgr = cv2.cvtColor(yuyv, cam.yuv422_to_bgr_code("YUYV"))
    assert bgr[..., 2].mean() > bgr[..., 0].mean() + 40        # red channel well above blue
    uyvy = yuyv[..., ::-1].copy()                              # same picture, UYVY byte order
    assert np.allclose(cv2.cvtColor(uyvy, cam.yuv422_to_bgr_code("UYVY")), bgr, atol=2)
    assert cam.yuv422_to_bgr_code("UYVY") != cam.yuv422_to_bgr_code("YUYV")


class Fake60:
    """A 59.94 fps camera: read() blocks one frame period, returns raw 4:2:2 frames tagged by number."""
    def __init__(self):
        self.n = 0

    def read(self):
        time.sleep(1 / 59.94)
        self.n += 1
        f = np.full((8, 8, 2), self.n % 250, np.uint8)
        return True, f

    def release(self):
        pass


def test_decimates_to_camera_fps_and_returns_bgr():
    feed = cam.CameraFeed(capture=Fake60(), fps=15.0)
    try:
        got = []
        for t, frame in feed.frames_for(2.0):
            got.append((t, frame))
        n = len(got)
        assert 24 <= n <= 36, n                                # ~15 fps over 2 s (not 60)
        assert all(f.shape == (8, 8, 3) for _, f in got)       # converted to BGR on read
        ts = [t for t, _ in got]
        assert all(b > a for a, b in zip(ts, ts[1:]))
        assert feed.received > 3 * feed.kept * 0.8             # all frames dequeued, ~1 in 4 kept
        assert feed.live and feed.fps == 15.0
        feed.flush()
        assert len(feed._buf) == 0
    finally:
        feed.close()


class Wide:
    """A 16:9 camera: 1080p-shaped frames, much smaller (9 x 16)."""
    def read(self):
        time.sleep(1 / 59.94)
        return True, np.full((9, 16, 3), 120, np.uint8)

    def release(self):
        pass


def test_recording_saves_what_was_read():
    import tempfile
    for rotate, size in ((0, (1280, 720)), (90, (720, 1280))):       # short side 720; rotated = portrait
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "live.mp4"
            feed = cam.CameraFeed(capture=Wide(), fps=15.0, record=str(path), rotate=rotate)
            try:
                n = len([1 for _ in feed.frames_for(1.5)])
            finally:
                feed.close()                                       # closing finalises the file
            c = cv2.VideoCapture(str(path))
            frames = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
            got = (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            c.release()
        assert got == size and abs(frames - n) <= 1, (rotate, got, frames, n)


def test_rotation_turns_the_picture_upright():
    class OneFrame:
        def read(self):
            time.sleep(0.01)
            f = np.zeros((4, 6, 3), np.uint8)               # 4 rows x 6 cols; a marker in the top-left corner
            f[0, 0] = 255
            return True, f

        def release(self):
            pass
    expect = {0: ((4, 6), (0, 0)), 90: ((6, 4), (0, 3)), 180: ((4, 6), (3, 5)), 270: ((6, 4), (5, 0))}
    for deg, (shape, marker) in expect.items():             # clockwise: top-left -> top-right after 90
        feed = cam.CameraFeed(capture=OneFrame(), fps=15.0, rotate=deg)
        try:
            _, frame = feed.read()
        finally:
            feed.close()
        assert frame.shape[:2] == shape and frame[marker].all() and frame.sum() == 3 * 255, (deg, frame.shape)
    try:
        cam.CameraFeed(capture=OneFrame(), rotate=45)
        assert False
    except ValueError:
        pass


def test_dead_camera_fails_early():
    class Dead:
        def read(self):
            time.sleep(0.01)
            return False, None
    from pipeline import config as C
    old, C.CAMERA_FIRST_FRAME_S = C.CAMERA_FIRST_FRAME_S, 0.5
    try:
        cam.CameraFeed(capture=Dead())
        assert False
    except RuntimeError as e:
        assert "no frames" in str(e)
    finally:
        C.CAMERA_FIRST_FRAME_S = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

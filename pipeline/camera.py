"""The Sony FCB camera on its USB interface board (Cypress FX3: "USB3 NeoHD"), as a live Feed.

    python run_gate2.py fcb --id 7        # "fcb" (or "neohd") = this camera, found by its USB ID

Copied and trimmed from the recorder in ~/fcb_orin (fcb_base_driver/devices.py and frame_grabber.py),
so gate_2 does not depend on that folder; fix camera quirks THERE first, then mirror them here.
What those files learned the hard way, kept here:

  * Identify the camera by its USB ID / card name, never by /dev/video order or a trial open: the
    board "wedges" after enough open/close churn (every later open times out until it is replugged),
    so it is opened ONCE and kept open for the session.
  * The board only streams raw 4:2:2 at 1920x1080 (YUYV on the NeoHD, UYVY on the Oppila board), so
    ask for 1080p and decimate in software. A frame is 4 MB raw, 6 MB as BGR (~370 MB/s at 60 fps).
  * The grab thread only dequeues. The colour conversion is done where the frame is consumed
    (read()): converting on the thread that services the V4L2 queue starved it and hitched the stream.
    It dequeues EVERY frame (~60/s) and keeps one in ~4, so the queue never backs up.
  * 04b4:00f8 is the NeoHD on a USB 2 link, which cannot carry 1080p: it opens and delivers nothing.
"""
import collections
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2

from . import config as C
from .feed import Feed
from .video_out import open_writer

#: Substrings of v4l2's "Card type" for this camera across the boards it ships on.
FCB_NAME_HINTS = ("neohd", "fcb", "harrier")
#: Interface boards that carry the FCB, by USB ID.
CAMERA_BOARD_USB_IDS = {"04b4:00f9": "NeoHD", "04b4:00f8": "NeoHD (USB 2 fallback)", "04b4:0040": "Oppila LVDS-USB3"}
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
USB2_FALLBACK_ID = "04b4:00f8"
#: Boards whose serial bridge holds VISCA replies back until a full 32-byte packet (visca_link pads for them).
CHUNKED_REPLY_USB_IDS = {"04b4:0040"}
VISCA_BAUDS = (9600, 38400, 115200)     # the baud is a persistent camera setting; 9600 out of the box
V4L2_LIST_TIMEOUT = 20          # the Oppila board's slow UVC queries took 5.1 s on an Orin NX
NO_FRAMES_GIVE_UP_S = 5.0       # reads failing this long = the stream is gone


def list_v4l2_devices():
    """{card name: [/dev/video nodes]} from `v4l2-ctl --list-devices`; None if v4l2-ctl is missing."""
    try:
        out = subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True, text=True,
                             timeout=V4L2_LIST_TIMEOUT).stdout
    except FileNotFoundError:
        return None
    return parse_v4l2_list(out)


def parse_v4l2_list(output):
    groups, card = {}, None
    for line in output.splitlines():
        if not line.strip():
            card = None
        elif not line.startswith(("\t", " ")):
            card = line.split(" (")[0].strip()
            groups[card] = []
        elif card is not None and line.strip().startswith("/dev/video"):
            groups[card].append(line.strip())
    return groups


def usb_id(node):
    """'vvvv:pppp' of the USB device behind a /dev video or tty node, or None."""
    link = next((Path("/sys/class") / sub / os.path.basename(node) / "device"
                 for sub in ("video4linux", "tty") if (Path("/sys/class") / sub / os.path.basename(node)).exists()), None)
    if link is None:
        return None
    dev = link.resolve().parent
    try:
        return f"{(dev / 'idVendor').read_text().strip()}:{(dev / 'idProduct').read_text().strip()}"
    except OSError:
        return None


def capture_capable(device):
    """True if the node can capture video (a UVC camera also has metadata-only nodes)."""
    try:
        out = subprocess.run(["v4l2-ctl", "-d", device, "--list-formats"], capture_output=True,
                             text=True, timeout=5).stdout
        return "Video Capture" in out
    except (FileNotFoundError, subprocess.SubprocessError):
        return True


def find_camera(groups=None, uid_of=usb_id, capable=capture_capable):
    """(device, board name, usb id) of the FCB camera, or raises. Chooses by what v4l2 reports,
    never by opening it, and never substitutes some other camera for a missing one."""
    groups = list_v4l2_devices() if groups is None else groups
    if groups is None:
        raise RuntimeError("v4l2-ctl is not installed, so the camera cannot be identified by USB ID")
    for card, nodes in groups.items():
        board = next((CAMERA_BOARD_USB_IDS[uid_of(n)] for n in nodes if uid_of(n) in CAMERA_BOARD_USB_IDS), None)
        if board is None and any(h in card.lower() for h in FCB_NAME_HINTS):
            board = card
        if board is None:
            continue
        for n in nodes:
            if capable(n):
                return n, board, uid_of(n)
        raise RuntimeError(f'found "{card}" but none of its nodes can capture video')
    raise RuntimeError(f"no FCB camera on USB (looked for cards named {FCB_NAME_HINTS} and USB IDs "
                       f"{tuple(CAMERA_BOARD_USB_IDS)}); is it plugged in?")


def find_visca():
    """(serial port, baud) of the camera's control channel: a /dev/ttyACM* that belongs to a known
    camera board AND answers a VISCA zoom inquiry (twice: stray bytes can pass once, a camera always can).
    Raises with the reason when there is none."""
    import glob
    from . import visca
    from .visca_link import ViscaLink
    ports = sorted(p for p in glob.glob("/dev/ttyACM*") if usb_id(p) in CAMERA_BOARD_USB_IDS)
    if not ports:
        raise RuntimeError("no camera control port: no /dev/ttyACM* belongs to the camera board "
                           f"(USB IDs {tuple(CAMERA_BOARD_USB_IDS)}); is it plugged in?")
    last = None
    for port in ports:
        for baud in VISCA_BAUDS:
            try:
                with ViscaLink(port, baud, timeout=1.5 if usb_id(port) in CHUNKED_REPLY_USB_IDS else 0.3) as link:
                    for _ in range(2):
                        reply = link.inquiry(visca.zoom_pos_inq())
                        if len(reply) != 5 or reply[0] != 0x50 or any(b > 0x0F for b in reply[1:]):
                            raise ValueError(f"not a zoom reply: {reply.hex()}")
                return port, baud
            except RuntimeError as e:
                if "locked by another process" in str(e):
                    raise RuntimeError(f"{port} is in use by another program (the ROS driver, the recorder, "
                                       f"or another camera tool); stop it first") from e
                last = e
            except Exception as e:
                last = e
    raise RuntimeError(f"found {ports} but none answered VISCA ({last})")


def open_capture(device, width=1920, height=1080):
    """V4L2 capture handing back RAW frames (conversion done by the consumer, see the module note)."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    return cap


def fourcc_of(cap):
    """The pixel format the capture negotiated ('YUYV' or 'UYVY')."""
    return int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", "replace").strip("\0 ")


def yuv422_to_bgr_code(fourcc):
    """YUYV and UYVY frames have the same shape; only the negotiated format says which. Decoding one
    as the other still gives a picture, with the wrong colours - easy to miss."""
    return cv2.COLOR_YUV2BGR_UYVY if fourcc == "UYVY" else cv2.COLOR_YUV2BGR_YUY2


class CameraFeed(Feed):
    """The FCB camera as a live Feed: the same read() / frames_for() / flush() the pipeline already
    uses, at CAMERA_FPS, frames as BGR. `capture` (any object with read() -> (ok, frame)) bypasses
    camera detection; tests use it."""

    def __init__(self, device=None, fps=None, capture=None, fourcc=None, record=None, rotate=None):
        self.live, self.start, self._idx, self._thread = True, 0.0, 0, None
        self._record, self._writer = record, None
        self.rotate = C.CAMERA_ROTATE if rotate is None else rotate
        if self.rotate not in ROTATIONS:
            raise ValueError(f"rotate must be one of {sorted(ROTATIONS)} (degrees clockwise), got {self.rotate!r}")
        self.board = self.device = None
        if capture is None:
            device, self.board, uid = find_camera() if device is None else (device, "given", usb_id(device))
            if uid == USB2_FALLBACK_ID:
                raise RuntimeError("the camera is on a USB 2 link, which cannot carry its 1080p video (no frames "
                                   "would arrive). Use a USB 3 port and cable, and check `lsusb -t` shows 5000M")
            capture = open_capture(device)
            if capture is None:
                raise RuntimeError(f"cannot open {device}")
            fourcc = fourcc_of(capture)
        self.cap, self.device, self.fourcc = capture, device, fourcc or "YUYV"
        self._yuv = yuv422_to_bgr_code(self.fourcc)
        self.fps = float(fps or C.CAMERA_FPS)
        self._min_dt = 0.9 / self.fps                       # keeps one camera frame in ~4 at 59.94 fps
        self._buf = collections.deque(maxlen=max(4, int(2 * self.fps)))   # raw frames: ~2 s, ~120 MB
        self._taps = []                                     # Feed.tap() readers (the chest window)
        self._cond = threading.Condition()
        self._done = False
        self.received = self.kept = 0
        self._thread = threading.Thread(target=self._grab, daemon=True, name="fcb-grab")
        self._thread.start()
        with self._cond:                                    # fail early, not 5 s into the first triage
            if not self._cond.wait_for(lambda: self._buf or self._done, C.CAMERA_FIRST_FRAME_S):
                self._done = True
            if not self._buf:
                raise RuntimeError(f"no frames from {device} within {C.CAMERA_FIRST_FRAME_S:.0f} s")

    def _grab(self):
        t0, last, bad_since = time.monotonic(), -1e9, None
        while not self._done:
            ok, raw = self.cap.read()
            now = time.monotonic()
            if not ok:
                bad_since = bad_since or now
                if now - bad_since > NO_FRAMES_GIVE_UP_S:
                    break
                time.sleep(0.05)
                continue
            bad_since = None
            self.received += 1
            t = now - t0
            if t - last < self._min_dt:
                continue                                    # dequeued (the queue must drain), not kept
            last = t
            self.kept += 1
            with self._cond:
                self._buf.append((t, raw))
                for q in self._taps:
                    q.append((t, raw))
                self._cond.notify_all()
        with self._cond:
            self._done = True
            self._cond.notify_all()

    def read(self, timeout=5.0):
        item = super().read(timeout)
        if item is None:
            return None
        t, raw = item
        frame = self._decode(raw)
        if self._record:
            if self._writer is None:                        # short side 720 px, so a long session stays small
                h, w = frame.shape[:2]
                size = (round(w * 720 / min(h, w) / 2) * 2, round(h * 720 / min(h, w) / 2) * 2)
                self._writer = open_writer(self._record, self.fps, size)
                self._size = size
            self._writer.write(cv2.resize(frame, self._size))
        return t, frame

    def _decode(self, raw):
        """BGR and upright - for read() and for a tap() (the chest window), on the consumer's thread."""
        # two channels per pixel = raw 4:2:2 (CONVERT_RGB stuck); anything else is already BGR
        frame = cv2.cvtColor(raw, self._yuv) if raw.ndim == 3 and raw.shape[2] == 2 else raw
        if ROTATIONS[self.rotate] is not None:              # upright BEFORE anything sees it (pose, VLM, chest)
            frame = cv2.rotate(frame, ROTATIONS[self.rotate])
        return frame

    def close(self):
        if self._writer is not None:
            self._writer.release()
        self._done = True
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            return      # still inside a V4L2 read(): releasing under it risks wedging the board; exit closes the fd
        self.cap.release()

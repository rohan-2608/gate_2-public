"""Control the FCB camera from Python or the command line. Direct VISCA over USB serial, no ROS.

    python -m pipeline.camera_ctl status              # what the camera is set to
    python -m pipeline.camera_ctl zoom 1              # 1 (wide) .. 30
    python -m pipeline.camera_ctl focus auto          # auto | manual [position] | push
    python -m pipeline.camera_ctl daynight day         # day | night | auto
    python -m pipeline.camera_ctl stabilizer on        # on | off
    python -m pipeline.camera_ctl brightness 1         # -7 .. +7, 0 = normal
    python -m pipeline.camera_ctl shutter 500          # 1/500 s (less motion blur); `shutter auto` goes back
    python -m pipeline.camera_ctl check                # is it healthy? link speed, VISCA, real frames

    with CameraControl() as cam:
        cam.zoom(1); cam.focus("auto"); print(cam.status())

Six settings, nothing else on purpose. Everything else the camera has (white balance, defog, noise
reduction, flip ...) stays as it is. Only ONE program may hold the control port (the ROS driver, the
recorder and this all want it); a second one is refused with a message saying so.
"""
import sys
import time

from . import visca
from .camera import find_visca
from .visca_link import ViscaError, ViscaLink, _check_position_reply

ZOOM_RANGE = (1, 30)
BRIGHTNESS_RANGE = (-7, 7)
ZOOM_SETTLE_S = 15.0            # the lens needs a few seconds for a big move


class CameraError(RuntimeError):
    pass


class CameraControl:
    """The camera's control channel. Use as a context manager (it holds the serial port while open).
    `link` (anything with command() and inquiry()) replaces the serial port; tests use it."""

    def __init__(self, link=None):
        self._own = link is None
        if link is None:
            port, baud = find_visca()
            link = ViscaLink(port, baud)
            self.port, self.baud = port, baud
        self.link = link

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._own:
            self.link.close()

    def _do(self, packet):
        try:
            self.link.command(packet)
        except ViscaError as e:
            raise CameraError(f"the camera refused that: {e}") from e

    def _ask(self, packet):
        return self.link.inquiry(packet)

    # ------------------------------------------------------------- the six settings

    def zoom(self, ratio=None, wait=True):
        """Set the zoom (1 .. 30, 1 = fully wide) and wait for the lens to arrive; None just reads it.
        Returns the ratio the camera is at."""
        if ratio is not None:
            if not ZOOM_RANGE[0] <= ratio <= ZOOM_RANGE[1]:
                raise ValueError(f"zoom must be {ZOOM_RANGE[0]}..{ZOOM_RANGE[1]}, got {ratio}")
            target = visca.ratio_to_position(ratio)
            self._do(visca.zoom_direct(target))
            t0 = time.monotonic()
            while wait and time.monotonic() - t0 < ZOOM_SETTLE_S:
                time.sleep(0.4)
                if abs(self._zoom_position() - target) <= 8:
                    break
        return round(visca.position_to_ratio(self._zoom_position()), 2)

    def _zoom_position(self):
        reply = self._ask(visca.zoom_pos_inq())
        _check_position_reply(reply, "zoom")
        return visca.parse_nibbles(reply, 4)

    def focus(self, mode, position=None):
        """"auto"; "manual" (optionally at a position, 4096 far .. 61440 near); or "push" = focus once, then hold."""
        if mode == "auto":
            self._do(visca.focus_auto(True))
        elif mode in ("manual", "push"):
            self._do(visca.focus_auto(False))
            if mode == "push":
                self._do(visca.focus_one_push())
            elif position is not None:
                self._do(visca.focus_direct(position))
        else:
            raise ValueError(f'focus must be "auto", "manual" or "push", got {mode!r}')

    def daynight(self, mode):
        """"day" (normal colour), "night" (infrared-sensitive black and white) or "auto" (the camera switches)."""
        if mode == "auto":
            self._do(visca.auto_icr(True))
            return
        if mode not in ("day", "night"):
            raise ValueError(f'daynight must be "day", "night" or "auto", got {mode!r}')
        self._do(visca.auto_icr(False))
        self._do(visca.icr(visca.ICR_DAY if mode == "day" else visca.ICR_NIGHT))

    def stabilizer(self, on):
        """Electronic image stabilizer; crops the picture slightly when on."""
        self._do(visca.stabilizer(bool(on)))

    def brightness(self, level):
        """-7 .. +7 steps (1.5 dB each) around the automatic exposure; 0 = normal."""
        if not BRIGHTNESS_RANGE[0] <= level <= BRIGHTNESS_RANGE[1] or level != int(level):
            raise ValueError(f"brightness must be a whole number {BRIGHTNESS_RANGE[0]}..{BRIGHTNESS_RANGE[1]}")
        self._do(visca.exp_comp_on(True))
        self._do(visca.exp_comp_direct(7 + int(level)))

    def shutter(self, speed):
        """A shutter speed, as the x in 1/x s (e.g. 500), to cut motion blur: the camera keeps iris and
        gain automatic. Nearest available speed is used. "auto" gives exposure back to the camera."""
        if speed == "auto":
            self._do(visca.ae_mode(visca.AE_MODES["auto"]))
            return
        position = min(range(len(visca.SHUTTER_SPEEDS)), key=lambda i: abs(visca.SHUTTER_SPEEDS[i] - speed))
        self._do(visca.ae_mode(visca.AE_MODES["shutter_priority"]))
        self._do(visca.shutter_direct(position))

    # ------------------------------------------------------------------ reading

    def status(self):
        """Everything readable, in plain units. A value the camera did not answer is None."""
        def get(packet, decode):
            try:
                return decode(self._ask(packet))
            except Exception:
                return None

        one = visca.parse_byte
        pos = lambda r: visca.parse_nibbles(r, 4)
        ae_name = {v: k for k, v in visca.AE_MODES.items()}
        auto_icr = get(visca.auto_icr_inq(), one)
        icr = get(visca.icr_inq(), lambda r: visca.ICR_NAMES.get(one(r)))
        shutter = get(visca.shutter_pos_inq(), pos)
        iris = get(visca.iris_pos_inq(), pos)
        gain = get(visca.gain_pos_inq(), pos)
        comp_on = get(visca.exp_comp_mode_inq(), one)
        comp = get(visca.exp_comp_pos_inq(), pos)
        zoom_pos = get(visca.zoom_pos_inq(), pos)
        model = get(visca.version_inq(), visca.parse_model)
        return {
            "model": None if model is None else ("FCB-EV9520L" if model == visca.MODEL_FCB_EV9520L else f"model 0x{model:04X}"),
            "zoom": None if zoom_pos is None else round(visca.position_to_ratio(zoom_pos), 2),
            "focus": {2: "auto", 3: "manual"}.get(get(visca.focus_mode_inq(), one)),
            "focus_position": get(visca.focus_pos_inq(), pos),
            "daynight": None if auto_icr is None else ("auto" if auto_icr in (2, 4) else "day" if icr == "day" else icr),
            "stabilizer": {2: "on", 3: "off", 0: "hold"}.get(get(visca.stabilizer_inq(), one)),
            "exposure": ae_name.get(get(visca.ae_mode_inq(), one)),
            "shutter": None if shutter is None or shutter >= len(visca.SHUTTER_SPEEDS) else f"1/{visca.SHUTTER_SPEEDS[shutter]}",
            "iris": None if iris is None else ("closed" if iris == 0 else f"F{visca.IRIS_F[iris]:g}" if iris in visca.IRIS_F else f"0x{iris:02X}"),
            "gain_db": None if gain is None or not 1 <= gain <= len(visca.GAIN_DB) else visca.GAIN_DB[gain - 1],
            "brightness": None if comp is None or comp_on is None else (comp - 7 if comp_on == 2 else 0),
        }

    # -------------------------------------------------------------------- setup

    def setup(self, settings):
        """Apply {"zoom": 1, "focus": "auto", "daynight": "day", "stabilizer": False, "brightness": 0,
        "shutter": "auto"} (any subset). Returns what was applied."""
        for key, value in settings.items():
            if key not in ("zoom", "focus", "daynight", "stabilizer", "brightness", "shutter"):
                raise ValueError(f"unknown camera setting {key!r}")
            getattr(self, key)(value)
        return dict(settings)


# ---------------------------------------------------------------------- command line


def format_status(s):
    names = {"zoom": "zoom", "focus": "focus", "focus_position": "focus position", "daynight": "day / night",
             "stabilizer": "stabilizer", "exposure": "exposure", "shutter": "shutter", "iris": "iris",
             "gain_db": "gain (dB)", "brightness": "brightness"}
    rows = [f"  {'camera':16s}{s['model']}"] + [f"  {label:16s}{'?' if s[k] is None else s[k]}" for k, label in names.items()]
    return "\n".join(rows)


def check():
    """A 10-second health check; returns True when everything needed is fine."""
    import cv2
    import numpy as np

    from .camera import CameraFeed, find_camera
    ok = True

    def say(good, text):
        nonlocal ok
        ok = ok and good
        print(("  ok   " if good else "  FAIL ") + text, flush=True)
    try:
        device, board, uid = find_camera()
        speed = open(f"/sys/class/video4linux/{device.split('/')[-1]}/device/../speed").read().strip()
        say(uid != "04b4:00f8" and int(speed) >= 5000,
            f"camera board {board} [{uid}] on {device}, USB link {speed} Mb/s"
            + ("" if int(speed) >= 5000 else "  -> needs USB 3 (5000): use a USB 3 port and cable, then check `lsusb -t`"))
    except Exception as e:
        say(False, f"camera video: {e}")
        return False
    try:
        with CameraControl() as cam:
            st = cam.status()
        say(st["model"] == "FCB-EV9520L", f"control (VISCA) answers: {st['model']}, zoom {st['zoom']}x, focus {st['focus']}, "
                                          f"day/night {st['daynight']}")
    except Exception as e:
        say(False, f"camera control: {e}")
    try:
        feed = CameraFeed()
        got = [(t, f) for t, f in feed.frames_for(3.0)]
        feed.close()
        ts = [t for t, _ in got]
        fps = (len(got) - 1) / (ts[-1] - ts[0])
        gap = max(b - a for a, b in zip(ts, ts[1:]))
        gray = cv2.cvtColor(got[-1][1], cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        say(fps > 13 and gap < 0.15, f"frames: {fps:.1f} fps, longest gap {gap * 1000:.0f} ms, {got[-1][1].shape[1]}x{got[-1][1].shape[0]}")
        say(10 < gray.mean() < 245, f"picture: mean brightness {gray.mean():.0f}/255, sharpness {sharp:.0f}"
                                    + ("" if sharp > 50 else "  (blurry: out of focus, or a lens cap / wall right in front?)"))
        if "--frame" in sys.argv:
            path = sys.argv[sys.argv.index("--frame") + 1]
            cv2.imwrite(path, got[-1][1])
            print(f"  saved a frame to {path}")
    except Exception as e:
        say(False, f"video frames: {e}")
    print("\ncamera OK" if ok else "\ncamera NOT ready")
    return ok


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, args = a[0], a[1:]
    if cmd == "check":
        return 0 if check() else 1
    num = lambda x: float(x) if "." in x else int(x)
    try:
        with CameraControl() as cam:
            if cmd == "status":
                print(format_status(cam.status()))
                return 0
            if cmd == "zoom":
                print(f"zoom {cam.zoom(float(args[0]))}x")
            elif cmd == "focus":
                cam.focus(args[0], int(args[1]) if len(args) > 1 else None)
            elif cmd == "daynight":
                cam.daynight(args[0])
            elif cmd == "stabilizer":
                cam.stabilizer(args[0] == "on")
            elif cmd == "brightness":
                cam.brightness(num(args[0]))
            elif cmd == "shutter":
                cam.shutter("auto" if args[0] == "auto" else int(args[0]))
            else:
                print(f"unknown command {cmd!r}\n{__doc__}")
                return 2
            print(format_status(cam.status()))
    except (CameraError, ValueError, IndexError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Gate 2 first-pass triage of one casualty from the rover camera.

    python run_gate2.py SOURCE --id 7 [--lat 38.9 --lon -77.0] [--out runs]

SOURCE is a video file, a camera index (0) or a stream URL (rtsp://...).
Writes runs/<id>/report.json, image.jpg (the report image) and annotated.jpg.
For a live run, keep one Gate2Triage alive and call assess() per casualty so
the models stay loaded (pipeline/triage.py).

Testing on a short recorded clip (10-20 s):
    python run_gate2.py clip.mp4 --short-clip --save-frames --mute
Add --posture rules to read the posture from YOLO keypoints instead of the VLM.

Serve mode (--serve): models loaded and the camera open ONCE, then one casualty per "arrival". The arrival is a
flag file (work/flag/arrive, or --flag PATH) - write the casualty id into it (scripts/arrive.sh 31) or press Enter
- which simulates the autonomy stack saying "parked at casualty 31". Each casualty prints and appends to
--events (JSON lines) three events: capture_start, capture_done (the rover can drive on), report.
"""
import argparse
import json
import select
import sys
import time
from pathlib import Path

from pipeline import config as C
from pipeline.feed import open_feed
from pipeline.triage import Gate2Triage


CAMERA_ONLY = {"--zoom": lambda a: a.zoom is not None, "--no-camera-setup": lambda a: a.no_camera_setup,
               "--rotate": lambda a: a.rotate is not None, "--record": lambda a: a.record}
FILE_ONLY = {"--short-clip": lambda a: a.short_clip, "--start-sec": lambda a: a.start_sec != 0.0}


def unused_flag_warnings(a):
    """One line per flag the chosen SOURCE ignores, so a flag never silently does nothing."""
    camera = str(a.source).lower() in ("fcb", "neohd")
    is_file = Path(a.source).is_file()
    out = [f"{flag} is ignored: it only applies to the fcb camera, and the source is "
           f"{'a video file' if is_file else repr(a.source)}"
           for flag, used in CAMERA_ONLY.items() if used(a) and not camera]
    out += [f"{flag} is ignored: it only applies to a video file, and the source is "
            f"{'the fcb camera' if camera else repr(a.source)}"
            for flag, used in FILE_ONLY.items() if used(a) and not is_file]
    return out


def prepare_camera(a):
    """Apply CAMERA_SETUP (and --zoom) over VISCA, print what the camera is set to, return that.
    A control problem is a warning, not a stop: the video can still work without it."""
    from pipeline.camera_ctl import CameraControl, format_status
    setup = {} if a.no_camera_setup else dict(C.CAMERA_SETUP)
    if a.zoom is not None and not a.no_camera_setup:
        setup["zoom"] = a.zoom
    try:
        with CameraControl() as cam:
            if setup:
                cam.setup(setup)
                print(f"camera set: {setup}")
            status = cam.status()
        print("camera:\n" + format_status(status), flush=True)
        return status
    except Exception as e:
        print(f"WARNING: camera control unavailable ({e}); using the camera as it is", flush=True)
        return None


def wait_for_flag(flag, poll=0.2, use_stdin=True):
    """Block until the arrival flag file exists (or Enter is pressed). Returns the casualty id written in the
    file ("" when empty) and removes the file, so writing it again means the next casualty."""
    flag = Path(flag)
    while True:
        if flag.exists():
            cid = flag.read_text().strip()
            flag.unlink(missing_ok=True)
            return cid
        if use_stdin and sys.stdin.isatty() and select.select([sys.stdin], [], [], poll)[0]:
            sys.stdin.readline()
            return ""
        if not (use_stdin and sys.stdin.isatty()):
            time.sleep(poll)


def event_logger(path):
    """on_event callback: one JSON line per event in `path` (flushed at once, for whoever tails it) and one
    human line on the screen."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def on_event(name, cid, seconds, info):
        line = {"event": name, "casualty": cid, "t": seconds, "wall": round(time.time(), 3), **({"info": info} if info else {})}
        with open(path, "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        print(f"EVENT {name:<13} casualty {cid} at {seconds:.1f} s" + (f"  {info.get('triage_label')}" if info else ""),
              flush=True)
    return on_event


def serve(a, triage, feed, camera, location):
    """One casualty per arrival, until Ctrl-C. A camera stays open for the whole session (the board wedges after
    open / close cycles); a video file is opened again for every arrival, so a recorded clip can stand in for a casualty."""
    flag, n = Path(a.flag), 0
    flag.parent.mkdir(parents=True, exist_ok=True)
    on_event = event_logger(a.events)
    print(f"serving: write the casualty id into {flag} (scripts/arrive.sh 31) or press Enter to start one; "
          f"events go to {a.events}; Ctrl-C to stop", flush=True)
    try:
        while True:
            n += 1
            cid = wait_for_flag(flag) or f"{a.id or 'casualty'}-{n}"
            this = feed if feed is not None else open_feed(a.source, a.start_sec, rotate=a.rotate)
            try:
                report = triage.assess(this, cid, location, on_event=on_event)
            finally:
                if feed is None:
                    this.close()
            print(json.dumps({k: report.get(k) for k in ("casualty_id", "triage_label", "elapsed_s")}), flush=True)
    except KeyboardInterrupt:
        print("stopped", flush=True)


def _pico_present():
    try:
        from serial.tools import list_ports
        return any(p.vid == 0x2E8A for p in list_ports.comports())
    except ImportError:                     # no pyserial: no mic to talk to either
        return False


def main():
    ap = argparse.ArgumentParser(description="Gate 2 first-pass triage of one casualty")
    ap.add_argument("source", help='video file, camera index, stream URL, or "fcb" for the FCB camera board (USB)')
    ap.add_argument("--id", help="casualty ID from the DARPA casualty list "
                                 "(default: the video's file name)")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--start-sec", type=float, default=0.0,
                    help="video files: skip this much (e.g. the rover's approach)")
    ap.add_argument("--short-clip", action="store_true",
                    help="recorded test clip under ~20 s: measure the chest over the whole "
                         "clip and accept windows down to 9 s (marked indicative)")
    ap.add_argument("--save-frames", action="store_true",
                    help="write every extracted frame, annotated, to <out>/<id>/frames/")
    ap.add_argument("--mute", action="store_true",
                    help="do not play the stand-up prompt (offline replays)")
    ap.add_argument("--speak-cmd",
                    help="shell command that plays the prompt on the rover; {text} = the words")
    ap.add_argument("--audio", metavar="auto|pico|WAV",
                    help="casualty audio (pipeline/audio.py): 'pico' (8-mic array), 'auto' "
                         "(pico if one is plugged in, else no audio) or an 8-channel 16 kHz "
                         "wav to replay. Default: no audio, the old stand-up prompt only")
    ap.add_argument("--audio-file", metavar="FILE",
                    help="a plain recording of the casualty (wav / flac / mp3 / m4a / a video with sound; any "
                         "rate and channels) - no 8-mic array or Pico needed; same as --audio FILE")
    ap.add_argument("--zoom", type=float, help="fcb camera: zoom 1..30 for this run (default: CAMERA_SETUP in config.py)")
    ap.add_argument("--no-camera-setup", action="store_true", help="fcb camera: leave its settings as they are")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270],
                    help="fcb camera: degrees clockwise to turn the picture upright (default: CAMERA_ROTATE in config.py)")
    ap.add_argument("--record", metavar="FILE.mp4", help="fcb camera: also save the frames the pipeline saw (720p)")
    ap.add_argument("--posture", choices=["vlm", "rules"],
                    help="who names the posture: the VLM, or YOLO keypoint rules "
                         f"(default: {C.POSTURE_SOURCE}, pipeline/config.py)")
    ap.add_argument("--serve", action="store_true",
                    help="stay running: models and camera loaded once, one casualty per arrival (the flag file or Enter)")
    ap.add_argument("--flag", default=str(Path(__file__).resolve().parent / "work" / "flag" / "arrive"),
                    help="serve mode: the arrival flag file; write the casualty id into it (scripts/arrive.sh 31)")
    ap.add_argument("--events", default=str(Path(__file__).resolve().parent / "work" / "events.jsonl"),
                    help="serve mode: JSON lines, one per capture_start / capture_done / report event")
    a = ap.parse_args()
    if a.audio_file:
        a.audio = a.audio_file
    if a.audio == "auto":
        a.audio = "pico" if _pico_present() else None
        print(f"audio: {'Pico found' if a.audio else 'no Pico - running without audio'}")
    if a.posture:
        C.POSTURE_SOURCE = a.posture

    cid = a.id or (Path(a.source).stem.replace(" ", "_") if Path(a.source).is_file()
                   else "casualty")
    location = ({"lat": a.lat, "lon": a.lon, "level": a.level}
                if a.lat is not None and a.lon is not None else None)
    triage = Gate2Triage(a.out, a.speak_cmd, a.mute, a.short_clip, a.save_frames, a.audio)
    for w in unused_flag_warnings(a):
        print(f"WARNING: {w}", flush=True)
    camera = prepare_camera(a) if str(a.source).lower() in ("fcb", "neohd") else None
    if a.serve:
        is_camera = str(a.source).lower() in ("fcb", "neohd")
        feed = open_feed(a.source, a.start_sec, record=a.record, rotate=a.rotate) if is_camera else None
        try:
            serve(a, triage, feed, camera, location)
        finally:
            if feed is not None:
                feed.close()
        return
    feed = open_feed(a.source, a.start_sec, record=a.record, rotate=a.rotate)
    try:
        report = triage.assess(feed, cid, location)
        if camera:                                  # what the camera was set to, next to the verdict
            path = Path(a.out) / cid / "report.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), camera=camera), indent=2, default=str))
    finally:
        feed.close()
    print(json.dumps({k: report.get(k) for k in
                      ("casualty_id", "triage", "triage_label", "elapsed_s")}, indent=2))
    print(f"report and images: {Path(a.out) / cid}/")


if __name__ == "__main__":
    main()

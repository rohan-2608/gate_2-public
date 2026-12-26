"""Record clips with the FCB camera from a browser on your own machine.

    on the Orin:   ~/gate2_env/bin/python scripts/fcb_recorder.py [--rotate 270]
    on your laptop: open  http://<orin-address>:8765   (the Orin's Tailscale or LAN address)

Live preview, Record / Stop, zoom, focus, brightness. Clips are saved on the Orin in ~/fcb_clips
(H.264, short side 720 px) and listed on the page with a download link. One program at a time may
use the camera: stop run_gate2.py / camera_ctl first. No login: use it on a network you trust.
"""
import argparse
import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import cv2
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.video_out import open_writer  # noqa: E402

PREVIEW_W = 960


class Recorder:
    """Reads the camera forever; keeps the newest preview JPEG; writes frames to a file while recording."""

    def __init__(self, feed, ctl, out_dir):
        self.feed, self.ctl, self.out = feed, ctl, Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.jpeg, self.n, self.cond = b"", 0, threading.Condition()
        self.writer = self.path = self.t0 = self.size = None
        self.lock = threading.Lock()                    # the serial port takes one command at a time
        self.zoom = None
        self.error = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            item = self.feed.read()
            if item is None:
                self.error = "the camera stopped sending frames (replug it: see the runbook)"
                self.stop()
                return
            frame = item[1]
            if self.writer is not None and self.path is not None:
                if self.writer is True:                     # first frame of a recording: now the size is known
                    h, w = frame.shape[:2]
                    self.size = (round(w * 720 / min(h, w) / 2) * 2, round(h * 720 / min(h, w) / 2) * 2)
                    self.writer = open_writer(str(self.path), self.feed.fps, self.size)
                w = self.writer
                if w is not True and w is not None:
                    w.write(cv2.resize(frame, self.size))
            small = cv2.resize(frame, (PREVIEW_W, round(frame.shape[0] * PREVIEW_W / frame.shape[1])))
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with self.cond:
                self.jpeg, self.n = buf.tobytes(), self.n + 1
                self.cond.notify_all()

    def start(self):
        if self.writer is not None or self.path is not None:
            return
        self.path = self.out / f"fcb-{datetime.now():%Y%m%d-%H%M%S}.mp4"
        self.size, self.t0 = None, time.monotonic()
        self.writer = True                              # the loop opens the file on the next frame (it knows the size)

    def stop(self):
        w, self.writer, self.path = self.writer, None, None
        if w not in (None, True):
            w.release()

    def status(self):
        clips = sorted((p for p in self.out.glob("*.mp4")), reverse=True)[:15]
        return {"recording": self.path is not None, "seconds": round(time.monotonic() - self.t0, 1) if self.path else 0,
                "clip": self.path.name if self.path else None, "zoom": self.zoom, "error": self.error,
                "clips": [{"name": p.name, "mb": round(p.stat().st_size / 2 ** 20, 1)} for p in clips]}

    def control(self, cmd, value):
        if self.ctl is None:
            raise RuntimeError("no camera control channel (VISCA serial port not found)")
        with self.lock:
            if cmd == "zoom":
                self.zoom = self.ctl.zoom(float(value))
            elif cmd == "focus":
                self.ctl.focus(value)
            elif cmd == "brightness":
                self.ctl.brightness(int(value))
            else:
                raise ValueError(f"unknown control {cmd!r}")


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>FCB recorder</title><style>
body{font:15px system-ui;margin:0;background:#111418;color:#e6e9ee}main{max-width:1000px;margin:auto;padding:12px}
img{width:100%;border-radius:8px;background:#000}button,select{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid #3a4350;background:#1a1f26;color:inherit;cursor:pointer}
button.rec{background:#d2453d;border-color:#d2453d;color:#fff;font-weight:700}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0}
.dim{color:#8b95a3}#err{color:#ff8a80}a{color:#6aa9ff}input[type=range]{width:240px}</style><main>
<img id=cam><div class=row><button id=rec class=rec></button><span id=st class=dim></span></div><div id=err></div>
<div class=row>zoom <input id=z type=range min=1 max=30 step=0.5 value=1 onchange="send('zoom',this.value)"><b id=zv>?</b>
<button onclick="send('zoom',1)">1x</button><button onclick="send('zoom',5)">5x</button><button onclick="send('zoom',12)">12x</button></div>
<div class=row>focus <button onclick="send('focus','auto')">auto</button><button onclick="send('focus','push')">focus once</button>
brightness <select onchange="send('brightness',this.value)">"""+"".join(f"<option{' selected' if i==0 else ''}>{i}</option>" for i in range(-7, 8))+"""</select></div>
<h3>Clips on the Orin (~/fcb_clips)</h3><div id=clips class=dim></div></main><script>
const $=i=>document.getElementById(i);let rec=false;
async function send(c,v){try{const r=await fetch('/api/'+c+'?value='+v,{method:'POST'});const j=await r.json();if(j.error)$('err').textContent=j.error;else $('err').textContent=''}catch(e){$('err').textContent=e}poll()}
$('rec').onclick=()=>send(rec?'stop':'start',0);
async function poll(){try{const s=await (await fetch('/api/status')).json();rec=s.recording;
$('rec').textContent=rec?'■ Stop':'● Record';$('st').textContent=rec?'recording '+s.clip+'  '+s.seconds+' s':'not recording';
if(s.zoom!=null){$('zv').textContent=s.zoom+'x';$('z').value=s.zoom}if(s.error)$('err').textContent=s.error;
$('clips').innerHTML=s.clips.map(c=>`<div><a href="/clips/${c.name}" download>${c.name}</a> ${c.mb} MB</div>`).join('')||'none yet'}catch(e){}}
setInterval(poll,1000);poll();
// one JPEG per request (long-poll), not a never-ending multipart stream: a stall just makes the next request retry
let seen=0;const cam=$('cam');
cam.onload=()=>URL.revokeObjectURL(cam.src);
(async function frames(){for(;;){try{const r=await fetch('/frame?after='+seen,{cache:'no-store',signal:AbortSignal.timeout(8000)});
if(!r.ok)throw 0;seen=+r.headers.get('X-N');cam.src=URL.createObjectURL(await r.blob())}catch(e){await new Promise(f=>setTimeout(f,500))}}})();</script>"""


def handler(rec):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._json(rec.status())
            elif path == "/frame":                  # the newest JPEG, once it differs from ?after=N (or after 5 s)
                q = self.path.partition("after=")[2]
                after = int(q) if q.isdigit() else -1
                with rec.cond:
                    rec.cond.wait_for(lambda: rec.n != after, 5)
                    n, jpg = rec.n, rec.jpeg
                if not jpg:
                    return self._json({"error": "no frame yet"}, 503)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("X-N", str(n))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
            elif path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                seen = 0
                try:
                    while True:
                        with rec.cond:
                            rec.cond.wait_for(lambda: rec.n != seen, 5)
                            seen, jpg = rec.n, rec.jpeg
                        if jpg:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif path.startswith("/clips/"):
                f = rec.out / Path(unquote(path[7:])).name          # name only: no ../
                if not f.is_file():
                    return self._json({"error": "no such clip"}, 404)
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(f.stat().st_size))
                self.end_headers()
                with open(f, "rb") as fh:
                    while chunk := fh.read(1 << 20):
                        self.wfile.write(chunk)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            cmd, _, q = self.path[5:].partition("?value=")
            try:
                if cmd == "start":
                    rec.start()
                elif cmd == "stop":
                    rec.stop()
                else:
                    rec.control(cmd, q)
                self._json({"ok": True})
            except Exception as e:
                self._json({"error": f"{type(e).__name__}: {e}"})
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rotate", type=int, default=None, help="degrees clockwise to turn the picture upright (default: config)")
    ap.add_argument("--fps", type=float, default=None, help="frames per second kept from the camera, for the preview and the clips (default: config, 15)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default=str(Path.home() / "fcb_clips"))
    a = ap.parse_args()
    from pipeline.camera import CameraFeed
    from pipeline.camera_ctl import CameraControl
    feed = CameraFeed(rotate=a.rotate, fps=a.fps)
    try:
        ctl = CameraControl().__enter__()
    except Exception as e:                                  # video still works without the control channel
        print(f"WARNING: no camera control ({e}); recording only")
        ctl = None
    rec = Recorder(feed, ctl, a.out)
    if ctl:
        rec.zoom = ctl.zoom()
    print(f"open http://<this machine's address>:{a.port}   (clips go to {a.out}; Ctrl-C to quit)")
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), handler(rec))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        rec.stop()
        feed.close()


if __name__ == "__main__":
    main()

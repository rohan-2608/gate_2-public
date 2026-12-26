"""fcb_recorder: preview, record start/stop makes a playable file, controls reach the camera (fake camera, no hardware)."""
import json
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fcb_recorder as R  # noqa: E402


class FakeFeed:
    fps = 15.0

    def read(self, timeout=5.0):
        time.sleep(1 / 15)
        return 0.0, np.full((1080, 1920, 3), 90, np.uint8)

    def close(self):
        pass


class FakeCtl:
    def __init__(self):
        self.calls = []

    def zoom(self, r=None):
        self.calls.append(("zoom", r))
        return r

    def focus(self, m):
        self.calls.append(("focus", m))


def post(port, path):
    return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST")))


def test_record_and_control(tmp_path):
    ctl = FakeCtl()
    rec = R.Recorder(FakeFeed(), ctl, tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), R.handler(rec))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)
    assert urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().startswith(b"<!doctype html>")
    assert post(port, "/api/zoom?value=5")["ok"] and ("zoom", 5.0) in ctl.calls
    assert post(port, "/api/focus?value=push")["ok"]
    r = urllib.request.urlopen(f"http://127.0.0.1:{port}/frame")          # the preview: one JPEG per request
    assert r.read(2) == b"\xff\xd8"
    n = int(r.headers["X-N"])
    r2 = urllib.request.urlopen(f"http://127.0.0.1:{port}/frame?after={n}")  # waits for a newer frame
    assert int(r2.headers["X-N"]) > n
    post(port, "/api/start")
    time.sleep(2.5)
    st = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status"))
    assert st["recording"] and st["seconds"] > 1
    post(port, "/api/stop")
    clips = list(tmp_path.glob("*.mp4"))
    assert len(clips) == 1 and clips[0].stat().st_size > 1000
    got = urllib.request.urlopen(f"http://127.0.0.1:{port}/clips/{clips[0].name}").read()
    assert len(got) == clips[0].stat().st_size
    assert "error" in post(port, "/api/bogus?value=1")
    srv.shutdown()

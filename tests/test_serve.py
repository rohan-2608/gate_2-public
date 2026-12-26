"""Serve mode: the arrival flag starts a casualty, and every casualty writes capture_start / capture_done / report."""
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_gate2 as R  # noqa: E402


def write_later(path, text, delay=0.3):
    threading.Timer(delay, lambda: Path(path).write_text(text)).start()


def test_the_flag_returns_the_casualty_id_and_is_consumed(tmp_path):
    flag = tmp_path / "arrive"
    write_later(flag, "31\n")
    assert R.wait_for_flag(flag, poll=0.05, use_stdin=False) == "31"
    assert not flag.exists()                              # writing it again means the next casualty


def test_an_empty_flag_means_a_casualty_without_an_id(tmp_path):
    flag = tmp_path / "arrive"
    write_later(flag, "")
    assert R.wait_for_flag(flag, poll=0.05, use_stdin=False) == ""


def test_events_are_json_lines(tmp_path, capsys):
    log = R.event_logger(tmp_path / "sub" / "events.jsonl")
    log("capture_start", "31", 0.0, {})
    log("report", "31", 20.4, {"triage_label": "Urgent / Airway", "elapsed_s": 20.4})
    lines = [json.loads(l) for l in (tmp_path / "sub" / "events.jsonl").read_text().splitlines()]
    assert [l["event"] for l in lines] == ["capture_start", "report"]
    assert lines[1]["info"]["triage_label"] == "Urgent / Airway" and lines[0]["casualty"] == "31"
    assert "EVENT report" in capsys.readouterr().out


class FakeTriage:
    def __init__(self):
        self.calls = []

    def assess(self, feed, cid, location=None, on_event=None):
        self.calls.append(cid)
        for name in ("capture_start", "capture_done", "report"):
            on_event(name, cid, 1.0, {"triage_label": "Non-Urgent / Stationary"} if name == "report" else {})
        if len(self.calls) == 2:
            raise KeyboardInterrupt                      # stops the serve loop in the test
        return {"casualty_id": cid, "triage_label": "Non-Urgent / Stationary", "elapsed_s": 1.0}


def test_serve_runs_one_casualty_per_arrival(tmp_path):
    a = SimpleNamespace(flag=str(tmp_path / "arrive"), events=str(tmp_path / "events.jsonl"), id="x",
                        source="clip.mp4", start_sec=0.0, rotate=None)
    triage = FakeTriage()
    write_later(a.flag, "31", 0.3)
    threading.Timer(1.0, lambda: Path(a.flag).write_text("")).start()     # the second arrival has no id
    t0 = time.time()
    R.serve(a, triage, feed=object(), camera=None, location=None)
    assert triage.calls == ["31", "x-2"]                  # the given id, then a made-up one
    events = [json.loads(l) for l in Path(a.events).read_text().splitlines()]
    assert [e["event"] for e in events] == ["capture_start", "capture_done", "report"] * 2
    assert time.time() - t0 < 10

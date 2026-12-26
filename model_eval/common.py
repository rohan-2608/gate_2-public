"""Shared pieces for the model comparisons (kept apart from the pipeline).

Every evaluation reads the SAME cached frames, picks the casualty with the
pipeline's own target rule and judges posture with the pipeline's own rules,
so the only thing that differs between rows of a table is the model.
"""
import csv
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
VIDEOS = Path.home() / "testing_videos"
CACHE = HERE / "cache"
RESULTS = HERE / "results"
WEIGHTS = HERE / "weights"
N_FRAMES = 10                       # sampled per video for pose / mannequin tests

sys.path.insert(0, str(HERE.parent))  # the pipeline package, for its rules only
from pipeline.pose import Person, classify, pick_target, vote  # noqa: E402,F401


SETS = {"test": ("labels.csv", "frames"),      # ~/testing_videos
        "val": ("val_labels.csv", "frames_val"),  # earlier clips, held out for the rules
        "vlm20": ("vlm20_labels.csv", "frames_vlm20")}  # 20 clips the VLM never saw


def labels(which="test"):
    with open(HERE / SETS[which][0]) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["stem"] = Path(r["video"]).stem
        r["path"] = Path(r["video"]) if Path(r["video"]).is_absolute() else VIDEOS / r["video"]
        r["ok"] = {r["posture"]} | {a for a in r["also_ok"].split(";") if a}
    return rows


def decodable_frames(path):
    """Frame count that actually decodes (one test file is truncated)."""
    c = cv2.VideoCapture(str(path))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 2))
    ok, _ = c.read()
    if ok:
        return n
    c = cv2.VideoCapture(str(path))
    n = 0
    while c.grab():
        n += 1
    return n


def sampled_frames(which="test"):
    """{stem: [(k, t_seconds, jpg_path), ...]} from cache/<frames dir>/index.json."""
    return json.loads((CACHE / SETS[which][1] / "index.json").read_text())


def write_md(path, title, header, rows, notes=()):
    lines = [f"## {title}", ""]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    lines += [""] + [f"{n}" for n in notes]
    Path(path).write_text("\n".join(lines) + "\n")

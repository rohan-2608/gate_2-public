"""Re-score saved keypoints with the pipeline's current posture rules.

Used to check a rule change on BOTH the test videos and the held-out
validation clips before it goes into pipeline/pose.py.

    model_eval/.venv/bin/python model_eval/rescore.py [--models a,b] [--show video]
"""
import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np

from common import RESULTS, Person, classify, labels, vote


def load(name, which):
    p = RESULTS / name
    if not p.exists():
        return []
    gt = {r["stem"]: r for r in labels(which)}
    rows = []
    for r in csv.DictReader(open(p)):
        if not r.get("kp"):
            if r["pred"] == "no-person":
                rows.append(dict(r, pred="no-person", ok=0, f={}))
            continue
        person = Person(np.array(json.loads(r["box"])), 0.0, np.array(json.loads(r["kp"])))
        pred, f = classify(person)
        rows.append(dict(r, pred=pred, ok=int(pred in gt[r["video"]]["ok"]), f=f))
    return rows, gt


def summary(rows, gt, title, models):
    print(f"\n== {title}")
    for m in models:
        mr = [r for r in rows if r["model"] == m]
        if not mr:
            continue
        by = defaultdict(list)
        for r in mr:
            by[r["video"]].append(r["pred"])
        vids = sum(vote([p for p in by[s] if p != "no-person"])[0] in g["ok"] for s, g in gt.items())
        wrong = Counter((r["video"], r["pred"]) for r in mr if not r["ok"])
        print(f"{m:16s} frames {sum(r['ok'] for r in mr):3d}/{len(mr)}  videos {vids}/{len(gt)}  "
              f"wrong: {dict(wrong.most_common(6))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="yolo26n,yolo11m,yolo11x,yolo26l,rtmpose-m,rtmpose-x")
    ap.add_argument("--show", help="print features for one video's frames")
    a = ap.parse_args()
    models = a.models.split(",")
    for name, which in (("pose_frames.csv", "test"), ("pose_frames_val.csv", "val")):
        loaded = load(name, which)
        if not loaded:
            continue
        rows, gt = loaded
        summary(rows, gt, f"{which} ({name})", models)
        if a.show:
            for r in rows:
                if r["video"] == a.show and r["model"] in models:
                    f = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r["f"].items()
                         if k in ("tilt", "aspect", "thigh", "thigh_tilt", "knee_drop",
                                  "ankle_drop", "wrist_drop", "hip_ang", "knee_ang",
                                  "elbow_ang", "hand_knee", "hand_chest", "sho_w", "torso")}
                    print(f"  {r['model']:12s} k{r['k']} {r['pred']:9s} {f}")


if __name__ == "__main__":
    main()

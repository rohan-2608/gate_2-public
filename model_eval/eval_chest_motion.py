"""Chest-movement measures of the pipeline's chest module, alive vs dead.

Re-uses exactly the windows eval_motion.py chose (results/motion_windows.csv)
- or, with --set val, one 8 s window of each held-out clip - and runs
chest detection/breathing_rate.py on each, recording both movement
measures (motion_px = max PC1 loading, motion_p90_px = 90th-percentile block
motion) and the breathing rate.

    model_eval/.venv/bin/python model_eval/eval_chest_motion.py
Writes results/chest_motion.csv.
"""
import csv

import cv2
import numpy as np

from common import RESULTS, labels, pick_target
from eval_motion import br, casualty_keypoints, load_window
from eval_pose import yolo


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=["test", "val"],
                    help="val: the held-out clips, one fixed window 0.5-8.5 s each")
    a = ap.parse_args()
    det = yolo("yolo26n-pose.pt")
    gt = {r["stem"]: r for r in labels(a.set)}
    if a.set == "test":
        wins = [r for r in csv.DictReader(open(RESULTS / "motion_windows.csv")) if r["frames"]]
    else:
        wins = [{"video": s, "start": "0.5"} for s in gt]
    out = "chest_motion.csv" if a.set == "test" else "chest_motion_val.csv"
    with open(RESULTS / out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "label", "start", "rate_bpm", "motion_px", "motion_p90_px", "note"])
        for r in wins:
            g = gt[r["video"]]
            c = cv2.VideoCapture(str(g["path"]))
            fps_src = c.get(cv2.CAP_PROP_FPS)
            dur = int(c.get(cv2.CAP_PROP_FRAME_COUNT)) / fps_src
            start = float(r["start"])
            frames, fps = load_window(g["path"], start, fps_src, dur - start)
            person = pick_target(det(frames[0]), frames[0].shape) if frames else None
            kp = casualty_keypoints(person) if person is not None else None
            if kp is None:
                w.writerow([r["video"], g["label"], start, "", "", "", "no shoulder/hip/knee keypoints"])
                continue
            full = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
            out = br.estimate_rate(full, frames[0], fps, kp=kp)
            w.writerow([r["video"], g["label"], start, out.get("rate_bpm"), out.get("motion_px"),
                        out.get("motion_p90_px"), out.get("reason", "")])
            fh.flush()
            print(f"{r['video']:14s} @{start:5.1f}s {g['label']:9s} rate {out.get('rate_bpm')} "
                  f"motion {out.get('motion_px')} p90 {out.get('motion_p90_px')}", flush=True)


if __name__ == "__main__":
    main()

"""Chest-movement measure on the PIPELINE's window (15 s at 15 fps).

eval_chest_motion.py used 8 s windows; the pipeline measures 15 s, and the
longer window admits more slow drift, so the threshold (CHEST_MOVING_PX) must
be set on 15 s windows. Static-camera videos only - a parked rover.

    model_eval/.venv/bin/python model_eval/calib_chest_window.py
Writes results/chest_15s.csv.
"""
import csv

import cv2
import numpy as np

from common import RESULTS, labels, pick_target
from eval_motion import br, casualty_keypoints
from eval_pose import yolo

WIN_S, FPS = 15.0, 15.0
STARTS = {  # several windows per long static clip
    "mannequin": [5, 25, 45, 65],
    "human": [5, 30],
}
SHORT = {"akrd", "aksitrd", "aknormsit"}              # whole clip (12-16 s)


def window(path, start, seconds):
    c = cv2.VideoCapture(str(path))
    fps_src = c.get(cv2.CAP_PROP_FPS)
    c.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps_src)))
    step = max(1, int(round(fps_src / FPS)))
    frames = []
    for i in range(int(seconds * fps_src)):
        ok, f = c.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
    return frames, fps_src / step


def main():
    det = yolo("yolo26n-pose.pt")
    test = {r["stem"]: r for r in labels("test")}
    val = {r["stem"]: r for r in labels("val")}
    clips = [(s, test[s], "static mannequin") for s in test
             if s.startswith("P2D2") and test[s]["label"] == "mannequin"]
    clips += [(s, test[s], "static human (sit/stand)") for s in test
              if s.startswith("P2D2") and test[s]["label"] == "human"]
    clips += [(s, val[s], "static human (lying)") for s in
              ("4", "normal_breathing", "VID20260526190343", "VID20260405164458",
               "VID20260405164037", "akrd")]
    clips += [(s, val[s], "static human (sitting)") for s in ("aksitrd", "aknormsit")]
    with open(RESULTS / "chest_15s.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "group", "start", "seconds", "rate_bpm", "motion_px", "motion_p90_px"])
        for stem, g, group in clips:
            n = int(cv2.VideoCapture(str(g["path"])).get(cv2.CAP_PROP_FRAME_COUNT))
            dur = n / cv2.VideoCapture(str(g["path"])).get(cv2.CAP_PROP_FPS)
            if stem in SHORT or dur < WIN_S + 2:
                plan = [(0.0, min(WIN_S, dur - 0.2))]
            else:
                plan = [(s, WIN_S) for s in STARTS["mannequin" if "mannequin" in group else "human"]
                        if s + WIN_S <= dur]
            for start, secs in plan:
                frames, fps = window(g["path"], start, secs)
                person = pick_target(det(frames[0]), frames[0].shape) if frames else None
                kp = casualty_keypoints(person) if person is not None else None
                if kp is None:
                    w.writerow([stem, group, start, round(secs, 1), "", "", ""])
                    continue
                full = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
                r = br.estimate_rate(full, frames[0], fps, kp=kp)
                w.writerow([stem, group, start, round(secs, 1), r.get("rate_bpm"),
                            r.get("motion_px"), r.get("motion_p90_px")])
                fh.flush()
                print(f"{group:24s} {stem:20s} @{start:4.0f}s {secs:4.1f}s  p90 {r.get('motion_p90_px')}  "
                      f"max {r.get('motion_px')}  rate {r.get('rate_bpm')}", flush=True)


if __name__ == "__main__":
    main()

"""Is the casualty visibly moving? The RAFT motion score for one clip.

The same measure as the raft column of eval_motion.py:
  1. an 8 s window - the steadiest one, or --start
  2. the casualty from yolo26n on the window's first frame; body = its box,
     ring = the ground around it (crop of 0.6 box widths each side)
  3. every frame warped onto the first, fitted to tracks on the ring, so a
     shaking camera does not count as motion
  4. RAFT dense flow from the first frame to every 3rd frame (5 a second);
     each pixel's wobble = std of its displacement over the window
  5. score = median wobble in the body / median wobble in the ring
     (1 = the body moves as much as the ground next to it)

Read it ONE-SIDED, and only from a steady camera (rover parked):
  score >= 1.5  MOVING -> alive. Still mannequins on a static camera all
                scored <= 0.78 (results/tables.md, motion section).
  score <  1.5  unknown - NOT dead. A person lying still and breathing quietly
                scored 0.54-1.05, the same as a mannequin; only the chest
                measure (pipeline/chest.py, CHEST_MOVING_PX) tells those apart.
A moving camera breaks it: a handheld mannequin clip scored 2.44.

    model_eval/.venv/bin/python model_eval/raft_check.py VIDEO [--start S]
"""
import argparse

import cv2
import numpy as np

from common import decodable_frames, pick_target
from eval_motion import (WIN_S, camera_motion, load_window, m_raft, pick_windows,
                         ring_and_body, stabilise)
from eval_pose import yolo

MOVING = 1.5


def main():
    ap = argparse.ArgumentParser(description="RAFT body-vs-ground motion score for one clip")
    ap.add_argument("video")
    ap.add_argument("--start", type=float, help="window start, s (default: the steadiest 8 s)")
    a = ap.parse_args()
    n = decodable_frames(a.video)
    fps_src = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS)
    dur = n / fps_src
    cam = camera_motion(a.video, n, fps_src)
    start = a.start if a.start is not None else pick_windows(cam, dur)[0]
    frames, _ = load_window(a.video, start, fps_src, dur - start)
    person = pick_target(yolo("yolo26n-pose.pt")(frames[0]), frames[0].shape)
    if person is None or len(frames) < 20:
        print("no casualty on the window's first frame" if person is None else "window too short")
        return
    H, W = frames[0].shape[:2]
    x0, y0, x1, y1 = person.box
    bw, bh = x1 - x0, y1 - y0
    rx0, ry0 = int(max(0, x0 - 0.6 * bw)), int(max(0, y0 - 0.6 * bh))
    rx1, ry1 = int(min(W, x1 + 0.6 * bw)), int(min(H, y1 + 0.6 * bh))
    gray = np.stack([cv2.cvtColor(f[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY) for f in frames])
    body, ring = ring_and_body(gray[0].shape, (x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0))
    S, valid, fit, _ = stabilise(gray, ring)
    score = m_raft(S, body & valid, ring & valid)
    shake = [d for t, d in cam if start <= t < start + WIN_S]
    print(f"window {start:.1f}-{start + min(WIN_S, dur - start):.1f} s, {len(frames)} frames; "
          f"camera shake (median px per 0.5 s at 480 px wide) {np.median(shake):.2f}; "
          f"stabilised {fit:.0%} of frames")
    print(f"RAFT score {score:.2f} -> " + ("MOVING: alive" if score >= MOVING else
          "not visibly moving: unknown (not 'dead' - use the chest measure)"))


if __name__ == "__main__":
    main()

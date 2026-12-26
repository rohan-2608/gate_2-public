"""Where should the rover stop its orbit? Live or on a recorded clip.

    python run_view_guide.py SOURCE --posture lying|sitting [--cam-height 0.7]

Samples the feed at POSE_RATE_HZ, finds the casualty with YOLO26s-pose
(VIEW_POSE_WEIGHTS), keeps to that one casualty (TargetLock), reads the view
(pipeline/viewpoint.py) and prints the rover command
for each sample: ORBIT LEFT / ORBIT RIGHT, HOLD (the view looks right and is
being confirmed - stay put) or STOP. A recorded clip is not
steered by the commands, so after the first STOP it keeps printing readings to
show how the view changes; a live run stops there. --jsonl prints one JSON
object per sample instead, for a rover node to read from stdout.
"""
import argparse
import json
from pathlib import Path

import cv2

from pipeline import config as C
from pipeline.feed import Feed
from pipeline.pose import LYING, SITTING, PoseModel, pick_target
from pipeline.triage import annotate
from pipeline.viewpoint import (NAMES, FaceModel, OrbitGuide, TargetLock, lying_view,
                                seated_view)


def main():
    ap = argparse.ArgumentParser(description="Orbit guide: where to stop round a casualty")
    ap.add_argument("source", help="video file, camera index or stream URL")
    ap.add_argument("--posture", choices=[LYING, SITTING], required=True)
    ap.add_argument("--cam-height", type=float, help=f"lens height, m (default {C.CAM_HEIGHT_M})")
    ap.add_argument("--radius", type=float, help=f"orbit radius, m (default {C.ORBIT_RADIUS_M})")
    ap.add_argument("--pose-weights", help=f"YOLO pose model (default {C.VIEW_POSE_WEIGHTS.name})")
    ap.add_argument("--no-lock", action="store_true",
                    help="no target lock: read whoever the pipeline's pick_target picks")
    ap.add_argument("--no-face", action="store_true",
                    help="sitting: YOLO head keypoints only, no InsightFace")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--save-frames", help="write each sample, annotated, to this folder")
    ap.add_argument("--jsonl", action="store_true", help="one JSON object per sample")
    a = ap.parse_args()
    if a.cam_height is not None:
        C.CAM_HEIGHT_M = a.cam_height
    if a.radius is not None:
        C.ORBIT_RADIUS_M = a.radius

    pose = PoseModel(a.pose_weights or C.VIEW_POSE_WEIGHTS)
    faces = None
    if a.posture == SITTING and not a.no_face:
        try:
            faces = FaceModel()
        except ImportError:
            print("insightface/onnxruntime not installed: using YOLO head keypoints only")
    out = Path(a.save_frames) if a.save_frames else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    feed = Feed(a.source, a.start_sec)
    guide, lock, prev, first_stop = OrbitGuide(a.posture), TargetLock(), None, None
    step = max(1, round(feed.fps / C.POSE_RATE_HZ))
    try:
        for i, (t, frame) in enumerate(feed.frames_for(a.seconds)):
            if i % step:
                continue
            people = pose(frame)
            if a.no_lock:
                person = pick_target(people, frame.shape, prev)
                prev = person or prev
            else:
                person = lock(people, frame.shape)
            r = (lying_view(person) if a.posture == LYING
                 else seated_view(frame, person, faces))
            cmd = guide.update(r)
            if cmd.action == "stop" and first_stop is None:
                first_stop = t
            if a.jsonl:
                print(json.dumps({"t": round(t, 2), "seen": r.seen, "off_deg": r.off_deg,
                                  "good": r.good, "source": r.source, "detail": r.detail,
                                  "action": cmd.action, "direction": NAMES[cmd.direction],
                                  "reason": cmd.reason}), flush=True)
            else:
                off = f"{r.off_deg:5.0f}" if r.off_deg is not None else "    -"
                print(f"{t:7.2f}s  off {off} deg  {'GOOD' if r.good else '    '}  "
                      f"{r.source:28s} {json.dumps(r.detail)[:70]:70s} -> {cmd}", flush=True)
            if out is not None:
                tag = f"off {r.off_deg:.0f} {'GOOD' if r.good else NAMES[r.direction]}" \
                    if r.off_deg is not None else r.source
                im = annotate(frame, person, tag) if person is not None else frame
                cv2.imwrite(str(out / f"{t:07.2f}s.jpg"), im)
            if first_stop is not None and feed.live:
                break
    finally:
        feed.close()
    if not a.jsonl:
        print(f"first STOP at {first_stop:.2f} s" if first_stop is not None else "never stopped")


if __name__ == "__main__":
    main()

# Model comparison (separate from the pipeline)

Tests candidate models on `~/testing_videos` before anything goes into
`pipeline/`. Nothing here is imported by the pipeline; it imports the
pipeline's rules (target choice, posture rules, VLM crops/prompts) so that a
table row differs from the next only by the model.

It has its own venv (`.venv`), because RTMPose (rtmlib) and MediaPipe pull in
`opencv-contrib-python`, which would clash with the pipeline venv's OpenCV.

| Script | What it compares | Output |
| --- | --- | --- |
| `sample_frames.py [--set test\|val\|vlm20]` | caches 10 evenly spaced frames per video, so every model sees identical frames | `cache/` |
| `eval_pose.py [--set test\|val\|vlm20] [--only a,b]` | posture configurations: YOLO26 n/s/m/l/x, YOLO11 n/s/m/l/x, YOLOv8x, RTMPose-m/-x, RTMO-l, ViTPose-B, ViTPose++-B, MediaPipe heavy, and Qwen3.5-4B asked directly — on the casualty crop (`qwen3.5-4b`), the whole frame (`-frame`), each with a "none" option (`-none`), and the pipeline's own prompt and crop (`qwen3.5-4b-pipeline`) | `results/pose_frames*.csv` |
| `eval_mannequin.py` | Qwen (pipeline method: body + head crops), Qwen body only, Qwen whole frame, SigLIP2 zero-shot, SigLIP2 / DINOv2 probes | `results/mannequin_frames.csv` |
| `eval_motion.py [--set test\|val] [--videos a,b]` | alive vs dead from body motion: frame differencing, Farneback, DIS, RAFT, Lucas-Kanade, CoTracker3, pose-keypoint jitter, the pipeline's chest module | `results/motion_windows*.csv` |
| `run_motion_per_video.sh`, `run_motion_val.sh` | run `eval_motion.py` one process per video (see below) | |
| `eval_chest_motion.py [--set test\|val]` | the chest module's movement measures on the same windows | `results/chest_motion*.csv` |
| `calib_chest_window.py` | the chest movement measure on the pipeline's 15 s window — sets `CHEST_MOVING_PX` | `results/chest_15s.csv` |
| `raft_check.py VIDEO [--start S]` | RAFT body-vs-ground motion score for any clip, with the one-sided verdict (≥ 1.5 moving → alive, else unknown) | stdout |
| `vlm_controls.py` | does Qwen name a posture for empty ground? (12 person-free crops × 4 questions) and does it see the casualty hidden in grass (P3D2_GA32_S1)? | `results/vlm20_controls.csv` |
| `report_vlm20.py` | the VLM posture test: per-video table on the 20 clips, the 25 test clips, frames the pipeline actually shows the VLM, controls | `results/vlm20_pose.md` |
| `rescore.py` | re-scores saved keypoints with the current posture rules, test + held-out | stdout |
| `report.py` | builds every comparison table | `results/tables.md` |

**Memory (16 GB Mac):** run the heavy scripts one at a time, and the motion
evaluation one process per video (`run_motion_per_video.sh`): PyTorch keeps
MPS memory wired for the life of a process (it reached 9 GB and swapped the
machine). Results and the decisions they support: `RESULTS.md`.

```bash
cd ~/gate_2/model_eval
export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")  # first-run downloads
.venv/bin/python sample_frames.py && .venv/bin/python sample_frames.py --set val
.venv/bin/python eval_pose.py && .venv/bin/python eval_pose.py --set val
.venv/bin/python eval_mannequin.py
./run_motion_per_video.sh && ./run_motion_val.sh
.venv/bin/python eval_chest_motion.py && .venv/bin/python eval_chest_motion.py --set val
.venv/bin/python calib_chest_window.py
.venv/bin/python report.py
```

## Ground truth

- `labels.csv` — the 25 test videos. human / mannequin from
  `testing_videos/video_labels.csv`; **posture labelled by eye** from the
  sampled frames (the CSV has none). Two seated humans lean forward with hands
  on the knees (P1_C1_h, P1_C3_a), so `tripod` also counts as right for them;
  the mannequin in S3 is propped against a car, so `lying` also counts.
- `val_labels.csv` — 16 earlier clips (Downloads), used only to check the
  posture rules on footage the comparison never saw.
- `vlm20_labels.csv` — the VLM posture test: those 16 plus alive, alive3,
  P3D3_GA15_S1 and P3D2_GA32_S1 (all lying; posture by eye).
- Alive / dead for the motion test: human = alive, mannequin = dead. The
  mannequins in these clips are assumed to have no simulated breathing.
- `P1_C3_k` is truncated: only its first 73 frames (2.4 s) decode.

## Fairness notes

- Keypoint models all go through the same target choice and posture rules;
  `report.py` re-scores them from the saved keypoints with the **current**
  pipeline rules.
- Speed is the median per frame on this Mac (M4): YOLO, RTMPose/RTMO and
  MediaPipe on CPU, ViTPose on MPS (person boxes from RTMPose's YOLOX-x
  detector), Qwen on MLX.
- Motion windows are each video's two steadiest 8 s stretches (a parked rover
  is a steady camera).

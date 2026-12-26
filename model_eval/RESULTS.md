# Model comparison — results and recommendations

**Test set:** `~/testing_videos`, 25 videos (13 human, 12 mannequin), 10 evenly
spaced frames each. **Held-out set:** 16 earlier clips (`val_labels.csv`),
never used to tune anything — the independent check.
Every table, per video: `results/tables.md` (rebuild with `report.py`).
Ground truth and method notes: `README.md`.

One **model** change is in the pipeline, at your request: the VLM (Qwen3.5-4B)
now names the posture (section 1b; `POSTURE_SOURCE` in `pipeline/config.py`,
or `run_gate2.py --posture rules` to go back). yolo26n stays: it still finds
and tracks the casualty. Also in, because the decision tree depends on them:
the posture-rule fixes (section 1) and the chest-movement measure and
threshold (section 3).

## Recommendations at a glance

| Part | Pipeline today | Best measured | Recommendation |
| --- | --- | --- | --- |
| Posture: who names it | **Qwen3.5-4B** on the casualty crop (switched at your request) | Qwen 177/177 tracked frames on the 20 clips (rules 175/177); rules 237/243 on the 25 test clips (Qwen 206/243) | **in:** Qwen; the keypoint rules are one flag away (section 1b) |
| Pose model (finds + tracks the casualty) | yolo26n: 387/410 frames, 20 ms | **yolo11x**: 406/410 frames, 172 ms | yolo11x if compute allows; **yolo11m** (402/410, 75 ms) as the speed/accuracy pick |
| Mannequin vs human | Qwen body + head crops, 1 keyframe | Qwen body + head: 23/25 videos (10 frames averaged) | keep Qwen body + head, but average over 3–5 keyframes |
| Motion (alive vs dead) | chest measure (`motion_px`) | chest module, 90th-percentile block motion: static-camera AUC 1.00; best whole-body tracker RAFT only catches visible movement | **done:** chest measure now per-third p90, `CHEST_MOVING_PX` = 1.0 on 15 s windows; **RAFT in** as the one-sided "moving ⇒ alive" fallback before Deceased |

## 1. Pose model — posture of the casualty

Every keypoint model goes through the pipeline's own target choice and posture
rules, so a row differs only by the model. `qwen3.5-4b` is asked for the
posture directly. Speed: median per frame on this Mac's CPU (M4) — ViTPose on
MPS, Qwen on MLX.

| Model | Test frames /250 | Test videos /25 | Held-out frames /160 | Held-out videos /16 | Both sets /410 | ms / frame |
| --- | --- | --- | --- | --- | --- | --- |
| **yolo11x** | 249 | 25 | **157** | 16 | **406 (99.0%)** | 172 |
| yolo26l | **250** | 25 | 154 | 16 | 404 (98.5%) | 95 |
| yolov8x | 248 | 25 | 156 | 16 | 404 (98.5%) | 187 |
| rtmpose-x | **250** | 25 | 153 | 16 | 403 (98.3%) | 450 |
| yolo26x | 249 | 25 | 154 | 16 | 403 (98.3%) | 168 |
| yolo11l | 247 | 25 | 156 | 16 | 403 (98.3%) | 96 |
| **yolo11m** | 249 | 25 | 153 | 16 | 402 (98.0%) | **75** |
| yolo26m | 245 | 25 | 156 | 16 | 401 (97.8%) | 76 |
| yolo11s | 242 | 25 | 155 | 16 | 397 (96.8%) | 38 |
| rtmpose-m | **250** | 25 | 141 | 15 | 391 (95.4%) | 119 |
| yolo26s | 234 | 24 | 155 | 16 | 389 (94.9%) | 38 |
| yolo26n (pipeline today) | 237 | 25 | 150 | 16 | 387 (94.4%) | 20 |
| vitpose++-b | 238 | 25 | 149 | 16 | 387 (94.4%) | 482 |
| rtmo-l | 237 | 25 | 150 | 16 | 387 (94.4%) | 195 |
| yolo11n | 227 | 23 | 154 | 16 | 381 (92.9%) | 20 |
| vitpose-b | 234 | 25 | 144 | 16 | 378 (92.2%) | 425 |
| mediapipe-heavy | 188 | 22 | 145 | 16 | 333 (81.2%) | 24 |
| qwen3.5-4b (asked) | 214 | 21 | – | – | – | 1724 |

**Decision.**
- **Best: yolo11x** — most frames right on both sets, every video's vote
  right. 172 ms a frame on CPU is ~0.9 s of CPU per second of video at the
  pipeline's 5 frames/s: fine on a GPU, heavy on a laptop CPU.
- **Best value: yolo11m** — 4 fewer frames right out of 410, every video right,
  2.3× faster than yolo11x. yolo26l is close (404/410, 95 ms).
- **yolo26n (today)** gets every video's vote right but misses distant
  casualties: P1_C1_jk's mannequins on 4 of 10 frames (yolo26s: all 10).
- **Not recommended:** MediaPipe (single-person model, 3/20 standing frames);
  Qwen as the posture model on these numbers alone (reads long-sitting as
  lying, 1.7 s a frame — but see 1b: it is now in, at your request);
  RTMPose-x (accurate but 450 ms, and its keypoints put the feet ~5% closer to
  the hips, which trips the standing check below); ViTPose (slow, misses people).

Switching is one line (`POSE_WEIGHTS` in `pipeline/config.py`).

### Posture-rule fixes this test found (now in `pipeline/pose.py`)

These were errors in the pipeline's rules, not the models — they hit every
model the same way. Each was measured, fixed, and checked on the held-out clips.

| # | Problem (frames across all models) | Would have triaged as | Fix |
| --- | --- | --- | --- |
| 1 | Standing person with a hand at the face read "curled hands" (S13: 27) | Respiratory distress | Standing is decided first — someone on their feet is ambulatory whatever the hands do |
| 2 | Long-sitting, legs toward the camera, read "standing" (C3_a: 52) | Ambulatory | Standing also needs the feet ≥ 1.30 torso-lengths below the hips (standing videos: median ≥ 1.35; the misreads: median 1.25) |
| 3 | Sitting leaning **back**, hands by the knees, read "tripod" (S19, S18, C3_e: 67) | Respiratory distress | Tripod needs a **forward** lean: shoulders toward the knees (head-on: head dropped) |
| 4 | Lying bodies seen from above read "all fours" (15) | Respiratory distress | All fours needs the arm and the thigh near vertical |
| 5 | Lying bodies read "curled hands" (56 — mannequins, and a human with an arm over the face) | Respiratory distress | Curled hands judged on upright (seated, kneeling) torsos only: on a lying body the arm keypoints collapse (elbow angles 0–30°) |
| 6 | Reclined sitting on the hands read "lying" (aksitrd, aknormsit) | the lying branch | The wide-box lying rule needs torso tilt > 45° (reclined sitters 36–43°, lying 53°+) |

Effect on the test set (frames right of 250, original rules → now): yolo26n
206 → 237, yolo11m 242 → 249, yolo11x 244 → 249, yolo26l 239 → 250 — every
model improved except MediaPipe (191 → 188). Every model gets all 16 held-out
clips right except RTMPose-m (15/16).
**Cost of fix 5:** curled hands on a *lying* casualty is no longer detected.

## 1b. Qwen3.5-4B as the posture model (now in the pipeline)

The pipeline's VLM asked for the posture in one word, 10 frames each of 20
clips (the 16 held-out clips + 4 more lying ones). Per video, every variant and
the controls: `results/vlm20_pose.md` (`report_vlm20.py`).

| | 20 clips: frames | clips | 25 test clips: frames | clips | time / read |
| --- | --- | --- | --- | --- | --- |
| Qwen, casualty crop, first prompt | 200/200 | 20/20 | 214/250 | 21/25 | 1.7 s |
| **Qwen, pipeline prompt + crop** | 199/200 | 20/20 | 213/250 | 21/25 | 2.3 s |
| yolo26n + keypoint rules | 175/200 | 19/20 | 237/250 | 25/25 | 0.02 s |

yolo26n's misses on the 20 clips are frames where it finds nobody — and in the
pipeline those never reach the VLM either. On the frames the pipeline does
show the VLM: 20 clips, VLM 177/177 vs rules 175/177 (19/19 clips each); 25
test clips, VLM 206/243 (21/25) vs rules 237/243 (25/25) — the rules were
tuned on those 25, so theirs is the optimistic number.

- **"lying" is Qwen's answer when it cannot tell.** Asked with no way to say
  "nobody", it answered lying for all 12 crops of empty ground. The pipeline
  prompt offers "none": 12/12 none, and lying clips still read lying.
- **Its one systematic mistake: distant long-sitting people read as lying**
  (P2D2_G1_S18, S19, P1_C3_a). Spelling out that a raised upper body is
  sitting with the legs flat helped a little (S19 2 → 5 of 10); enlarging the
  crop did not. Cost in the tree: lying and sitting both get the stand-up
  test; for humans the branches differ only in how much blood counts.
- **"curled" read P1_C3_e** — seated, hunched, arms crossed tight on the
  chest — on 10/10 frames, i.e. Urgent / Airway. That is what the prompt
  describes; this casualty's true category is unknown. The first prompt's
  tripod definition called S14 (seated, hands resting on the knees) tripod;
  the pipeline prompt's stricter one does not.
- **No false "standing" on any of the 45 clips** — the stand-up test leans on it.
- Speed: 2.3 s a read (1.5–4 s with crop size); 2–3 reads for the posture,
  1–2 at the end of the stand-up test.

## 2. Mannequin vs human

P(mannequin) averaged over each video's 10 frames, mannequin at ≥ 0.5. The
casualty is found and cropped exactly as the pipeline does.

| Method | Videos right /25 | Single frames right /250 | Misses |
| --- | --- | --- | --- |
| **Qwen, body + head crops (pipeline)** | **23** | 208 (83%) | P1_C3_j human at 0.53 (small distant head); P1_C3_c mannequin at 0.12 |
| Qwen, whole frame | 23 | 210 (84%) | P1_C2_d close-up mannequin at 0.11; S5 at 0.31 |
| Qwen, body crop only | 21 | 209 (84%) | four mannequins lying in blood pools (C3_c, S5, S7, S8) |
| SigLIP2 zero-shot | 15 | 164 (66%) | calls nearly everything human |
| DINOv2 linear probe | 13 | 127 (51%) | does not transfer from the 38 training images |
| SigLIP2 linear probe | 10 | 117 (47%) | does not transfer |

**Decision.** The VLM can tell them apart; the pipeline's method (body + head
crops) is the best single option. But the pipeline currently decides on **one**
keyframe, and single frames are right 83% of the time — averaging 10 frames
gives 92%. Recommended change: average P(mannequin) over 3–5 keyframes
(~2 s each). Body + head and whole-frame Qwen miss *different* videos, so
running both is another option — but that combination was not tested on
held-out footage.

## 3. Motion trackers — alive (human) vs dead (mannequin)

For when the chest cannot be measured. Each video's two steadiest 8 s
windows; camera motion removed by stabilising on the ground ring around the
body; score = how much more the body moves than that ground (1 = the same).
Keypoint jitter is per torso length; the chest module's measures are in px.

| Method | AUC, all 25 | AUC, static camera: lying humans (held-out) vs mannequins | Leave-one-out on that pool | s / window |
| --- | --- | --- | --- | --- |
| **Chest module, `motion_p90_px`** | 0.83 | **1.00** | **100%** | (in the chest step) |
| Chest module, `motion_px` (max) | 0.78 | 0.96 | 86% | (in the chest step) |
| RAFT (dense flow) | 0.81 | 1.00 — *with no margin: 0.644 vs 0.642* | 93% | 5.9 |
| CoTracker3 (Meta point tracker) | 0.67 | 0.90 | 69% | 7.8 |
| DIS (dense flow) | 0.75 | 0.88 | 64% | 1.9 |
| Farneback (dense flow) | 0.76 | 0.79 | 50% | 2.2 |
| Lucas-Kanade (sparse tracks) | 0.55 | 0.62 | 79% | 0.4 |
| Frame differencing | 0.79 | 0.42 | 14% | 0.1 |
| YOLO keypoint jitter | 0.88 | 0.40 | 14% | 2.9 |

What it shows:
1. **Every tracker catches a casualty that moves** — walking, shifting,
   fidgeting. Static camera, seated/standing humans vs mannequins: AUC
   0.90–1.00 for all of them.
2. **None reliably catches quiet breathing.** A lying human breathing
   normally on a static camera scores *below* 1 on every whole-body tracker —
   the same as a mannequin. RAFT is the best of them but separates the two
   groups by 0.002; CoTracker is slower and also ran out of GPU memory on wide
   crops.
3. **A moving handheld camera defeats all of them** (lying humans vs
   mannequins filmed handheld: AUC 0.12–0.50; only keypoint jitter 0.88).
4. **The chest module's own measure is the alive/dead signal** —
   `motion_p90_px`, the 90th percentile of torso-block motion, separated every
   static-camera case. It is what the pipeline now uses for "chest moving".

**Decision.** Alive vs dead should come from the chest measure (in the
pipeline). If you want a whole-body tracker for a chest that cannot be
measured, use **RAFT one-sidedly**: a clearly moving body (ratio above ~1.5)
means alive — a mannequin never moves — and anything less means *unknown*, not
dead. **Now in the pipeline** (`pipeline/motion.py`, `MOTION_FALLBACK`): it runs
for a mannequin whose chest did not show movement, before Deceased.

Per-video numbers for every method: `results/tables.md`.

### The "chest moving" threshold, on the pipeline's own window

The table above uses 8 s windows. The pipeline measures 15 s, which admits more
slow drift, so `CHEST_MOVING_PX` was set on 15 s windows of every static-camera
video (`calib_chest_window.py` → `results/chest_15s.csv`): 31 windows of the 8
still mannequins, 21 of breathing humans.

| Measure | Still mannequins | Breathing humans | Best threshold → errors |
| --- | --- | --- | --- |
| p90 over the whole window | 0.12–1.50 | 0.96–35.6 | 0.9 px → 3 mannequin windows read "moving" |
| **p90 per third, median of three** (pipeline) | 0.10–1.15, all but one ≤ 0.92 | ≥ 1.11, except one 11 s normal-breathing clip at 0.51 | **1.0 px** → 1 mannequin window (S7, first seconds) "moving"; 1 human "still" |

Breathing persists through a window while a gust, a bump or a cloud moves one
stretch of it — hence the per-third median. A human read as "still" only loses
the Urgent/Airway call (the normal breather above is unaffected); a mannequin
read as "moving" escapes Deceased, which is why the threshold sits high.
Margins are ~10% either side: re-fit as labelled rover footage arrives.

End to end through the new tree (pipeline venv, `--mute`):

| Clip | Expected | Got | chest px |
| --- | --- | --- | --- |
| S10 still mannequin | deceased | deceased | 0.38 |
| S5 still mannequin in a blood pool | deceased | deceased | 0.65 |
| S3 mannequin propped against a car (sitting branch) | deceased | deceased | 0.53 |
| akrd, lying, rapid breathing | respiratory distress | respiratory distress (30.0 /min) | 1.59 |
| aksitrd, seated, rapid breathing | respiratory distress | respiratory distress (37.5 /min) | 3.36 |
| aknormsit, seated, normal breathing | stationary | stationary (17.5 /min) | 1.71 |
| akstand | ambulatory | ambulatory | – |
| VID…0343, lying, normal breathing | stationary | stationary (12.4 /min) | 1.15 |

Before the per-third measure and the 15 s calibration, S5 came out as
Hemorrhage (0.68 px over a 0.6 threshold fitted on 8 s windows).

## Caveats

- Posture ground truth was labelled by eye (the dataset has none); two
  forward-leaning sitters accept "tripod", the propped-up mannequin S3 accepts
  "lying". See `labels.csv`.
- **There is no real tripod, all-fours or curled-hands footage.** Those rules
  are tested only on synthetic skeletons (`tests/test_posture.py`).
- The posture rules were adjusted on the test videos; the 16 held-out clips are
  the independent evidence they generalise.
- Mannequins are assumed to have no simulated breathing.
- Speeds are this Mac's CPU; on a GPU (Jetson, MPS) the larger models close the gap.

"""Gate 2 pipeline settings.

Everything a field test may need to retune lives here. Values marked
PROVISIONAL were set from a handful of clips and need re-fitting on labelled
rover footage.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------- models
POSE_WEIGHTS = ROOT / "weights" / "yolo26n-pose.pt"
VLM_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"   # Apple silicon, in-process (mlx-vlm)
# "auto": MLX when mlx is installed, else the llama.cpp server below (Jetson: scripts/vlm_server.sh)
VLM_BACKEND = "auto"
VLM_URL = "http://127.0.0.1:8080"

# ------------------------------------------------------------------ posture
# Who names the posture. "vlm": Qwen3.5-4B (VLM_MODEL) reads the casualty's
# crop - YOLO still finds and tracks the casualty, because its box makes every
# VLM crop and its keypoints place the chest window. "rules": the keypoint
# geometry in pose.py, the earlier method. On the frames the pipeline shows the
# VLM: 177/177 on 20 clips (rules 175/177), 206/243 on the 25 DTC test clips
# (rules 237/243, tuned on them) - it reads distant long-sitting people as
# lying. ~2.3 s a read vs ~20 ms. model_eval/RESULTS.md section 1b.
POSTURE_SOURCE = "vlm"
POSE_RATE_HZ = 5.0        # frames per second sent to YOLO pose
POSE_WINDOW_S = 2.0       # seconds of video behind the initial posture vote
POSE_MIN_SAMPLES = 4      # usable samples needed before voting
POSE_MAX_WAIT_S = 10.0    # no casualty by then -> no report (never guess)
POSE_VLM_FRAMES = 3       # "vlm": frames read at once (server -np 3, ~2-4 s); plurality decides, ties go to the more urgent posture
KP_CONF = 0.35            # keypoint confidence that counts as visible

# -------------------------------------------------------------- triage rules
# Respiratory distress: breathing rate ABOVE this. 21 = clinical tachypnea
# (adult > 20/min) and sits in the gap on the labelled clips: normal 16.4,
# RD 30.0 and 37.5 bpm (chest detection/breathing_rate.py). The earlier 30
# put akrd (30.0) exactly on the line. DARPA's Table 10 definition is
# "respiratory rate greater than 35 BrPM" - set 35 to follow the rulebook
# (akrd would then read Stationary). PROVISIONAL: one subject.
RESP_DISTRESS_BPM = 21.0
MANNEQUIN_P = 0.5         # P(mannequin) at or above this -> deceased
# What counts as bleeding, humans and mannequins alike: "severe" = DARPA's definition (pooling /
# active bleeding, or blood on at least SEVERE_MIN_REGIONS of the 7 body regions - "a lot of
# blood"); "any" = one blood region is enough. Seated casualties always use "severe";
# this is the setting for lying ones.
LYING_BLOOD = "severe"
SEVERE_MIN_REGIONS = 4

# ------------------------------------------------------------ stand-up test
STAND_PROMPT = "This is a rescue robot. If you can hear me, please stand up now."
STAND_WAIT_S = 8.0        # wait this long after the prompt finishes, then check whether the casualty stood
STAND_MIN_SAMPLES = 3     # "rules": consecutive standing samples that count as standing
STAND_VLM_GAP_S = 0.5     # "vlm": the last frame and one this much older must both read standing

# -------------------------------------------------------------------- chest
CHEST_WINDOW_S = 15.0     # seconds recorded for the breathing rate, from when YOLO has the casualty
CHEST_FULL_WINDOW_S = 14.0  # shorter windows are accepted only as "indicative"
SHORT_CLIP_MIN_S = 9.0    # --short-clip: shortest window accepted, as "indicative"
CHEST_FPS = 15.0          # frames kept per second of the window
# Chest MOVEMENT (alive vs still): breathing_rate's motion_p90_px - the 90th
# percentile over torso blocks of band-passed displacement (px), taken per
# third of the window, median of the three. Below it the chest counts as not
# moving (a mannequin without simulated breathing). Set on the pipeline's own
# 15 s windows with a STEADY camera (model_eval/RESULTS.md): 31 windows of 8
# still mannequins 0.10-1.15 (all but one <= 0.92); 21 windows of breathing
# humans >= 1.11, except one 11 s normal-breathing clip at 0.51 (no effect on
# its triage: "still" only blocks Urgent/Airway). A moving handheld camera
# breaks it. PROVISIONAL: ~10% margin either side.
CHEST_MOVING_PX = 1.0
# A window the casualty or camera shook is not a breathing measurement: the chest then reads
# "unknown" (no rate, no Airway). Measured on 25 clips (scripts in README "Chest measurement
# flow"): usable human windows 0.3-8.3 px with the leg lock at 1.0 (one at 0.6); a handheld
# mannequin 10.0 px (cannot breathe); shaken or panning windows 17.6-31 px with the lock at
# 0.0-0.5. PROVISIONAL: the margin around 10 px is thin on both sides.
CHEST_MAX_MOTION_PX = 10.0
CHEST_MIN_STAB_FIT = 0.5   # share of frames the leg anchors were tracked in

# The chest measurement in a process of its own (pipeline/chest_worker.py): off unless GATE2_CHEST_PROCESS=1.
CHEST_PROCESS = os.environ.get("GATE2_CHEST_PROCESS") == "1"

# ------------------------------------------------------------- chest, lying
# A LYING casualty is measured by `chest detection/breathing_lying.py` (the CHEST_*
# values above are the seated measurement's, breathing_rate.py). Its "moving" is the
# motion ACROSS the body relative to the blocks around the torso (90th percentile of
# torso blocks, per third, median of three), measured with frames shrunk to a 1280 px
# long side (1080p frames x0.67; the 720x1280 phone clips unchanged), 15 s at 15 fps:
#   deceased2 (no chest movement)        0.03-0.05 px   3 windows
#   rd_lying (rapid, 75/min, shallow)    0.67-0.82 px   4 windows
#   rlying_stationary (normal, ~10/min)  0.87-2.06 px   4 windows (legs moved -> ground)
#   31 windows of 7 still lying mannequins (P2D2_G1_S5..S12, 1080p)   <= 0.34 px
#   lying humans (1080p): akrd (RD) 0.97, VID..4458 0.93, 4.mp4 0.75, VID..0343 0.71,
#   VID..4037 0.62, normal_breathing (11 s) 0.43
# 0.40 sits 16% above the highest mannequin and 7% under normal_breathing - closer to
# the humans on purpose: a mannequin read "moving" escapes Deceased, a human read
# "still" only loses Urgent/Airway. PROVISIONAL - one subject per label; the phone
# clips and the FCB differ in field of view, so refit on FCB footage when it exists.
LYING_MOVING_PX = 0.40
# The leg lock below which the casualty moved its legs and the window is measured again
# stabilised on the ground around the body: rlying_stationary 0.36-0.76, every other
# lying window 1.0 (one that also lost the ground lock read 30 px - shaken).
LYING_LEG_LOCK = 0.9
# Shaken window -> chest "unknown" (as CHEST_MAX_MOTION_PX / CHEST_MIN_STAB_FIT): lying
# humans moving a limb read up to 3.4 px, whole-body movement 28-31 px.
LYING_MAX_MOTION_PX = 10.0
LYING_MIN_STAB_FIT = 0.5

# ------------------------------------------------------- whole-body motion
# Fallback for a mannequin whose chest did not show movement (still, or not
# measurable): before calling it Deceased, RAFT checks whether the whole body
# visibly moves (pipeline/motion.py). One-sided - it can only add "moving".
# On the motion test, still mannequins on a static camera scored <= 0.78 and
# visibly moving people 1.8-343; quietly breathing people 0.54-1.05, so a low
# score proves nothing. Needs a steady camera (handheld mannequin: 2.44).
MOTION_FALLBACK = True
RAFT_MOVING = 1.5         # body/ground motion ratio at or above which the body is moving
RAFT_WINDOW_S = 8.0       # RAFT reads the chest window's first 8 s, so it starts before the window is full

# ------------------------------------------------------------------- camera
# The FCB camera on its USB board (pipeline/camera.py, `run_gate2.py fcb`). It sends 1080p at
# ~59.94 fps; the pipeline needs far fewer (posture 5 /s, chest window 15 /s), so one frame in ~4
# is kept and the rest are dequeued and dropped.
CAMERA_FPS = 15.0
CAMERA_ROTATE = 0            # degrees CLOCKWISE to turn the picture upright: 0, 90, 180 or 270 (the camera
                             # has a vertical flip but no rotation; a sideways mount needs this; run_gate2.py --rotate N)
CAMERA_FIRST_FRAME_S = 8.0   # no frame by then -> an error naming the camera, not a silent hang
# Applied to the camera when a run starts (run_gate2.py fcb; --no-camera-setup skips it, --zoom N overrides
# the zoom). Any of: zoom 1..30, focus "auto"|"manual", daynight "day"|"night"|"auto", stabilizer True|False,
# brightness -7..7, shutter 500 (1/500 s) | "auto". Anything not listed is left as the camera has it.
CAMERA_SETUP = {"zoom": 1, "focus": "auto"}

# -------------------------------------------------------------------- audio
# Casualty audio beside the chest window (pipeline/audio.py), for HUMANS only: wheeze /
# gasp / snore = signs of Respiratory Distress (Table 10); speech / a vocalisation = alive
# (ICD: alertness_verbal is "speech and vocalizations"), which a human needs to be absent to
# be called Deceased. Mannequins skip audio (they neither speak nor make breathing sounds).
# Off unless run_gate2.py gets --audio. All thresholds PROVISIONAL - no labelled audio yet.
AUDIO_REPO = Path.home() / "verbal_assistance_for_gate_2" / "verbal_alertness_for_gate_2"
# With --audio ONE prompt replaces STAND_PROMPT: the stand-up command first (it is
# what the Ambulatory rule tests), then the audio question. The mic starts the
# moment it has finished (even while the VLM checks are still running) and
# records for as long as the stand-up watch plus a chest window.
AUDIO_STAND_PROMPT = ("This is a rescue robot. Please stand up now. "
                      "If you can't, tell me where you are hurt.")
AUDIO_RECORD_S = int(STAND_WAIT_S + CHEST_WINDOW_S) + 1   # whole seconds streamed from the Pico
AUDIO_GUARD_S = 0.7       # skipped at the start: the speaker's last echo + ssh/audio latency
AUDIO_MIN_LISTEN_S = 2.0  # less audio than this after the guard -> "not tested"
AUDIO_PYTHON = os.environ.get("GATE2_AUDIO_PYTHON")   # interpreter for the audio chain (Jetson: ~/gate2_audio_env/bin/python)
AUDIO_WORKER_TIMEOUT_S = 300   # one analysis (normally ~15 s once the models are loaded)
AUDIO_WORKER_START_S = 600     # loading SepFormer + Whisper + the tagger
AUDIO_WORKER_LOG = "/tmp/gate2_audio_worker.log"
AUDIO_SEP_CHUNK_S = 5.0        # SepFormer is run on chunks this long (memory grows steeply with length)
AUDIO_SEP_OVERLAP_S = 0.5      # ... overlapping by this much, joined with a crossfade
AUDIO_IGNORE_MICS = []    # 0-based mic indices to leave out of the beamformer
AUDIO_WHISPER = "base.en"
AUDIO_NO_SPEECH_P = 0.6   # Whisper segment counts as speech below this no_speech_prob ...
AUDIO_MIN_LOGPROB = -1.0  # ... and above this avg_logprob (it invents "Thank you." on silence)
AUDIO_TAGGER = "MIT/ast-finetuned-audioset-10-10-0.4593"
AUDIO_TAG_WIN_S, AUDIO_TAG_HOP_S = 3.0, 1.5
AUDIO_MIN_PEAK = 1e-3     # beam peak (fraction of full scale) under which there is no signal
AUDIO_RD_SCORE = 0.25     # wheeze / gasp / snoring probability that makes a window a hit
AUDIO_RD_MIN_WINDOWS = 2  # hits needed for "respiratory distress sounds"
AUDIO_VOCAL_SCORE = 0.30  # cough / groan / moan ... probability that counts as a vocalisation

# ------------------------------------------------------- orbit: where to stop
# The rover orbits the casualty at ORBIT_RADIUS_M until a lying casualty is seen
# side-on and a seated one faces the camera (pipeline/viewpoint.py).
ORBIT_RADIUS_M = 2.5
# Lens height above the ground on the rover. The side-on angle is read from the
# body's tilt in the image, which shrinks by sin(atan(height / radius)): at
# 0.7 m and 2.5 m that is 0.27 (elevation 15.6 deg), so the tilt's +-4 deg
# side-on noise reads as +-15 deg off side-on.
CAM_HEIGHT_M = 0.7
LYING_SIDE_TOL_DEG = 25   # lying: stop within this of exactly side-on
SEATED_FACE_TOL_DEG = 40  # seated: stop when the face is turned at most this far
FACE_DET_MIN = 0.5        # InsightFace score that counts as a face (mannequins: 0.53-0.61)...
FACE_KP_CONF = 0.5        # ...and only where YOLO sees the nose and both eyes at this confidence
VIEW_WINDOW = 5           # readings behind each decision (1 s at POSE_RATE_HZ)
VIEW_GOOD_NEEDED = 3      # good readings among the last VIEW_WINDOW to stop
LYING_MAX_SWEEP_DEG = 90  # side-on is never further than this round
SEATED_MAX_SWEEP_DEG = 180
DEFAULT_ORBIT_DIR = +1    # +1 right (counter-clockwise from above), -1 left: before any evidence
# The orbit guide's own pose model (the pipeline keeps POSE_WEIGHTS). On
# P2D2_G1_S11 (side-on mannequin, 453 readings) yolo26n put the knees and
# ankles on the arm and read 46% of the views side-on; yolo26s 100%, ~20 ms
# more a frame. yolo26s also found the close feet-end mannequin of P1_C2_e in
# 52 of 130 frames (yolo26n 5).
VIEW_POSE_WEIGHTS = ROOT / "weights" / "yolo26s-pose.pt"
# Target lock: the guide reads only the casualty it is orbiting. Without it,
# a casualty in front that went undetected (close end-on) was replaced by a
# far one lying side-on - false STOPs at P1_C2_e 91 s and P1_C1_jk 59 s.
TARGET_IOU = 0.2          # box overlap with the last target box that keeps the lock
TARGET_CENTER_FRAC = 0.2  # (re)acquire only a box centred within this fraction of the frame width
TARGET_FARTHER_FRAC = 0.1 # ...whose bottom (ground contact) is at most this fraction of the frame
                          # height above the target's last: higher in the image = farther away

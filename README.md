# Gate 2 — rover first-pass triage

> **Team project.** Built by the UAS-DTU team for the DARPA Triage Challenge. Contributors: [VedantK750](https://github.com/VedantK750), [aadi121205](https://github.com/aadi121205) and [rohan-2608](https://github.com/rohan-2608). Published here with the team's permission.
>
> **Not included:** datasets, test videos, label files (`*.csv`), per-frame evaluation outputs (`model_eval/results/`) and model weights. The evaluation scripts in `model_eval/` need your own clips and label files.

Rapid (first-pass) triage of one casualty at a time from the rover's camera,
following DTC Phase 3 rules §9.8.2.2: one report per casualty ID, never
revised; a correct report scores more the earlier it arrives, and a wrong one
costs half a correct one.

Runs on Apple silicon (VLM through MLX, in-process) and on a Jetson Orin NX
16 GB (VLM through llama.cpp, see *Deploying on a Jetson Orin NX* below).

## Decision tree

```mermaid
flowchart TD
    F["Rover video feed → frames (5 per second)"] --> P{"Posture<br/>Qwen reads 3 frames of the<br/>casualty YOLO tracks (~2 s), at once"}
    P -- standing --> A1["Non-Urgent / Ambulatory"]
    P -- "tripod · all fours · hands curled inward" --> R1["Urgent / Airway"]
    P -- lying --> LS["Say: please stand up<br/>(--audio: + tell me where you are hurt)<br/>wait ~8 s, then check"]
    P -- "sitting, incl. propped against a wall or car" --> SS["Say: please stand up<br/>(--audio: + tell me where you are hurt)<br/>wait ~8 s, then check"]

    LS -- stands up --> A2["Non-Urgent / Ambulatory"]
    LS -- stays down --> LM{"Mannequin?<br/>Qwen"}
    LM -- human --> LHB{"A lot of blood?"}
    LHB -- yes --> H1["Urgent / Hemorrhage"]
    LHB -- no --> LHL{"Any sign of life?<br/>chest · breathing sounds · speech · RAFT<br/>(humans: audio on)"}
    LHL -- "none, all measured" --> D3["Deceased<br/>(humans: positive evidence only)"]
    LHL -- "life, or not measured" --> LHC{"Breathing above threshold<br/>or wheeze / gasp / snore heard?"}
    LHC -- yes --> R2["Urgent / Airway"]
    LHC -- no --> S1["Non-Urgent / Stationary"]
    LM -- mannequin --> LMC{"Chest moving?"}
    LMC -- "no, or not measurable" --> LMX{"Whole body moving?<br/>(RAFT)"}
    LMX -- "no, or not measurable" --> D1["Deceased<br/>(chest and RAFT show no life)"]
    LMX -- yes --> LMB
    LMC -- yes --> LMB{"A lot of blood?"}
    LMB -- yes --> H2["Urgent / Hemorrhage"]
    LMB -- no --> LMR{"Breathing above threshold<br/>or wheeze / gasp / snore heard?"}
    LMR -- yes --> R3["Urgent / Airway"]
    LMR -- no --> S2["Non-Urgent / Stationary"]

    SS -- stands up --> A3["Non-Urgent / Ambulatory"]
    SS -- stays seated --> SM{"Mannequin?<br/>Qwen"}
    SM -- human --> SHL{"Any sign of life?<br/>chest · breathing sounds · speech · RAFT<br/>(humans: audio on)"}
    SHL -- "none, all measured" --> D4["Deceased<br/>(humans: positive evidence only)"]
    SHL -- "life, or not measured" --> SHC{"Breathing above threshold<br/>or wheeze / gasp / snore heard?"}
    SHC -- yes --> R4["Urgent / Airway"]
    SHC -- no --> SHB{"A lot of blood?"}
    SHB -- yes --> H3["Urgent / Hemorrhage"]
    SHB -- no --> S3["Non-Urgent / Stationary"]
    SM -- mannequin --> SMC{"Chest moving?"}
    SMC -- "no, or not measurable" --> SMX{"Whole body moving?<br/>(RAFT)"}
    SMX -- "no, or not measurable" --> D2["Deceased<br/>(chest and RAFT show no life)"]
    SMX -- yes --> SMR
    SMC -- yes --> SMR{"Breathing above threshold<br/>or wheeze / gasp / snore heard?"}
    SMR -- yes --> R5["Urgent / Airway"]
    SMR -- no --> SMB{"A lot of blood?"}
    SMB -- yes --> H4["Urgent / Hemorrhage"]
    SMB -- no --> S4["Non-Urgent / Stationary"]
```

The same tree as text:

```
posture (Qwen3.5-4B, on the casualty YOLO tracks)
├─ standing ─────────────────────────────────────────► Non-Urgent / Ambulatory
├─ tripod · all fours · hands curled inward ─────────► Urgent / Airway
├─ lying ── "please stand up" ── stands ─────────────► Non-Urgent / Ambulatory
│   ├─ human      a lot of blood ────────────────────► Urgent / Hemorrhage
│   │             no sign of life: chest still (or unusable
│   │               and RAFT still), no sounds, no speech ► Deceased
│   │             breathing above threshold,
│   │               or wheeze / gasp / snore heard ──► Urgent / Airway
│   │             otherwise ─────────────────────────► Non-Urgent / Stationary
│   └─ mannequin  no chest movement (or unmeasurable)
│                   and no visible body motion (RAFT) ► Deceased
│                 a lot of blood + chest movement (or audio) ► Urgent / Hemorrhage
│                 breathing above threshold,
│                   or wheeze / gasp / snore heard ──► Urgent / Airway
│                 otherwise (normal breathing) ──────► Non-Urgent / Stationary
└─ sitting ── "please stand up" ── stands ───────────► Non-Urgent / Ambulatory
    ├─ human      no sign of life: chest still (or unusable
    │               and RAFT still), no sounds, no speech ► Deceased
    │             breathing above threshold,
    │               or wheeze / gasp / snore heard ──► Urgent / Airway
    │             a lot of blood ────────────────────► Urgent / Hemorrhage
    │             otherwise ─────────────────────────► Non-Urgent / Stationary
    └─ mannequin  no chest movement (or unmeasurable)
     (propped up)   and no visible body motion (RAFT) ► Deceased
                  breathing above threshold,
                    or wheeze / gasp / snore heard ──► Urgent / Airway
                  a lot of blood ────────────────────► Urgent / Hemorrhage
                  otherwise ─────────────────────────► Non-Urgent / Stationary
```

Rules are checked top to bottom within each branch. "Breathing above
threshold" is `RESP_DISTRESS_BPM` and needs the chest to be moving; "chest
moving" is `CHEST_MOVING_PX` for a seated casualty and `LYING_MOVING_PX` for a
lying one, which has a chest measurement of its own (all in `pipeline/config.py`;
see "Breathing, lying" below). A human lying with
a lot of blood is called Hemorrhage straight away, without the chest; everything else
uses the 15 s chest window, which has been recording since YOLO found the
casualty (below). The rules after the stand-up test are `decide_lying` /
`decide_sitting` in `pipeline/triage.py`, tested in `tests/test_triage_rules.py`.

**Deceased** needs no respiration AND absent motor AND absent verbal, found by the *life cascade*
(below). A **mannequin** is Deceased when its chest and whole-body motion (RAFT) both show no life
or could not be measured; it neither speaks nor makes breathing sounds, so audio is not checked
(the mic is released once it is recognised as a mannequin). A **human** is Deceased only on
*positive* evidence: respiration absent (chest measured and still; or, when the chest is not
visible / unusable, RAFT whole-body motion measured and still), a usable recording with no breathing
sounds and no speech, and no body motion. If nothing could be measured, or the recording is missing
or unusable, the human is never Deceased (it falls through to Airway / Stationary as before), and a
bleeding human is still called Hemorrhage straight away. Humans need `--audio`; without it they can
never be Deceased.

If no casualty is seen within 10 s there is **no report**: silence costs less
than a wrong guess.

**Who names the posture.** YOLO26n-pose finds and tracks the casualty at
5 frames/s; Qwen3.5-4B (the same VLM as the mannequin and blood checks) reads
the casualty's crop and answers standing / sitting / lying / tripod /
all_fours / curled / none. It reads the sharpest frame of each third of the
~2 s window, all three at once (server `-np 3`); the plurality decides, a tie goes to the more urgent posture
(curled, tripod, all fours, lying, sitting, standing), and a reply of none or unknown does not vote. In the stand-up test it reads
the last frame of the window and, if that is standing, one 0.5 s older.
`POSTURE_SOURCE = "rules"` (or `--posture rules`) goes back to the keypoint
rules in `pipeline/pose.py`. YOLO is still needed either way: its box makes
every VLM crop and its keypoints place the chest window.

### The posture vote: how many VLM reads, and how they agree

**How many reads per casualty** (`POSE_VLM_FRAMES = 3`):

| The casualty ends up | VLM posture reads | Which |
| --- | --- | --- |
| Standing, tripod, all fours, curled | 3 | the initial vote only; the prompt is cancelled and the casualty is reported |
| Lying or sitting, does not stand | 4 | 3 initial + 1 stand-up read (the newest frame says "not standing") |
| Lying or sitting, stands up | 5 | 3 initial + 2 stand-up reads (the newest frame and one at least 0.5 s older both say standing) |
| No casualty found | 0 | nothing to read, no report |

**The initial vote.** YOLO collects samples for about 2 s (at least 4 samples spanning 2 s; it gives up after 10 s).
The samples are split into 3 equal runs and the sharpest, most confidently posed frame of each run is read
(`_spread`, `_quality`). The 3 reads go to the server together (`-np 3`). The reply is parsed by `parse_posture`: the
first posture word wins, "walking" counts as standing, a reply of `none` or one that names no posture is UNKNOWN.
The votes are then counted by plurality, with no minimum share (`vote` in `pipeline/pose.py`).

| Case | Result |
| --- | --- |
| 2 votes against 1 (lying, lying, sitting) | the majority: lying |
| 3 different answers, or a tie | the **most urgent** posture: curled, tripod, all fours, lying, sitting, standing |
| One or two reads are none or unknown | they do not vote; the rest decide, even a single vote |
| All reads none or unknown | UNKNOWN: "no casualty seen", no report (the pipeline never guesses) |
| Fewer than 3 samples | as many reads as there are samples |
| No samples | no reads, UNKNOWN |
| The casualty rises to the prompt | no effect: the frames were taken before the prompt started |
| Frame used by the later steps (mannequin, blood) | the sharpest frame that matches the voted posture |

**What the policy does not cover:**

1. One usable vote can decide: `[none, tripod, none]` is tripod, so Airway. The share of the vote is saved in the report
   (`evidence.posture.share`) but no threshold is applied to it.
2. The tie-break leans urgent, so a wrong tripod or curled becomes a wrong Airway (the safe direction, but an over-call).
3. The 3 frames come from the same 2 s of one casualty, so the same mistake tends to repeat on all of them
   (`rd_inwardcurling` read "lying" three times with the old prompt).
4. The stand-up check needs two frames. If YOLO loses the casualty during the 8 s (they walk out of view) there are
   no samples and the result is "did not stand".

## The FCB camera (live source)

```bash
python run_gate2.py fcb --id 7 [--audio auto]      # "fcb" or "neohd" = the Sony FCB on its USB board
```

`pipeline/camera.py` (`CameraFeed`) opens the camera board by its USB ID (never by `/dev/video` order),
once, and keeps it open. It is copied and trimmed from `~/fcb_orin` (`fcb_base_driver/devices.py`,
`frame_grabber.py`) so `gate_2` does not depend on that folder: fix camera quirks there first, then mirror
them here. Behaviour worth knowing:

- **Needs a USB 3 link.** The board only streams raw 4:2:2 at 1920x1080. On USB 2 it is `04b4:00f8` and
  delivers nothing; `CameraFeed` refuses to start and says so. Check `lsusb -t` shows the camera at **5000M**
  (bus 002).
- **Frames:** the grab thread dequeues every camera frame, keeps one in ~4 (`CAMERA_FPS`, 15) and converts
  YUYV / UYVY to BGR only when the pipeline reads it (converting on the grab thread starved the V4L2 queue
  and hitched the stream in the recorder). About 120 MB of raw frames are buffered. The chest window
  reads through `tap()`, a second queue of the same kept frames, converted (and rotated) on its own thread.
- **Open it once.** The board wedges after enough open/close cycles (every later open times out until it is
  replugged), so keep one `CameraFeed` for the whole session and call `assess()` per casualty.
- **Mount orientation.** The camera has a vertical flip but no rotation. If it is mounted sideways the
  picture arrives sideways and posture, pose and chest are all judged on it (the first live test was
  rotated 90° and gave a nonsense skeleton). `CAMERA_ROTATE` in `config.py` (or `run_gate2.py fcb --rotate N`)
  turns the picture N° clockwise before anything sees it; the test mount needed `--rotate 270`. Check it with
  `python -m pipeline.camera_ctl check --frame f.jpg` and look at the frame.
- **The camera forgets your settings when it loses power**: after the Orin was power-cycled it came back
  at 12.6x zoom, which is why every run applies `CAMERA_SETUP` first.
- Measured on the Orin NX: opens in 0.9 s; a 15 s window gives 225 frames at 14.99 fps with every gap
  67 ms (no hitches); the camera delivered ~35 frames/s through OpenCV (57/s through `v4l2-ctl`), which is
  more than the pipeline uses. End to end with nobody in view: "no casualty seen in 10 s", no report. With a seated person in view
  (picture rotated upright): sitting, human (P(mannequin) 0.00), did not stand, chest unmeasurable (legs
  hidden), Non-Urgent / Stationary in 21 s; `--record` made a 12.7 s 720x1280 video and `report.json`
  carried the camera settings.
- Not tested: a casualty in view, the camera running for a whole session, power cycles (the board can come
  back as `04b4:0040` "FX3 CAMERA" with UYVY; the format is read from the device, but that board is untested here).

### Controlling the camera (no ROS)

`pipeline/camera_ctl.py` talks VISCA straight to the camera's serial port, so Gate 2 needs no ROS. It
offers **six settings and nothing else** (everything else the camera has stays as it is):

```bash
python -m pipeline.camera_ctl status              # what it is set to
python -m pipeline.camera_ctl zoom 1              # 1 (wide) .. 30
python -m pipeline.camera_ctl focus auto          # auto | manual [position] | push (focus once, hold)
python -m pipeline.camera_ctl daynight day         # day | night (infrared B&W) | auto
python -m pipeline.camera_ctl stabilizer on        # on | off
python -m pipeline.camera_ctl brightness 1         # -7 .. +7, 0 = normal
python -m pipeline.camera_ctl shutter 500          # 1/500 s, less motion blur; `shutter auto` hands exposure back
python -m pipeline.camera_ctl check [--frame f.jpg]    # health: USB 3 link, VISCA answers, real frames, picture
```

From Python: `with CameraControl() as cam: cam.zoom(1); cam.focus("auto"); cam.status()`.

`run_gate2.py fcb` applies `CAMERA_SETUP` from `config.py` (default: zoom 1, autofocus) before it opens the
video, prints what the camera is set to, and writes that into `report.json` under `camera`.
`--zoom N` overrides the zoom, `--no-camera-setup` leaves the camera alone, `--record f.mp4` also saves the
frames the pipeline saw (short side 720 px) so a live run can be replayed. The recording is **H.264**
(`pipeline/video_out.py` pipes frames into GStreamer's `x264enc`; the Jetson's pip OpenCV cannot write H.264 and
its MPEG-4 Part 2 output cannot be played by Chrome or Firefox) and holds only the frames the pipeline read, so
it is short when a run ends early (for example when the chest cannot be measured). A control problem is a warning, not a stop.

Only one program may hold the control port (`/dev/ttyACM0`): the ROS driver, the recorder and this all want
it, and a second is refused with a message saying so. The byte codes are from the **FCB-EV9520L Technical
Manual** (H-292-100-11); the Sony "VISCA Command List" for the ILME-FR7 is a different camera and not used.
Every setting was exercised on the real camera and read back (zoom, brightness, shutter, focus, stabilizer,
day/night); `tests/test_camera_ctl.py` pins every packet to its manual row.

### Recording clips from a browser (`scripts/fcb_recorder.py`)

A small web page for checking the feed and recording test clips with the FCB, on the Orin or on a laptop:

```bash
python scripts/fcb_recorder.py [--rotate 270] [--fps 15] [--port 8000] [--out ~/fcb_clips]
# then open http://localhost:8000  (the machine's address from another computer)
```

Live preview, Record / Stop, zoom, focus, brightness; clips are saved as H.264 and listed with download links.
`--fps` is how many of the camera's ~60 frames per second are kept (preview and clips; default `CAMERA_FPS`, 15):
every kept frame is converted, rotated and JPEG-encoded, so a laptop that cannot keep up shows a lagging picture and
clips that play too fast. The preview fetches one JPEG per request, so a stall retries by itself. No login: use it on
a trusted network. One program at a time may hold the camera.

**Laptop set-up, once:** `sudo apt install v4l-utils` (the camera is found by USB ID through `v4l2-ctl`) and
`sudo usermod -aG dialout $USER` (zoom / focus use the `/dev/ttyACM*` serial port, which belongs to the `dialout`
group). The group only applies to *new* logins. Until you log out and in again, start the recorder from a shell that
has it:

```bash
newgrp dialout          # a new shell with the dialout group added (type `exit` to leave it)
python scripts/fcb_recorder.py --port 8000
```

Without the group the video still works, but zoom, focus and brightness answer "VISCA serial port not found".

## What the robot says (the prompts)

| Run | Spoken once, at the stand-up test | Source |
| --- | --- | --- |
| default (no `--audio`) | "This is a rescue robot. If you can hear me, please stand up now." | `STAND_PROMPT` |
| with `--audio` | "This is a rescue robot. Please stand up now. If you can't, tell me where you are hurt." | `AUDIO_STAND_PROMPT` |

With `--audio` the two are **one** prompt, not two: the stand-up command comes
first (it is what the Ambulatory rule, "able to stand or walk given verbal
command", tests), then the question. The mic starts the moment the prompt has
ended - the prompt itself calls `arec.go()`, even while Qwen is still checking
mannequin and blood - and records for `AUDIO_RECORD_S`, the 8 s stand-up wait
(`STAND_WAIT_S`) plus a chest window's length. Both are in `pipeline/config.py`. The merged prompt is wired in
and unit-tested, but has **not** been run end to end with real audio: the Orin
has no audio packages installed and no Pico mic was attached during testing,
so every Orin run below used the default prompt.

## Running in parallel

Qwen, the chest window and RAFT look at the casualty at the same time, and the
first answers that decide the category win; whatever is still running when the
report goes out is cancelled.

```
YOLO has the casualty (~2 s of video: the posture frames are taken)
├─ chest window: records 15 s on its own thread and its own reader of the feed
├─ stand-up prompt starts NOW (before the posture is read)
└─ Qwen: posture, the 3 frames read at once (server -np 3), majority wins
   ├─ standing / tripod / all fours / curled ─► prompt cancelled, report now; chest dropped
   └─ lying / sitting ─► the chest window goes to that posture's measurement:
        every frame recorded so far, then each new one, frame by frame
        (lying: breathing_lying; sitting: breathing_rate)
      worker thread: mannequin check, then blood (they overlap the wait below)
          └─ mannequin? ─► RAFT starts on the window's first 8 s (GPU)
          (--audio: the mic starts when the prompt ends; a mannequin frees it)
      stand-up thread, started when the prompt ENDS (not when the posture is known): watches 8 s (STAND_WAIT_S),
        then Qwen reads 1-2 frames
          ├─ stood up ─► report now (a blood check not yet started is skipped)
          ├─ human lying + blood ─► report now (chest not needed)
          └─ otherwise ─► chest result + RAFT's for a mannequin whose chest is still
```

**Why this order.** The 8 s wait for the casualty is real time, so the posture reads and the mannequin and blood checks
are done inside it instead of before it. The posture frames are taken *before* the prompt, so a casualty rising to the
command cannot change the posture they show. Measured with `scripts/debug_run.py --realtime` (see
`OPTIMIZATION_EXPERIMENTS.md`): about 2 s faster on average than speaking the prompt after the posture, up to 6 s on
lying casualties, same verdicts. `-np 3` lets the final stand-up read run beside a slow blood check instead of queueing
behind it (5 s faster over 12 paired runs on the shared NX).

- **Live**, the 15 s window runs from ~2 s to ~17 s, about when the stand-up
  test ends, so the chest adds almost nothing; before, it only started
  recording after the stand-up test and was then measured all at once.
- **The window now includes the stand-up prompt.** A casualty who moves in
  answer to it but does not stand is in the chest window (before, the window
  started after the test). `--short-clip` measured from the clip's start
  already, so short test clips give the same chest numbers as before.
- **RAFT reads the first 8 s of the window, not the steadiest 8 s of all 15**,
  so it can start before the window is full. For a parked rover the camera is
  equally steady throughout; on a handheld clip the two can differ.
- RAFT runs **only for mannequins** (it changes nothing for a human), from the
  moment Qwen says mannequin: Qwen and RAFT share the GPU, so RAFT on every
  casualty would slow every Qwen check.
- Qwen's checks run on the posture keyframe (the sharpest frame of the voted
  posture), not on a frame from after the stand-up test, in a worker thread
  beside the stand-up test; a casualty who stands up skips the blood check if
  it has not started.
- **With `--audio`** a human's verdict also waits for the recording
  (`AUDIO_RECORD_S` from the end of the prompt) and its analysis, which then
  usually come last. RAFT for a human (usable audio, chest still, no sound of
  life) runs at that point rather than alongside, since it is rarely needed.
- The log says how long each step took and how long the triage waited for the
  chest and RAFT results ("waited 0.0 s" = it was ready).

Measured (2026-10-17, M4; "prompt" = a 5.3 s prompt, the length of `say`;
"live" = the clip fed at camera speed); same categories as before:

| Clip | Old | New |
| --- | --- | --- |
| `1.mp4` (seated, RD), file, prompt | 20.3 s | 14.4 s |
| `P2D2_G1_S10` (mannequin), file, prompt | 28.0 s | 18.7 s |
| `akrd` (lying, RD), file, muted | 12.5 s | 10.2 s |
| `P2D2_G1_S10`, live, prompt | 42.1 s | 22.5 s |
| `VID20260526190343` (lying, normal), live, prompt | 32.4 s (Airway ✗) | 17.4 s (Stationary) |

The last clip changed category only because a different 15 s of it was
measured (old: ~16–31 s, after the stand-up test; new: 2–17 s); breathing on
long handheld clips is still an open item (below).

## Events for the autonomy stack, and serve mode

`assess()` tells its caller three things through `on_event(name, casualty, seconds, info)` (seconds count from the start
of the assessment):

| Event | Fires | The rover |
| --- | --- | --- |
| `capture_start` | when the assessment begins | must be parked and still from here |
| `capture_done` | once, when the last camera frame the case needs has been captured | **can drive on**: only processing is left (the VLM reads, the chest result, the report) |
| `report` | when `report.json` is written (`info` = verdict, label, reason, elapsed) | the report follows the departure by a moment |

`capture_done` is: right when the posture decides alone (standing, tripod, all fours, curled) or nobody was seen; for a
lying or seated casualty when the stand-up watch has seen its last frame **and** the chest window has been recorded
(or cancelled); and never later than the report. Real runs (Orin NX): about 2 to 3 s before the report for a casualty
who stays down; the posture-only cases get no head start, because the decision itself is the moment you can know
that no more frames are needed. The time is also in `evidence.capture_done_s` and in the log
(`capture done at 19.9 s: no more camera frames are needed, the rover can move on ...`).

**Serve mode** keeps the models loaded and the camera open and starts one casualty per *arrival*, which is a flag
file standing in for the autonomy stack's "parked at casualty 31":

```bash
scripts/gate2.sh ~/gate2_env/bin/python run_gate2.py fcb --id c --rotate 270 --serve      # waits ...
scripts/arrive.sh 31          # (another terminal) the flag: casualty 31 starts; no id = a made-up one; Enter works too
```

Every casualty appends three JSON lines to `work/events.jsonl` (`--events PATH`) - tail it from the bridge - and prints
`EVENT capture_done casualty 31 at 19.9 s`. The flag is `work/flag/arrive` (`--flag PATH`, `GATE2_FLAG`); writing it
again starts the next casualty. A video file works as the source too: it is opened again for every arrival, so a
recorded clip can stand in for a casualty. No ROS: the autonomy side only needs to write a file and read lines.

## Run

Use the environment that has the VLM (it also has `ultralytics`):

```bash
cd ~/gate_2
~/mannequin-vs-human/.venv/bin/python run_gate2.py SOURCE --id 7 --lat 38.91 --lon -77.04
```

`SOURCE` is a video file, a camera index (`0`) or a stream URL (`rtsp://…`).
Each casualty gets `runs/<id>/report.json` (category + all evidence),
`image.jpg` (the image for the DARPA report) and `annotated.jpg`.

`SOURCE` is one of: **`fcb`** (the FCB camera board, live), a **video file**, a **camera number** (`0`) or a
**stream URL** (`rtsp://...`); the last two are untested here. The full flag tables, with which flag works
with which source and ready-made recipes, are in the runbook (`~/gate2_runbook.md`). The short version:

| Flag | Meaning | Source |
| --- | --- | --- |
| `--id` | casualty ID from the DARPA list (not automatic: reusing an ID overwrites) | all |
| `--out` | results folder (`<out>/<id>/report.json`, images) | all |
| `--lat --lon --level` | casualty location, echoed into the report | all |
| `--mute` | don't play the stand-up prompt | all |
| `--speak-cmd` | play the prompt elsewhere, e.g. `"ssh rover espeak-ng {text}"` | all |
| `--posture` | `vlm` (default) or `rules`: who names the posture | all |
| `--save-frames` | write every extracted frame, annotated, to `runs/<id>/frames/` | all |
| `--audio`, `--audio-file` | casualty audio (default off): `pico` / `auto` / a recording | all |
| `--zoom`, `--no-camera-setup` | camera zoom 1..30 for this run / leave the camera alone | `fcb` only |
| `--rotate` | degrees clockwise to turn the picture upright (0/90/180/270) | `fcb` only |
| `--record` | also save what the pipeline saw (720p) | `fcb` only |
| `--short-clip` | recorded clip under ~20 s: chest over the whole clip, ≥ 9 s accepted | file only |
| `--start-sec` | skip the rover's approach in a file | file only |

A flag that does not apply to the source (for example `--rotate` with a file) is ignored, with a `WARNING:` line saying so.

**Testing on a short recorded clip (10–20 s):**

```bash
~/mannequin-vs-human/.venv/bin/python run_gate2.py ~/Downloads/clip.mp4 --short-clip --save-frames --mute
```

`--short-clip` measures the chest over the whole clip (a full window is
14 s after the posture step) and accepts windows down to 9 s, marked
*indicative*. `--save-frames` writes every extracted frame with its skeleton
to `runs/<id>/frames/`, plus each frame the VLM read with its answer. `--id` defaults to the file name. Drop
`--mute` to hear the stand-up prompt (lying and seated casualties); a file
pauses while it plays.

For a live run keep one `Gate2Triage` alive and call `assess(feed, id)` per
casualty, so the models (≈5 s to load) stay in memory. Submitting the report
to the DARPA command post (ICD) is not implemented: `report.json` + `image.jpg`
are what to send.

Tests: `python tests/test_vlm_posture.py` (VLM posture: parsing, which
frames are read, the stand-up decision), `python tests/test_posture.py`
(keypoint posture rules), `python tests/test_triage_rules.py` (the
decision tree), `python tests/test_motion_fallback.py` (RAFT fallback),
`python tests/test_audio.py` (audio windows, thresholds, how audio changes the call),
`python tests/test_parallel.py` (what runs at once, what is cancelled, the
feed's tap) and `python tests/test_viewpoint.py` (orbit guide).
Rover chest measurement on its own: `python -m pipeline.chest VIDEO --start-sec S`
(add `--min-s 9` for a clip under 14 s, `--posture lying` for the lying measurement).

## Pieces

| File | Role |
| --- | --- |
| `pipeline/camera.py` | The FCB camera board as a live Feed (`run_gate2.py fcb`): found by USB ID, raw 4:2:2 grabbed on a thread, decimated to 15 fps, converted on read (and for the chest window's `tap()`). |
| `pipeline/camera_ctl.py` | The camera's six settings over VISCA (zoom, focus, day/night, stabilizer, brightness, shutter), `status`, `check`. With `visca.py` (byte codes from the manual) and `visca_link.py` (serial transport, exclusive port lock). |
| `pipeline/feed.py` | Feed + frame extraction. Files replay deterministically (each step consumes the video it would have watched live); live sources are drained by a thread so frames never go stale behind the VLM. `tap()` gives the chest window a reader of its own (a second capture of a file; a copy of every live frame). |
| `pipeline/pose.py` | YOLO26n-pose (8 MB, ~20 ms/frame on CPU) finds and tracks the casualty (most central / tracked person); keypoint posture rules (`POSTURE_SOURCE = "rules"`); vote. |
| `pipeline/vlm.py` | Qwen3.5-4B: the posture in one word; P(mannequin) from the first answer token's probabilities; blood regions + pooling as JSON. `MlxVLM` (Apple silicon, in-process) or `LlamaVLM` (llama.cpp server over HTTP, used on the Jetson); `VLM_BACKEND = "auto"` picks MLX when installed. |
| `pipeline/chest.py` | Breathing rate: records the window on its own thread; once the VLM names the posture (`set_posture`) it measures every recorded frame and then each new one as it arrives - `RateTracker` (`chest detection/breathing_rate.py`) for a seated casualty, `LyingRateTracker` (`chest detection/breathing_lying.py`) for a lying one (below). |
| `pipeline/motion.py` | Whole-body motion fallback: RAFT body-vs-ground motion on the first 8 s of the chest window; cancellable between batches. |
| `pipeline/audio.py` | Casualty audio: Pico recorder (starts when the prompt ends) or any recording file (`load_audio`), speech path (array: WPE → GSC → SepFormer → MVDR → Whisper; plain file: SepFormer → Whisper) and sound path (AudioSet tagger stub on the raw signal: the channel average for the array, the recording itself for a plain file - never WPE / GSC / SepFormer). Runs in `GATE2_AUDIO_PYTHON`'s interpreter when set (Jetson). |
| `pipeline/voice.py` | The stand-up prompt (DARPA: all casualty audio must be autonomous); notes when it has played and starts the mic then. |
| `pipeline/triage.py` | The decision tree, reports; runs Qwen, the chest window and RAFT at once and cancels what the decision did not need. |
| `pipeline/viewpoint.py` | Orbit guide: where the rover stops round the casualty - side-on for lying, face for seated (below). Not yet called from `triage.py`. |
| `pipeline/config.py` | Every threshold. |
| `pipeline/chest_worker.py` | The chest trackers in a process of their own (`GATE2_CHEST_PROCESS=1`): the recorder sends each frame, the worker measures on another core. A dead worker = chest unknown. |
| `scripts/gate2.sh` | Starts the VLM server in the background if needed, turns the chest worker on, optionally pins cores, runs ONE command (below). |
| `scripts/vlm_server.sh` | Starts llama.cpp's `llama-server` (`-np 3 -c 6144`: three requests at once) with the Qwen3.5-4B Q4_K_M GGUF + vision projector (Jetson). |
| `scripts/vlm_bench.py`, `scripts/blood_prompt_ab.py` | Bench only: time the VLM call types (`-np`, KV cache); compare blood-prompt answer lengths. |
| `scripts/smoke.py` | Runs clips through `Gate2Triage` and prints per-stage time, RAM and GPU load (reads `tegrastats`). |

### Choices worth knowing

- **Posture by the VLM** (your call, `model_eval/RESULTS.md` §1b). On the
  frames the pipeline shows it: 177/177 right on 20 clips (keypoint rules
  175/177), but 206/243 on the 25 DTC test clips (rules 237/243, tuned on
  them). Its one systematic mistake is a distant person sitting with the legs
  straight out, read as lying (both branches still get the stand-up test).
  The prompt offers "none" because, given no way out, Qwen calls bare ground
  "lying". It read one seated, hunched, arms-crossed casualty (P1_C3_e) as
  curled → Airway. It costs ~2.3 s a read: 3 reads (at once) for the posture and 1–2
  in the stand-up test, where the rules cost nothing.
- **Pose model.** YOLO26n-pose gave one clean box per casualty on ground-level
  clips; YOLO11n produced duplicate boxes on lying people.
- **Mannequin check** sends Qwen a tight body crop *and* a head close-up. On
  ground-level crops: humans P ≤ 0.10, DTC manikins ≥ 0.68 on 6 of 7. The
  body crop alone (the prompt from `mannequin-vs-human/`) let 3 of 8 manikin
  crops through as "human".
- **Blood** returns DARPA's 7 body regions plus pooling, and separates blood
  from shadows, red clothing and burn/wound make-up. Every casualty, human or
  mannequin, lying or seated, needs "a lot" of blood: pooling or ≥ 4 regions,
  DARPA's severe-hemorrhage definition. `LYING_BLOOD = "any"` (in `config.py`)
  makes one blood region enough for lying casualties; it was the default until 2026-10-17.
- **Respiratory distress above 21 /min** (`RESP_DISTRESS_BPM`): clinical
  tachypnea, and the gap on the labelled clips (normal 17.5, RD 26.5 and
  30.0). The earlier 30 put akrd (30.0) exactly on the line. DARPA's Table 10
  says "> 35 BrPM"; set 35 to follow the rulebook, but then both labelled RD
  clips read Stationary.
- **Inward curling** is read as DARPA's "involuntary inward curling of the
  hands": both elbows sharply flexed, both hands on the upper chest. COCO-17
  has no finger keypoints, so crossed arms can look the same.
- **All fours** ("dog position") is the second tripod posture: torso as level
  as when lying but held up — hands well below the shoulders on a straight
  arm, knees well below the hips on a near-vertical thigh. Lying flat, hands
  and knees stay near the body line.
- **Posture rules were corrected on `~/testing_videos`** and checked on 16
  held-out clips (`model_eval/RESULTS.md`): standing is decided before curled
  hands and needs the feet ≥ 1.30 torso-lengths below the hips; tripod needs a
  forward lean; all fours needs a vertical arm and thigh; curled hands is judged
  on upright torsos only (on lying bodies the arm keypoints collapse — so curled
  hands on a lying casualty is not detected); the wide-box lying rule starts at
  45° torso tilt. yolo26n went from 206 to 237 of 250 test frames.
- **Mannequins are not automatically Deceased.** A mannequin can simulate
  breathing and bleeding, so it goes through blood and chest movement too; only
  a mannequin whose chest does not move is Deceased. The chest module reports
  `motion_px` — the 90th percentile of band-passed torso-block motion, taken
  per third of the window (median of three, so a gust or a bump in one stretch
  does not count) — and `moving = motion_px ≥ CHEST_MOVING_PX` (1.0 px, set on
  15 s windows: still mannequins ≤ 0.92 bar one, breathing humans ≥ 1.11 bar
  one). It needs a **steady camera**; a moving handheld camera makes mannequins
  look alive. When the chest cannot be measured (no shoulder/hip/knee
  keypoints, clip too short), `moving` is unknown.
- **Whole-body motion fallback (RAFT).** Second in the life cascade: before a mannequin whose chest did
  not show movement (still or unmeasurable) is called Deceased, RAFT measures
  how much the whole body moves relative to the ground around it, on the
  first 8 s of the chest window. A score ≥ `RAFT_MOVING` (1.5) counts as
  moving, so the casualty is treated as alive and goes on to blood / breathing
  (`moving_source: "raft"` in the report). It is one-sided: below 1.5 means
  unknown and nothing changes, because a quietly breathing person scores
  0.54–1.05, like a mannequin (still mannequins on a static camera ≤ 0.78,
  visibly moving people 1.8–343; `model_eval/RESULTS.md` §3). Humans skip it:
  for them movement only gates the breathing rate, which RAFT cannot give.
  It starts when Qwen says mannequin and runs alongside the blood check and
  the stand-up test (~6–9 s on an M4). Needs a steady camera (a handheld
  mannequin clip scored 2.44). Off: `MOTION_FALLBACK = False`.

## Casualty audio (`--audio`, `pipeline/audio.py`)

One spoken prompt replaces the stand-up prompt: *"This is a rescue robot.
Please stand up now. If you can't, tell me where you are hurt."* (the stand-up
command comes first, it is what the Ambulatory rule tests). The mic is made
ready while the prompt plays and starts the moment it ends (the prompt starts
it, even while Qwen is still checking mannequin and blood), so the robot never
talks while recording. It records for `AUDIO_RECORD_S` (24 s: the 8 s stand-up
wait plus a chest window's length); the first `AUDIO_GUARD_S` (0.7 s) is
skipped for the speaker's echo. If the casualty stands up, Qwen says
mannequin, or the call is made early, the recording is cancelled.

```
t:  chest window (15 s, since YOLO found the casualty) ─────────────┐ measured as it records
    prompt spoken ──┐ mic starts   stand wait 8 s                    │
                    │              (robot silent; Qwen may still be  │
    Pico loads ─────┘               checking mannequin / blood)      ▼
    (during the prompt)          ◄──── audio recorded, 24 s ────────► analyse: speech + sounds
```

| Heard | Counts as | Effect |
| --- | --- | --- |
| Speech (Whisper: a segment with no_speech_prob < 0.6, avg_logprob > -1) | alive (verbal present) | a human is not Deceased |
| Vocalisation: cough, groan, moan, whimper, crying, screaming, throat clearing (AudioSet ≥ 0.30) | alive (breathing sounds) | a human is not Deceased |
| Wheeze, gasp or snoring (AudioSet ≥ 0.25 in ≥ 2 windows of 3 s) | respiratory distress | `rapid = true` → Urgent / Airway |
| Nothing, a mic that is missing, or an analysis error | nothing | the decision is unchanged |

Table 10 lists gasping, wheezing and snoring as respiratory distress; a cough
is not on the list, so it proves life but never calls Airway by itself. The
ICD defines `alertness_verbal` as "speech and vocalizations". The sound path
reads the raw signal, never the SepFormer / GSC / WPE output (SepFormer removes everything that is
not speech, and WPE / GSC can treat noise-like breathing as reverb or noise): the audio splits into
two branches, **speech** (WPE → GSC → SepFormer → MVDR → Whisper, or SepFormer → Whisper for a plain
file) and **sounds** (raw channel average → tagger). On the speech branch SepFormer helps: a cough
alone is removed, so Whisper hears silence instead of hallucinating words.
### The life cascade (is the casualty alive?)

Deceased needs no respiration AND absent motor AND absent verbal. Each source reports **present**
(shows life), **absent** (usable, shows none) or **unknown** (its gate failed). They are asked in
this order, and the first "present" stops the cascade:

| # | Source | Rulebook term | Usable when | Asked for |
| --- | --- | --- | --- | --- |
| 1 | Chest motion | respiration | shoulder / hip / knee keypoints visible, window ≥ 14 s (9 s `--short-clip`), motion measured | everyone |
| 2 | Breathing sounds (wheeze, gasp, snore, cough, moan; also feed RD) | respiration | audio recorded, ≥ 2 s after the guard, beam level ≥ `AUDIO_MIN_PEAK` | humans, `--audio` |
| 3 | Speech (present / absent) | verbal | same audio gate; Whisper found a real segment | humans, `--audio` |
| 4 | Whole-body motion (RAFT) | motor | ≥ 8 frames and ground visible around the casualty | mannequins; humans whose audio was usable |

| | Deceased when |
| --- | --- |
| **Mannequin** (decided 2026-10-12) | chest and RAFT show no life, **absent or unknown** |
| **Human** | respiration absent: chest **absent** (measured), **or** chest unknown/unusable with RAFT **absent** (measured, still); **and** breathing sounds **absent** and speech **absent** (usable recording); **and** RAFT not present. Unknown everywhere, or no usable audio, is never Deceased |

RAFT costs 15–17 s on the Orin. For a mannequin it starts as soon as Qwen says mannequin, alongside
the other checks, and its answer counts only if the chest shows no life; for a human it runs only when
the earlier sources show no life.
`report.json` carries `evidence.life` with each source's state and `ruled_out_by` (the first source
that showed life), e.g.
`{"chest": "absent", "breathing_sounds": "absent", "speech": "absent", "body_motion": "absent", "ruled_out_by": null}`.
Breathing sounds also feed Respiratory Distress (Airway) independently of this cascade.

### Breathing-sound detection is a stub

Wheeze / gasp / snore detection is a **placeholder**: an off-the-shelf AudioSet tagger (AST,
`_make_tagger` / `_tag` in `pipeline/audio.py`), which scored poorly on the ISR clips (it missed the
wheeze, gasp and snoring heard on cas 3). A purpose-built model is being made separately and
replaces `_tag`. Contract: mono float32 signal at 16 kHz in; `None` (no signal) or one
`{label: probability}` dict per 3 s window out, with at least `Wheeze`, `Gasp`, `Snoring` and the
vocalisation labels; `aggregate()` and the thresholds in `config.py` do the rest. No tuning of the
stand-in is planned.

### Plain recordings (no mic array)

`--audio-file FILE` (or `--audio FILE`) takes any audio, or a video with sound, at any sample rate and
with any channel count, so you can test without the Pico. It is converted to mono 16 kHz and run
through a **mono path**: no WPE / GSC / MVDR (they need the array's geometry and break on
identical channels), only SepFormer enhancement then Whisper for speech, and the AudioSet tagger
on the raw signal for breathing sounds. An 8-channel 16 kHz array wav still takes the full
array path. `evidence.audio.input` says which one ran. wav / flac / ogg need `soundfile`; mp3,
m4a or a video file need `ffmpeg`.

Audio is applied after the chest result, for humans only, in `Gate2Triage._audio` (the cascade is `Gate2Triage._life`);
the evidence is in `report.json` under `evidence.audio` (`speech`, `vocal`,
`distress`, `peak` AudioSet scores, `transcript`, or `reason` when not tested).
The thresholds are provisional: no labelled audio yet. Needs the verbal
alertness repo (`AUDIO_REPO`) and its requirements (torch, whisper,
speechbrain, nara_wpe, transformers, pyserial).

## Deploying on a Jetson Orin NX 16 GB

Tested on JetPack 7.2.1 (Ubuntu 24.04, CUDA 13.2, Python 3.12), 8 cores, 15.6 GB
RAM shared with the GPU. PyTorch 2.14 (cu130) works on the Orin's GPU even
though it warns that sm_87 is not in its arch list; YOLO pose and RAFT run on it.

**Layout on the Orin :**

| Path | What |
| --- | --- |
| `~/gate_2` | this repo |
| `~/gate2_env` | venv (`--system-site-packages`, so it reuses the system torch / OpenCV / ultralytics; `soundfile` added for audio files) |
| `~/gate2_audio_env` | second venv for the audio chain: torch 2.11 + torchaudio 2.11 (cu130) + speechbrain, openai-whisper, transformers, nara_wpe (5 GB). Separate because torchaudio has no build for the system torch 2.14 |
| `~/verbal_assistance_for_gate_2` | the verbal-alertness repo the audio chain imports (`AUDIO_REPO`) |
| `~/llama.cpp/build/bin/llama-server` | llama.cpp built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87` |
| `~/gate2_models/qwen3.5-4b-gguf/` | `Qwen3.5-4B-Q4_K_M.gguf` (2.7 GB) + `mmproj-F16.gguf` (0.7 GB) from `unsloth/Qwen3.5-4B-GGUF` |
| `~/gate_2/weights/yolo26n-pose.pt` | pose model (fetched by ultralytics on first use) |
| `~/gate_2/work/` | everything that is not code: `clips/` (`oct17/`, `isr10/`: 6 ISR-summer clips, 20 s, 720p, with sound, + `wav8/`; `misc/`), `live_runs/`, `debug_out/`, `benchmarks/`, `code_copies/`, `runs/`, `smoke/casualty_videos/` (see its `README.md`) |
| `~/gate2_runbook.md` -> `~/gate_2/gate2_runbook.md` | the step-by-step runbook (also kept on the dev laptop) |

**Run:**

```bash
cd ~/gate_2
scripts/vlm_server.sh                       # own tmux window; ~30 s to load, ~5.5 GB RAM (-np 3)
curl localhost:8080/health                  # {"status":"ok"}
~/gate2_env/bin/python run_gate2.py CLIP --id 7 --short-clip --mute
~/gate2_env/bin/python scripts/smoke.py CLIP [CLIP ...]     # timing + memory
```

**One command that does it all, `scripts/gate2.sh`:**

```bash
scripts/gate2.sh ~/gate2_env/bin/python run_gate2.py fcb --id 21 --rotate 270 --record ~/run21.mp4 \
  --speak-cmd 'amixer -c 2 -q sset PCM 100%; espeak-ng --stdout {text} | aplay -q -D plughw:CARD=CS202,DEV=0' 2>&1 | tee ~/run21.log
MAIN_CORES=0-3 CHEST_CORES=4-7 scripts/gate2.sh ...      # the chest worker on cores of its own
```

It starts `vlm_server.sh` in the background (`&`) if nothing answers on :8080 and waits for it, runs the chest
measurement in its own process (`GATE2_CHEST_PROCESS=1`; `0` keeps it in-process), runs your command in the foreground,
and stops the server only if it started it. The rover's ROS camera container must be stopped first (it holds the
camera). With the worker on, the debug page re-measures the kept frames in the debug process after the verdict so its
chest card still shows the signal.

Without the script: the server must be running first: `LlamaVLM` talks to it on `127.0.0.1:8080`
(`VLM_URL`). `vlm_server.sh` passes `--cache-ram 0`: llama.cpp's default 8 GB
prompt cache is useless here (every image differs) and grew the server from
4.5 GB to 10 GB over nine clips.

**Measured** (9 clips of `~/casualty_videos`; clips under 22 s
run as `--short-clip`; files are replayed as fast as they decode, so these are
not real-time — live (before the parallel flow, "Running in parallel" above;
not re-measured on the Orin since), the 15 s chest window took 15 s of real
time and overlapped the mannequin and blood checks, roughly 30–35 s per lying casualty,
an estimate):

| Clip | Result | Time |
| --- | --- | --- |
| `P1_C3_b` (human lying) | Airway, 35.3 /min | 27.2 s |
| `P2D2_G1_S10` (mannequin) | Deceased (P 0.99, chest 0.44 px) | 37.6 s |
| `P1_C2_d` (mannequin, blood, handheld) | Hemorrhage | 59.0 s |
| `P2D2_G1_S5` (mannequin, blood) | Deceased (P 0.91, chest 0.69 px) | 43.3 s |
| `P2D2_G1_S3` (mannequin on a car) | Deceased (P 1.00, chest 0.88 px) | 43.6 s |
| `P1_C3_e` (human seated, far) | Airway (read as curled) | 4.0 s |
| `P1_C3_l` (human lying) | Airway, 24.3 /min | 20.5 s |
| `P2D2_G1_S18` (human seated) | Hemorrhage | 13.7 s |
| `P1_C3_a` (human seated, shaken window) | Stationary: chest unknown (legs tracked in 48% of frames, 17.6 px); was Airway at 21.7 /min before gate 4 | 24.0 s |

`S10`, `S5`, `S3` and `P1_C3_e` match the Mac results above. Typical stage times:
posture 4–6 s (the first YOLO call adds ~4 s of one-time GPU warm-up), stand-up
wait 8 s, mannequin check 1–2 s, blood check 5–9 s, chest measure 6–14 s, RAFT
fallback 15–17 s (about 9–12 s on an M4). VLM calls: posture ~1.5–2.2 s,
P(mannequin) ~1–2 s. GPU averaged 50–80 % with peaks at 100 %.

**Memory** with `--cache-ram 0`: the whole pipeline plus the server peaked at
8.7–10.3 GB (idle with the server loaded: ~6 GB), flat across clips; about 5 GB
free. The server itself sits at ~5 GB (4.9 GB at start, 5.3 GB after five
clips). Whole 1080p grey frames are kept for the 15 s chest window (~470 MB;
they are measured one by one as they arrive, and RAFT copies its 8 s), which is most of the per-clip peak.

**ISR-summer smoke test (2026-10-12)** - 6 clips from the DS3 data (one per casualty, no smoke
occluder, 0 % occluded, 20 s, 720p, with sound), replayed as files with `--short-clip --mute
--audio self`. "Your label" is the clip's own labelling from the video alone
(`gate2_isr10_labels.csv`, treated as ground truth); "Sheet" is the spreadsheet's 0-5 min
first pass. RAM is the whole board (CPU and GPU share it): 7.9 GB idle with the VLM server loaded.
Times are file replay, not real time.

| Clip | Verdict | Your label | Sheet | Time | Peak RAM | GPU avg / peak | How it got there |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cas 1 Out13 G2 | Airway | Airway | Airway | 9.7 s | 8.9 GB | 45 % / 99 % | posture read as all fours, decided on posture alone |
| cas 2 Out01 G1 | Hemorrhage | Airway | Airway | 12.8 s | 9.1 GB | 78 % / 100 % | blood on arm and torso, human lying: early exit |
| cas 3 Out28 G2 | Hemorrhage | Airway | Hemorrhage | 11.9 s | 9.2 GB | 83 % / 99 % | blood on the head, human lying: early exit |
| cas 4 Out16 G2 | Hemorrhage | Hemorrhage | Hemorrhage | 14.9 s | 9.2 GB | 82 % / 100 % | blood with pooling: early exit |
| cas 6 Out04 G2 | Deceased | Deceased | Hemorrhage | 30.1 s | 10.0 GB | 67 % / 100 % | P(mannequin) 0.56, chest 0.33 px, RAFT 0.77: mannequin path |
| cas 8 Out24 G2 | Ambulatory | Hemorrhage | Hemorrhage | 2.1 s | 9.2 GB | 70 % / 99 % | posture read as standing |

3 of 6 match the clip labels (cas 1, 4, 6), and 3 of 6 match the sheet (cas 1, 3, 4).

What this run did **not** test: the audio analysis and the human life cascade. Every clip
finished before reaching them - cas 1 and 8 on posture, cas 2-4 on the early Hemorrhage exit,
cas 6 on the mannequin path (audio is not used there). Peak RAM above is therefore the video
pipeline plus VLM server only.

Misses worth looking at (this run used the then-default `LYING_BLOOD = "any"`; the default is now
`"severe"`): cas 2 and 3 are called Hemorrhage by `LYING_BLOOD = "any"` (any blood
region) while the clip labels say Airway with only "some" blood (`"severe"` follows Table 10);
cas 8 is read as standing by the VLM; cas 6 is a live actor that the mannequin check scores 0.56,
just over `MANNEQUIN_P = 0.5`.

Audio warm-up on cas 1's sound (the only audio run; first run, so it includes downloading the
Whisper and sound-tagger weights): SepFormer 14 s, tagger 208 s, Whisper 27 s for 19 s of audio.
Result: no speech, "throat clearing" 0.98 (so a vocalisation), wheeze 0.002, gasp 0.16 (below the
0.25 bar), so no distress sounds - the clip label says cough and wheeze.

**Unattended offline batch (2026-10-12, 16:20-16:34, no internet, `HF_HUB_OFFLINE=1`)** - three runs on
the same Orin. Run 1 (6 ISR clips, default config) reproduced the table above exactly (same verdicts,
same times within 0.2 s). Run 3 (the 9 `casualty_videos` clips, no audio) gave the same 9 verdicts as the
first Orin run (Airway / Deceased / Hemorrhage / Deceased / Deceased / Airway / Airway / Hemorrhage /
Airway; 4-59 s). Run 2 used `--lying-blood severe`, which lets the lightly bleeding humans (cas 2, 3)
reach the human life cascade with audio for the first time:

| Clip (run 2, severe blood) | Verdict | Your label | Time | Peak RAM | What the cascade saw |
| --- | --- | --- | --- | --- | --- |
| cas 2 Out01 G1 | Stationary | Airway | 69.0 s | 14.0 GB | chest still (0.40 px), no sounds, "speech" = Whisper heard "cold" but the segment was rejected, **RAFT 4.8 = moving** so not Deceased |
| cas 3 Out28 G2 | Stationary | Airway | **360.1 s** | **15.4 GB** | chest moving (2.1 px, 8.0 /min), no sounds, no speech; audio alone took 339 s |
| cas 4, 6, 8, 1 | unchanged from run 1 | | 2-29 s | 9.0-11.5 GB | (early exits / mannequin path) |

Two findings:

- **The human audio step is too slow and too big on this board.** One audio analysis normally costs
  25-40 s (SepFormer 12.5-13 s, sound tagger 8-9 s, Whisper 15 s, models reloaded for every casualty
  because the worker was a fresh process, and `setdefault(name, Model())` also rebuilt each model on
  every call - both fixed by the persistent worker). On cas 3 Whisper alone took 312 s while the board sat at
  15.4 of 15.6 GB: the VLM server (5.3 GB), the pipeline and the audio worker's own PyTorch together nearly
  fill memory, and the board has **no swap** active. That is a failure mode, not a typical cost; it
  needs a fix before audio is used live (persistent worker, done; enabling swap, which needs root,
  still open). Freeing the chest frames early was considered and dropped: RAFT runs after the audio
  and needs them.
- **Wrong calls on cas 2 and 3 are detection misses, not cascade bugs.** The cascade did what it
  should (RAFT correctly showed life on cas 2). The clip labels say Airway (cas 3: wheeze, gasp and
  snoring heard); the sound tagger scored gasp 0.04, wheeze 0.001 and snoring 0.003 there, so no
  distress sounds were found.

**Audio on the Orin:** the audio chain runs in a **separate interpreter**. Set
`GATE2_AUDIO_PYTHON=~/gate2_audio_env/bin/python` and `pipeline/audio.py` runs
`python -m pipeline.audio --serve` there as ONE long-lived worker: SepFormer, Whisper and the
tagger load once (started in the background when `Gate2Triage` is created) and each casualty is a
request over a pipe; a dead or silent worker is restarted once. Log: `/tmp/gate2_audio_worker.log`.
No Pico mic is attached on the Orin, so use `--audio-file FILE`.

**Not done on the Orin:** a text-to-speech engine (only `spd-say` is present, untested; use
`--mute` or `--speak-cmd`), and the pytest files.

## Orbit: where to stop (`pipeline/viewpoint.py`)

At 2.5 m the rover does not know whether it sees a lying casualty side-on
(what the chest measurement needs) or a seated one from the front. It orbits,
and every sampled frame (5 /s) gives a reading - how far the view is from the
one wanted, and which way round is shorter. `OrbitGuide` turns the readings
into `ORBIT LEFT` / `ORBIT RIGHT` / `HOLD` (looks right, confirming - stay
put) / `STOP`. Right = the rover drives to its
own right round the casualty, keeping it in front (counter-clockwise seen
from above).

```bash
python3 run_view_guide.py SOURCE --posture lying                      # side-on
python3 run_view_guide.py SOURCE --posture sitting                    # face
```

`--jsonl` prints one JSON object per sample for a rover node to read;
`--save-frames DIR` writes the annotated samples. Sitting uses InsightFace
(`insightface` + `onnxruntime`; installed in the system Python 3.13, not in
`~/mannequin-vs-human/.venv`) and falls back to YOLO head keypoints without it
(`--no-face`).

- **Lying - body tilt.** Side-on, the shoulder-hip-ankle line is level in the
  image; turned ψ from side-on it tilts by atan(tan ψ · sin e), e = camera
  elevation = atan(`CAM_HEIGHT_M` / `ORBIT_RADIUS_M`). A body rising to the
  right ("/") is side-on sooner orbiting right, "\\" orbiting left. Side-on,
  the raw line rose 2–12° toward the head on every clip (the shoulders lie
  higher than the ankles); the shoulder point is lowered by 6% of the body
  length to cancel it. Stop within `LYING_SIDE_TOL_DEG` (25°).
- **Seated - the face.** InsightFace on the head region: |yaw| ≤
  `SEATED_FACE_TOL_DEG` (40°) is the stop; orbit toward where the face points.
  InsightFace counts only where YOLO also sees the nose and both eyes
  (`FACE_KP_CONF` 0.5): just past profile it reported near-frontal yaws
  (−9..+14°) on a head showing one eye, and that check lets the score bar sit
  at 0.5 for mannequin faces (S3 scored 0.53–0.61). Otherwise YOLO's
  keypoints: the nose's offset from the midpoint between the eyes gives the
  yaw (150° per eye width; r = 0.95 against InsightFace on 70 upright frames);
  from behind the nose drops (< 0.15) and the visible ear says which side the
  rover is on.
- **Target lock.** The guide reads only the casualty it orbits: acquired as
  the nearest centred person (lowest box bottom, centre within 20% of the
  frame width of the middle), then followed by box overlap. Lost, it is taken
  back only from a centred box reaching at least as low in the image (no
  farther away); anyone else gives "not detected", so the rover keeps going.
- **Pose model: yolo26s** (`VIEW_POSE_WEIGHTS`; the pipeline keeps yolo26n).
  `--pose-weights` runs another, `--no-lock` turns the lock off.
- **Guide.** Stops on 3 good readings out of the last 5, or when the readings
  swing to the other direction near the target (it just passed the best view).
  Keeps the first direction the readings agree on and reverses once if they
  swing far from the target. Given the rover's orbit angle (odometry) it caps
  the sweep - 90° lying, 180° seated - and returns to the best view seen, or,
  if none was usable, goes to the fixed 90° / 180° checkpoint.

Measured (each clip at its own rough camera height):

| Case | Clips | Result |
| --- | --- | --- |
| Lying, side-on (yolo26n) | 12 segments (6 phone clips, S10, P1_C1_jk ×2, P1_C2_d, P1_C2_e, P1_C3_l) | all STOP at once; median 1–20° off (P1_C3_l 25°, slightly oblique) |
| Lying, oblique (yolo26n) | P1_C2_e 6–26 s, P1_C3_b, h, j | never STOP; median 43–65° off; one direction each, matching the "/" "\\" rule |
| Lying, close end-on | P1_C1_jk 62–92 s, P1_C2_e 88–108 s | yolo26n never detects the casualty; the guide orbits the default way until it appears |
| Seated / face | 360° walk-round (`Downloads/2.mp4`), closed loop from 24 start angles (yolo26s + lock) | stops on the face side from all 24, on readings ≤ 40°; never at the back of the head (before the eye check: 11/24, stopping behind) |
| Seated, side or front | P1_C1_h, S14, S18, S19, P1_C3_a, e, aksitrd, aknormsit, VID…750 (yolo26n) | profile → orbit toward the face (checked by eye on aksitrd, P1_C1_h); frontal → STOP |
| Seated, propped mannequin | P2D2_G1_S3, face turned ~54° (455 readings) | face found in 449; every command ORBIT RIGHT, no STOP (before: a false STOP at 4 s on "both eyes visible") |
| Lying, side-on mannequin | P2D2_G1_S5 (454 readings) | yolo26s 100% good (median 7°, max 18°), STOP at 0.4 s; yolo26n 90% (drifts to 24° median at 75–90 s) |
| Lying, side-on, far mannequin | P2D2_G1_S11 (90 s, 453 readings) | yolo26n: 46% good - it puts the knees and ankles on the arm (confidence 0.87-0.97), median 26° off. yolo26s: 100% good, median 10°, max 20° (~20 ms more per frame); yolo26m: 100% |

**Target lock, measured.** Without it a far casualty lying side-on gave false
STOPs when the near one went undetected (P1_C2_e 91 s, P1_C1_jk 59 s). With
it: P1_C2_e's close feet-end stretch (86–115 s) has 0 false "good" readings
(3 before); arriving at P1_C1_jk 57 s no longer stops on the far mannequin;
arriving at 104–108 s it stops at 109 s on the near one as it turns side-on.
Left: arriving at 54 s, the near mannequin is undetected and the far one is
the most centred, so the far one is locked - the lock trusts the first
centred, nearest person, as when the rover parks facing its casualty.

The "no farther" limit is anchored at the first lock and applies while
following too: box overlap alone walked the lock from the near mannequin to the
far one in small steps (P1_C1_jk 53–59 s, box bottom 0.99 → 0.42 of the
frame). Cost on handheld clips: P1_C2_d's camera tilts during the clip (bottom
0.87 → 0.68), so the lock drops the true casualty for its last ~35 s; a
rover's fixed camera at a fixed radius should not do that.

**Pose models for the guide** (lying, target lock, each clip at its rough
filming height; % of readings right: side-on read side-on, oblique not, close
end-on no false "good"):

| Segment | yolo26n | yolo26s | yolo26m | yolo11s | yolo11m |
| --- | --- | --- | --- | --- | --- |
| S11 side-on | 59 | 100 | 100 | 100 | 100 |
| S10 side-on | 71 | 33 | 100 | 72 | 100 |
| P1_C1_jk 0–52 s side-on, camera near the ground | 69 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0 (seen 98%, tilt −5..−10°) |
| P1_C1_jk 112–152 s side-on | 100 | 0 (unseen) | 7 | 100 | 100 |
| 4.mp4, akrd side-on | 100 | 100 | 100 | 100 | 100 |
| P1_C2_d side-on (handheld tilt, see above) | 68 | 51 | 52 | 65 | 61 |
| 4 oblique segments | 98–100 | 100 | 100 | 98–100 | 100 |
| Close end-on: detected (false "good") | 0–3% (0) | 0–43% (0) | 72–96% (0) | 0–8% (0) | 95–99% (1) |
| Mean of segments | 89% | 75% | 81% | 87% | 89% |
| ms / frame, M4 CPU | 24 | 48 | 121 | 48 | 87 |

yolo26s, the guide's current model, is the weakest overall: it never detects
P1_C1_jk's mannequin. yolo11m ties yolo26n on the mean and is the only one
that both reads the side-on mannequins and keeps seeing a close end-on
casualty.

Not tested: a lying casualty filmed while orbiting (none recorded). The
rover's camera is 0.7 m up (`CAM_HEIGHT_M`), so at 2.5 m the tilt's ±4°
side-on noise reads as ±15° off side-on (×1/sin e, e = 15.6°), inside the 25°
stop.

## Breathing rate (`chest detection/breathing_rate.py`)

The previous rover mode of the drone detector (`breathing_sota` channels
`tn` / `ta` / `div`, rate = median of their autocorrelation lags) did not
measure breathing: it read the labelled RD clips akrd and aksitrd at 10.2 and
~13 /min and the normal aknormsit at ~12. A period read off the
autocorrelation of an integrated signal slides to the longest allowed lag, so
every clip landed near the bottom of the band. It has been replaced:

| Step | What | Why |
| --- | --- | --- |
| Stabilise | Similarity fit to LK tracks on hip → knee → ankle (pose keypoints), every frame mapped to the first | The legs lie at the body's depth and do not breathe. A background fit has parallax on a ground-level camera and left more fake chest motion than the breathing itself |
| Measure | DIS optical flow first frame → frame t on the stabilised torso, 16×16 blocks, both components, PCA → PC1 | Displacement from a reference, not integrated velocity, so a one-frame glitch stays one frame; PCA keeps the shared rhythm whatever its direction (belly edge up, shoulders along the axis) |
| Rate | 60 / median breath-to-breath interval of PC1 (spectral peak if fewer than 3 intervals) | The spectrum under-reads bursty, irregular breathing: the distress case |

`pipeline/chest.py` re-detects the casualty on the **first recorded frame**
(breathing_rate places the leg anchor from frame-0 keypoints; with
`--short-clip` the seated branch re-reads the clip from 0 s with keypoints
from after the stand-up test, and the handheld aknormsit had panned ~290 px:
31.6 /min instead of 17.5). Frames are kept whole, grey, at 15 fps
(~470 MB per 15 s of 1080p): a crop around the body box lost the panning
casualty (17.3 → 20.0). 30 / 15 / 10 fps agree within 0.6 /min.

Measured with `python -m pipeline.chest` and end to end (VLM stubbed: human,
no blood):

| Clip | Label | Rate | Category |
| --- | --- | --- | --- |
| `akrd` (lying) | RD | 30.0 | Urgent / Airway |
| `aksitrd` (seated) | RD | 26.5 | Urgent / Airway |
| `aknormsit` (seated) | normal | 17.5 | Non-Urgent / Stationary |

There is no fallback without shoulder, hip and knee keypoints: stabilising on
the background instead called akrd normal and aknormsit RD. The chest step
then returns `valid: false` and the casualty is not called Airway on it.

### Chest measurement flow (what runs, in order, and where it can stop)

Two measurements share one flow: `breathing_rate` for a seated casualty and `breathing_lying` for a lying one (below).
The window starts recording when YOLO has the casualty, before the posture is known, and is measured by the lying or
the seated measurement once Qwen names the posture. With `GATE2_CHEST_PROCESS=1` (set by `scripts/gate2.sh`) the per-frame
measuring runs in the chest worker process (`pipeline/chest_worker.py`); the numbers are the same.

```mermaid
flowchart TD
    Y["YOLO has the casualty (end of the 2 s pose window)"] --> R["ChestRecorder starts<br/>records 15 s at 15 fps, grey, on its own reader of the feed"]
    R --> V["Qwen names the posture: lying or seated<br/>every frame recorded so far goes to that measurement, then each new one"]
    V --> G{"GATE 1: keypoints on the casualty<br/>lying: shoulders and hips<br/>seated: shoulders, hips and knees<br/>confidence 0.35, one side of a pair is enough"}
    G -- "no" --> U1["chest = UNKNOWN<br/>reason: keypoints needed"]
    G -- "yes" --> W{"GATE 2: window long enough?<br/>14 s = full, 9 s = indicative in short-clip mode"}
    W -- "no" --> U2["chest = UNKNOWN<br/>only X s of video"]
    W -- "yes" --> S["STABILISE on the legs: track hip, knee, ankle points<br/>leg lock = share of frames they were tracked in"]
    S --> L{"leg lock<br/>seated: under 0.5<br/>lying: under 0.9"}
    L -- "yes" --> GR["measure the kept frames again<br/>stabilised on the ground ring around the body<br/>lying thresholds"]
    L -- "no" --> M["MEASURE: DIS optical flow on the torso, 16x16 blocks<br/>PCA, PC1 = the breathing signal"]
    GR --> M
    M --> MV{"lying: did the casualty move?<br/>PC1 envelope over 6x its median"}
    MV -- "yes" --> CUT["cut that stretch, measure the longest still stretch<br/>it needs 10 s, otherwise no rate"]
    MV -- "no" --> RATE["rate: breath count when the spectrum agrees,<br/>else the spectral peak<br/>a peak on the band edge is no rate"]
    CUT --> RATE
    RATE --> G4{"GATE 4: shaken window?<br/>lock under 0.5 or motion over 10 px"}
    G4 -- "yes" --> U4["chest = UNKNOWN, rate not used<br/>window unreliable"]
    G4 -- "no" --> G3{"GATE 3: dominant rhythm?"}
    G3 -- "no" --> U3["valid = false<br/>no dominant breathing rhythm"]
    G3 -- "yes" --> MO{"moving?<br/>seated 1.0 px, lying 0.4 px"}
    MO -- "no" --> NM["moving = false<br/>rate is noise, not used"]
    MO -- "yes" --> RAP{"rapid?<br/>valid AND moving AND rate above 21 per minute"}
    RAP -- "yes" --> AIR["Urgent / Airway"]
    RAP -- "no" --> CAS["to the life cascade:<br/>chest present, absent or unknown<br/>unknown never decides alone for a human"]
    U1 --> CAS
    U2 --> CAS
    U4 --> CAS
    U3 --> CAS
    NM --> CAS
```

What the gates mean in practice:

| Gate | Checked when | Fails when | Result |
| --- | --- | --- | --- |
| 1: keypoints | when Qwen names the posture, on the last frame of the 2 s pose window (one frame, no second look) | shoulders or hips hidden or low confidence (lying), or knees too (seated): a table, a bag, too close | chest unknown, at once; a human is never Deceased on "unknown" |
| 2: window | after the window fills | under 14 s of video (9 s accepted as indicative in short-clip mode) | chest unknown |
| Stabilise | before any measuring | fewer than 12 trackable features on the legs, torso too small | chest unknown |
| Leg lock | after the measurement | seated under 0.5, lying under 0.9 | measured again on the ground ring (lying thresholds) |
| Casualty moved (lying) | after the measurement | PC1 envelope over 6x its median (4x when the rate is in doubt) | the longest still stretch is measured, 10 s needed, else no rate |
| 4: shaken window | after the measurement | lock under 0.5 (seated: after the ground re-measure) or amplitude over 10 px | chest unknown, rate ignored, never Airway on it |
| 3: rhythm | after the rate is found | no dominant rhythm | valid false, not used for Airway |
| Moving | after the amplitude | seated under 1.0 px, lying under 0.4 px | rate ignored, the chest counts as not moving |
| Rapid | last | valid, moving and above 21 /min | Urgent / Airway |

**A dead chest worker** (with `GATE2_CHEST_PROCESS=1`) makes the chest "unknown" (`chest measurement failed ...` in the
log). A human lying down is then reported Stationary: without a rate the chest cannot call Airway. Watch for that log
line on unattended runs; a new casualty gets a fresh worker.

Gate 4 exists because a casualty or camera that moves still produces a "rate":
a seated person gesturing in front of a camera read 40 /min, 21.8 px and a leg
lock of 0%, and was called Airway. Limits (`CHEST_MAX_MOTION_PX`,
`CHEST_MIN_STAB_FIT` in `config.py`) come from 25 clips: usable windows 0.3 to
8.3 px, a handheld mannequin 10.0 px, shaken or panning windows 17.6 to 31 px
with the lock at 0 to 0.5. The margin around 10 px is thin on both sides, so
treat it as provisional. The debug page shows the lock rate (and, after a
ground re-measure, both locks) and the amplitude.

## Breathing, lying (`chest detection/breathing_lying.py`)

A lying casualty has a measurement of its own: the seated one above got two of
the three labelled lying clips wrong. `pipeline/chest.py` picks it the moment
the VLM says "lying"; the window recorded until then is measured first.

| | Seated (`breathing_rate`) | Lying (`breathing_lying`) | Why lying differs |
| --- | --- | --- | --- |
| Stabilise | legs | legs; **ground ring around the body** when the leg lock falls below `LYING_LEG_LOCK` (0.9) - the kept frames are measured again | a lying casualty moves its legs: rlying_stationary raised a knee 20-35 px, the leg lock fell to 36-76% and the swinging "stabilised" torso was counted as 50 breaths/min |
| Motion | both directions, torso blocks | **across the body only, relative to the blocks around the torso** (ground beside it, arms, neck, hips) | rapid shallow breathing lying down is ~0.7-0.8 px across the body; still mannequins read up to 1.15 px on the seated measure but ≤ 0.57 px on this one |
| Working size | native resolution | **frames shrunk to a 1280 px long side** (from `~/1_pipeline/motion_alive`) | a px threshold then means the same on 720x1280 phone clips and 1080p frames (mannequin clips, the FCB): 1080p still mannequins fell from ≤ 0.57 to ≤ 0.34 px |
| Moving | `CHEST_MOVING_PX` 1.0 | `LYING_MOVING_PX` 0.40 | 16% over the highest mannequin (0.34), 7% under the quietest lying human (normal_breathing 0.43); rd_lying ≥ 0.67 |
| Rate | breath count (spectral if < 3 intervals) | breath count **only when the spectrum has ≥ 25% of its peak power at the counted rate**, else the spectral peak; **no rate when that peak sits on a band edge** (6 or 90 /min) | counting over-read slow breathing (31 and 60 /min on two ~10 /min breathers); the spectral peak can drift to the band floor on fast shallow breathing (rd_lying 6 /min, counted 75) - a peak on the edge is a one-off movement or drift, not a rate |
| Casualty moved | - | **the rate is measured again on the longest still stretch** where PC1's envelope bursts over 6x its median (4x when the rate is already in doubt), if that lasts ≥ 10 s; else no rate ("casualty moved"). "Moving" is always the whole window's | rd_lying lifts an arm over his chest at 13.5-15 s; the window from 0 s ended on it and read **6 /min** on the Orin NX (below) |

Fitted on 15 s windows at 15 fps (`config.py` `LYING_*` has the numbers):

| Clip | Label | Seated measurement | Lying measurement |
| --- | --- | --- | --- |
| `deceased2` | no chest movement | still (0.16 px) | still (0.03-0.05 px) |
| `rd_lying` | respiratory distress | **still** (0.9 px), counted 75 | moving (0.61-0.98 px), rapid 72-82 /min from every start 0-6.5 s |
| `rlying_stationary` | normal breathing | moving, **rapid 50 /min** | moving (0.87-2.06 px, ground), normal 9.4-10.7 /min |
| 31 windows, 7 still lying mannequins | - | 0.10-1.15 px | ≤ 0.34 px, all still |
| `akrd` (lying RD) | RD | rapid 30 | rapid 30 |
| `VID…0343` / `4` / `VID…4458` / `VID…4037` | lying humans | | moving (0.62-0.93 px), 8.7-20 /min |
| `normal_breathing` (11 s) | normal | still (0.51) | moving (0.43), 10.5 /min |

PROVISIONAL: one subject per label; refit on FCB footage (its field of view
differs from the phone's). The re-measure on the ground costs ~2.5 s at the
end of the window, and only when the legs moved.

Two more checks from `motion_alive/motion.py` were tried on the same windows
and are **not** used (`LyingRateTracker(checks=True)` still computes them):
a frame-to-frame flow summed and kept only where it agrees with the direct
one under-read rd_lying (≥ 0.52 instead of 0.67 px) and left the mannequins
where they were (0.33); subtracting the background's own motion as a noise
floor zeroed 5 of the 6 lying humans on the handheld 1080p clips (their
background, at another depth, moves 0.7-1.3 px) and is ~0.01 px on a static
camera, where it changes nothing.

**The casualty moved (2026-10-18).** On the Orin NX rd_lying read **6 /min** from 0 s and
75 /min from 2 or 4 s. He lifts an arm over his chest at ~13.5 and 14.5-15 s, and the window
from 0 s ends on it: the arm (a few blocks moving tens of px) takes PC1 over, the spectrum
peaks at the band floor (6 /min) and the count is not confirmed (support 0.07) - Stationary
instead of Airway, with nothing flagging the window (legs locked 100%, 0.66 px). It is not
about the clip starting at 0 s: live, the window starts whenever YOLO finds the casualty, and
the stand-up prompt plays ~4 s into it, inviting exactly this. The result also depended on
the build: system python3 on this Mac (OpenCV 4.12, ultralytics 8.4.69) read 6 /min like the
NX, and 12.8 / 64.3 /min from 0.5 / 1.5 s; `~/mannequin-vs-human/.venv` (OpenCV 5.0,
ultralytics 8.4.174), where the numbers above were first measured, scraped 75 (support 0.36).

PC1's envelope (1 s average) against its median: ≤ 4.1x on rd_lying windows that read right,
7.5-17x on the three the arm broke (4.9x / 5.7x in the other build, with the spectrum on the
band floor), ≤ 5.6x on every other lying window, one still mannequin window 10.5x. Hence the
two levels (6x; 4x when the rate is already in doubt). Old vs new on 55 lying windows
(deceased2 ×5, rd_lying ×7, rlying_stationary ×7, 27 mannequin windows, 9 human windows), in
both builds: "moving" changed on none; the rate changed on rd_lying from 0 s (6 -> 75 /min;
in the other build 75 -> 75, now with the count confirmed, support 1.0) and one still
mannequin window (no rate, still not moving). rd_lying reads 72-82 /min from every start
0-6.5 s in both builds. One more measurement when it cuts: +0.05 s on this Mac.
Tests: `tests/test_lying_chest.py`.

Not fixed by this: the margin of `LYING_MOVING_PX` (0.40) moves with the build too -
normal_breathing reads 0.43 px (moving) in the venv but **0.35 px (still)** under system
python3; mannequins ≤ 0.34 and ≤ 0.31. Refit on the Orin's own build before trusting it.

End to end (2026-10-18, `run_gate2.py CLIP --short-clip --mute` in `~/mannequin-vs-human/.venv`,
Qwen naming the posture):

| Clip | Posture (Qwen) | Chest | Category | Run |
| --- | --- | --- | --- | --- |
| `deceased2` | lying | NOT moving, 0.05 px | Non-Urgent / Stationary (a human is Deceased only with audio showing no life) | 9.1 s |
| `rd_lying` from 0 s | lying | moving, 0.82 px, 75 /min - "casualty moved at 13.0-14.7 s, measured the still 12.9 s" | Urgent / Airway | 9.4 s |
| `rd_lying` from 2 s | lying | moving, 0.71 px, 75 /min | Urgent / Airway | 8.7 s |
| `rd_lying` from 4 s | lying | moving, 0.67 px, 75 /min | Urgent / Airway | 8.9 s |
| `rlying_stationary` | lying | moving, 2.00 px (ground re-measure), 10.7 /min | Non-Urgent / Stationary | 11.3 s |
| `aknormsit` | sitting | moving, 1.71 px, 17.5 /min | Non-Urgent / Stationary | 14.3 s |
| `aksitrd` | sitting | moving, 3.36 px, 37.5 /min | Urgent / Airway | 14.6 s |
| `r_sitting` | sitting | moving, 2.03 px, 81.8 /min (indicative, 13.9 s) | Urgent / Airway | 14.8 s |
| `stat_sit` | sitting | moving, 1.85 px, 20.5 /min (indicative, 12.9 s) | Non-Urgent / Stationary | 12.6 s |

Chest step alone (`python -m pipeline.chest`, 2026-10-17, this Mac): deceased2 1.2 s
(2.1 ms/frame), rd_lying 3.1 s (10.8 ms/frame), rlying_stationary 5.3 s (2.4 s of it the
ground re-measure), seated clips 1.4-4.0 s (3.3-14.4 ms/frame).

## Tested

End to end with the VLM naming the posture (2026-10-11, `--mute`; the
casualties are not labelled ground truth, these are the expected categories).
The posture was right on all 12; the two misses are the breathing rate, and
`--posture rules` gives the same chest numbers and the same misses:

| Clip | Expected | Posture (VLM) | Got |
| --- | --- | --- | --- |
| mannequin (`P2D2_G1_S10`) | deceased | lying | deceased (P = 1.00, chest still 0.38 px) |
| mannequin + blood (`P2D2_G1_S5`) | deceased | lying | deceased (P = 0.95, chest still 0.65 px) |
| mannequin against a car (`P2D2_G1_S3`) | deceased | lying | deceased (P = 1.00, chest still 0.53 px) |
| lying, rapid breathing (`akrd`, 12 s) | resp. distress | lying | Airway (30.0 /min) |
| seated, rapid breathing (`aksitrd`, 14 s) | resp. distress | sitting | Airway (37.5 /min) |
| seated, normal breathing (`aknormsit`, 16 s) | stationary | sitting | stationary (17.5 /min) |
| standing (`akstand`) | ambulatory | standing | ambulatory |
| standing person (`VID20260526190111`) | ambulatory | standing | ambulatory |
| lying side-on, normal breathing (`VID20260526190343`) | stationary | lying | stationary (12.4 /min) |
| lying, arm over face (`VID20260405164037`) | stationary | lying | stationary (9.7 /min) |
| **seated cross-legged (`VID20260526190750`)** | stationary | sitting | **Airway (24.9 /min)** ✗ |
| **lying, hands on chest (`VID20260405164458`)** | stationary | lying | **Airway (47.2 /min)** ✗ |

The posture step took 3.2–7.7 s (2 VLM reads each; 0.4 s with the rules).
Not re-run since the chest changes: `P3D3_M32`, `P3D3_GA15` (expected
deceased).

## Open items

- **No tripod, all-fours, curled-hands or stand-up footage yet.** Neither the
  VLM nor the keypoint rules have been tested on them on real video; the rules
  have synthetic skeletons in `tests/test_posture.py`, the VLM only the
  false-alarm count (no false tripod/all-fours on 45 clips, one curled).
- **`CHEST_MOVING_PX` is provisional** (still vs moving chest, ~10% margin on
  52 windows) — see `model_eval/RESULTS.md`. The pose (tracker) model and the
  mannequin method are waiting on your choice from that comparison.
- **The RAFT fallback has not met a moving mannequin or an unmeasurable chest
  on real footage yet**; its threshold rests on 8 static-camera mannequins.
- **The breathing threshold rests on three clips of one subject** (handheld,
  side-on). Re-fit `RESP_DISTRESS_BPM` on labelled rover clips (≥ 15 s,
  casualty still, rover parked).
- A casualty lying **end-on** (head or feet toward the camera): the orbit guide
  (`pipeline/viewpoint.py`) finds the side-on view, but it is not yet wired
  into `triage.py` - that needs the rover's orbit command and odometry. Close
  end-on, yolo26n does not detect the casualty at all. On P1_C2_e (from the
  feet) yolo26s/m/x and yolo11x do; on P1_C1_jk (from the head) they return
  boxes not checked to be the near mannequin rather than the one behind it.
- **The Jetson backend is a different quantisation of the VLM** (GGUF Q4_K_M
  through llama.cpp, vs MLX 4-bit). Thresholds (`MANNEQUIN_P`, blood) were set on
  the MLX model. Posture and P(mannequin) agree on the clips above, but the
  blood check looks less specific: it reported six blood regions on `S10` (a
  plain mannequin on grass) and two on `S18` (a seated human, which turned that
  clip into Hemorrhage). Compare the two backends on the same frames before
  trusting blood on the Orin.
- **Breathing threshold vs the rulebook:** `P1_C3_l` (24.3 /min)
  went Airway only because `RESP_DISTRESS_BPM = 21`; the rulebook's 35 would
  call it Stationary (`P1_C3_a` used to be a second case; its shaken window is
  now rejected by gate 4).
- **A handheld camera is slow and unreliable for the chest:** `P1_C2_d`
  spent 42 s in the chest step.
- **Audio is untested end to end** (see *What the robot says* and *Deploying on
  a Jetson*).
- **Time per casualty on the Orin NX** (real-time replay, `scripts/debug_run.py --realtime`, 2026-10-18; the board
  is shared with the rover's ROS stack): 8-10 s when the posture decides alone, 15-27 s for a lying or seated
  casualty who stands or has a quick chest, 25-37 s when the chest is slow (`rlying_stationary`: its legs move, so a
  second pass on the ground runs after the window). What each speed-up bought, and the ones that did not work, is in
  `OPTIMIZATION_EXPERIMENTS.md`.
- **Not yet done:** (1) a live run of the final setup (prompt-first, `-np 3`, chest worker) with a person reacting
  to the prompt - replays cannot show that; (2) one full before-and-after table of all the changes together on the
  same clips (each was measured against the step before it); (3) `--audio` together with the chest worker; (4) a
  loud warning when the chest worker dies (today only a log line, and a lying human reads Stationary); (5) pinning
  the chest worker to its own cores was tried once (26.0 s against 29.1 s); (6) the ground re-measure after the
  window is still serial.
- **The server is `-np 3 -c 6144`** (three requests at once, about 0.35 GB more than one slot). The old one-slot
  setting queued the final stand-up read behind a slow blood check.
- **Breathing rate on long handheld clips:** `VID20260526190750` (24.9 /min)
  and `VID20260405164458` (47.2 /min) read as Airway; both were expected
  stationary. Same with either posture source.

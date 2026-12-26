# Speed experiments: what we tried, and why each idea was kept or dropped

Written 2026-10-18 on the `prompt-first` branch. All numbers are from the Jetson Orin NX (16 GB) with the
rover's ROS stack running beside us, so absolute times are a bit slower than on a quiet machine. The comparisons
are fair because every test ran under the same conditions.

## The problem we started with

A lying or seated casualty took **25 to 40 s** to triage (slowest: `rd_sitting`, 40 s). The time was spent one
step after another:

| Step | Typical time | Why it is slow |
|---|---|---|
| Find the casualty and read the posture | 7 to 10 s | two VLM reads of about 2.7 s each |
| Mannequin check | 1.2 s | one VLM call |
| Blood check | 5 to 7 s | the VLM writes a long JSON answer |
| Stand-up test | 8 s wait + one VLM read | a fixed wait for the casualty to react |
| Chest result | 8 to 14 s after the recording ends | CPU work that falls behind |

The VLM server handles **one request at a time** (`-np 1`), so its calls queue up.

## The ideas, one by one

Final state: ideas 4 and 7 kept, idea 2 kept after a second, fairer test; 1, 3, 5 and 6 dropped.

### 1. Cache the prompts in the VLM server (KV cache): DROPPED
**Hypothesis:** the instruction text is the same on every call, so the server should not re-process it each time.

**Test:** `scripts/vlm_bench.py`, text before or after the image, with and without a fixed slot per call type.

**Result:** the server reused only about 200 tokens per call. Posture got 0.2 s faster (2.12 s to 1.90 s), blood and
mannequin got nothing, and the total did not improve.

**Why dropped:** the instruction text is only a small part of each call (a call is about 700 tokens, mostly image).
The blood check is slow because of the long *answer*, not the prompt.

### 2. Let the server run 3 requests at once (`-np 3`) with the posture reads in parallel: DROPPED, THEN KEPT
**Hypothesis:** with 3 slots the posture, mannequin and blood calls overlap and the VLM time shrinks.

**Test 1 (the calls alone, `scripts/vlm_bench.py`; memory 5.2 GB to 5.6 GB):**

| | `-np 1` | `-np 3` |
|---|---|---|
| Posture + mannequin + blood, one after another | 7.5 s | 7.5 s |
| Same three at once | 8.4 s | 7.8 s |
| Three posture reads at once | 6.0 s | **2.75 s** |

Only the three posture reads gain. Mannequin plus blood do not: the GPU is shared, so blood slows from 5.3 s to
7.8 s when it runs beside another call.

**First verdict (wrong): dropped.** I reasoned that on an idle board the VLM chain (posture, mannequin, blood) fits
inside the stand-up wait, so parallel reads would save under 1 s and not move the finish time.

**Test 2 (the whole prompt-first flow, real-time replay, chest in its own process, 6 clips, order A B B A):**

| | `-np 3` + parallel posture reads | `-np 1` + sequential reads |
|---|---|---|
| Mean total (12 runs each) | **26.4 s** | 31.4 s |
| Faster in the clip average | all 6 clips | |
| Verdicts that differ | 0 | |

**Why the first verdict was wrong:** the NX is shared with the rover's ROS stack, so the VLM chain does *not* fit
inside the wait. In `rd_lying` on `-np 1` the blood check ended at 18.1 s, after the stand-up deadline, so the final
stand-up read queued behind it (stand-up test ended at 23.8 s, against 21.7 s on `-np 3`). With 3 slots the stand-up
read runs beside the blood check instead of waiting for it. That was the condition we set for bringing `-np 3` back.

**Decision: kept** (`scripts/vlm_server.sh` is `-np 3 -c 6144`; `_posture` reads the three frames at once). Memory
cost about 0.35 GB for the server; board peaks were not higher in this test (11.9 GB mean, 13.4 GB max), but they
were confounded by other jobs on the NX.

### 3. Make the blood answer shorter: REJECTED
**Hypothesis:** the blood check is slow because it writes a long explanation. Cut it and save time.

**Test:** `scripts/blood_prompt_ab.py` on 27 real blood crops: A = as is, B = explanation cut to 12 words, C = no
explanation.

| | A (current) | B (12 words) | C (none) |
|---|---|---|---|
| Time per call | 5.79 s | 3.92 s | 3.10 s |
| Same answer as A | n/a | 22 of 27 | 22 of 27 |

**Result:** it is 2 to 2.7 s faster, but the answers changed on 5 of the 7 crops that actually show blood. Regions
moved and **pooling flipped** on two crops. Pooling counts toward "a lot of blood", so verdicts would change.

**Why rejected:** the explanation acts as a short reasoning step before the answer. Removing it makes the answers
less reliable. Not worth 2 s.

### 4. Speak the prompt first, so the 8 s wait overlaps the VLM work: KEPT
**Hypothesis:** the 8 s wait for the casualty is dead time. If the prompt starts right after the posture frames are
captured, the posture reads and the mannequin and blood checks can run during the wait.

**What changed:** after the 2 s pose window the prompt starts at once. Posture reads run beside it. The mannequin and
blood checks run in a worker thread while the main thread waits and watches. A posture that decides alone (standing,
tripod, all fours, curled) cancels the prompt and is reported immediately.

**First test (misleading):** a normal replay showed the new flow *slower* (14.6 s to 16.8 s). That was an artifact: a
replay reads the file as fast as the models go, so the wait costs no real time and the VLM calls just queue.

**Fair test (`debug_run.py --realtime`):** the prompt really takes 4.6 s, the chest window is read at real speed, and
the stand-up check waits 8 s after the prompt ends.

| | Old flow | Prompt-first |
|---|---|---|
| Mean of 12 clips | 18.5 s | **16.7 s** |
| Median | 16.2 s | **15.0 s** |
| `rd_lying` | 32.9 s | **26.5 s** (-6.4 s) |
| Stand-on-command clips | 23.0 / 24.5 s | **20.2 / 20.5 s** |
| Verdicts that differ | | **0 of 12** |

**Why kept:** a real saving with identical verdicts.

### 5. Stop the 8 s wait early using the pose model: DROPPED
**Hypothesis:** if YOLO reads "standing" for 3 samples in a row, stop waiting and let the VLM confirm.

**Result:** the two on-command clips got slower (8.6 s against 5.2 s). The pose model fired early while the actor was
only rising, the VLM disagreed, and the pipeline paid for two extra VLM reads before resuming the wait.

**Why dropped:** it only helps when a casualty stands cleanly and early, and we had no clip showing that.

### 6. Speed up the CPU code with Numba or vectorising: NOT BUILT
**Hypothesis:** the chest measurement is CPU work, so compile or vectorise it.

**Profile (`py-spy`, `rd_sitting`):** the hot lines are OpenCV calls (point tracking, optical flow), which are already
compiled C++. The numpy and Python around them is small.

**Why not built:** Numba cannot speed up OpenCV, so the gain would be a few percent. The pipeline used about one
core in a 35 s run (35 CPU-seconds), so the problem is serial design, not slow arithmetic.

## What stayed from earlier changes
- The stand-up wait is now **8 s** (was 3 s). It fixed the two on-command clips that stood too late.
- The seated measurement falls back to the ground when the legs are lost.

### 7. Run the chest measurement in a process of its own: KEPT
**Hypothesis:** the chest tracker runs as threads inside the same Python process as the VLM client, the pose model and
everything else, so it falls behind (the verdict came 7.6 to 8.2 s after the recording ended).

**What was built:** `pipeline/chest_worker.py`, a child process (started by the pipeline, talking pickles over its
stdin and stdout, like the audio worker) that runs the same two trackers and the ground re-measure. The recorder keeps
recording and sends it each frame. `scripts/gate2.sh` starts the VLM server with `&`, turns it on
(`GATE2_CHEST_PROCESS=1`), can pin cores (`MAIN_CORES`, `CHEST_CORES`) and runs one command. A dead worker makes the
chest "unknown", never a crash. Tests prove the worker gives the same numbers as the in-process trackers.

**Test (real-time replay, 15 clips, then a repeat of the 4 chest-heavy clips):**

| | Chest in-process | Chest in its own process |
|---|---|---|
| Mean total, 15 clips | 18.9 s | **17.3 s** |
| Mean chest wait, 15 clips | 3.9 s | **1.6 s** |
| 4 chest-heavy clips, 2 runs each: mean total | 31.7 s | **29.1 s** |
| ... mean chest wait | 10.6 to 13.1 s | **5.4 to 6.8 s** |
| ... own process pinned to cores 4-7 (1 run) | | 26.0 s |
| Verdicts that differ | | **0 (40 runs)** |

Clips that never reach the chest did not change. **Kept**, run through `scripts/gate2.sh`. The debug page needed one fix: with the worker the page's probes cannot see inside it, so `debug_chest.py` re-measures the kept frames in the debug process after the verdict (card shows the signal; the re-run matches). Left over: when the
legs move, a second full pass on the ground runs after the window (`rlying_stationary` still waits 12 to 20 s).

**Risk to know about: a dead chest worker reads as Stationary for a lying human.** If the worker crashes or hangs, the
chest result becomes "unknown" (`chest measurement failed (...)`). A human with an unknown chest goes on to the cascade
and is never called Deceased on "unknown", but without a breathing rate the chest cannot call Airway either, so a fast
breather is reported Stationary. It is logged in the chest reason, but it is not a loud warning. Before running live
unattended: watch for that line in the log, or add a warning that is hard to miss (and a restart of the worker for the
next casualty already happens: `get()` starts a fresh one if the old one is dead).

### 8. Start the stand-up watch when the prompt ends, not when the posture is known: KEPT
**What we found:** the live logs of runs 30 to 51 showed the posture decided at about 9.8 s, while the prompt had
finished at about 8.0 s. The stand-up watch lived on the main thread, so it only began after the VLM posture reads and the
check came at *posture known + 8 s* (17.8 s), not *prompt end + 8 s* (16.0 s). The README and my explanations said the
latter; the real-time replay modelled the latter, so its stand-up numbers were about 1.8 s too good.

**Change:** `_stand_watch` runs on a thread of its own, started at the end of the prompt (`_start_prompt`), and is stopped
if the posture decides alone. `STAND_WAIT_S` now means what it says. Real-time replays on the NX (4 cases, same
verdicts): `rd_lying` 20.6 s (earlier runs 21.7 to 24.9 s), `r_sitting` 23.1 s (24.4 to 32.4 s), a casualty who stands 19.8 s
(unchanged: the posture reads set the pace), a posture-only case 9.1 s (unchanged). The posture reads can run a little
slower now, because the YOLO watch shares the GPU with them.

### 9. Events for the rover: capture start, capture done, report (with a simulated arrival flag)
`assess(on_event=...)` reports `capture_start`, `capture_done` (the last camera frame the case needs has been captured:
the rover can drive on) and `report`; `run_gate2.py --serve` starts one casualty per arrival flag (`scripts/arrive.sh`).
In the live logs the head start is small: capture is done 2 to 3 s before the report for a casualty who stays down, and
there is none for posture-only cases. The data collection itself (the 15 s chest window) is what holds the rover.

## What is slowest now, and the next step
The chest's second (ground) pass after the window, in clips where the legs moved. It could start in parallel from the
beginning when the legs look poor.

## How to read these numbers
- A normal replay cannot show live timing. Use `scripts/debug_run.py --realtime` when comparing flows.
- Replays cannot show a real person reacting to the prompt. A live test with an actor is still needed.
- The NX was shared with the ROS stack, so repeat any close result before trusting it.

## How to run the final setup
```
scripts/gate2.sh ~/gate2_env/bin/python run_gate2.py fcb --id 21 --rotate 270 --record ~/run21.mp4 \
  --speak-cmd '...'                       # prompt-first, -np 3 server, chest in its own process
MAIN_CORES=0-3 CHEST_CORES=4-7 scripts/gate2.sh ...    # optional: pin the chest worker to its own cores (one run so far)
scripts/debug_run.py CLIP --realtime --out DIR          # replay with the live robot's timing
```
Open questions: the pinned-cores setting was tried once (26.0 s against 29.1 s for the unpinned worker); the ground
re-measure after the window is still serial; nothing here was run live with a person yet.

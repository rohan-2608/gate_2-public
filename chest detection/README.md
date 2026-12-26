# Chest-Motion (Breathing) Detection from a Hovering Drone

Decide whether a casualty lying on the ground is **breathing** (MOVING → alive)
or **still** (deceased), from an overhead hover video, with no contact sensors
and no hand-placed boxes.

The problem is that a breathing chest, seen from a drone at altitude, moves by a
**fraction of a pixel**. The whole pipeline is built around one constraint: do
nothing that destroys sub-pixel information, and reject everything that moves
the *whole scene* rather than the chest.

```
video ──► ROI (auto torso/chest) ──► global-motion tracking (integer shifts)
      ──► monogenic phase velocity ──► tx / ty / div channels
      ──► fractional-offset decorrelation ──► band-pass 0.15–0.90 Hz
      ──► autocorrelation × persistence ──► score vs threshold ──► verdict
```

## Files

| File | Role |
| --- | --- |
| `breathing_sota.py` | The detector and CLI entry point |
| `auto_torso.py` | Automatic torso/chest ROI (YOLO-pose primary, appearance fallback) |
| `breathing_common.py` | Clip loading and temporal filtering |
| `breathing_rate.py` | Respiratory **rate** and the respiratory-distress call (see below); used by `../pipeline/chest.py` for a **seated** casualty |
| `breathing_lying.py` | The same for a **lying** casualty: motion across the body relative to the blocks around the torso, legs -> ground stabilisation, spectrum-confirmed breath count, the rate re-measured on the longest still stretch when the casualty moved; used by `../pipeline/chest.py` (its docstring and `../README.md` "Breathing, lying" have the numbers) |

---

## The maths, stage by stage

### 1. Finding the chest (ROI)

**Primary: YOLO pose.** A COCO-17 pose model gives left/right shoulders
(keypoints 5, 6) and left/right hips (11, 12). Let

- `sh = (L_sho + R_sho)/2`, `hp = (L_hip + R_hip)/2`
- torso axis `a = sh − hp`, length `n = |a|`, unit `u = a/n`
- perpendicular `v = (−u_y, u_x)`
- shoulder width `w = max(|L_sho − R_sho|, 0.45·n)`

The chest box is centred at `c = hp + 0.55·a` with half-extents `0.45·n` along
`u` and `0.575·w` along `v`, then reduced to its axis-aligned bounding box.

Among detected people, the one maximising
`mean(keypoint confidence) × max(centrality, 0.05)` is chosen, where
`centrality = 1 − ‖centre − frame centre‖ / ‖frame centre‖`. The drone hovers
**on** the casualty, so centrality is what rejects bystanders standing at the
frame edge.

The box is deliberately an axis-aligned **box**, not a body-shaped mask: the
divergence channel (stage 4) cancels camera translation only when the amplitude
weights are roughly radially symmetric, and a body silhouette is maximally
asymmetric.

**Fallback: appearance-based segmentation** (used when no pose model is
available, or pose finds nothing).

1. *Letterbox rejection.* Rows/columns that are both very dark (`mean < 45`)
   and nearly uniform (`std < 6`) are removed first — black bars are maximally
   far from grass in Lab and would otherwise win the "most unlike background"
   contest.
2. *Robust background model.* The scene is overwhelmingly grass, so grass is
   the robust mode. In Lab colour, with per-channel median `m` and
   `MAD·1.4826 = s`, each pixel gets a robust z-distance
   `z = ‖(Lab − m)/s‖₂`. The foreground threshold is
   `max(3.0, 98th percentile of z)`. MAD scaling means a few bright objects
   cannot inflate the spread.
3. *Blob selection.* Components are scored
   `score = area × max(centrality, 0.05) × (1.25 if elongation > 1.4 else 0.8) × (0.25 if touching border else 1)`,
   with area constrained to `[3e-4, 0.30]` of the frame and elongation ≤ 8:1.
4. *Trunk by distance transform.* A Euclidean distance transform `dt` measures
   how deep each pixel sits inside the silhouette. Arms and legs are **thin**,
   so their depth is small; the torso is the thick core. Thresholding
   `dt > 0.55·max(dt)`, keeping the largest component and dilating back by the
   peak radius removes limbs **without knowing the pose**.
5. *Length limit.* Thighs pressed together are as thick as a torso, so the
   distance transform alone cannot drop them. The body's principal axis is
   taken from the SVD of the mask coordinates, and only the central 42 % of the
   body length is kept. No attempt is made to guess which end is the head —
   a width-profile heuristic was tried and mis-oriented onto the legs, because
   outstretched arms and together-thighs both create width peaks. Lying supine,
   chest *and* abdomen both move with breathing, so a central band is safe.

### 2. Cancelling drone motion **without resampling**

Frame-to-frame motion is estimated with ORB features +
`estimateAffinePartial2D` under RANSAC, composed into a chain
`C_i = M_1 M_2 … M_i` mapping frame *i* to frame 0. The ROI centre `p₀` is
pushed forward as `p_i = C_i⁻¹ p₀`, giving a per-frame shift `s_i = p_i − p₀`.

Two deliberate choices:

- **Phase correlation is not used.** On self-similar grass `cv2.phaseCorrelate`
  locks onto spurious peaks (it reported 254 px of drift on a clip whose true
  final offset is 59 px). ORB+RANSAC discards bad correspondences and fits
  100 % of frames on the test clips.
- **The frames are never warped.** The analysis *window* is moved by
  `round(s_i)` — an **integer** number of pixels. An integer shift relocates
  data without interpolating. Bilinear resampling is a low-pass filter, so
  warping to stabilise would blur away exactly the sub-pixel displacement being
  measured.

### 3. Measuring phase, not intensity (the monogenic signal)

For each log-Gabor centre wavelength λ the image is band-passed radially:

```
r  = |(u, v)|                     (normalised spatial frequency)
LG = exp( −ln(r/f₀)² / (2 ln σ)² ),   f₀ = 1/λ,  σ = 0.55
```

and the two **Riesz** multipliers `−i·u/r`, `−i·v/r` give the odd parts. The
Riesz transform is the 2-D generalisation of the Hilbert transform, and the
triple `(e, o₁, o₂)` is the **monogenic signal**, which factors every local
patch into

```
A   = sqrt(e² + o₁² + o₂²)      how much STRUCTURE a pixel has (contrast)
φ                                WHERE that structure sits in its cycle
```

Amplitude and phase are independent, and for a displacement `d` at wavenumber
`k` the phase moves by `k·d` — **proportional to displacement, unaffected by
contrast**. This is what stops a boldly striped shirt out-scoring a plain one,
and it is why sub-pixel motion is measurable at all (phase is continuous, so a
fraction of a sample can be resolved).

Between consecutive frames the quaternionic conjugate product gives the signed
phase displacement:

```
A_c = e_t·e_p + o₁t·o₁p + o₂t·o₂p           ("cos" part)
B_x = o₁t·e_p − e_t·o₁p                      ("sin" part, x)
B_y = o₂t·e_p − e_t·o₂p                      ("sin" part, y)
Δφ  = atan2( |B|, A_c )
p_x = Δφ · B_x/|B| ,   p_y = Δφ · B_y/|B|
weight w = A_t · A_(t−1)
```

The weight is texture confidence: untextured pixels contribute ≈ 0 instead of
injecting noise. Weights are winsorised at the 95th percentile so a few very
bright pixels cannot dominate the ROI average, and multiplied by the torso mask
where one exists.

### 4. The three channels — and why **divergence** is the one that works

Over the ROI, with pixel coordinates centred and `(u_x, u_y) = (x, y)/r` the
unit radial field:

```
tx  = Σ w·p_x / Σ w          mean translation, x
ty  = Σ w·p_y / Σ w          mean translation, y
div = Σ w·(p_x·u_x + p_y·u_y) / Σ w       radial / divergence
```

From directly overhead, a **rising chest moves toward the camera**, which
projects as a local **expansion**. Mean signed translation over an expanding
field largely *cancels*; the radial component adds **coherently**. And
crucially, the divergence of a uniform translation is identically zero — so
`div` is analytically immune to residual translational jitter. `div.raw` is the
primary decision statistic.

Each channel is then integrated (`cumsum` of the mean-removed velocity, turning
velocity back into displacement), normalised by its standard deviation, and
**fused across scales** λ ∈ {3, 4, 6} px, because breathing shows up across
spatial scales while sensor noise does not.

### 5. Common-mode rejection

Residual sub-pixel motion is a global phase ramp that hits the torso and the
ground around it **identically**. So the same measurement is run on control
patches of identical size and the median background channel is subtracted —
a differential amplifier rejecting common mode. Drone jitter, platform sway and
altitude wobble are common mode; breathing is differential and survives.

Control patches are placed at offsets of ±1.35 and ±2.2 ROI-widths, **preferring
the same image rows** (left/right first): CMOS **rolling-shutter** distortion
under airframe vibration is row-dependent, so same-row patches make that
confound common mode too.

### 6. Removing the fractional-offset ripple

Because the window sits on integer pixels, a residual **fractional** offset
`f_i = s_i − round(s_i)` remains. Under a steady constant-velocity drift that
fraction cycles 0→1 at a fixed rate, stamping a genuinely *periodic* ripple on
the signal — and a periodicity score cannot tell that from breathing. (Measured:
a drift-only synthetic clip false-positived at 0.046, and got *worse* with finer
rendering, so it is real and not a rendering artifact.)

The offset is known exactly, so the ripple is a deterministic, unit-periodic
function of it. A least-squares basis

```
[ 1, f_x, f_y, sin(2πk f_x), cos(2πk f_x), sin(2πk f_y), cos(2πk f_y) ]  k = 1, 2
```

is projected out of each channel. What remains is unrelated to where the window
happens to sit on the pixel grid.

Note: subtracting the weighted-mean translation from each pixel *instead* was
tried and made things worse (drift-only 0.046 → 0.186) — per-pixel phase error
is not uniform, so the mean is the wrong estimate of the leak and the correction
overshoots.

### 7. Band-pass

Signals are band-passed to **0.15–0.90 Hz (9–54 bpm)** with a 2nd-order
Butterworth (zero-phase `filtfilt`; brick-wall FFT fallback if SciPy is absent),
after detrending.

The low cut-off matters more than it looks. Residual camera drift piles energy
just above DC; with a band of (0.10, 1.0) the alive/dead separation collapses in
**every** scale configuration. Fine scales also win clearly: λ = (3, 4, 6) gives
6.0× separation, λ = 6 alone 4.3×, λ = (9, 13, 18) only 1.2× — sub-pixel
displacement is best resolved against fine-scale structure.

### 8. Scoring: autocorrelation × persistence

A peak/median spectral SNR assumes one steady rate, which penalises exactly the
irregular, labored breathing of the casualties that most need catching. Instead:

```
r(k)         = normalised autocorrelation of the band-passed signal
autocorr     = max r(k) over lags k ∈ [ fps/0.90 , fps/0.15 ]
rate_bpm     = 60·fps / argmax
persistence  = min over 3 equal time segments of that segment's autocorr
score        = autocorr × max(persistence, 0)
```

A physiological rhythm recurs in **every** segment; a gust of wind or a jitter
transient shows up in one only. Two non-obvious points:

- The textbook rule of capping the lag at `n/2` is **wrong here**. The breathing
  period (3–5 s) is comparable to a segment (4–6 s), so the cap excludes the
  very lag the rhythm lives at — all labelled clips collapsed to 0.0000. The
  segment autocorrelation is really asking *"does the second half of the segment
  look like the first half"*, which is statistically thin.
- Because of that thinness, the number of segments is fixed at 3 and short clips
  are **refused, not weakened**. Falling back to one segment collapses
  persistence onto the whole-clip autocorrelation and separation falls to 1.01×.

### 9. Decision

```
score = div.raw.score
MOVING (alive) if score ≥ MOVING_THRESHOLD = 0.005
```

The threshold is the geometric midpoint of the alive-minimum (0.0167) and the
dead-maximum (0.0016) observed with the automatic YOLO-pose chest ROI (10.4×
separation). **The threshold is tied to how the ROI is placed** — with
hand-drawn boxes the operating point was 0.014 at 5.25× separation; automatic
ROIs land on the real thorax, which lowers the still-body floor about 4×, so the
threshold moves with it.

Scores within **2× of the threshold in either direction are reported as LOW
CONFIDENCE and should be treated as ABSTAIN**: Gate 2 scores silence better than
a coin flip (break-even confidence is 1/3).

### 10. Minimum clip length

With 3 segments, a segment of `S` seconds can only reach down to `2/S` Hz, so a
14 s window (4.7 s segments) covers roughly 26 bpm and up. `MIN_WINDOW_SEC =
14.0`. Clips shorter than that cannot see breathing at all and must be rejected
rather than scored.

---

## How to run it on a video feed

### Install

```bash
pip install numpy opencv-python scipy
pip install ultralytics        # optional but strongly recommended (pose ROI)
```

Point the pose weights at a checkpoint:

```bash
export CHEST_POSE_WEIGHTS=/path/to/yolov8x-pose.pt
```

If unset, `auto_torso.py` searches for `yolov8n-pose.pt` / `yolov8x-pose.pt`
next to the script and on a few known machine paths; failing all of that it
falls back to the appearance-based segmentation ROI.

### Run on a video file (fully automatic ROI)

```bash
python3 breathing_sota.py clip.mp4
```

### Run on a folder of frames

FPS cannot be recovered from an image folder, so it must be given:

```bash
python3 breathing_sota.py frames_dir/ --fps 30
```

### Skip the approach, place the ROI by hand, cap the length

```bash
python3 breathing_sota.py clip.mp4 --start-sec 3.0 --roi 420 260 560 380 --max-frames 900
```

`--start-sec` drops the opening seconds. A drone clip usually begins while the
aircraft is still flying **into** position, and that gross camera translation
would dominate any breathing-band measurement.

### Arguments

| Flag | Meaning |
| --- | --- |
| `path` | Video file **or** a directory of frames |
| `--roi X0 Y0 X1 Y1` | Torso box; omit for automatic detection |
| `--fps F` | Required for an image folder; overrides container fps for a video |
| `--start-sec S` | Drop the first S seconds (the fly-in) |
| `--max-frames N` | Analyse at most N frames after the start offset |

### Operating conditions for a usable measurement

- **Hover, roughly overhead.** The divergence channel assumes a rising chest
  projects as a local expansion. A strongly oblique view breaks that.
- **≥ 14 s of steady footage** after `--start-sec` (see `MIN_WINDOW_SEC`).
- **Enough texture on the clothing.** Amplitude weighting means a perfectly
  untextured garment contributes nothing; phase cannot be measured without
  structure.
- **Room around the casualty for background patches.** `bg_boxes` needs
  in-frame control patches at ±1.35 ROI-widths for common-mode rejection; the
  printout reports how many were usable.

### Reading the output

Per clip, the console prints the frame count, fps, duration, estimated global
drift, the ORB/RANSAC fit rate, the number of background patches, and a table of
`raw` vs `diff` (common-mode-rejected) scores per channel, then the verdict.
The same record is written to `results_breathing/<clip>_sota.json`, including
`roi`, `roi_method`, `global_drift_px`, `in_frame_frac`, `track_fit`, the
primary `score`, the `threshold`, `moving` and the full `channels` breakdown.

Sanity checks before trusting a verdict:

- `track_fit` well below 1.0 → ORB failed on many frames; motion compensation is
  unreliable.
- `in_frame_frac` below 1.0 → the shifted window hit the frame edge and got
  clamped; the ROI drifted out of view.
- `roi_method` = `segmentation-band` → no pose model was used, so the ROI is the
  whole central trunk rather than the thorax, and the tuned threshold (which was
  fitted with pose ROIs) is less trustworthy.
- `score` within 2× of `0.005` → ABSTAIN.

---

## Respiratory rate and distress (`breathing_rate.py`)

The per-channel `rate_bpm` in `breathing_sota`'s output is an autocorrelation
lag of an integrated signal, **not a breathing rate**: on short clips it slides
to the bottom of the band (it read ~10 /min on both labelled RD clips). It is
kept as a diagnostic only. The rate comes from `breathing_rate.py`:

1. Stabilise on the casualty's legs (YOLO-pose hip → knee → ankle, LK tracks,
   similarity fit to frame 0). Ground-level cameras have parallax, so a
   background fit leaves fake chest motion.
2. DIS optical flow frame 0 → t on the stabilised torso, 16×16 blocks, PCA.
3. Rate = 60 / median breath-to-breath interval of PC1; spectral peak as
   cross-check and as fallback when fewer than 3 intervals are found.
4. Distress if rate > `RD_HIGH_BPM` = 21 (tachypnea) or < `RD_LOW_BPM` = 8
   (unvalidated). `../pipeline/config.py` `RESP_DISTRESS_BPM` governs Gate 2.

No pose → no rate (the background-stabilised fallback misclassified 2 of 3
labelled clips). `breathing_sota.py` prints the rate and status after the
moving/still verdict and stores them under `respiration` in its JSON.

```bash
python3 breathing_rate.py clip.mp4 [--start-sec S]
```

## Rejected approaches (measured, not assumed)

| Approach | Why it was dropped |
| --- | --- |
| Warp-based stabilisation (`stabilize_clip`) | Bilinear resampling low-passes away the sub-pixel signal being measured |
| `cv2.phaseCorrelate` for global motion | Locks onto spurious peaks on self-similar grass (254 px reported vs 59 px true) |
| Torchvision Keypoint R-CNN | Zero people detected on one clip at 1×/2×/3× upscale; locked onto a standing bystander on another |
| Body-silhouette mask instead of a chest box | Maximally asymmetric weights let translational drift leak into `div` (0.47× vs 0.52×) |
| Per-pixel mean-translation subtraction | Overshoots — drift-only synthetic went 0.046 → 0.186 |
| Width-profile head/foot orientation | Mis-oriented onto the legs; arms and thighs both create width peaks |
| Coarse scales λ = (9, 13, 18) | 1.2× separation vs 6.0× for λ = (3, 4, 6) |
| Band starting at 0.10 Hz | Residual-drift shoulder swamps the chest signal; separation collapses |
| `n/2` autocorrelation lag cap | Excludes the breathing lag itself; all labelled clips collapsed to 0.0000 |
| Fewer segments on short clips | Persistence collapses onto whole-clip autocorrelation; separation 1.01× |

---

## Testing status

**This is yet to be tested properly on a good dataset.** Everything above was
tuned and measured on a very small set of labelled hover clips — five clips
across four subjects — and the threshold `MOVING_THRESHOLD = 0.005` is
explicitly **provisional**: it is a geometric midpoint fitted on that handful of
subjects, not a validated operating point.

What that means in practice:

- The reported separation figures (10.4× with pose ROIs, 6.0× across scales) are
  from that same small set and are almost certainly optimistic.
- The threshold must be **re-fitted as more labelled clips arrive**, and it moves
  whenever the ROI placement method changes.
- There is no evaluation yet across varied altitudes, camera models, lighting,
  ground cover other than grass, clothing types, body orientations, or genuinely
  irregular/agonal breathing.
- Until a proper labelled dataset exists, scores within 2× of the threshold
  should be treated as ABSTAIN rather than as a decision.

# Blood Detection on Casualty Drone Imagery (VLM)

`run_blood_qwen35.py` runs a vision-language model (Qwen3.5 multimodal, 27B by
default) over aerial drone images of casualties and decides, per image, whether
**blood is visible**. Per-image answers are then aggregated into a per-casualty
verdict.

## How it works

1. **Grouping.** Every file in the dataset directory named
   `casuality<N>_<variant>.png` is parsed for its casualty id `<N>`. Several
   images (different views/variants) can belong to the same casualty.
2. **Per-image inference.** Each image is sent to the model with a single
   structured prompt. The prompt is deliberately long because the failure modes
   on this data are known and specific:
   - **Shadow vs. blood** — the single most common error. Dark regions under
     arms, between legs and beside the torso are shadows. The rule enforced in
     the prompt is: *if a dark region is not red or maroon, it is not blood.*
   - **Red objects vs. blood** — red clothing, tags and equipment are uniform
     in colour with clean geometric edges; blood is an irregular stain or pool.
   - **Degraded imagery** — the model is told up front to expect low
     resolution, compression blocking, colour casts and oblique/overhead
     foreshortening, and explicitly told not to let poor quality bias the
     answer in either direction.
3. **Structured output.** The model must reply with a single JSON object:
   `observations`, `blood_visible`, `blood_location`, `confidence`. The parser
   strips any `<think>` block, then takes the first fenced or brace-balanced
   JSON object it finds; unparseable replies are kept verbatim under `raw` and
   flagged with `parse_ok: false`.
4. **Aggregation.** A casualty is marked bleeding if **any** of its images shows
   blood — this matches the triage rule, where a missed haemorrhage is far more
   costly than a false alarm. The per-casualty record keeps the count of
   positive images, the maximum confidence and the filenames that served as
   evidence.

Two details matter for accuracy:

- **`--min-pixels` (default 1003520).** The drone frames are small (~640x480)
  and blood stains occupy very few pixels. Raising the pixel floor fed to the
  vision encoder gives roughly 3x more visual tokens per image, which is what
  makes small stains visible to the model at all.
- **Thinking is off by default.** Qwen3.5 is a thinking model; left enabled it
  spends the whole token budget reasoning and gets truncated before emitting
  the JSON. The `observations` field in the required output carries the
  reasoning that is actually needed. Use `--thinking` only together with a much
  larger `--max-new-tokens`.

Decoding is greedy (`do_sample=False`) so runs are reproducible.

## Requirements

- Python 3.10+
- A CUDA GPU with enough VRAM for the chosen model (the 27B default in bfloat16
  wants ~60 GB; `device_map="auto"` will shard across multiple GPUs or offload
  if needed). Smaller Qwen3.5 multimodal checkpoints work via `--model`.

```bash
pip install torch transformers accelerate pillow
```

## How to run

Basic run over a dataset directory of `.png` frames:

```bash
python run_blood_qwen35.py --dataset Gate2-dataset --out blood_results.json
```

A smaller model, or a quick smoke test on the first few images:

```bash
python run_blood_qwen35.py --model Qwen/Qwen3.5-7B --dataset Gate2-dataset --limit 5
```

With the model's reasoning block enabled (slow — raise the token budget):

```bash
python run_blood_qwen35.py --dataset Gate2-dataset --thinking --max-new-tokens 2048
```

### Arguments

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | `Qwen/Qwen3.5-27B` | HF model id; any Qwen3.5 multimodal size |
| `--dataset` | `Gate2-dataset` | Directory of `casuality<N>_*.png` images |
| `--out` | `blood_results.json` | Output JSON path |
| `--max-new-tokens` | `512` | Generation budget per image |
| `--thinking` | off | Keep the `<think>` block enabled |
| `--limit` | none | Process only the first N images |
| `--min-pixels` | `1003520` | Pixel floor into the vision encoder |

### Input layout

```
Gate2-dataset/
  casuality1_top.png
  casuality1_oblique.png
  casuality2_top.png
  ...
```

Files whose names do not contain `casuality<N>` are skipped.

### Output

`blood_results.json` contains the run configuration plus two arrays:

- `per_image` — one record per image: `blood_visible`, `blood_location`,
  `confidence`, `observations`, `parse_ok`, `raw` (only on parse failure) and
  the wall-clock `seconds` for that image.
- `per_casualty` — one record per casualty id: `blood_visible`,
  `n_images_with_blood`, `max_confidence` and the `evidence` filenames.

Progress prints per image, and the run ends with the list of bleeding casualty
ids and a warning if any reply could not be parsed.

## Developments to do

- **Posture / casualty pose detection.** We are thinking of detecting the
  posture of a casualty using a lightweight YOLO pose model. A small
  pose network (e.g. a YOLO-pose nano variant) is cheap enough to run on the
  drone-side compute alongside the VLM, and the keypoints would let us classify
  posture — supine, prone, recovery position, seated, limbs splayed or twisted,
  unnatural joint angles — which is a strong triage signal on its own and would
  also give the blood detector a body-frame reference for *where* a stain sits
  (torso vs. limb) rather than relying on the VLM's free-text location string.

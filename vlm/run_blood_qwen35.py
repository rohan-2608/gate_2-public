"""
Blood detection on casualty drone imagery with Qwen/Qwen3.5-27B.

Groups images by casualty id (casuality<N>_<variant>.png), runs per-image
blood detection, then aggregates to a per-casualty verdict.

Usage:
    python run_blood_qwen35.py --dataset Gate2-dataset --out blood_results.json
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_MODEL = "Qwen/Qwen3.5-27B"

PROMPT = """You are an expert triage assistant analyzing aerial drone images of casualties at a mass-casualty scene. Your ONLY task is to decide whether BLOOD is visible.

## EXPECT LOW-QUALITY IMAGES
These are drone captures. Expect low resolution, blur, heavy compression artifacts (blocky patches, smeared edges), and strong color distortion: washed-out, oversaturated, or yellow/green-tinted colors. Clothing may look bleached or glowing. Viewing angles are overhead or oblique, so the body may look foreshortened. Expect long, hard shadows falling across or around the body, plus ground clutter: grass, leaves, marker flags or placards (e.g. small yellow squares), bags, and colored equipment.
Do not let poor image quality push you toward any answer. Decide only from what is actually visible.

## BLOOD VS. SHADOW (THE MOST COMMON MISTAKE)
Shadows can look like dark stains or pools. Do NOT confuse them with blood. Blood has a distinct RED or MAROON color.
- Blood: red, dark red, or maroon (brownish-red if dried). Even in a degraded, color-shifted image it keeps a clear red hue. It is usually irregular in shape, soaked into clothing, splattered, or pooled on or next to the body.
- Shadows: black, gray, dark green, or dark blue, with NO red hue. They point in the same direction as other shadows in the image, have straight or smoothly tapering edges, and extend onto the grass away from the body.
- Dark areas between the legs, under the arms, beside the torso, or below the feet are almost always shadows.
Rule: if a dark region is not red or maroon, it is NOT blood. Ignore it.

## BLOOD VS. RED OBJECTS
Red clothing, tags, cloth, or equipment typically have a uniform color, clean or geometric edges, and a fabric or plastic texture. Blood looks like a stain or pool, not an object. A red shirt is not blood.

## PROCEDURE
1. Locate the subject.
2. Scan the body and the ground immediately around it for regions with a red or maroon hue.
3. For each red region, decide: blood, red object, or color artifact. Discard every dark region that is not red as shadow.
4. Decide whether any genuine blood is visible.

## OUTPUT FORMAT
Respond with ONLY a JSON object, no other text:
{
  "observations": "<1-3 sentences on what you see, including any red/maroon regions and how you ruled out shadows or red objects>",
  "blood_visible": true or false,
  "blood_location": "<where the blood is, e.g. 'torso', 'left leg', 'pooled on ground beside head'; use \\"none\\" if no blood>",
  "confidence": <float 0.0-1.0>
}"""

ID_RE = re.compile(r"casuality(\d+)", re.IGNORECASE)


def casualty_id(path: Path):
    m = ID_RE.search(path.stem)
    return int(m.group(1)) if m else None


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def parse_json(text: str):
    """Pull the first JSON object out of the model's reply."""
    text = THINK_RE.sub("", text)
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        blob = fence.group(1)
    else:
        start = text.find("{")
        if start == -1:
            return None
        depth, end = 0, None
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            return None
        blob = text[start:end]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None


def parse_args():
    p = argparse.ArgumentParser(description="Blood detection with Qwen3.5-27B")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id (any Qwen3.5 multimodal size)")
    p.add_argument("--dataset", default="Gate2-dataset", help="Directory of casualty images")
    p.add_argument("--out", default="blood_results.json", help="Where to write results")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--thinking", action="store_true",
                   help="Leave the model's <think> block enabled. Much slower and needs a far "
                        "larger --max-new-tokens, since the JSON only comes after the reasoning.")
    p.add_argument("--limit", type=int, default=None, help="Only process the first N images")
    p.add_argument("--min-pixels", type=int, default=1003520,
                   help="Floor on image pixels fed to the vision encoder. These drone frames are "
                        "small (~640x480) and blood stains are tiny, so upscaling past the default "
                        "buys ~3x more visual tokens per image.")
    return p.parse_args()


def main():
    args = parse_args()

    images = sorted(
        (p for p in Path(args.dataset).glob("*.png") if casualty_id(p) is not None),
        key=lambda p: (casualty_id(p), p.stem),
    )
    if args.limit:
        images = images[: args.limit]
    print(f"Found {len(images)} casualty images across "
          f"{len({casualty_id(p) for p in images})} subjects", flush=True)

    print(f"Loading {args.model} ...", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=args.min_pixels)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    print(f"Loaded in {time.time() - t0:.0f}s", flush=True)

    results = []
    for n, path in enumerate(images, 1):
        img = Image.open(path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}],
        }]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            # Qwen3.5 is a thinking model: left on, it spends the whole token
            # budget reasoning and gets truncated before emitting the JSON.
            # The prompt's "observations" field keeps the reasoning we need.
            enable_thinking=args.thinking,
        ).to(model.device)

        t1 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        reply = processor.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        elapsed = time.time() - t1

        parsed = parse_json(reply)
        rec = {
            "image": str(path),
            "casualty_id": casualty_id(path),
            "blood_visible": parsed.get("blood_visible") if parsed else None,
            "blood_location": parsed.get("blood_location") if parsed else None,
            "confidence": parsed.get("confidence") if parsed else None,
            "observations": parsed.get("observations") if parsed else None,
            "parse_ok": parsed is not None,
            "raw": None if parsed else reply,
            "seconds": round(elapsed, 2),
        }
        results.append(rec)
        print(f"[{n}/{len(images)}] {path.name}: blood={rec['blood_visible']} "
              f"conf={rec['confidence']} ({elapsed:.1f}s)", flush=True)

    # Aggregate per casualty: blood on ANY view counts (matches the triage rule).
    by_casualty = defaultdict(list)
    for r in results:
        by_casualty[r["casualty_id"]].append(r)

    casualties = []
    for cid in sorted(by_casualty):
        recs = by_casualty[cid]
        positives = [r for r in recs if r["blood_visible"] is True]
        casualties.append({
            "casualty_id": cid,
            "n_images": len(recs),
            "blood_visible": bool(positives),
            "n_images_with_blood": len(positives),
            "max_confidence": max((r["confidence"] or 0) for r in recs) if recs else None,
            "evidence": [Path(r["image"]).name for r in positives],
        })

    payload = {
        "model": args.model,
        "min_pixels": args.min_pixels,
        "thinking": args.thinking,
        "dataset": str(Path(args.dataset).resolve()),
        "n_images": len(results),
        "n_casualties": len(casualties),
        "per_image": results,
        "per_casualty": casualties,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))

    bleeding = [c for c in casualties if c["blood_visible"]]
    print(f"\nWrote {args.out}")
    print(f"Casualties with blood: {len(bleeding)}/{len(casualties)} "
          f"-> {[c['casualty_id'] for c in bleeding]}")
    failed = [r for r in results if not r["parse_ok"]]
    if failed:
        print(f"WARNING: {len(failed)} images had unparseable output")


if __name__ == "__main__":
    main()

"""Controls for the VLM posture test (results/vlm20_controls.csv).

Does Qwen name a posture when nobody is in the picture? Person-free ground is
cut from frame 5 of six clips (the largest strip outside the yolo26n box, and
that strip's centre square) and asked four questions:
  posture       the eval_pose.py question (no way to answer "nobody")
  posture_none  the same with a neutral opening and a "none" option
  posture_pipeline  the pipeline's prompt (pipeline/vlm.py POSTURE_PROMPT)
  person        "is there a person ...? yes or no"
The person question is also put to every P3D2_GA32_S1 frame, where yolo26n
finds nobody (the casualty is half hidden in tall grass).

    model_eval/.venv/bin/python model_eval/vlm_controls.py
"""
import csv
from pathlib import Path

import cv2

from common import CACHE, RESULTS, pick_target, sampled_frames
from eval_pose import VLM_PROMPT, VLM_PROMPT_NONE, yolo
from pipeline.vlm import POSTURE_PROMPT

CLIPS = ["1", "normal_breathing", "VID20260526190750", "alive3", "P3D3_GA15_S1", "P3D2_GA32_S1"]
PERSON_PROMPT = "Is there a person or a human-shaped body anywhere in this image? Answer yes or no."
OUT = CACHE / "empty_ground"


def cut():
    """[(clip, kind, path)]: the person-free strip and its centre square."""
    det = yolo("yolo26n-pose.pt")
    frames = sampled_frames("vlm20")
    OUT.mkdir(exist_ok=True)
    paths = []
    for stem in CLIPS:
        img = cv2.imread(frames[stem][5][2])
        H, W = img.shape[:2]
        t = pick_target(det(img), img.shape)
        if t is not None:
            x0, y0, x1, y1 = t.box
            mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)      # keep clear of the body
            x0, y0, x1, y1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)
        else:            # P3D2_GA32_S1: nobody detected; the casualty is in the top 62%
            x0, y0, x1, y1 = 0, 0, W, 0.62 * H
        strips = {"left": img[:, :int(x0)], "right": img[:, int(x1):],
                  "top": img[:int(y0)], "bottom": img[int(y1):]}
        side = max(strips, key=lambda k: strips[k].size)
        s = strips[side]
        h, w = s.shape[:2]
        sq = s[:, (w - h) // 2:(w - h) // 2 + h] if w > h else s[(h - w) // 2:(h - w) // 2 + w]
        for kind, im in (("strip", s), ("square", sq)):
            p = OUT / f"{stem}_{side}_{kind}.jpg"
            cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append((stem, kind, p))
    return paths


def main():
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image
    paths = cut()
    model, processor = load("mlx-community/Qwen3.5-4B-MLX-4bit")
    prompts = {k: apply_chat_template(processor, model.config, v, num_images=1)
               for k, v in (("posture", VLM_PROMPT), ("posture_none", VLM_PROMPT_NONE),
                            ("posture_pipeline", POSTURE_PROMPT), ("person", PERSON_PROMPT))}

    def ask(path, which, size):
        pil = Image.open(path).convert("RGB")
        pil.thumbnail((size, size))
        return generate(model, processor, prompts[which], image=[pil], max_tokens=6,
                        temperature=0.0, verbose=False).text.strip().lower()

    rows = [[p.name, f"empty ground, {kind}", which, ask(p, which, 768)]
            for stem, kind, p in paths for which in prompts]
    rows += [[Path(p).name, "P3D2_GA32_S1 frame", "person", ask(p, "person", 1024)]
             for k, t, p in sampled_frames("vlm20")["P3D2_GA32_S1"]]
    with open(RESULTS / "vlm20_controls.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "kind", "prompt", "answer"])
        w.writerows(rows)
    for r in rows:
        print(" | ".join(r))


if __name__ == "__main__":
    main()

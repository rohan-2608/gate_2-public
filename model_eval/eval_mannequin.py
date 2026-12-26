"""Mannequin vs human on the cached test frames.

The casualty is found the way the pipeline finds it (yolo26n + pick_target)
and cropped with the pipeline's own body/head crops. Methods:
  qwen body+head   the pipeline's method (pipeline/vlm.py p_mannequin)
  qwen body        the same model, body crop only
  qwen frame       the same model on the whole frame, no detection
  siglip2 0-shot   SigLIP2 with the prompts from ~/mannequin-vs-human
  siglip2 / dinov2 probe   logistic regression on ~/mannequin-vs-human/
                   sample_data (38 images) - never trained on these videos

    model_eval/.venv/bin/python model_eval/eval_mannequin.py
Writes results/mannequin_frames.csv.
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from common import RESULTS, labels, pick_target, sampled_frames
from eval_pose import yolo
from pipeline.vlm import VLM, body_crop, head_crop

TRAIN = Path.home() / "mannequin-vs-human/sample_data"
SIGLIP = "google/siglip2-base-patch16-224"
DINO = "facebook/dinov2-base"
PROMPTS = {"human": ["a photo of a real person", "a photo of a living human being",
                     "a photo of a real human body"],
           "mannequin": ["a photo of a mannequin", "a photo of a store display dummy",
                         "a photo of a plastic mannequin wearing clothes"]}
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def _train_set():
    paths, ys = [], []
    for y, cls in enumerate(("human", "mannequin")):
        for p in sorted((TRAIN / cls).iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                paths.append(p)
                ys.append(y)
    return [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in paths], np.array(ys)


class Encoders:
    """SigLIP2 (zero-shot + probe) and DINOv2 (probe) on PIL images."""

    def __init__(self):
        from sklearn.linear_model import LogisticRegression
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor
        self.sig = AutoModel.from_pretrained(SIGLIP).to(DEV).eval()
        self.sig_p = AutoProcessor.from_pretrained(SIGLIP)
        self.dino = AutoModel.from_pretrained(DINO).to(DEV).eval()
        self.dino_p = AutoImageProcessor.from_pretrained(DINO)
        with torch.no_grad():
            cls = []
            for name in ("human", "mannequin"):
                t = self.sig_p(text=PROMPTS[name], padding="max_length", max_length=64,
                               return_tensors="pt").to(DEV)
                f = self._pooled(self.sig.get_text_features(**t))
                f = torch.nn.functional.normalize(f, dim=-1).mean(0)
                cls.append(torch.nn.functional.normalize(f, dim=-1))
            self.cls = torch.stack(cls)
            self.scale = float(self.sig.logit_scale.exp()) if hasattr(self.sig, "logit_scale") else 100.0
        imgs, ys = _train_set()
        self.sig_probe = LogisticRegression(max_iter=2000, C=10).fit(self.sig_feats(imgs), ys)
        self.dino_probe = LogisticRegression(max_iter=2000, C=10).fit(self.dino_feats(imgs), ys)

    @staticmethod
    def _pooled(out):
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    @torch.no_grad()
    def sig_feats(self, imgs, as_numpy=True):
        x = self.sig_p(images=imgs, return_tensors="pt").to(DEV)
        f = torch.nn.functional.normalize(self._pooled(self.sig.get_image_features(**x)), dim=-1)
        return f.float().cpu().numpy() if as_numpy else f

    @torch.no_grad()
    def dino_feats(self, imgs):
        x = self.dino_p(images=imgs, return_tensors="pt").to(DEV)
        tok = self.dino(**x).last_hidden_state
        f = torch.cat([tok[:, 0], tok[:, 1:].mean(1)], -1).float().cpu().numpy()
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def scores(self, img):
        f = self.sig_feats([img], as_numpy=False)
        logits = self.scale * (f @ self.cls.T)
        zs = float(torch.softmax(logits, -1)[0, 1])
        sp = float(self.sig_probe.predict_proba(f.float().cpu().numpy())[0, 1])
        dp = float(self.dino_probe.predict_proba(self.dino_feats([img]))[0, 1])
        return zs, sp, dp


def main():
    gt = {r["stem"]: r for r in labels()}
    det = yolo("yolo26n-pose.pt")
    vlm = VLM()
    enc = Encoders()
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "mannequin_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "k", "label", "detected", "qwen_body_head", "qwen_body",
                    "qwen_frame", "siglip2_zs", "siglip2_probe", "dinov2_probe", "qwen_ms"])
        for stem, items in sampled_frames().items():
            for k, t, p in items:
                img = cv2.imread(p)
                person = pick_target(det(img), img.shape)
                frame_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                frame_pil.thumbnail((768, 768))
                if person is not None:
                    body, head = body_crop(img, person), head_crop(img, person)
                else:
                    body, head = frame_pil, None
                t0 = time.perf_counter()
                q_bh = vlm.p_mannequin(body, head)
                q_ms = (time.perf_counter() - t0) * 1000
                q_b = vlm.p_mannequin(body, None)
                q_f = vlm.p_mannequin(frame_pil, None)
                zs, sp, dp = enc.scores(body)
                w.writerow([stem, k, gt[stem]["label"], int(person is not None)]
                           + [round(v, 4) for v in (q_bh, q_b, q_f, zs, sp, dp)]
                           + [round(q_ms)])
            fh.flush()
            print(f"{stem}: done", flush=True)


if __name__ == "__main__":
    main()

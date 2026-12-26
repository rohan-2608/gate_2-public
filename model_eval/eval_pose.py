"""Posture accuracy of candidate pose models on the cached test frames.

Each model's keypoints go through the PIPELINE's target choice (pick_target)
and posture rules (classify), so a row differs only by the model. The VLM row
asks Qwen for the posture directly (no keypoints).

    model_eval/.venv/bin/python model_eval/eval_pose.py [--only name,name]

Writes results/pose_frames.csv (one row per frame x model).
"""
import argparse
import csv
import json
import os
import time
import urllib.request

import cv2
import numpy as np

from common import RESULTS, WEIGHTS, Person, classify, labels, pick_target, sampled_frames

PIPE_WEIGHTS = WEIGHTS.parent.parent / "weights"            # gate_2/weights
COCO_FROM_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def _box_from_kp(kp, H, W):
    v = kp[kp[:, 2] > 0.3]
    if len(v) < 3:
        return None
    x0, y0 = v[:, :2].min(0)
    x1, y1 = v[:, :2].max(0)
    mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
    return np.array([max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)])


# ------------------------------------------------------------------ models
def yolo(name):
    from ultralytics import YOLO
    path = PIPE_WEIGHTS / name if (PIPE_WEIGHTS / name).exists() else WEIGHTS / name
    if name == "yolov8x-pose.pt" and not path.exists():
        path = WEIGHTS.parents[2] / "chest_pipeline" / name
    m = YOLO(str(path))

    def run(img):
        r = m.predict(img, verbose=False, conf=0.25, device="cpu")[0]
        if r.boxes is None or not len(r.boxes) or r.keypoints is None:
            return []
        return [Person(b, float(c), k) for b, c, k in zip(
            r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
            r.keypoints.data.cpu().numpy())]
    return run


def rtm(mode, pose=None):
    from rtmlib import Body
    body = Body(mode=mode, pose=pose, backend="onnxruntime", device="cpu")

    def run(img):
        H, W = img.shape[:2]
        kps, scores = body(img)
        out = []
        for k, s in zip(kps, scores):
            kp = np.concatenate([k, np.clip(s, 0, 1)[:, None]], 1)
            b = _box_from_kp(kp, H, W)
            if b is not None:
                out.append(Person(b, float(np.mean(kp[:, 2])), kp))
        return out
    return run


def vitpose(repo):
    import torch
    from PIL import Image
    from rtmlib import YOLOX
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    from rtmlib import Body
    det = YOLOX(Body.MODE["performance"]["det"], model_input_size=(640, 640),
                backend="onnxruntime", device="cpu")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(repo)
    model = VitPoseForPoseEstimation.from_pretrained(repo).to(dev).eval()
    plus = "plus" in repo

    def run(img):
        boxes = det(img)
        if boxes is None or not len(boxes):
            return []
        xywh = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes], np.float32)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        inputs = proc(pil, boxes=[xywh], return_tensors="pt").to(dev)
        if plus:
            inputs["dataset_index"] = torch.zeros(len(xywh), dtype=torch.long, device=dev)
        with torch.no_grad():
            res = proc.post_process_pose_estimation(model(**inputs), boxes=[xywh])[0]
        out = []
        for b, r in zip(boxes, res):
            kp = np.concatenate([r["keypoints"].cpu().numpy(),
                                 r["scores"].cpu().numpy()[:, None]], 1)
            out.append(Person(np.asarray(b[:4], float), float(kp[:, 2].mean()), kp))
        return out
    return run


def mediapipe_pose():
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    path = WEIGHTS / "pose_landmarker_heavy.task"
    if not path.exists():
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task", path)
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.IMAGE, num_poses=4,
        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3))

    def run(img):
        H, W = img.shape[:2]
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        out = []
        for pl in res.pose_landmarks:
            kp = np.array([[pl[i].x * W, pl[i].y * H, pl[i].visibility] for i in COCO_FROM_MP])
            b = _box_from_kp(kp, H, W)
            if b is not None:
                out.append(Person(b, float(kp[:, 2].mean()), kp))
        return out
    return run


VLM_PROMPT = (
    "Look at the person in this image. Which ONE word best describes their body position?\n"
    "standing - upright on their feet\n"
    "sitting - on the ground or propped against something, upper body raised\n"
    "lying - flat on the ground (back, front or side)\n"
    "tripod - sitting or kneeling, leaning forward with hands on the knees\n"
    "all_fours - on hands and knees\n"
    "Answer with exactly one word: standing, sitting, lying, tripod or all_fours.")
VLM_WORDS = ("all_fours", "tripod", "standing", "sitting", "lying")
# Same question with a way out: without it Qwen answers "lying" for bare ground.
VLM_PROMPT_NONE = VLM_PROMPT.replace(
    "Look at the person in this image. Which ONE word best describes their body position?",
    "Is there a person in this image? If there is, which ONE word best describes "
    "their body position?").replace(
    "all_fours - on hands and knees\n",
    "all_fours - on hands and knees\nnone - no person is visible\n").replace(
    "tripod or all_fours.", "tripod, all_fours or none.")


def vlm_posture(whole_frame=False, allow_none=False):
    """Qwen3.5-4B asked for the posture of the person the pipeline would
    pick (yolo26n target, crop with 30% margin; whole frame if nobody found).
    whole_frame=True: the VLM alone - the whole frame, no detector.
    allow_none=True: the prompt also offers "none" (scored as no-person)."""
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image
    model, processor = load("mlx-community/Qwen3.5-4B-MLX-4bit")
    prompt = apply_chat_template(processor, model.config,
                                 VLM_PROMPT_NONE if allow_none else VLM_PROMPT, num_images=1)
    det = yolo("yolo26n-pose.pt")

    def run(img):
        H, W = img.shape[:2]
        t = None if whole_frame else pick_target(det(img), img.shape)
        crop = img
        if t is not None:
            x0, y0, x1, y1 = t.box
            mx, my = 0.3 * (x1 - x0), 0.3 * (y1 - y0)
            crop = img[int(max(0, y0 - my)):int(min(H, y1 + my)), int(max(0, x0 - mx)):int(min(W, x1 + mx))]
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        pil.thumbnail((1024, 1024) if whole_frame else (768, 768))
        text = generate(model, processor, prompt, image=[pil], max_tokens=6,
                        temperature=0.0, verbose=False).text.lower().replace("-", "_").replace(" ", "_")
        word = next((w for w in VLM_WORDS if w in text), "unknown")
        if word == "unknown" and allow_none and "none" in text:
            word = "no-person"
        return word, text.strip()
    return run


def vlm_pipeline():
    """The pipeline's own posture call (pipeline/vlm.py: prompt, crop, parsing)
    on the yolo26n target. When yolo26n finds nobody it gets the whole frame,
    so the prompt is compared on the same images as qwen3.5-4b; the pipeline
    itself skips such frames."""
    from PIL import Image
    from pipeline.vlm import VLM, posture_crop
    vlm = VLM()
    det = yolo("yolo26n-pose.pt")

    def run(img):
        t = pick_target(det(img), img.shape)
        if t is not None:
            pil = posture_crop(img, t)
        else:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pil.thumbnail((768, 768))
        word, raw = vlm.posture(pil)
        return ("no-person" if word == "none" else word), raw
    return run


MODELS = {
    **{f"yolo26{s}": (lambda s=s: yolo(f"yolo26{s}-pose.pt")) for s in "nsmlx"},
    **{f"yolo11{s}": (lambda s=s: yolo(f"yolo11{s}-pose.pt")) for s in "nsmlx"},
    "yolov8x": lambda: yolo("yolov8x-pose.pt"),
    "rtmpose-m": lambda: rtm("balanced"),
    "rtmpose-x": lambda: rtm("performance"),
    "rtmo-l": lambda: rtm("performance", pose="rtmo"),
    "vitpose-b": lambda: vitpose("usyd-community/vitpose-base-simple"),
    "vitpose++-b": lambda: vitpose("usyd-community/vitpose-plus-base"),
    "mediapipe-heavy": mediapipe_pose,
    "qwen3.5-4b": vlm_posture,
    "qwen3.5-4b-frame": lambda: vlm_posture(whole_frame=True),
    "qwen3.5-4b-none": lambda: vlm_posture(allow_none=True),
    "qwen3.5-4b-frame-none": lambda: vlm_posture(whole_frame=True, allow_none=True),
    "qwen3.5-4b-pipeline": vlm_pipeline,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated model names")
    ap.add_argument("--smoke", action="store_true", help="one frame per model")
    ap.add_argument("--set", default="test", choices=["test", "val", "vlm20"])
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(MODELS)
    gt = {r["stem"]: r for r in labels(a.set)}
    frames = sampled_frames(a.set)
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / ("pose_smoke.csv" if a.smoke else
                          "pose_frames.csv" if a.set == "test" else f"pose_frames_{a.set}.csv")
    done = set()
    if out_path.exists() and not a.smoke:
        with open(out_path) as fh:
            done = {r["model"] for r in csv.DictReader(fh)}
    new = not out_path.exists() or a.smoke
    with open(out_path, "w" if new else "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["model", "video", "k", "t", "gt", "pred", "correct", "n_people",
                        "kp_conf", "ms", "raw", "box", "kp"])
        for name in names:
            if name in done:
                print(f"{name}: already in {out_path.name}, skipped", flush=True)
                continue
            t0 = time.time()
            run = MODELS[name]()
            print(f"{name}: loaded in {time.time() - t0:.1f}s", flush=True)
            n_ok = n_all = 0
            for stem, items in frames.items():
                for k, t, p in (items[:1] if a.smoke else items):
                    img = cv2.imread(p)
                    t1 = time.perf_counter()
                    box_s = kp_s = ""
                    if name.startswith("qwen3.5-4b"):
                        pred, raw = run(img)
                        n_people, conf = "", ""
                    else:
                        people = run(img)
                        target = pick_target(people, img.shape)
                        pred = classify(target)[0] if target is not None else "no-person"
                        n_people, raw = len(people), ""
                        conf = "" if target is None else round(float(np.mean(target.kp[:, 2])), 3)
                        if target is not None:   # kept so the rules can be re-scored offline
                            box_s = json.dumps([round(float(v), 1) for v in target.box])
                            kp_s = json.dumps(np.round(target.kp, 3).tolist())
                    ms = (time.perf_counter() - t1) * 1000
                    ok = pred in gt[stem]["ok"]
                    n_ok += ok
                    n_all += 1
                    w.writerow([name, stem, k, t, gt[stem]["posture"], pred, int(ok),
                                n_people, conf, round(ms, 1), raw, box_s, kp_s])
                if a.smoke:
                    break
            fh.flush()
            print(f"{name}: {n_ok}/{n_all} frames correct", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("YOLO_VERBOSE", "False")
    main()

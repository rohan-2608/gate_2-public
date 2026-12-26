"""Qwen3.5-4B (MLX, 4-bit) checks: posture, mannequin vs human, and blood.

Posture: one word for the casualty YOLO is tracking (its box + 30% margin).
The prompt offers "none", because without a way out the model answers "lying"
for bare ground; and it spells out that a raised upper body is sitting even
with the legs stretched flat, the one mistake it kept making
(model_eval/results/vlm20_pose.md).

Mannequin: the model sees a tight crop of the casualty plus a close-up of the
head, and P(mannequin) is read from the probabilities of its first answer
token instead of a parsed word. On ground-level crops this separated DTC
manikins from live actors far better than the body crop alone: humans
<= 0.10, manikins >= 0.68 on 6 of 7 crops, where the body-only prompt let 3 of
8 manikin crops through as "human" (the camera operator's legs in frame were
enough to flip it). Without visible head keypoints the body crop is used alone.

Blood: one JSON answer naming the body regions with blood (DARPA's 7 regions)
and whether blood is pooled or actively flowing. The "observations" field comes
first so the model describes before it decides.
"""
import base64
import io
import json
import math
import re
import urllib.request

import cv2
import numpy as np
from PIL import Image

from .config import KP_CONF, SEVERE_MIN_REGIONS, VLM_BACKEND, VLM_MODEL, VLM_URL

MANNEQUIN_PROMPT_HEAD = (
    "The first image shows a figure lying or sitting on the ground; the second "
    "image is a close-up of its head. Is the figure a mannequin (a plastic or "
    "rubber dummy, such as a medical training manikin) or a real living human? "
    "Answer with exactly one word: mannequin or human.")
MANNEQUIN_PROMPT_BODY = (
    "Look at the main figure in this image. Is it a mannequin (a display dummy) "
    "or a real living human? Answer with exactly one word: mannequin or human.")

POSTURE_PROMPT = (
    "Is there a person or a mannequin in this image? If there is, which ONE word best "
    "describes the position of its body?\n"
    "standing - upright on the feet, or walking\n"
    "sitting - the upper body is raised: upright, leaning back on the hands, or propped "
    "against something; the legs may be bent or stretched out flat in front\n"
    "lying - the body, including the head and shoulders, rests on the ground or another "
    "supporting surface, on the back, front, or side. The arms and hands are not prominently "
    "tucked inward in a compact, protective, or fetal-like posture.\n"
    "tripod - sitting, kneeling or standing, bent forward with the hands or elbows braced "
    "on the knees or thighs to hold the upper body up\n"
    "all_fours - on hands and knees\n"
    "curled - the body is folded inward into a compact, hunched, or fetal-like position. "
    "The arms are bent and pulled toward the chest, abdomen, or face, with the hands or "
    "forearms tucked against the body or folded across it. This includes lying on the side "
    "with bent knees and arms tightly drawn inward, or sitting or kneeling hunched over with "
    "the hands pulled toward the chest. Classify as curled when this distinctive "
    "inward-tucked posture is visible, even if the person is lying down.\n"
    "none - no person or mannequin is visible\n"
    "Answer with exactly one word: standing, sitting, lying, tripod, all_fours, curled "
    "or none.")
POSTURE_WORDS = ("standing", "sitting", "lying", "tripod", "all_fours", "curled", "none")

BLOOD_PROMPT = """You are a triage assistant. The image comes from a ground robot's camera at a mass-casualty exercise and shows one casualty. Your ONLY task is to assess BLOOD on and around the casualty.

BLOOD is red, dark red or maroon liquid or stains (brownish-red when dried): soaked into clothing, smeared on skin, dripping, or pooled on the ground next to the body. Fake (theatrical) blood counts as blood.

NOT blood:
- Shadows and dirt: grey, black, brown or dark green, with no red hue.
- Red clothing, straps, tags, bags or equipment: uniform colour, clean edges, fabric or plastic texture.
- Burns, bruises, rashes or wound make-up without liquid blood: reddened, blistered, charred or discoloured skin is a burn, not bleeding.

Body regions: head (including neck), torso front, torso back, left arm, right arm, left leg, right leg.

Respond with ONLY this JSON object, no other text:
{"observations": "<1-2 sentences on any red regions and why they are or are not blood>", "blood_regions": [<body regions with blood on clothes or skin, [] if none>], "pooling": <true if blood is pooled on the ground or is actively oozing, spurting or dripping; otherwise false>}"""


# --------------------------------------------------------------------- crops
def _crop(frame, box, margin, max_side):
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = box
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    c = frame[int(max(0, y0 - my)):int(min(H, y1 + my)),
              int(max(0, x0 - mx)):int(min(W, x1 + mx))]
    img = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    img.thumbnail((max_side, max_side))
    return img


def body_crop(frame, person):
    return _crop(frame, person.box, 0.04, 768)


def posture_crop(frame, person):
    """The margin shows the ground and whatever the casualty leans on."""
    return _crop(frame, person.box, 0.30, 768)


def blood_crop(frame, person):
    """Wider than the body: pooled blood lies on the ground beside it."""
    return _crop(frame, person.box, 0.30, 1024)


def head_crop(frame, person):
    kp = person.kp
    head = [i for i in range(5) if kp[i, 2] >= KP_CONF]       # nose, eyes, ears
    if not head:
        return None
    cx, cy = kp[head, 0].mean(), kp[head, 1].mean()
    sho_w = (np.linalg.norm(kp[5, :2] - kp[6, :2])
             if min(kp[5, 2], kp[6, 2]) >= KP_CONF else 0.0)
    torso = (np.linalg.norm((kp[5, :2] + kp[6, :2]) / 2 - (kp[11, :2] + kp[12, :2]) / 2)
             if min(kp[[5, 6, 11, 12], 2]) >= KP_CONF else 0.0)
    half = max(0.9 * sho_w, 0.45 * torso, 40.0)
    return _crop(frame, (cx - half, cy - half, cx + half, cy + half), 0.0, 448)


# -------------------------------------------------------------------- parsing
REGIONS = ("head", "torso_front", "torso_back", "arm_left", "arm_right",
           "leg_left", "leg_right")


def _region(name):
    """Free-text body part -> one of DARPA's 7 regions (None if unknown)."""
    n = str(name).lower()
    side = "left" if "left" in n else "right" if "right" in n else None
    if any(w in n for w in ("head", "neck", "face", "scalp", "throat")):
        return "head"
    if "back" in n:
        return "torso_back"
    if any(w in n for w in ("torso", "chest", "abdomen", "stomach", "belly", "trunk",
                            "hip", "shoulder", "groin", "pelvis")):
        return "torso_front"
    for part, words in (("arm", ("arm", "hand", "wrist", "elbow", "finger")),
                        ("leg", ("leg", "thigh", "knee", "foot", "feet", "ankle", "shin", "calf"))):
        if any(w in n for w in words):
            return f"{part}_{side}" if side else part     # side unknown: still one region
    return None


def parse_posture(text):
    """The first posture word in a reply; "none" if it says nobody is there,
    "unknown" if it names none of the words. "walking" is standing (the prompt
    offers it under standing; DARPA: ambulatory = standing or walking)."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).lower()
    t = t.replace("-", "_").replace("all fours", "all_fours")
    t = re.sub(r"\bwalking\b", "standing", t)
    hits = [(m.start(), w) for w in POSTURE_WORDS
            for m in [re.search(rf"\b{w}\b", t)] if m]
    return min(hits)[1] if hits else "unknown"


def parse_json(text):
    """First JSON object in a reply (fenced or bare), or None."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    blob = m.group(1) if m else None
    if blob is None and (start := text.find("{")) >= 0:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                blob = text[start:i + 1]
                break
    try:
        return json.loads(blob) if blob else None
    except json.JSONDecodeError:
        return None


def _blood_result(reply):
    """The blood dict for the VLM's JSON reply (unreadable counts as no blood)."""
    d = parse_json(reply)
    if d is None:
        # Unreadable: count as no blood, but say so in the evidence.
        return {"regions": [], "pooling": False, "any": False, "severe": False,
                "parse_ok": False, "raw": reply[:500]}
    regions = sorted({r for r in map(_region, d.get("blood_regions") or []) if r})
    pooling = d.get("pooling") is True or str(d.get("pooling")).lower() == "true"
    return {"regions": regions, "pooling": pooling,
            "any": bool(regions) or pooling,
            "severe": pooling or len(regions) >= SEVERE_MIN_REGIONS,
            "observations": d.get("observations"), "parse_ok": True}


# ---------------------------------------------------------------------- model
class MlxVLM:
    """Apple silicon: mlx-vlm in this process."""

    def __init__(self, model=VLM_MODEL):
        import mlx.core as mx
        from mlx_vlm import load
        self._mx = mx
        self.model, self.processor = load(model)
        tok = self.processor.tokenizer
        self._mann = self._first_tokens(tok, ("mannequin", "dummy"))
        self._human = self._first_tokens(tok, ("human", "person"))

    def _first_tokens(self, tok, words):
        ids = set()
        for w in words:
            for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
                enc = tok.encode(v, add_special_tokens=False)
                if enc:
                    ids.add(enc[0])
        return self._mx.array(sorted(ids))

    def _prompt(self, text, n_images):
        from mlx_vlm.prompt_utils import apply_chat_template
        return apply_chat_template(self.processor, self.model.config, text, num_images=n_images)

    def posture(self, img):
        """(word from POSTURE_WORDS or "unknown", raw reply) for posture_crop()."""
        from mlx_vlm import generate
        reply = generate(self.model, self.processor, self._prompt(POSTURE_PROMPT, 1),
                         image=[img], max_tokens=8, temperature=0.0, verbose=False).text
        return parse_posture(reply), reply.strip()

    def p_mannequin(self, body, head=None):
        from mlx_vlm import stream_generate
        imgs = [body] if head is None else [body, head]
        text = MANNEQUIN_PROMPT_BODY if head is None else MANNEQUIN_PROMPT_HEAD
        lp = None
        for r in stream_generate(self.model, self.processor, self._prompt(text, len(imgs)),
                                 image=imgs, max_tokens=1, temperature=0.0):
            if r.logprobs is not None:
                lp = r.logprobs.reshape(-1)
                break
        if lp is None:
            return 0.5
        pm = float(self._mx.exp(lp[self._mann]).sum())
        ph = float(self._mx.exp(lp[self._human]).sum())
        return pm / (pm + ph) if pm + ph > 0 else 0.5

    def blood(self, img):
        from mlx_vlm import generate
        reply = generate(self.model, self.processor, self._prompt(BLOOD_PROMPT, 1),
                         image=[img], max_tokens=256, temperature=0.0, verbose=False).text
        return _blood_result(reply)


class LlamaVLM:
    """Jetson / any CUDA box: the same Qwen3.5-4B as a GGUF behind llama.cpp's
    llama-server (scripts/vlm_server.sh), over its OpenAI-style HTTP API. The
    server keeps the model resident, so the pipeline starts in seconds.
    P(mannequin) comes from the logprobs of the first answer token, as in MlxVLM."""

    def __init__(self, url=VLM_URL):
        self.url = url.rstrip("/")
        self._post("/tokenize", {"content": "x"})        # fails early if the server is down
        self._mann = self._first_pieces(("mannequin", "dummy"))
        self._human = self._first_pieces(("human", "person"))

    def _post(self, path, body, timeout=120):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _first_pieces(self, words):
        """The text of the first token of each spelling, as the server detokenizes it."""
        pieces = set()
        for w in words:
            for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
                toks = self._post("/tokenize", {"content": v, "add_special": False,
                                                "with_pieces": True})["tokens"]
                if toks:
                    pieces.add(toks[0]["piece"] if isinstance(toks[0], dict) else None)
        pieces.discard(None)
        return pieces

    def _chat(self, text, imgs, max_tokens, **extra):
        content = []
        for im in imgs:
            buf = io.BytesIO()
            im.save(buf, "PNG")
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
        content.append({"type": "text", "text": text})
        return self._post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}, **extra})

    def posture(self, img):
        reply = self._chat(POSTURE_PROMPT, [img], 8)["choices"][0]["message"]["content"]
        return parse_posture(reply), reply.strip()

    def p_mannequin(self, body, head=None):
        imgs = [body] if head is None else [body, head]
        text = MANNEQUIN_PROMPT_BODY if head is None else MANNEQUIN_PROMPT_HEAD
        r = self._chat(text, imgs, 1, logprobs=True, top_logprobs=20)
        try:
            top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError):
            return 0.5
        pm = sum(math.exp(t["logprob"]) for t in top if t["token"] in self._mann)
        ph = sum(math.exp(t["logprob"]) for t in top if t["token"] in self._human)
        return pm / (pm + ph) if pm + ph > 0 else 0.5

    def blood(self, img):
        reply = self._chat(BLOOD_PROMPT, [img], 256)["choices"][0]["message"]["content"]
        return _blood_result(reply)


def VLM():
    """The VLM for this machine: VLM_BACKEND "mlx", "llama", or "auto" (MLX if installed)."""
    backend = VLM_BACKEND
    if backend == "auto":
        try:
            import mlx.core  # noqa: F401
            backend = "mlx"
        except ImportError:
            backend = "llama"
    return MlxVLM() if backend == "mlx" else LlamaVLM()

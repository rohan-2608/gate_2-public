"""A/B the blood prompt's answer length against a running llama-server (bench only, nothing in pipeline/ imports it).

    python scripts/blood_prompt_ab.py CROP_DIR

A = the prompt as it is (a 1-2 sentence "observations" first, then the regions);
B = the same with the sentence cut to 12 words; C = no "observations" at all.
Per crop: the regions / pooling each variant returns and how long it took; at the end, how often B and C agree with A."""
import argparse
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import vlm as V  # noqa: E402

OBS = '"observations": "<1-2 sentences on any red regions and why they are or are not blood>", '
VARIANTS = {"A": (V.BLOOD_PROMPT, 256),
            "B": (V.BLOOD_PROMPT.replace(OBS, '"observations": "<at most 12 words on any red regions>", '), 96),
            "C": (V.BLOOD_PROMPT.replace(OBS, ""), 64)}
assert all(VARIANTS[k][0] != V.BLOOD_PROMPT for k in "BC")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crops")
    a = ap.parse_args()
    m = V.LlamaVLM()
    m._chat(V.POSTURE_PROMPT, [Image.new("RGB", (64, 64))], 1)                       # warm-up
    agree, secs, rows = {"B": 0, "C": 0}, {k: [] for k in VARIANTS}, 0
    for f in sorted(Path(a.crops).glob("*.jpg")):
        img, out = Image.open(f).convert("RGB"), {}
        for k, (text, mx) in VARIANTS.items():
            t = time.monotonic()
            r = V._blood_result(m._chat(text, [img], mx)["choices"][0]["message"]["content"])
            secs[k].append(time.monotonic() - t)
            out[k] = (tuple(r["regions"]), r["pooling"], r["parse_ok"])
        rows += 1
        for k in "BC":
            agree[k] += out[k][:2] == out["A"][:2]
        flag = "" if out["B"][:2] == out["A"][:2] == out["C"][:2] else "   <-- differs"
        print(f"{f.name[:44]:44} A {out['A'][0]} pool={out['A'][1]} | B {out['B'][0]} pool={out['B'][1]} | C {out['C'][0]} pool={out['C'][1]}{flag}", flush=True)
    for k in VARIANTS:
        print(f"{k}: mean {sum(secs[k]) / len(secs[k]):.2f} s per call")
    print(f"agreement with A over {rows} crops: B {agree['B']}, C {agree['C']}")

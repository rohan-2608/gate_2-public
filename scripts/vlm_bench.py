"""Time the three VLM call types (posture, mannequin, blood) against a running llama-server: one after another,
and all at once, with the instruction text before or after the image, with and without a fixed slot per call type.

    python scripts/vlm_bench.py IMAGE_DIR [--rounds 6]

IMAGE_DIR holds posture_N.jpg, mann_N_body.jpg, mann_N_head.jpg, blood_N.jpg (different images per round, so only the
instruction text can be served from the KV cache). Bench only: nothing in pipeline/ imports it. The server's
-np / -c are set by whoever started it; run it once per setting."""
import argparse
import base64
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.vlm import BLOOD_PROMPT, MANNEQUIN_PROMPT_HEAD, POSTURE_PROMPT  # noqa: E402

URL = "http://127.0.0.1:8080"


def b64(p):
    return "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode()


def call(kind, text, imgs, max_tokens, text_first, slot, extra=None):
    """-> (seconds, prompt tokens, tokens served from the cache)."""
    parts = [{"type": "image_url", "image_url": {"url": b64(p)}} for p in imgs]
    parts = [{"type": "text", "text": text}] + parts if text_first else parts + [{"type": "text", "text": text}]
    body = {"messages": [{"role": "user", "content": parts}], "max_tokens": max_tokens, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True, **(extra or {})}
    if slot is not None:
        body["id_slot"] = slot
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.load(r)
    tm = d.get("timings", {})
    return time.monotonic() - t, tm.get("prompt_n"), tm.get("cache_n")


def specs(d, i, text_first, use_slots):
    return {"posture": (POSTURE_PROMPT, [d / f"posture_{i}.jpg"], 8, None, 0),
            "mannequin": (MANNEQUIN_PROMPT_HEAD, [d / f"mann_{i}_body.jpg", d / f"mann_{i}_head.jpg"], 1,
                          {"logprobs": True, "top_logprobs": 20}, 1),
            "blood": (BLOOD_PROMPT, [d / f"blood_{i}.jpg"], 256, None, 2)}


def run(d, rounds, text_first, use_slots):
    seq = {k: [] for k in ("posture", "mannequin", "blood")}
    cache = {k: [] for k in seq}
    seq_total, par_total, par_each, par3 = [], [], {k: [] for k in seq}, []
    for i in range(rounds):                                     # one after another
        t = time.monotonic()
        for k, (text, imgs, mx, ex, slot) in specs(d, i, text_first, use_slots).items():
            s, pn, cn = call(k, text, imgs, mx, text_first, slot if use_slots else None, ex)
            seq[k].append(s); cache[k].append(cn or 0)
        seq_total.append(time.monotonic() - t)
    for i in range(rounds):                                     # all three at once
        res, th = {}, []
        sp = specs(d, (i + 3) % rounds, text_first, use_slots)
        def go(k):
            text, imgs, mx, ex, slot = sp[k]
            res[k] = call(k, text, imgs, mx, text_first, slot if use_slots else None, ex)
        t = time.monotonic()
        for k in sp:
            th.append(threading.Thread(target=go, args=(k,))); th[-1].start()
        for x in th:
            x.join()
        par_total.append(time.monotonic() - t)
        for k in sp:
            par_each[k].append(res[k][0])
    for i in range(rounds):                                     # three posture reads at once
        res, th = [], []
        t = time.monotonic()
        for j in range(3):
            def go(j=j):
                res.append(call("posture", POSTURE_PROMPT, [d / f"posture_{(i + j) % rounds}.jpg"], 8, text_first,
                                0 if use_slots else None))
            th.append(threading.Thread(target=go)); th[-1].start()
        for x in th:
            x.join()
        par3.append(time.monotonic() - t)
    m = statistics.median
    print(f"  one after another: posture {m(seq['posture']):.2f} s, mannequin {m(seq['mannequin']):.2f} s, "
          f"blood {m(seq['blood']):.2f} s, all three {m(seq_total):.2f} s")
    print(f"  cached prompt tokens (median): posture {m(cache['posture']):.0f}, mannequin {m(cache['mannequin']):.0f}, blood {m(cache['blood']):.0f}")
    print(f"  all three at once: wall {m(par_total):.2f} s (each: posture {m(par_each['posture']):.2f}, "
          f"mannequin {m(par_each['mannequin']):.2f}, blood {m(par_each['blood']):.2f})")
    print(f"  three posture reads at once: wall {m(par3):.2f} s (one alone {m(seq['posture']):.2f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--np", type=int, default=1, help="how many slots the server was started with (-np)")
    a = ap.parse_args()
    d = Path(a.images)
    call("posture", POSTURE_PROMPT, [d / "posture_0.jpg"], 8, False, None)       # warm-up, not timed
    for text_first, use_slots in ((False, False), (True, False), (True, True))[:3 if a.np >= 3 else 2]:
        print(f"text {'first' if text_first else 'after the image'}, {'one slot per call type' if use_slots else 'server picks the slot'}:")
        run(d, a.rounds, text_first, use_slots)

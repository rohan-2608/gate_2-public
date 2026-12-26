"""Cache N_FRAMES evenly spaced frames per video (3%-97% of what decodes).

    model_eval/.venv/bin/python model_eval/sample_frames.py [--set test|val]
"""
import argparse
import json

import cv2

from common import CACHE, N_FRAMES, SETS, decodable_frames, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=list(SETS))
    a = ap.parse_args()
    out = CACHE / SETS[a.set][1]
    index = {}
    for r in labels(a.set):
        n = decodable_frames(r["path"])
        c = cv2.VideoCapture(str(r["path"]))
        fps = c.get(cv2.CAP_PROP_FPS)
        d = out / r["stem"]
        d.mkdir(parents=True, exist_ok=True)
        items = []
        for k in range(N_FRAMES):
            i = int(round((0.03 + 0.94 * k / (N_FRAMES - 1)) * (n - 1)))
            c.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = c.read()
            if not ok:
                continue
            p = d / f"f{k:02d}_{i / fps:07.2f}s.jpg"
            cv2.imwrite(str(p), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            items.append((k, round(i / fps, 2), str(p)))
        index[r["stem"]] = items
        print(f"{r['stem']:22s} {len(items)} frames  ({n} decodable)")
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()

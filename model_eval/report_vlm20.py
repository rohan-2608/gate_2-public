"""Per-video table for the 20-clip VLM posture test.

    model_eval/.venv/bin/python model_eval/report_vlm20.py

Reads results/pose_frames_vlm20.csv (eval_pose.py --set vlm20) and
results/vlm20_controls.csv (vlm_controls.py); writes results/vlm20_pose.md.
A clip's answer is the pipeline's own vote (plurality over its 10 frames,
ties to the more urgent posture).
"""
import csv
from collections import Counter, defaultdict

import numpy as np

from common import RESULTS, labels, vote

MODELS = {"qwen3.5-4b": ("Qwen crop", "crop"),
          "qwen3.5-4b-frame": ("Qwen whole frame", "frame"),
          "qwen3.5-4b-none": ("Qwen crop, + none", "crop+none"),
          "qwen3.5-4b-frame-none": ("Qwen whole frame, + none", "frame+none"),
          "qwen3.5-4b-pipeline": ("Qwen crop, pipeline prompt", "pipeline"),
          "yolo26n": ("yolo26n (pipeline)", "yolo26n")}
NO_ANSWER = {"no-person", "unknown"}
PREDS = ["standing", "sitting", "lying", "tripod", "all_fours", "no person"]


def answer(p):
    return "no person" if p in NO_ANSWER else p


def counts_str(c):
    return ", ".join(f"{k} ×{v}" for k, v in c.most_common())


def rescore_pipeline(rows, gt):
    """The pipeline prompt's saved replies, re-read with the pipeline's CURRENT
    parser (as report.py re-scores keypoints with the current rules)."""
    from pipeline.vlm import parse_posture
    for r in rows:
        if r["model"] == "qwen3.5-4b-pipeline":
            w = parse_posture(r["raw"])
            r["pred"] = "no-person" if w == "none" else w
            r["correct"] = str(int(r["pred"] in gt[r["video"]]["ok"]))


def test_set_section():
    """The same comparison on the 25 harder test clips (results/pose_frames.csv)."""
    from report import rescore_rows
    path = RESULTS / "pose_frames.csv"
    want = ("qwen3.5-4b", "qwen3.5-4b-pipeline", "yolo26n")
    rows = [r for r in csv.DictReader(open(path)) if r["model"] in want] if path.exists() else []
    models = [m for m in want if any(r["model"] == m for r in rows)]
    if "qwen3.5-4b-pipeline" not in models:
        return []
    gt = {r["stem"]: r for r in labels("test")}
    rescore_rows(rows, gt)                       # yolo26n: current posture rules
    rescore_pipeline(rows, gt)
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["video"])].append(r)
    out = ["", "## The 25 test clips (`~/testing_videos`)", "",
           "Harder footage: DTC field clips with distant casualties, long-sitting people, "
           "mannequins propped against cars, bystanders. yolo26n's posture rules were "
           "tuned on these clips, so its score here is optimistic.", "",
           "| Model | Frames right | Clips right (vote) |", "|---|---|---|"]
    per_clip = {}
    for m in models:
        f_ok = sum(int(r["correct"]) for r in rows if r["model"] == m)
        f_n = sum(1 for r in rows if r["model"] == m)
        c_ok = 0
        for stem in gt:
            rs = by[(m, stem)]
            v = vote([r["pred"] for r in rs if r["pred"] not in NO_ANSWER])[0]
            v = "no person" if v == "unknown" else v
            c_ok += v in gt[stem]["ok"]
            per_clip[(m, stem)] = (sum(int(r["correct"]) for r in rs), len(rs), v,
                                   v in gt[stem]["ok"],
                                   Counter(answer(r["pred"]) for r in rs if not int(r["correct"])))
        out.append(f"| {MODELS[m][0]} | {f_ok}/{f_n} ({100 * f_ok / f_n:.1f}%) | {c_ok}/{len(gt)} |")
    out += ["", "Clips where any of them missed a frame:", "",
            "| Video | Truth | " + " | ".join(MODELS[m][0] for m in models) + " | Wrong frames |",
            "|" + "---|" * (len(models) + 3)]
    for stem in gt:
        if all(per_clip[(m, stem)][0] == per_clip[(m, stem)][1] for m in models):
            continue
        cells, wrongs = [], []
        for m in models:
            right, n, v, ok, wrong = per_clip[(m, stem)]
            cells.append(f"{right}/{n} → {v} {'✓' if ok else '✗'}")
            if wrong:
                wrongs.append(f"{MODELS[m][1]}: {counts_str(wrong)}")
        truth = gt[stem]["posture"] + (f" (or {', '.join(sorted(gt[stem]['ok'] - {gt[stem]['posture']}))})"
                                       if len(gt[stem]["ok"]) > 1 else "")
        out.append(f"| {stem} | {truth} | " + " | ".join(cells) + " | " + "; ".join(wrongs) + " |")
    return out


def tracked_section():
    """Only the frames where yolo26n tracks the casualty - the only frames the
    pipeline shows the VLM (with no target the pipeline makes no report)."""
    from report import rescore_rows
    want = ("qwen3.5-4b-pipeline", "yolo26n")
    out = ["", "## What the pipeline sees: frames where yolo26n tracks the casualty", "",
           "In the pipeline YOLO finds and tracks the casualty and the VLM reads its crop, "
           "so a frame without a YOLO target never reaches the VLM (P3D2_GA32_S1: no report "
           "either way).", "",
           "| Set | Posture from | Tracked frames right | Clips right (vote) |", "|---|---|---|---|"]
    for which, name in (("vlm20", "pose_frames_vlm20.csv"), ("test", "pose_frames.csv")):
        if not (RESULTS / name).exists():
            continue
        gt = {r["stem"]: r for r in labels(which)}
        rows = [r for r in csv.DictReader(open(RESULTS / name)) if r["model"] in want]
        if not any(r["model"] == want[0] for r in rows):
            continue
        rescore_rows(rows, gt)
        rescore_pipeline(rows, gt)
        seen = {(r["video"], r["k"]) for r in rows if r["model"] == "yolo26n" and r["pred"] != "no-person"}
        for m in want:
            rs = [r for r in rows if r["model"] == m and (r["video"], r["k"]) in seen]
            by = defaultdict(list)
            for r in rs:
                by[r["video"]].append(r["pred"])
            clips = [c for c in gt if by[c]]
            ok = sum(vote([q for q in by[c] if q not in NO_ANSWER])[0] in gt[c]["ok"] for c in clips)
            f = sum(int(r["correct"]) for r in rs)
            label = "VLM (pipeline prompt)" if m != "yolo26n" else "YOLO keypoint rules"
            out.append(f"| {'20 clips' if which == 'vlm20' else '25 test clips'} | {label} | "
                       f"{f}/{len(rs)} ({100 * f / len(rs):.1f}%) | {ok}/{len(clips)} |")
    return out


def main():
    rows = list(csv.DictReader(open(RESULTS / "pose_frames_vlm20.csv")))
    gt = {r["stem"]: r for r in labels("vlm20")}
    rescore_pipeline(rows, gt)
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["video"])].append(r)
    models = [m for m in MODELS if any(k[0] == m for k in by)]

    out = ["# Qwen3.5-4B as a posture model: 20 clips", "",
           "The pipeline's VLM (mlx-community/Qwen3.5-4B-MLX-4bit) asked for the posture "
           "in one word, on 10 evenly spaced frames of each clip.", "",
           "- **crop**: the casualty the pipeline would pick (yolo26n box + 30% margin; "
           "the whole frame when yolo26n finds nobody), 768 px.",
           "- **whole frame**: the VLM alone, no detector, 1024 px.",
           "- **+ none**: same, but the question opens neutrally and offers "
           "\"none - no person is visible\" (scored wrong if given).",
           "- **yolo26n**: the pipeline's current pose model + posture rules, for reference.",
           "", "Cell = frames right / 10 → the clip's vote. "
           "Clips 1–16 are the held-out set; 17–20 are new.", ""]

    head = ["#", "Video", "Truth"] + [MODELS[m][0] for m in models] + ["Wrong frames"]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tot = {m: [0, 0, 0] for m in models}            # frames right, frames, clips right
    for i, stem in enumerate(gt, 1):
        cells = [str(i), stem, gt[stem]["posture"]]
        wrongs = []
        for m in models:
            rs = by[(m, stem)]
            right = sum(int(r["correct"]) for r in rs)
            v = vote([r["pred"] for r in rs if r["pred"] not in NO_ANSWER])[0]
            v = "no person" if v == "unknown" else v
            ok = v in gt[stem]["ok"]
            tot[m][0] += right
            tot[m][1] += len(rs)
            tot[m][2] += ok
            cells.append(f"{right}/{len(rs)} → {v} {'✓' if ok else '✗'}")
            wrong = Counter(answer(r["pred"]) for r in rs if not int(r["correct"]))
            if wrong:
                wrongs.append(f"{MODELS[m][1]}: {counts_str(wrong)}")
        cells.append("; ".join(wrongs) or "–")
        out.append("| " + " | ".join(cells) + " |")

    out += ["", "## Summary", "",
            "| Model | Frames right | Clips right (vote) | Sitting frames | Lying frames "
            "| Standing frames | Median time / frame |",
            "|---|---|---|---|---|---|---|"]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        per = {}
        for p in ("sitting", "lying", "standing"):
            sub = [r for r in rs if r["gt"] == p]
            per[p] = f"{sum(int(r['correct']) for r in sub)}/{len(sub)}"
        ms = np.median([float(r["ms"]) for r in rs[1:]])   # first call includes warm-up
        f_ok, f_n, c_ok = tot[m]
        out.append(f"| {MODELS[m][0]} | {f_ok}/{f_n} ({100 * f_ok / f_n:.1f}%) | {c_ok}/{len(gt)} | "
                   f"{per['sitting']} | {per['lying']} | {per['standing']} | {ms:,.0f} ms |")

    for m in models:
        if not m.startswith("qwen"):
            continue
        out += ["", f"### {MODELS[m][0]}: truth (rows) × answer (columns), frames", "",
                "| Truth | " + " | ".join(PREDS) + " |", "|" + "---|" * (len(PREDS) + 1)]
        for p in ("sitting", "lying", "standing"):
            c = Counter(answer(r["pred"]) for r in rows if r["model"] == m and r["gt"] == p)
            out.append(f"| {p} | " + " | ".join(str(c.get(q, 0) or "·") for q in PREDS) + " |")

    nobody = Counter(r["video"] for r in rows if r["model"] == "yolo26n" and r["pred"] == "no-person")
    if nobody:
        out += ["", f"yolo26n found nobody in {sum(nobody.values())} frames "
                f"({counts_str(nobody)}); on those frames the crop variants saw the whole frame."]

    out += test_set_section()
    out += tracked_section()

    ctl_path = RESULTS / "vlm20_controls.csv"
    if ctl_path.exists():
        ctl = list(csv.DictReader(open(ctl_path)))
        out += ["", "## Control: images with nobody in them", "",
                "Person-free ground cut from 6 of the clips (a strip beside the casualty and "
                "its centre square: 12 images), plus every P3D2_GA32_S1 frame "
                "(`vlm_controls.py`).", "",
                "| Images | Question | Answers |", "|---|---|---|"]
        groups = defaultdict(Counter)
        for r in ctl:
            kind = "empty ground" if r["kind"].startswith("empty") else r["kind"]
            groups[(kind, r["prompt"])][r["answer"]] += 1
        names = {"posture": "posture (as above, no way to say nobody)",
                 "posture_none": "posture + none", "posture_pipeline": "pipeline prompt",
                 "person": "is there a person? yes/no"}
        for (kind, prompt), c in groups.items():
            out.append(f"| {kind} ({sum(c.values())}) | {names[prompt]} | {counts_str(c)} |")
    text = "\n".join(out) + "\n"
    (RESULTS / "vlm20_pose.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

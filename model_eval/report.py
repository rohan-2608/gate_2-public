"""Build results/tables.md from the three result CSVs.

    model_eval/.venv/bin/python model_eval/report.py
"""
import csv
import json
from collections import Counter, defaultdict

import numpy as np

from common import RESULTS, Person, classify, labels, vote

SHORT = {"P2D2_G1_": ""}


def short(stem):
    for a, b in SHORT.items():
        stem = stem.replace(a, b)
    return stem


def read(name):
    p = RESULTS / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def auc(pos, neg):
    """P(score of a random alive > a random dead), ties count half."""
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def best_threshold(xs, ys):
    """(threshold, accuracy) maximising accuracy of 'alive if score >= t'."""
    cands = sorted(set(xs))
    cands = [cands[0] - 1] + [(a + b) / 2 for a, b in zip(cands, cands[1:])] + [cands[-1] + 1]
    best = max(cands, key=lambda t: sum((x >= t) == y for x, y in zip(xs, ys)))
    return best, sum((x >= best) == y for x, y in zip(xs, ys)) / len(xs)


def loo_accuracy(xs, ys):
    """Threshold fitted on the other videos, applied to the held-out one."""
    ok = 0
    for i in range(len(xs)):
        t, _ = best_threshold(xs[:i] + xs[i + 1:], ys[:i] + ys[i + 1:])
        ok += (xs[i] >= t) == ys[i]
    return ok / len(xs)


def pose_tables(gt, out):
    rows = read("pose_frames.csv")
    if not rows:
        return
    rescore_rows(rows, gt)
    models = list(dict.fromkeys(r["model"] for r in rows))
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["video"])].append(r)
    out.append("## Pose models - posture of the casualty\n")
    out.append("Each keypoint model's output goes through the pipeline's own target "
               "choice and posture rules; `qwen3.5-4b` is asked for the posture directly. "
               "10 frames per video; `frames` = frames correct out of 250; `videos` = "
               "videos whose 10-frame vote is correct (the pipeline votes the same way); "
               "`no person` = frames where the model found nobody; `ms` = median per "
               "frame on this Mac (CPU for YOLO/RTM/MediaPipe, MPS for ViTPose, MLX for Qwen).\n")
    hdr = ["model", "frames", "videos", "sitting", "lying", "standing", "no person", "ms"]
    out.append("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    summary = []
    for m in models:
        mr = [r for r in rows if r["model"] == m]
        fr = sum(int(r["correct"]) for r in mr)
        vids = 0
        cls = Counter()
        tot = Counter()
        for stem, g in gt.items():
            rr = by[(m, stem)]
            v = vote([r["pred"] for r in rr if r["pred"] != "no-person"])[0]
            vids += v in g["ok"]
            for r in rr:
                tot[g["posture"]] += 1
                cls[g["posture"]] += int(r["correct"])
        nop = sum(r["pred"] in ("no-person", "unknown") for r in mr)
        ms = np.median([float(r["ms"]) for r in mr[1:]]) if len(mr) > 1 else float("nan")
        summary.append((m, fr, vids))
        out.append(f"| {m} | {fr}/{len(mr)} ({100 * fr / len(mr):.0f}%) | {vids}/{len(gt)} | "
                   + " | ".join(f"{cls[c]}/{tot[c]}" for c in ("sitting", "lying", "standing"))
                   + f" | {nop} | {ms:.0f} |")
    out.append("")
    # per video, frames correct out of 10, split in two tables to keep them readable
    groups = [[m for m in models if m.startswith("yolo")], [m for m in models if not m.startswith("yolo")]]
    for title, ms_ in zip(("YOLO family", "Other models"), groups):
        if not ms_:
            continue
        out.append(f"### Per video, frames correct out of 10 - {title}\n")
        hdr = ["video", "label", "truth"] + ms_
        out.append("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
        for stem, g in gt.items():
            cells = []
            for m in ms_:
                rr = by[(m, stem)]
                n = sum(int(r["correct"]) for r in rr)
                wrong = Counter(r["pred"] for r in rr if not int(r["correct"]))
                tag = "" if not wrong else " (" + ",".join(f"{k[:5]}{v}" for k, v in wrong.most_common(2)) + ")"
                cells.append(f"{n}{tag}")
            truth = g["posture"] + ("/" + "/".join(sorted(g["ok"] - {g["posture"]})) if len(g["ok"]) > 1 else "")
            out.append(f"| {short(stem)} | {g['label'][:3]} | {truth} | " + " | ".join(cells) + " |")
        out.append("\nIn brackets: the wrong answers and how often (first 5 letters).\n")
    pose_val_table(out)


def rescore_rows(rows, gt):
    """Re-score keypoint models with the pipeline's CURRENT posture rules."""
    for r in rows:
        if r.get("kp"):
            p = Person(np.array(json.loads(r["box"])), 0.0, np.array(json.loads(r["kp"])))
            r["pred"] = classify(p)[0]
            r["correct"] = str(int(r["pred"] in gt[r["video"]]["ok"]))


def pose_val_table(out):
    rows = read("pose_frames_val.csv")
    if not rows:
        return
    gt = {r["stem"]: r for r in labels("val")}
    rescore_rows(rows, gt)
    out.append("### Held-out check: 16 earlier clips (`val_labels.csv`)\n")
    out.append("Never used to tune the posture rules; same rules, same models.\n")
    hdr = ["model", "frames", "videos", "most common mistakes"]
    out.append("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for m in dict.fromkeys(r["model"] for r in rows):
        mr = [r for r in rows if r["model"] == m]
        by = defaultdict(list)
        for r in mr:
            by[r["video"]].append(r["pred"])
        vids = sum(vote([p for p in by[s] if p != "no-person"])[0] in g["ok"] for s, g in gt.items())
        wrong = Counter(f"{r['video']}→{r['pred']}" for r in mr if not int(r["correct"]))
        out.append(f"| {m} | {sum(int(r['correct']) for r in mr)}/{len(mr)} | {vids}/{len(gt)} | "
                   + ", ".join(f"{k} ×{v}" for k, v in wrong.most_common(3)) + " |")
    out.append("")


def mannequin_tables(gt, out):
    rows = read("mannequin_frames.csv")
    if not rows:
        return
    methods = ["qwen_body_head", "qwen_body", "qwen_frame", "siglip2_zs", "siglip2_probe", "dinov2_probe"]
    out.append("## Mannequin vs human\n")
    out.append("P(mannequin) averaged over the video's 10 frames; the video is called a "
               "mannequin at >= 0.5. `qwen_body_head` is what the pipeline runs. Probes "
               "are trained on ~/mannequin-vs-human/sample_data (38 images), never on "
               "these videos.\n")
    by = defaultdict(list)
    for r in rows:
        by[r["video"]].append(r)
    hdr = ["video", "label"] + methods
    out.append("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    vid_ok, frame_ok, frame_n = Counter(), Counter(), Counter()
    for stem, g in gt.items():
        rr = by[stem]
        y = g["label"] == "mannequin"
        cells = []
        for m in methods:
            ps = [float(r[m]) for r in rr]
            p = float(np.mean(ps))
            ok = (p >= 0.5) == y
            vid_ok[m] += ok
            frame_ok[m] += sum((q >= 0.5) == y for q in ps)
            frame_n[m] += len(ps)
            cells.append(f"{p:.2f} {'✓' if ok else '✗'}")
        out.append(f"| {short(stem)} | {g['label']} | " + " | ".join(cells) + " |")
    out.append("| **videos correct** | | " + " | ".join(f"**{vid_ok[m]}/{len(gt)}**" for m in methods) + " |")
    out.append("| frames correct | | " + " | ".join(f"{frame_ok[m]}/{frame_n[m]}" for m in methods) + " |")
    ms = [float(r["qwen_ms"]) for r in rows]
    out.append(f"\nQwen body+head: median {np.median(ms):.0f} ms per frame.\n")


MOTION = ["fd", "farneback", "dis", "raft", "lk", "cotracker", "pose_kp", "chest", "chest_p90"]


def motion_scores(windows_csv, chest_csv):
    """{video: {method: [score per window]}}, {method: [seconds per window]}."""
    per = defaultdict(lambda: defaultdict(list))
    secs = defaultdict(list)
    for r in read(windows_csv):
        for m in MOTION[:-1]:
            if r.get(m) not in ("", None):
                per[r["video"]][m].append(float(r[m]))
            if r.get(f"{m}_s") not in ("", None):
                secs[m].append(float(r[f"{m}_s"]))
    for r in read(chest_csv):
        if r.get("motion_p90_px") not in ("", None):
            per[r["video"]]["chest_p90"].append(float(r["motion_p90_px"]))
    return per, secs


def motion_tables(gt, out):
    if not read("motion_windows.csv"):
        return
    methods = MOTION
    per, secs = motion_scores("motion_windows.csv", "chest_motion.csv")
    rows = read("motion_windows.csv")
    out.append("## Motion trackers - alive (human) vs dead (mannequin)\n")
    out.append("Score per video = mean over its (up to) two steadiest 8 s windows. Methods "
               "fd..cotracker: body motion / ground-ring motion after stabilising on the "
               "ring (1 = body moves like the ground). pose_kp: keypoint jitter / torso "
               "length. chest / chest_p90: the chest module's max-loading motion / "
               "90th-percentile block motion over the whole 8 s window, px (the pipeline now takes it per third of a 15 s window - see RESULTS.md). `-` = could not be measured.\n")
    hdr = ["video", "label", "posture"] + list(methods)
    out.append("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    posture = {}
    for r in rows:
        posture.setdefault(r["video"], r["posture"])
    for stem, g in gt.items():
        cells = [f"{np.mean(per[stem][m]):.3g}" if per[stem][m] else "-" for m in methods]
        out.append(f"| {short(stem)} | {g['label']} | {posture.get(stem, '')} | " + " | ".join(cells) + " |")
    out.append("")
    hdr = ["method", "videos scored", "AUC all", "AUC lying only", "best-threshold acc",
           "leave-one-out acc", "s per window"]
    out.append("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for m in methods:
        xs, ys, lx, ly = [], [], [], []
        for stem, g in gt.items():
            if not per[stem][m]:
                continue
            x, y = float(np.mean(per[stem][m])), g["label"] == "human"
            xs.append(x)
            ys.append(y)
            if g["posture"] == "lying":
                lx.append(x)
                ly.append(y)
        if len(set(ys)) < 2:
            out.append(f"| {m} | {len(xs)} | - | - | - | - | - |")
            continue
        t, acc = best_threshold(xs, ys)
        a_all = auc([x for x, y in zip(xs, ys) if y], [x for x, y in zip(xs, ys) if not y])
        a_ly = auc([x for x, y in zip(lx, ly) if y], [x for x, y in zip(lx, ly) if not y])
        sec = f"{np.median(secs[m]):.1f}" if secs[m] else "-"
        out.append(f"| {m} | {len(xs)}/{len(gt)} | {a_all:.2f} | {a_ly:.2f} | "
                   f"{acc:.0%} (t={t:.3g}) | {loo_accuracy(xs, ys):.0%} | {sec} |")
    out.append("\nAUC: chance 0.5, perfect 1.0. Leave-one-out: the threshold is fitted on "
               "the other videos and tested on the held-out one - the honest accuracy.\n")
    motion_subsets(gt, per, out)


def motion_subsets(gt, per, out):
    """The same scores split by camera, plus the held-out static lying humans."""
    lab = {s: g["label"] for s, g in gt.items()}
    static_m = [s for s in gt if s.startswith("P2D2") and lab[s] == "mannequin"]
    groups = [
        ("static camera: humans (all sit/stand) vs mannequins",
         [s for s in gt if s.startswith("P2D2") and lab[s] == "human"], static_m, per),
        ("handheld: lying humans vs mannequins",
         [s for s in gt if s.startswith("P1") and lab[s] == "human" and gt[s]["posture"] == "lying"],
         [s for s in gt if s.startswith("P1") and lab[s] == "mannequin"], per),
    ]
    vper, _ = motion_scores("motion_windows_val.csv", "chest_motion_val.csv")
    val_lying = [s for s in ("4", "normal_breathing", "VID20260526190343", "VID20260405164458",
                             "VID20260405164037", "akrd") if vper[s]]
    if val_lying:
        merged = defaultdict(lambda: defaultdict(list))
        for d in (per, vper):
            for v, ms in d.items():
                for m, xs in ms.items():
                    merged[v][m] = xs
        groups.append(("STATIC camera, LYING: held-out humans vs test mannequins",
                       val_lying, static_m, merged))
    out.append("### By camera — AUC (human scored above mannequin)\n")
    out.append("Most lying humans in the test set were filmed handheld and most mannequins "
               "on a static camera, so the overall AUC mixes camera motion into 'alive'. "
               "A parked rover is a static camera: the last row is the case that matters.\n")
    hdr = ["subset", "humans", "mannequins"] + MOTION
    out.append("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for name, hs, ms_, src in groups:
        cells = []
        for m in MOTION:
            hv = [np.mean(src[v][m]) for v in hs if src[v][m]]
            mv = [np.mean(src[v][m]) for v in ms_ if src[v][m]]
            cells.append(f"{auc(hv, mv):.2f}" if hv and mv else "-")
        out.append(f"| {name} | {len(hs)} | {len(ms_)} | " + " | ".join(cells) + " |")
    if val_lying:
        out.append("\nHeld-out static lying humans, per video:\n")
        out.append("| video | " + " | ".join(MOTION) + " |\n|" + "---|" * (len(MOTION) + 1))
        for v in val_lying:
            out.append(f"| {v} | " + " | ".join(
                f"{np.mean(vper[v][m]):.3g}" if vper[v][m] else "-" for m in MOTION) + " |")
    out.append("")


def main():
    gt = {r["stem"]: r for r in labels()}
    out = ["# Model comparison on ~/testing_videos\n",
           "Generated by `model_eval/report.py`. Ground truth: `model_eval/labels.csv` "
           "(human/mannequin from video_labels.csv; posture labelled by eye from the "
           "sampled frames).\n"]
    pose_tables(gt, out)
    mannequin_tables(gt, out)
    motion_tables(gt, out)
    (RESULTS / "tables.md").write_text("\n".join(out) + "\n")
    print(f"wrote {RESULTS / 'tables.md'}")


if __name__ == "__main__":
    main()

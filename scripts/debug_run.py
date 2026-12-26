"""Debug run: triage one or more clips and write a self-contained HTML bundle that shows what ran
when, what the VLM saw and said, and which decision each step led to.

    python scripts/debug_run.py CLIP [CLIP ...] --out ~/gate_2/work/debug_out/default [--audio self|FILE]
                                [--lying-blood severe] [--posture rules] [--realtime]

Per clip it writes <out>/<clip>/index.html (open it in any browser), trace.json, the VLM's input
crops and the clip itself (when under 60 MB), then refreshes <out>/index.html listing every clip.
The pipeline runs unmodified; this script only wraps it to record events.
"""
import argparse
import html
import json
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402

from pipeline import config as C  # noqa: E402
from pipeline import triage as T  # noqa: E402
from pipeline.feed import Feed  # noqa: E402
from pipeline.video_out import make_browser_playable  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import debug_chest  # noqa: E402
import debug_page_extra as X  # noqa: E402
from debug_mem import MemSampler  # noqa: E402
from pipeline.pose import PoseModel  # noqa: E402

STAGES = ("_posture", "_stand_watch", "_is_mannequin", "_blood", "_measure", "_audio", "_motion_fallback", "_life")
LABEL = {"_posture": "posture", "_stand_watch": "stand-up test", "_is_mannequin": "mannequin check",
         "_blood": "blood check", "_measure": "chest (wait + measure)", "_audio": "audio (humans)",
         "_motion_fallback": "RAFT body motion", "_life": "life cascade"}
SETTINGS = ("POSTURE_SOURCE", "VLM_BACKEND", "MANNEQUIN_P", "LYING_BLOOD", "SEVERE_MIN_REGIONS", "RESP_DISTRESS_BPM",
            "POSE_VLM_FRAMES", "CHEST_PROCESS", "CHEST_MOVING_PX", "CHEST_MIN_STAB_FIT", "CHEST_MAX_MOTION_PX", "LYING_MOVING_PX", "LYING_LEG_LOCK",
            "LYING_MIN_STAB_FIT", "LYING_MAX_MOTION_PX", "RAFT_MOVING", "MOTION_FALLBACK", "STAND_WAIT_S", "CHEST_WINDOW_S",
            "AUDIO_RD_SCORE", "AUDIO_RD_MIN_WINDOWS", "AUDIO_VOCAL_SCORE")


def make_realtime(g):
    """--realtime: a replay that keeps the live robot's TIMING (for comparing how long flows take; the
    verdict logic is untouched). A replay reads the file as fast as the models go, so the 8 s wait for the
    casualty would cost only compute and the VLM work would have nothing to hide behind. Here the prompt
    really takes 4.6 s (the speak command is `sleep 4.6`), the chest window is read at real speed, and the
    stand-up check waits until STAND_WAIT_S after the prompt ended."""
    orig_tap = Feed._file_tap

    def paced_tap(self, seconds, idx):
        t0 = t0w = None
        for t, f in orig_tap(self, seconds, idx):
            if t0 is None:
                t0, t0w = t, time.monotonic()
            time.sleep(max(0.0, (t - t0) - (time.monotonic() - t0w)))
            yield t, f
    Feed._file_tap = paced_tap
    real_stood = g._stood_vlm

    def stood(samples):                    # the check comes STAND_WAIT_S after the prompt ENDED (the watch thread)
        end = getattr(getattr(g, "_prompt", None), "_end", None)
        if end is not None:
            time.sleep(max(0.0, end + C.STAND_WAIT_S - time.monotonic()))
        return real_stood(samples)
    g._stood_vlm = stood
    g._debug_realtime = True


def run_clip(g, clip, out_root, audio, short_clip_under=22.0):
    stem = Path(clip).stem
    out = Path(out_root) / stem
    shutil.rmtree(out, ignore_errors=True)
    (out / "img").mkdir(parents=True)
    feed = Feed(str(clip))
    g.short_clip = feed.cap.get(cv2.CAP_PROP_FRAME_COUNT) / feed.fps < short_clip_under
    g.audio = clip if audio == "self" else audio
    g.out_dir = out / "runs"
    events, t0 = [], time.monotonic()
    now = lambda: round(time.monotonic() - t0, 2)
    mem = MemSampler(t0).start()                  # debug only: tegrastats + /proc, read in a thread
    reader = lambda: round(feed._idx / feed.fps, 2) if not feed.live else None   # where the file reader is
    seen = threading.local()   # per THREAD: clip time of the frame that thread is analysing (a Sample's own time);
    #                            the posture reads and the mannequin / blood checks run on several threads at once

    def vt():
        """Clip time to show for an event. The file reader runs AHEAD of the analysis (the chest recorder
        reads the whole window on its own thread), so while a sample is being analysed use ITS time."""
        t = getattr(seen, "t", None)
        return t if t is not None else reader()
    n_img = [0]

    def save(im, tag):
        n_img[0] += 1
        name = f"img/{n_img[0]:02d}_{tag}.jpg"
        im.save(out / name, quality=92)
        return name

    # --- every pipeline log line, with the time it happened and where the clip was
    real_log = T._log

    def log(cid, msg):
        events.append({"kind": "log", "t": now(), "vt": vt(), "msg": msg})
        real_log(cid, msg)
    T._log = log

    # --- the chest recorder and the sample it was started from: kept for the chest view, built after the verdict
    kept = {}
    real_chest = g._chest

    def chest_started(feed_, s_, cid_):
        rec_ = real_chest(feed_, s_, cid_)
        kept["rec"], kept["sample"] = rec_, s_
        return rec_
    g._chest = chest_started

    # --- calls that analyse one sample (a frame at a known clip time): remember that time while they run
    def wrap_sample(name):
        f = getattr(g, name)

        def w(s, *a, **k):
            seen.t = round(s.t, 2)
            try:
                return f(s, *a, **k)
            finally:
                seen.t = None
        setattr(g, name, w)
    for name in ("_read", "_is_mannequin", "_blood"):
        wrap_sample(name)

    def torch_reset():
        try:
            import torch
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def torch_peak():
        try:
            import torch
            return round(torch.cuda.max_memory_allocated() / 2 ** 20)
        except Exception:
            return None

    # --- the pipeline's stages: when they started / ended
    def wrap_stage(name):
        f = getattr(g, name)

        def w(*a, **k):
            s = now()
            v = round(a[0].t, 2) if name in ("_is_mannequin", "_blood") else reader()      # these take the Sample
            torch_reset()
            try:
                return f(*a, **k)
            finally:
                if name == "_measure" and getattr(a[0], "_times", None):         # the chest window's first frame
                    v = round(a[0]._times[0], 2)
                events.append({"kind": "stage", "name": LABEL[name], "t0": s, "t1": now(), "vt0": v, "vt1": reader(),
                               "torch_peak_mb": torch_peak()})
        setattr(g, name, w)
    for name in STAGES:
        wrap_stage(name)

    # --- the VLM calls: the exact image(s) it saw and what it answered
    def wrap_vlm(name, images):
        f = getattr(g.vlm, name)

        def w(*a, **k):
            s, v = now(), vt()
            r = f(*a, **k)
            ims = [save(im, f"{name}_{i}") for i, im in enumerate(images(a)) if im is not None]
            events.append({"kind": "vlm", "name": name, "t0": s, "t1": now(), "vt0": v, "images": ims,
                           "output": r if not isinstance(r, tuple) else {"word": r[0], "raw": r[1]}})
            return r
        setattr(g.vlm, name, w)
    wrap_vlm("posture", lambda a: [a[0]])
    wrap_vlm("p_mannequin", lambda a: [a[0], a[1] if len(a) > 1 else None])
    wrap_vlm("blood", lambda a: [a[0]])

    rep = g.assess(feed, stem)
    clip_len = round(feed.cap.get(cv2.CAP_PROP_FRAME_COUNT) / feed.fps, 2)
    feed.close()
    mem.stop()
    T._log = real_log
    g._chest = real_chest
    for f in ("image.jpg", "annotated.jpg"):
        p = Path(g.out_dir) / stem / f
        if p.exists():
            shutil.copy(p, out / "img" / f)
    clip_name = None
    if Path(clip).stat().st_size < 60e6:
        clip_name = f"{stem}{Path(clip).suffix}"
        make_browser_playable(clip, out / clip_name)
    mem_trace = chest_trace = None
    try:                                           # a fault in the extras must never lose the main bundle
        for e in events:
            if e["kind"] != "log":
                e["mem"] = mem.window(e["t0"], e["t1"])
        mem_trace = mem.summary([e for e in events if e["kind"] == "stage"])
    except Exception as err:
        print(f"WARNING: memory view failed: {err}", flush=True)
    try:
        if kept.get("rec") is not None:
            chest_trace = debug_chest.build(kept["rec"], kept["sample"], rep["evidence"].get("chest"), out, clip_len)
        else:
            chest_trace = {"ran": False, "why": "The chest measurement was never started: the verdict was reached before it."}
    except Exception as err:
        chest_trace = {"ran": False, "why": f"the chest view failed: {type(err).__name__}: {err}"}
        print(f"WARNING: chest view failed: {err}", flush=True)
    kept.clear()
    trace = {"clip": stem, "video": clip_name, "chest": chest_trace, "mem": mem_trace, "verdict": rep["triage_label"] or "NO REPORT",
             "elapsed_s": rep["elapsed_s"], "short_clip": g.short_clip, "realtime": bool(getattr(g, "_debug_realtime", False)), "audio": str(g.audio) if g.audio else None,
             "settings": {k: str(getattr(C, k, None)) for k in SETTINGS},
             "events": events, "evidence": rep["evidence"]}
    (out / "trace.json").write_text(json.dumps(trace, indent=1, default=str))
    (out / "index.html").write_text(PAGE.replace("__CSS__", X.CSS).replace("__CARDS__", X.CARDS).replace("__JS__", X.JS).replace("__TRACE__", json.dumps(trace, default=str).replace("</", "<\\/")))
    return trace


def write_index(out_root):
    rows = []
    for tj in sorted(Path(out_root).glob("*/trace.json")):
        t = json.loads(tj.read_text())
        rows.append(f'<tr><td><a href="{html.escape(tj.parent.name)}/index.html">{html.escape(t["clip"])}</a></td>'
                    f'<td>{html.escape(t["verdict"])}</td><td>{t["elapsed_s"]} s</td>'
                    f'<td>{html.escape(t["settings"].get("LYING_BLOOD", ""))}</td>'
                    f'<td>{"yes" if t["audio"] else "no"}</td></tr>')
    (Path(out_root) / "index.html").write_text(
        '<!doctype html><meta charset=utf-8><title>Gate 2 debug runs</title>'
        '<style>body{font:15px system-ui;margin:24px;max-width:820px}table{border-collapse:collapse;width:100%}'
        'td,th{text-align:left;padding:6px 10px;border-bottom:1px solid #8884}</style>'
        '<h2>Gate 2 debug runs</h2><table><tr><th>clip<th>verdict<th>time<th>blood rule<th>audio</tr>'
        + "".join(rows) + "</table>")


PAGE = r"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Gate 2 debug</title><style>
:root{--bg:#f5f6f8;--card:#fff;--line:#d8dce2;--fg:#1b1f24;--dim:#5b6571;--blue:#2f7de1;--grn:#2e9d57;--amb:#d08a12;--red:#d2453d}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--card:#1a1f26;--line:#2a313b;--fg:#e6e9ee;--dim:#8b95a3}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:16px 20px;display:grid;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
h1{margin:0;font-size:20px}h3{margin:0 0 8px;font-size:13px;color:var(--dim);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.verdict{font-size:22px;font-weight:700;color:var(--blue)}.dim{color:var(--dim)}
.grid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:14px}@media(max-width:900px){.grid{grid-template-columns:1fr}}
video{width:100%;max-height:62vh;border-radius:6px;background:#000}
.col{display:grid;gap:14px;align-content:start;min-width:0}
/* the inspect panel is a drawer docked to the bottom of the window: always fully on screen when open */
#inspect{display:none;position:fixed;left:0;right:0;bottom:0;max-height:40vh;overflow:auto;z-index:10;margin:0;
 border-radius:12px 12px 0 0;box-shadow:0 -8px 28px #0006}#inspect.on{display:block}body.drawer{padding-bottom:42vh}
#inspect h3{display:flex;justify-content:space-between;align-items:center}#closebtn{cursor:pointer;border:1px solid var(--line);
 background:var(--bg);color:var(--fg);border-radius:6px;padding:2px 9px;font:inherit}
.warn{margin-top:8px;padding:8px 10px;border-radius:6px;background:#d2453d22;border:1px solid var(--red)}
.tl{position:relative;margin-top:6px}.bar{position:relative;height:22px;margin:3px 0;border-radius:4px}
.seg{position:absolute;height:22px;border-radius:4px;background:var(--blue);opacity:.85;cursor:pointer;overflow:hidden;
 white-space:nowrap;font-size:11px;line-height:22px;padding:0 5px;color:#fff;min-width:3px}
.seg.vlm{background:var(--amb)}.seg.sel{outline:2px solid var(--fg)}
.lbl{font-size:12px;color:var(--dim);margin-top:6px}
.logrow{display:grid;grid-template-columns:62px 62px 1fr;gap:8px;padding:3px 4px;border-bottom:1px solid var(--line);cursor:pointer}
.logrow:hover{background:#8881}.logrow b{color:var(--dim);font-weight:500;font-variant-numeric:tabular-nums}
.imgs{display:flex;gap:8px;flex-wrap:wrap}.imgs img{max-height:220px;border-radius:6px;border:1px solid var(--line)}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0 0;background:#8881;padding:8px;border-radius:6px;font-size:12px}
table.kv{border-collapse:collapse;width:100%}table.kv td{padding:3px 6px;border-bottom:1px solid var(--line);vertical-align:top}
__CSS__</style></head><body><main>
<div class=card><h1 id=title></h1><div class=verdict id=verdict></div><div class=dim id=meta></div></div>
<div class=grid>
 <div class=card><h3>Clip</h3><video id=v controls muted playsinline></video><div class=dim id=novid></div>
  <h3 style="margin-top:12px">Key frame the report used</h3><div class=imgs id=keyimg></div></div>
 <div class=col>
  <div class=card><h3>What ran when (seconds of wall time; amber = a VLM call; click a bar to inspect it)</h3><div class=tl id=tl></div>
   <div class=lbl id=axis></div></div>
 </div>
</div>
<div class=card id=inspect><h3><span id=dtitle>Inspect a step</span><button id=closebtn title="close (Esc)">✕</button></h3><div id=detail></div></div>
<div class=card><h3>Decision log (click a line to jump the video to the frame the pipeline was looking at)</h3><div id=log></div></div>
__CARDS__
<div class=card><h3>Evidence the pipeline recorded</h3><pre id=ev></pre></div>
<div class=card><h3>Settings in effect</h3><table class=kv id=set></table></div>
</main><script>
const T=__TRACE__,$=i=>document.getElementById(i),esc=s=>String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
$("title").textContent=T.clip;$("verdict").textContent=T.verdict;
$("meta").textContent=`${T.elapsed_s} s${T.short_clip?" · short-clip mode (chest measured over the whole clip)":""}${T.realtime?" · real-time replay (the prompt really takes 4.6 s, the chest is read at real speed, the stand-up check waits STAND_WAIT_S after the prompt)":""} · audio: ${T.audio?"on":"off"}`;
if(T.video){$("v").src=T.video;$("v").addEventListener("error",()=>{$("novid").innerHTML=`<div class=warn>This browser cannot play the clip: it is MPEG-4 Part 2 (what the live <code>--record</code> writes), which Chrome and Firefox cannot decode. Make a copy they can play: <code>ffmpeg -i ${esc(T.video)} -c:v libx264 -pix_fmt yuv420p fixed.mp4</code>, or fetch the bundle with <code>scripts/get_debug.sh</code>, which does that for you. (VLC plays it as it is.)</div>`})}else{$("novid").textContent="(clip not bundled: over 60 MB)"}
for(const f of["image.jpg","annotated.jpg"])$("keyimg").innerHTML+=`<img src="img/${f}" onerror="this.remove()">`;
const ev=T.events,end=Math.max(1,...ev.map(e=>e.t1??e.t??0)),pct=t=>(t/end*100).toFixed(2)+"%";
const rows=[...new Set(ev.filter(e=>e.kind!="log").map(e=>e.kind=="vlm"?"VLM: "+e.name:e.name))];
$("tl").innerHTML=rows.map(r=>`<div class=lbl>${esc(r)}</div><div class=bar>`+ev.map((e,i)=>({e,i})).filter(({e})=>e.kind!="log"&&(e.kind=="vlm"?"VLM: "+e.name:e.name)==r)
 .map(({e,i})=>`<div class="seg ${e.kind=="vlm"?"vlm":""}" id=s${i} style="left:${pct(e.t0)};width:${pct(Math.max(.15,e.t1-e.t0))}" onclick="show(${i})" title="${e.t0}–${e.t1} s">${(e.t1-e.t0).toFixed(1)}s</div>`).join("")+"</div>").join("");
$("axis").textContent=`0 s … ${end.toFixed(1)} s`;
$("log").innerHTML=ev.filter(e=>e.kind=="log").map(e=>`<div class=logrow onclick="seek(${e.vt??-1})"><b>+${e.t.toFixed(1)} s</b><b>${e.vt!=null?"clip "+e.vt+" s":""}</b><span>${esc(e.msg)}</span></div>`).join("");
function seek(t){if(t>=0&&T.video){$("v").currentTime=t}}
function show(i){const e=ev[i];document.querySelectorAll(".seg").forEach(s=>s.classList.remove("sel"));$("s"+i).classList.add("sel");
 let h=`<div><b>${esc(e.kind=="vlm"?"VLM call: "+e.name:e.name)}</b> <span class=dim>${e.t0}–${e.t1} s (${(e.t1-e.t0).toFixed(2)} s)${e.vt0!=null?" · clip "+(+e.vt0).toFixed(2)+" s":""}</span></div>`;
 if(e.kind=="vlm"){h+=`<div class=imgs style="margin-top:8px">`+e.images.map(s=>`<img src="${s}">`).join("")+`</div><div class=dim style="margin-top:8px">What it answered</div><pre>${esc(JSON.stringify(e.output,null,1))}</pre>`}
 else{const near=ev.filter(x=>x.kind=="log"&&x.t>=e.t0-.01&&x.t<=e.t1+.5).map(x=>`+${x.t.toFixed(1)} s  ${x.msg}`).join("\n");h+=`<div class=dim style="margin-top:8px">Log lines during/just after this step</div><pre>${esc(near||"(none)")}</pre>`}
 h+=memLine(e);$("detail").innerHTML=h;if(e.vt0!=null)seek(e.vt0);
 $("inspect").classList.add("on");document.body.classList.add("drawer")}
function closeDrawer(){$("inspect").classList.remove("on");document.body.classList.remove("drawer");document.querySelectorAll(".seg").forEach(s=>s.classList.remove("sel"))}
$("closebtn").onclick=closeDrawer;addEventListener("keydown",e=>{if(e.key==="Escape")closeDrawer()});
__JS__
$("ev").textContent=JSON.stringify(T.evidence,null,1);
$("set").innerHTML=Object.entries(T.settings).map(([k,v])=>`<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("");
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", default="work/debug_out/gate2_debug")
    ap.add_argument("--audio", help='a recording file, or "self" = each clip\'s own sound; default: audio off')
    ap.add_argument("--lying-blood", choices=["any", "severe"])
    ap.add_argument("--posture", choices=["vlm", "rules"])
    ap.add_argument("--realtime", action="store_true", help="replay with the live robot's timing (see make_realtime)")
    a = ap.parse_args()
    if a.lying_blood:
        C.LYING_BLOOD = a.lying_blood
    if a.posture:
        C.POSTURE_SOURCE = a.posture
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    g = T.Gate2Triage(str(out / "_runs"), "sleep 4.6" if a.realtime else None, not a.realtime, True, False, a.audio)   # muted
    if a.realtime:
        make_realtime(g)
    for clip in a.clips:
        t = run_clip(g, clip, out, a.audio)
        write_index(out)
        print(f"\n>>> {t['clip']}: {t['verdict']} in {t['elapsed_s']} s -> {out / t['clip'] / 'index.html'}", flush=True)
    shutil.rmtree(out / "_runs", ignore_errors=True)


if __name__ == "__main__":
    main()

"""The "Chest measurement" and "Memory" sections of the debug page (CSS, HTML cards, JavaScript).
Debug-only; scripts/debug_run.py splices these into its page template. Kept apart so the template stays readable."""

CSS = r"""
.yes{color:var(--grn);font-weight:700}.no{color:var(--red);font-weight:700}.na{color:var(--dim)}
table.chk{border-collapse:collapse;width:100%;margin:6px 0 10px}table.chk td{padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}
table.chk td:first-child{width:26px;text-align:center}table.chk td:nth-child(2){width:30%;color:var(--dim)}
.imgs2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px;margin:8px 0}.imgs2 figure{margin:0}
.imgs2 img{width:100%;border-radius:6px;border:1px solid var(--line);cursor:zoom-in}
.imgs2 img.big{position:fixed;inset:2vh 2vw;width:96vw;height:96vh;object-fit:contain;background:#000e;z-index:30;cursor:zoom-out}
.imgs2 figcaption{font-size:12px;color:var(--dim);margin-top:4px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:6px 0 12px}
.tile{border:1px solid var(--line);border-radius:8px;padding:8px 10px}.tile b{display:block;font-size:19px}.tile span{color:var(--dim);font-size:12px}
svg text{font:11px system-ui,sans-serif;fill:var(--dim)}svg .lbl2{fill:var(--fg)}
table.mem{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}table.mem td,table.mem th{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right}
table.mem td:first-child,table.mem th:first-child{text-align:left}table.mem th{color:var(--dim);font-weight:600;font-size:12px}table.mem tr.pk td{font-weight:700}
.note{color:var(--dim);font-size:12px;margin-top:6px}
"""

CARDS = r"""
<div class=card id=chestcard style="display:none"><h3>Chest measurement: what it saw</h3><div id=chestbody></div></div>
<div class=card id=memcard style="display:none"><h3>Memory: the Orin's CPU and GPU share one pool, so this is the "VRAM"</h3><div id=membody></div></div>
"""

JS = r"""
const MB=n=>n==null?"?":(n>=1024?(n/1024).toFixed(1)+" GB":n+" MB");
const fmt=(v,d=1)=>v==null?"?":(+v).toFixed(d);
function svg(w,h,inner){return `<svg viewBox="0 0 ${w} ${h}" width="100%" preserveAspectRatio="xMidYMid meet">${inner}</svg>`}

/* ---------------------------------------------------------------- chest */
function chestRow(state,what,saw){const s=state===true?'<span class=yes>✓</span>':state===false?'<span class=no>✗</span>':'<span class=na>–</span>';return `<tr><td>${s}</td><td>${what}</td><td>${saw}</td></tr>`}
function windowBar(W){
  const total=Math.max(W.clip_s||0,W.end_s||0,1),w=1000,L=10,pw=w-2*L,X=t=>L+pw*t/total;
  const a=W.start_s||0,b=W.end_s||a;
  let o=`<rect x=${L} y=14 width=${pw} height=14 rx=3 fill="#8883"/><rect x=${X(a)} y=14 width=${Math.max(2,X(b)-X(a))} height=14 rx=3 fill="var(--blue)"/>`;
  for(const [need,col,lab] of [[W.need_min_s,"var(--amb)","min "+W.need_min_s+" s"],[W.need_full_s,"var(--grn)","full "+W.need_full_s+" s"]]){
    if(a+need<=total){o+=`<line x1=${X(a+need)} x2=${X(a+need)} y1=8 y2=34 stroke="${col}" stroke-width=2 /><text x=${X(a+need)+4} y=44>${lab}</text>`}}
  o+=`<text x=${L} y=44>clip 0 s</text><text x=${w-L} y=44 text-anchor=end>${total.toFixed(1)} s</text>`;
  return svg(w,52,o)}
function signalPlot(C){
  const S=C.signal,W=C.window,R=C.result,n=S.pc1.length,w=1000,h=240,L=44,Rr=10,Tp=22,B=30,pw=w-L-Rr,ph=h-Tp-B;
  const off=S.offset_s||0,T=Math.max(W.span_s||0,off+(n-1)/S.fps),mx=Math.max(...S.pc1.map(Math.abs))||1,X=i=>L+pw*(off+i/S.fps)/T,Y=v=>Tp+ph/2-(v/mx)*(ph/2-4);
  let o="";
  const th=S.motion_thirds;                                       // seated legs measurement only: the three thirds the motion is taken in
  if(th)for(let k=0;k<3;k++){const x0=L+pw*k/3;o+=`<rect x=${x0} y=${Tp} width=${pw/3} height=${ph} fill="${k%2?"#8881":"#8882"}"/>`+(th[k]!=null?`<text x=${x0+6} y=${Tp-6}>third ${k+1}: motion ${th[k]} px</text>`:"")}
  for(const [a,b] of (R.moved_s||[]))o+=`<rect x=${L+pw*a/T} y=${Tp} width=${Math.max(2,pw*(b-a)/T)} height=${ph} fill="var(--red)" fill-opacity=.18><title>casualty moved ${a} to ${b} s: cut</title></rect><text x=${L+pw*a/T+3} y=${Tp+12} style="fill:var(--red)">moved: cut</text>`;
  for(let s=0;s<=T;s++){const x=L+pw*s/T;o+=`<line x1=${x} x2=${x} y1=${Tp+ph} y2=${Tp+ph+4} stroke="var(--dim)"/>`+(s%2==0?`<text x=${x} y=${h-10} text-anchor=middle>${s} s</text>`:"")}
  o+=`<line x1=${L} x2=${w-Rr} y1=${Y(0)} y2=${Y(0)} stroke="var(--dim)" stroke-dasharray="3 4"/><text x=4 y=${Y(0)+4}>0</text>`;
  o+=`<polyline fill=none stroke="var(--blue)" stroke-width=1.8 points="${S.pc1.map((v,i)=>X(i).toFixed(1)+","+Y(v).toFixed(1)).join(" ")}"/>`;
  const click=i=>`onclick="seek(${(W.start_s+off+i/S.fps).toFixed(2)})"`;
  for(const [k,col,sym] of [["up","var(--grn)","peak"],["down","var(--amb)","trough"]]){
    for(const i of S.peaks[k]){o+=`<line x1=${X(i)} x2=${X(i)} y1=${Tp} y2=${Tp+ph} stroke="${col}" stroke-opacity=.35 stroke-dasharray="2 3"/><circle cx=${X(i)} cy=${Y(S.pc1[i])} r=5 fill="${col}" style="cursor:pointer" ${click(i)}><title>${sym} at ${(off+i/S.fps).toFixed(2)} s</title></circle>`}}
  return svg(w,h,o)}
function spectrumPlot(C){
  const sp=C.signal.spectrum,th=C.thresholds,w=1000,h=150,L=44,Rr=10,Tp=14,B=26,pw=w-L-Rr,ph=h-Tp-B;
  const x0=sp.bpm[0],x1=sp.bpm[sp.bpm.length-1],X=b=>L+pw*(b-x0)/(x1-x0),Y=p=>Tp+ph*(1-p);
  let o=`<polygon fill="var(--blue)" fill-opacity=.25 stroke="var(--blue)" points="${X(x0)},${Y(0)} ${sp.bpm.map((b,i)=>X(b).toFixed(1)+","+Y(sp.p[i]).toFixed(1)).join(" ")} ${X(x1)},${Y(0)}"/>`;
  for(let b=10;b<=x1;b+=10){o+=`<line x1=${X(b)} x2=${X(b)} y1=${Tp+ph} y2=${Tp+ph+4} stroke="var(--dim)"/><text x=${X(b)} y=${h-8} text-anchor=middle>${b}</text>`}
  o+=`<text x=${w-Rr} y=${h-8} text-anchor=end>breaths per minute</text>`;
  o+=`<line x1=${X(th.rapid_bpm)} x2=${X(th.rapid_bpm)} y1=${Tp} y2=${Tp+ph} stroke="var(--red)" stroke-dasharray="5 4"/><text x=${X(th.rapid_bpm)+4} y=${Tp+10} style="fill:var(--red)">rapid above ${th.rapid_bpm}</text>`;
  o+=`<line x1=${X(sp.peak_bpm)} x2=${X(sp.peak_bpm)} y1=${Tp} y2=${Tp+ph} stroke="var(--grn)" stroke-width=2 /><text x=${X(sp.peak_bpm)+4} y=${Tp+36} style="fill:var(--grn)">strongest rhythm ${sp.peak_bpm}</text>`;
  return svg(w,h,o)}
function medianOf(a){a=[...a].sort((x,y)=>x-y);return a.length?(a.length%2?a[(a.length-1)/2]:(a[a.length/2-1]+a[a.length/2])/2):null}
function renderChest(C){
  $("chestcard").style.display="";const el=$("chestbody");
  if(!C.ran){el.innerHTML=`<div class=dim>${esc(C.why||"The chest measurement did not run.")}</div>`;return}
  const W=C.window,R=C.result,G=C.gate,F=C.first,th=C.thresholds,S=C.signal;
  let head=R.reason?`<b class=no>Not measured.</b> ${esc(R.reason)}`:`<b>${R.rate_bpm} breaths/min</b> (${esc(R.rate_source)}) · chest ${R.moving?"moving":"not moving"} (${R.motion_px} px, needs ${th.moving_px}) · ${R.rapid?"<b class=no>RAPID: Airway</b>":"not rapid"}${R.indicative?" · window under 14 s: indicative":""}`;
  let rows="";
  rows+=chestRow(G.passed,`Joints the gate needs (sample frame, clip ${G.clip_t} s)`,G.pairs.map(p=>`${p.name} ${p.ok?"✓":"✗"}${p.borrowed?" (one side borrowed)":""}`).join(" · ")+` <span class=na>(confidence ≥ ${th.kp_conf}; one side of each pair is enough)</span>`);
  rows+=chestRow(G.passed?W.span_s>=W.need_min_s:null,"Window it could use",`${W.frames} frames over ${W.span_s} s at ${W.fps} fps (clip ${W.start_s} to ${W.end_s} s). Needs ${W.need_full_s} s for a full result, ${W.need_min_s} s at least`);
  const g=F&&F.geometry;
  if(!g&&C.posture=="lying")rows+=chestRow(null,"Leg anchor and torso crop","the lying measurement has its own layout, not drawn here: it stabilises on the legs, or on the ground ring around the body when the legs move");
  else rows+=chestRow(g?true:(G.passed?false:null),"Leg anchor and torso crop",g?`hip, knee${g.legs.length>2?" and ankle":""} points tracked (${g.legs.length}); the crop the flow is measured in is ${g.crop[2]-g.crop[0]}×${g.crop[3]-g.crop[1]} px`:"not reached");
  const ground=R.method=="lying-ground",pct=v=>Math.round(v*100)+"%";
  rows+=chestRow(R.stab_fit!=null?R.stab_fit>=0.5:(R.reason&&G.passed?false:null),"Camera and body motion cancelled",R.stab_fit==null?"not reached":
    (ground?(R.legs_stab_fit!=null?`the legs were locked onto in only ${pct(R.legs_stab_fit)} of frames, so the frames were measured again stabilised on the ground around the body, locked in ${pct(R.stab_fit)}`:`stabilised on the ground around the body, locked in ${pct(R.stab_fit)} of frames`)
     :`the legs were locked onto in ${pct(R.stab_fit)} of frames`)+(R.stab_fit<0.5?" <b class=no>(too few: the stabilisation mostly did not work, so any motion left in the signal is not breathing)</b>":""));
  if(R.moved_s&&R.moved_s.length)rows+=chestRow(R.measured_s!=null,"Casualty moved a limb",`at ${R.moved_s.map(m=>m[0]+" to "+m[1]).join(", ")} s: that stretch is cut and the rate measured on the longest still stretch`+(R.measured_s!=null?` (${R.measured_s} s, from ${R.still_from_s} s)`:` <b class=no>(too short, a rate needs 10 s: no rate)</b>`));
  if(S){const iv=[];for(const k of["up","down"]){const p=S.peaks[k];for(let i=1;i<p.length;i++)iv.push((p[i]-p[i-1])/S.fps)}const med=medianOf(iv);
    rows+=chestRow(R.valid,"Breathing rhythm",`${S.peaks.up.length} peaks and ${S.peaks.down.length} troughs → ${iv.length} intervals`+(med?`, median ${med.toFixed(2)} s = ${(60/med).toFixed(1)}/min`:"")+` · spectral peak ${S.spectrum.peak_bpm}/min${R.count_bpm!=null?" · breath count "+R.count_bpm+"/min, spectrum agrees "+R.count_support:""} · share at the peak ${R.peak_share}${R.interval_cv!=null?" · irregularity "+R.interval_cv:""}`);
    rows+=chestRow(R.moving,"Chest motion",`${R.motion_px} px (${S.motion_thirds?"median of the thirds "+JSON.stringify(S.motion_thirds):"across the body, relative to the blocks around the torso"}), alive if at least ${th.moving_px} px. Real breathing is about 1 to 8 px; much more usually means the person or camera moved`)}
  else rows+=chestRow(null,"Breathing rhythm","not measured");
  rows+=chestRow(null,"Outcome",`moving ${R.moving} · rapid ${R.rapid} (needs a valid rate above ${th.rapid_bpm}/min) · ${C.recheck_matches_pipeline===false?"<b class=no>the debug re-run did NOT match the pipeline's own numbers</b>":C.recheck_matches_pipeline?"debug re-run matches the pipeline's numbers":""}`);
  let imgs=`<div class=imgs2><figure><img src="${G.image}" onclick="this.classList.toggle('big')"><figcaption>The frame the gate judged (clip ${G.clip_t} s). Dots: green = confident (≥ ${th.kp_conf}), amber = weak, red = not seen. The labelled joints are the ones the chest code needs. Click to enlarge.</figcaption></figure>`;
  if(F)imgs+=`<figure><img src="${F.image}" onclick="this.classList.toggle('big')"><figcaption>The first recorded frame of the window (clip ${F.clip_t} s)${F.used?": yellow band = the leg anchor it stabilises on, cyan = torso line and the crop the flow is measured in":": not used, the measurement stopped before this"}.</figcaption></figure>`;
  imgs+="</div>";
  let plots="";
  if(S)plots=`<h3 style="margin-top:10px">Breathing signal through the window (green ▲ peaks and orange ▼ troughs are what gets counted; click one to jump the video there)</h3>${signalPlot(C)}<h3 style="margin-top:6px">Spectrum: how strongly each rate is present</h3>${spectrumPlot(C)}`;
  el.innerHTML=`<div>${head}</div><table class=chk>${rows}</table>${imgs}<h3>Window used, against the clip</h3>${windowBar(W)}${plots}`}

/* --------------------------------------------------------------- memory */
function memTable(M){
  const e2=ev.filter(e=>e.kind!="log"&&e.mem),top=Math.max(...e2.map(e=>e.mem.ram_peak));
  const rows=e2.map(e=>{const m=e.mem,name=e.kind=="vlm"?"VLM: "+e.name:e.name;
    return `<tr class="${m.ram_peak===top?"pk":""}"><td>${esc(name)}</td><td>${MB(m.ram_start)}</td><td>${MB(m.ram_peak)}</td><td>${m.ram_growth>=0?"+":""}${m.ram_growth} MB</td><td>${m.gpu_avg??"?"}% / ${m.gpu_peak??"?"}%</td><td>${MB(m.self_peak)}</td><td>${MB(m.llama)}</td><td>${e.torch_peak_mb!=null?MB(e.torch_peak_mb):""}</td></tr>`}).join("");
  return `<table class=mem><tr><th>part</th><th>board RAM at start</th><th>peak during</th><th>growth</th><th>GPU load avg / peak</th><th>pipeline process</th><th>llama-server</th><th>PyTorch GPU (this process)</th></tr>${rows}</table>`}
function memChart(M){
  const s=M.samples,w=1000,h=210,L=56,Rr=40,Tp=12,B=30,pw=w-L-Rr,ph=h-Tp-B,tmax=Math.max(end,s[s.length-1][0]),X=t=>L+pw*t/tmax,Y=m=>Tp+ph*(1-m/M.total_mb),YG=g=>Tp+ph*(1-g/100);
  let o="";
  for(const e of ev.filter(e=>e.kind=="stage"))o+=`<rect x=${X(e.t0)} y=${Tp} width=${Math.max(1.5,X(e.t1)-X(e.t0))} height=${ph} fill="var(--blue)" fill-opacity=.07><title>${esc(e.name)}</title></rect>`;
  for(const e of ev.filter(e=>e.kind=="vlm"))o+=`<rect x=${X(e.t0)} y=${Tp+ph-6} width=${Math.max(1.5,X(e.t1)-X(e.t0))} height=6 fill="var(--amb)"><title>VLM: ${esc(e.name)}</title></rect>`;
  for(let g=0;g<=M.total_mb;g+=4096)o+=`<line x1=${L} x2=${w-Rr} y1=${Y(g)} y2=${Y(g)} stroke="#8883"/><text x=4 y=${Y(g)+4}>${g/1024} GB</text>`;
  o+=`<polyline fill=none stroke="var(--blue)" stroke-width=2 points="${s.map(x=>X(x[0]).toFixed(1)+","+Y(x[1]).toFixed(1)).join(" ")}"/>`;
  o+=`<polyline fill=none stroke="var(--grn)" stroke-width=1.3 stroke-opacity=.8 points="${s.filter(x=>x[2]!=null).map(x=>X(x[0]).toFixed(1)+","+YG(x[2]).toFixed(1)).join(" ")}"/>`;
  o+=`<circle cx=${X(M.peak_t)} cy=${Y(M.peak_mb)} r=5 fill="var(--red)"/><text x=${X(M.peak_t)-8} y=${Y(M.peak_mb)-8} text-anchor=end style="fill:var(--red)">peak ${MB(M.peak_mb)}</text>`;
  o+=`<text x=${w-Rr+4} y=${YG(100)+4} style="fill:var(--grn)">100%</text><text x=${w-Rr+4} y=${YG(0)+4} style="fill:var(--grn)">0%</text><text x=${L} y=${h-8}>0 s</text><text x=${w-Rr} y=${h-8} text-anchor=end>${tmax.toFixed(1)} s</text>`;
  return svg(w,h,o)}
function renderMem(M){
  $("memcard").style.display="";
  $("membody").innerHTML=`<div class=tiles><div class=tile><span>board memory</span><b>${MB(M.total_mb)}</b></div><div class=tile><span>before the run (servers loaded)</span><b>${MB(M.baseline_mb)}</b></div>
   <div class=tile><span>peak during the run</span><b>${MB(M.peak_mb)}</b><span>at +${fmt(M.peak_t)} s${M.peak_step?" in "+esc(M.peak_step):""}</span></div><div class=tile><span>headroom at the peak</span><b>${MB(M.headroom_mb)}</b></div></div>
   ${memChart(M)}<div class=note>blue line: board RAM used · green line: GPU load · pale blue bands: pipeline steps · orange strip: VLM calls</div>${memTable(M)}
   <div class=note>The GPU has no memory of its own on a Jetson, so "VRAM" is part of this one pool. Steps overlap (the chest recorder runs while the mannequin and blood checks do), so a step's growth is what the board's memory did while it ran, not a private bill. "llama-server" is the VLM, a separate process; the PyTorch column counts only this process's own GPU allocations (YOLO, RAFT).</div>`}
function memLine(e){const m=e.mem;if(!m)return"";
  return `<div class=dim style="margin-top:8px">Memory during this step: board RAM ${MB(m.ram_start)} → peak ${MB(m.ram_peak)} (${m.ram_growth>=0?"+":""}${m.ram_growth} MB) · GPU load ${m.gpu_avg??"?"}% avg, ${m.gpu_peak??"?"}% peak · llama-server ${MB(m.llama)}${e.torch_peak_mb!=null?" · PyTorch GPU "+MB(e.torch_peak_mb):""}</div>`}
if(T.chest)renderChest(T.chest);
if(T.mem&&T.mem.samples&&T.mem.samples.length)renderMem(T.mem);
"""

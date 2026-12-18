"""
ONE HTML page to compare every field-extraction pipeline on every photo.

  python extraction_viewer.py                 # builds the page and opens it in your browser
  python extraction_viewer.py --no-open       # only build it
  python extraction_viewer.py --max-side 700  # smaller images -> smaller HTML (default 900 px)
  python extraction_viewer.py --no-cleaned    # leave out the flattened+cleaned images (half the size)

Output: results/receipt_clean/extraction/viewer.html   (self-contained: images are embedded, no server needed)

For the photo you select you see
  * the photo (switch: damaged photo | flattened + cleaned | the clean ORIGINAL of that receipt)
  * GOLD     = VLM reading of the ORIGINAL photo of the receipt (what everything is scored against)
  * VLM      = the VLM on THIS photo
  * RapidOCR / PaddleOCR / Tesseract = rules + layout on each engine's OCR lines (+ the raw OCR text)
  * MERGE    = the three engines voting per field (votes shown)
Every field shows value, confidence, REVIEW flag (confidence < 0.7) and green/red against the gold.
A red field that is NOT flagged is a SILENT ERROR (nobody would look at it).
Top bar: switch English / multilingual (en+el+zh) OCR runs; "Scoreboard" gives accuracy / flag rate / silent
errors / accuracy-after-human per method over the damaged photos. Keys: left/right (or j/k) = previous/next.

It only reads results that already exist (run `python run_extraction.py rules merge vlm` first if something is missing).
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import webbrowser
from pathlib import Path

import cv2
import numpy as np

from ocr_lab import config
from ocr_lab.data_sources import receipt_test_info
from ocr_lab.extract_eval import FIELDS, same_value

DATASET = "receipt_clean"
THRESHOLD = 0.70
ENGINES = ("rapidocr", "paddleocr", "tesseract")
LANGS = {"en": "", "ml": "_ml"}          # key -> folder suffix


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def data_url(path: Path | None, max_side: int, quality: int) -> str | None:
    if path is None or not path.exists():
        return None
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    k = max_side / max(h, w)
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def fields_of(res: dict | None, ref: dict | None) -> dict | None:
    """-> {field: {v, c, flag, ok, votes?, notes?}}   ok = matches the gold (None if the gold has no value)"""
    if res is None:
        return None
    out = {}
    for f in FIELDS:
        p = res[f]
        rv = ref[f]["value"] if ref else None
        item = {"v": p["value"], "c": p["confidence"], "flag": p["confidence"] < THRESHOLD,
                "ok": None if (ref is None or rv is None) else bool(same_value(f, p["value"], rv))}
        if p.get("votes"):
            item["votes"] = p["votes"]
        if p.get("notes"):
            item["notes"] = p["notes"]
        out[f] = item
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-side", type=int, default=900, help="longest image side in px (embedded)")
    ap.add_argument("--quality", type=int, default=62, help="JPEG quality of embedded images")
    ap.add_argument("--no-cleaned", action="store_true", help="do not embed the flattened+cleaned images")
    ap.add_argument("--no-open", action="store_true", help="do not open the page in the browser")
    a = ap.parse_args()

    root = config.RESULTS_DIR / DATASET
    ext = root / "extraction"
    info = receipt_test_info()                      # id -> {file, condition, source}
    if not (ext / "vlm").exists():
        raise SystemExit("No extraction results found. Run: python run_extraction.py rules merge vlm")

    quality = {}
    qcsv = root / "quality.csv"
    if qcsv.exists():
        with open(qcsv, newline="", encoding="utf-8-sig") as fh:
            quality = {r["image_id"]: r for r in csv.DictReader(fh)}

    items = {}
    for n, (iid, meta) in enumerate(sorted(info.items()), 1):
        src = meta["source"]
        ref = read_json(ext / "vlm" / f"{src}.json")
        vlm = read_json(ext / "vlm" / f"{iid}.json")
        it = {"id": iid, "condition": meta["condition"], "source": src, "is_original": iid == src,
              "gold": fields_of(ref, None), "vlm": fields_of(vlm, ref),
              "quality": quality.get(iid), "engines": {}, "merge": {}}
        for lang, suf in LANGS.items():
            engs = {}
            for e in ENGINES:
                name = e + suf
                res = read_json(ext / "rules" / name / f"{iid}.json")
                pred = read_json(root / "predictions" / f"{name}__e2e" / iid / "result.json") or {}
                if it["quality"] is None and pred.get("border"):
                    b = pred["border"]
                    it["quality"] = {**b.get("quality", {}), "fixes": "+".join(b.get("fixes", [])) or "none"}
                engs[e] = {"fields": fields_of(res, ref), "text": pred.get("text_raw") or "",
                           "sec": round((pred.get("ocr_time_s") or 0) + (pred.get("prep_time_s") or 0), 2) if pred else None}
                if pred.get("border") and "border" not in it:
                    it["border"] = {"found": pred["border"].get("found"), "score": pred["border"].get("score"),
                                    "method": pred["border"].get("method")}
            it["engines"][lang] = engs
            it["merge"][lang] = fields_of(read_json(ext / "rules" / ("merge" + ("_ml" if suf else "")) / f"{iid}.json"), ref)
        it["img"] = data_url(config.RECEIPT_TEST_DIR / meta["file"], a.max_side, a.quality)
        if not a.no_cleaned:
            hits = sorted((root / "cleaned").glob(f"{iid}.*"))
            it["cleaned"] = data_url(hits[0] if hits else None, a.max_side, a.quality)
        items[iid] = it
        print(f"\r{n}/{len(info)} {iid:<32}", end="", flush=True)
    print()

    payload = {"ids": list(items), "items": items, "threshold": THRESHOLD, "fields": FIELDS, "engines": ENGINES}
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = ext / "viewer.html"
    out.write_text(TEMPLATE.replace("__DATA__", blob), encoding="utf-8")
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB)")
    if not a.no_open:
        webbrowser.open(out.resolve().as_uri())


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Receipt extraction viewer</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#1c1c1a;--mute:#6b6b66;--line:#dcdcd6;--ok:#1e8e4e;--okbg:#e7f5ec;--bad:#c0392b;--badbg:#fbeae8;
--warn:#b26a00;--warnbg:#fff3de;--acc:#2456d6;--chip:#eceae4}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#ecece8;--mute:#9a9a92;--line:#34342f;--ok:#4cc27f;--okbg:#17301f;
--bad:#ff7a6b;--badbg:#38201d;--warn:#f0a63a;--warnbg:#352a14;--acc:#7da2ff;--chip:#2a2a27}}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:13px/1.4 system-ui,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column}
header{display:flex;gap:14px;align-items:center;padding:8px 14px;background:var(--panel);border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:15px;margin:0}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:7px;overflow:hidden}
.seg button{border:0;background:transparent;color:var(--ink);padding:5px 10px;cursor:pointer;font:inherit}
.seg button.on{background:var(--acc);color:#fff}
button.plain{border:1px solid var(--line);background:var(--panel);color:var(--ink);padding:5px 10px;border-radius:7px;cursor:pointer;font:inherit}
select,label{font:inherit;color:var(--ink)}select{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:4px}
#wrap{flex:1;display:flex;min-height:0}
#side{width:250px;border-right:1px solid var(--line);background:var(--panel);overflow-y:auto;flex:none}
#side .it{padding:6px 10px;border-bottom:1px solid var(--line);cursor:pointer;display:flex;justify-content:space-between;gap:6px;align-items:center}
#side .it:hover{background:var(--chip)}#side .it.sel{background:var(--acc);color:#fff}
#side .id{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dots{display:flex;gap:3px;flex:none}.dot{width:9px;height:9px;border-radius:50%;background:var(--line)}
.dot.g{background:var(--ok)}.dot.r{background:var(--bad)}.dot.y{background:var(--warn)}
#main{flex:1;overflow:auto;padding:12px}
#meta{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;align-items:center}
.chip{background:var(--chip);border-radius:20px;padding:2px 9px;color:var(--mute)}
.chip b{color:var(--ink)}
#cols{display:flex;gap:12px;align-items:flex-start}
#imgcol{flex:none;width:min(34vw,420px);position:sticky;top:0}
#imgcol img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:zoom-in;display:block}
#cards{flex:1;display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:10px;min-width:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:8px 10px}
.card.merge{border:2px solid var(--acc)}.card.gold{border:2px dashed var(--mute)}
.card h3{margin:0 0 6px;font-size:13px;display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.card h3 small{font-weight:400;color:var(--mute)}
.f{border-left:4px solid var(--line);padding:4px 7px;margin:5px 0;border-radius:3px;background:var(--bg)}
.f.ok{border-color:var(--ok);background:var(--okbg)}.f.bad{border-color:var(--bad);background:var(--badbg)}
.fn{font-size:10.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);display:flex;justify-content:space-between;gap:6px}
.fv{font-size:14px;font-weight:600;word-break:break-word;min-height:18px}.fv i{color:var(--mute);font-weight:400}
.bar{height:4px;background:var(--line);border-radius:3px;margin-top:3px;overflow:hidden}.bar>div{height:100%;background:var(--acc)}
.tag{font-size:10px;font-weight:700;border-radius:4px;padding:0 5px;margin-left:4px;white-space:nowrap}
.tag.rev{background:var(--warnbg);color:var(--warn)}.tag.sil{background:var(--bad);color:#fff}.tag.caught{background:var(--okbg);color:var(--ok)}
.votes{font-size:11px;color:var(--mute);margin-top:3px;border-top:1px dashed var(--line);padding-top:3px}
.votes div{display:flex;gap:6px}.votes span:first-child{width:62px;flex:none}.votes .w{word-break:break-word}
details{margin-top:6px}summary{cursor:pointer;color:var(--mute)}pre{white-space:pre-wrap;margin:4px 0 0;font:11.5px Consolas,monospace;max-height:220px;overflow:auto;background:var(--bg);padding:5px;border-radius:5px}
#score{display:none;margin-bottom:12px;background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:10px;overflow-x:auto}
#score table{border-collapse:collapse;width:100%}#score th,#score td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
#score th:first-child,#score td:first-child{text-align:left}#score tr.m td{font-weight:700;color:var(--acc)}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9;cursor:zoom-out;overflow:auto}
#zoom img{max-height:96vh;max-width:96vw}
@media (max-width:900px){#cols{flex-direction:column}#imgcol{position:static;width:100%}#side{width:170px}}
</style></head><body>
<header>
 <h1>Receipt extraction viewer</h1>
 <span class="seg" id="langseg"><button data-l="ml" class="on">Multilingual OCR (en+el+zh)</button><button data-l="en">English OCR</button></span>
 <label>Condition <select id="fcond"><option value="">all</option></select></label>
 <label><input type="checkbox" id="fsil"> only photos where MERGE has a silent error</label>
 <label><input type="checkbox" id="fvlm"> only photos where the VLM is wrong</label>
 <button class="plain" id="sbtn">Scoreboard</button>
 <span style="color:var(--mute)">keys: ← → / j k · side dots = VLM, MERGE: <span style="color:var(--ok)">●</span> all right <span style="color:var(--warn)">●</span> wrong but flagged <span style="color:var(--bad)">●</span> silent error</span>
</header>
<div id="wrap">
 <div id="side"></div>
 <div id="main">
  <div id="score"></div>
  <div id="meta"></div>
  <div id="cols">
   <div id="imgcol">
     <div class="seg" id="imgseg" style="margin-bottom:6px"></div>
     <img id="img" alt="receipt">
   </div>
   <div id="cards"></div>
  </div>
 </div>
</div>
<div id="zoom"><img id="zimg"></div>
<script>
const D = __DATA__;
const F = D.fields, TH = D.threshold;
let lang = "ml", cur = null, imgMode = "img";
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const NAMES = {rapidocr:"RapidOCR", paddleocr:"PaddleOCR", tesseract:"Tesseract"};

function methodsOf(it){ // [key, title, fields, extra]
  const e = it.engines[lang];
  return [
    ["gold","GOLD · VLM on the original", it.gold, {gold:true}],
    ["vlm","VLM · this photo", it.vlm, {note: it.is_original ? "same photo as gold" : ""}],
    ...D.engines.map(k => [k, NAMES[k]+" + rules", e[k].fields, {sec:e[k].sec, text:e[k].text}]),
    ["merge","MERGE · "+D.engines.map(k=>NAMES[k]).join(" + "), it.merge[lang], {merge:true}]
  ];
}
function tally(fields){ // right / scored / flagged / silent
  let r=0,n=0,fl=0,si=0;
  if(!fields) return {r,n,fl,si};
  for(const f of F){const x=fields[f]; if(x.ok===null) continue; n++; if(x.ok) r++; if(x.flag) fl++; if(!x.ok && !x.flag) si++;}
  return {r,n,fl,si};
}
function fieldHTML(name, x, isGold){
  if(!x) return `<div class="f"><div class="fn">${name}</div><div class="fv"><i>no result</i></div></div>`;
  let cls = "", tags = "";
  if(!isGold && x.ok!==null){
    cls = x.ok ? "ok" : "bad";
    if(x.flag) tags += `<span class="tag ${x.ok?'rev':'caught'}">${x.ok?'REVIEW (was right)':'REVIEW · error caught'}</span>`;
    else if(!x.ok) tags += `<span class="tag sil">SILENT ERROR</span>`;
  } else if(!isGold && x.flag) tags += `<span class="tag rev">REVIEW</span>`;
  const v = (x.v===null||x.v===undefined) ? "<i>— not found</i>" : esc(typeof x.v==="number" ? x.v.toFixed(2) : x.v);
  let votes = "";
  if(x.votes){
    votes = `<div class="votes">` + Object.entries(x.votes).map(([k,v])=>`<div><span>${esc(k)}</span><span class="w">${v===null?"<i>—</i>":esc(v)}</span></div>`).join("")
          + (x.notes&&x.notes.length ? `<div><span>note</span><span class="w">${esc(x.notes[0])}</span></div>`:"") + `</div>`;
  }
  const c = isGold ? "" : `<span>${Math.round(x.c*100)}%${tags}</span>`;
  const bar = isGold ? "" : `<div class="bar"><div style="width:${Math.round(x.c*100)}%"></div></div>`;
  return `<div class="f ${cls}"><div class="fn"><span>${name}</span>${c}</div><div class="fv">${v}</div>${bar}${votes}</div>`;
}
function render(){
  const it = D.items[cur]; if(!it) return;
  $("#meta").innerHTML = [
    `<span class="chip"><b>${it.id}</b></span>`,
    `<span class="chip">defect: <b>${it.is_original?"none (original)":it.condition}</b></span>`,
    `<span class="chip">receipt: <b>${it.source}</b></span>`,
    ...(it.quality ? [`<span class="chip">blur <b>${it.quality.blur}</b></span>`,`<span class="chip">brightness <b>${it.quality.brightness}</b></span>`,
      `<span class="chip">skew <b>${it.quality.skew_deg}°</b></span>`,`<span class="chip">fixes <b>${it.quality.fixes}</b></span>`] : []),
    ...(it.border ? [`<span class="chip">border <b>${it.border.found?"found":"not found"}</b> (${it.border.method}, ${it.border.score})</span>`] : [])
  ].join("");
  // image switch
  const modes = [["img","Photo"]]; if(it.cleaned) modes.push(["cleaned","Flattened + cleaned"]);
  if(!it.is_original) modes.push(["orig","Clean original"]);
  if(!modes.find(m=>m[0]===imgMode)) imgMode = "img";
  $("#imgseg").innerHTML = modes.map(m=>`<button data-m="${m[0]}" class="${m[0]===imgMode?'on':''}">${m[1]}</button>`).join("");
  $("#img").src = imgMode==="orig" ? D.items[it.source].img : it[imgMode];
  // cards
  $("#cards").innerHTML = methodsOf(it).map(([key,title,fields,ex])=>{
    const t = tally(fields), isGold = !!ex.gold;
    const sub = isGold ? "" : fields ? `<small>${t.r}/${t.n} right · ${t.fl} flagged${t.si?` · <b style="color:var(--bad)">${t.si} silent</b>`:""}${ex.sec?` · ${ex.sec}s`:""}</small>` : "<small>no result</small>";
    const body = F.map(f=>fieldHTML(f, fields&&fields[f], isGold)).join("");
    const txt = ex.text ? `<details><summary>OCR text</summary><pre>${esc(ex.text)}</pre></details>` : "";
    return `<div class="card ${ex.merge?'merge':''} ${isGold?'gold':''}"><h3><span>${esc(title)}</span>${sub}</h3>${body}${txt}</div>`;
  }).join("");
  document.querySelectorAll("#side .it").forEach(e=>e.classList.toggle("sel", e.dataset.id===cur));
}
function dotFor(fields){const t=tally(fields); if(!fields||!t.n) return "dot"; return "dot "+(t.si?"r":(t.r===t.n?"g":"y"));}
function buildSide(){
  const cond=$("#fcond").value, onlySil=$("#fsil").checked, onlyVlm=$("#fvlm").checked;
  const ids = D.ids.filter(id=>{
    const it=D.items[id];
    if(cond && it.condition!==cond) return false;
    if(onlySil && !tally(it.merge[lang]).si) return false;
    if(onlyVlm){const t=tally(it.vlm); if(it.is_original || t.r===t.n) return false;}
    return true;
  });
  $("#side").innerHTML = ids.map(id=>{
    const it=D.items[id];
    return `<div class="it" data-id="${id}"><span class="id">${id}</span><span class="dots" title="VLM · merge">`
      + `<span class="${dotFor(it.is_original?null:it.vlm)}"></span><span class="${dotFor(it.merge[lang])}"></span></span></div>`;
  }).join("") || "<div class='it'>no photo matches</div>";
  if(ids.length && !ids.includes(cur)) cur = ids[0];
  render();
}
function scoreboard(){
  const rows = [["vlm","VLM (this photo)"], ...D.engines.map(k=>[k,NAMES[k]+" + rules"]), ["merge","MERGE (vote)"]];
  const trs = rows.map(([k,name])=>{
    let n=0,r=0,fl=0,si=0;
    for(const id of D.ids){const it=D.items[id]; if(it.is_original) continue;
      const fields = k==="vlm"?it.vlm : k==="merge"?it.merge[lang] : it.engines[lang][k].fields;
      const t=tally(fields); n+=t.n; r+=t.r; fl+=t.fl; si+=t.si;}
    const unf=n-fl, pc=x=>(100*x).toFixed(1)+"%";
    return `<tr class="${k==='merge'?'m':''}"><td>${name}</td><td>${n}</td><td>${pc(r/n)}</td><td>${pc(fl/n)}</td><td>${unf?pc((unf-si)/unf):"-"}</td><td>${si}</td><td>${pc(1-si/n)}</td></tr>`;
  }).join("");
  $("#score").innerHTML = `<b>Scoreboard</b> — damaged photos only, agreement with the gold, ${lang==="ml"?"multilingual":"English"} OCR runs. “After human” assumes every flagged field is corrected perfectly.`
    + `<table><tr><th>method</th><th>fields</th><th>raw accuracy</th><th>flagged</th><th>accuracy of unflagged</th><th>silent errors</th><th>accuracy after human</th></tr>${trs}</table>`;
}
// wiring
const conds=[...new Set(D.ids.map(i=>D.items[i].condition))].sort();
$("#fcond").innerHTML += conds.map(c=>`<option>${c}</option>`).join("");
$("#fcond").onchange=$("#fsil").onchange=$("#fvlm").onchange=buildSide;
$("#langseg").onclick=e=>{const l=e.target.dataset.l; if(!l) return; lang=l;
  document.querySelectorAll("#langseg button").forEach(b=>b.classList.toggle("on",b.dataset.l===l)); scoreboard(); buildSide();};
$("#side").onclick=e=>{const r=e.target.closest(".it"); if(r&&r.dataset.id){cur=r.dataset.id; render();}};
$("#imgseg").onclick=e=>{const m=e.target.dataset.m; if(m){imgMode=m; render();}};
$("#sbtn").onclick=()=>{const s=$("#score"); s.style.display=s.style.display==="block"?"none":"block"; scoreboard();};
$("#img").onclick=()=>{$("#zimg").src=$("#img").src; $("#zoom").style.display="flex";};
$("#zoom").onclick=()=>$("#zoom").style.display="none";
document.addEventListener("keydown",e=>{
  if(e.target.tagName==="SELECT") return;
  const els=[...document.querySelectorAll("#side .it[data-id]")]; const i=els.findIndex(x=>x.dataset.id===cur);
  if(["ArrowRight","ArrowDown","j"].includes(e.key) && i<els.length-1){cur=els[i+1].dataset.id; render(); els[i+1].scrollIntoView({block:"nearest"});}
  if(["ArrowLeft","ArrowUp","k"].includes(e.key) && i>0){cur=els[i-1].dataset.id; render(); els[i-1].scrollIntoView({block:"nearest"});}
  if(e.key==="Escape") $("#zoom").style.display="none";
});
cur = D.ids.find(i=>!D.items[i].is_original) || D.ids[0];
buildSide(); scoreboard();
</script></body></html>
"""

if __name__ == "__main__":
    main()

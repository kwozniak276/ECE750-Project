#!/usr/bin/env python3
"""Step through solved jobs in a browser, to eyeball that the pieces work.

Reads a run file and writes a self-contained HTML page: pick an instance,
click Step, and watch the worker move. Each frame shows the action taken, the
training label the step would produce, and the Manhattan heuristic's estimate,
so a wrong heuristic or a broken transition shows up immediately.

    python3 scripts/visualize.py --run runs/small__worker_b1600.json --open
    python3 scripts/visualize.py --scenario scenarios/small.json --budget 5000

Given a scenario rather than a run it solves the instances itself, which is
the quickest way to look at a layout you have just generated.
"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warehouse.agents.agent import Agent
from warehouse.data.scenario import Scenario
from warehouse.data.trace import RunFile
from warehouse.env.layout import Layout
from warehouse.heuristics.manhattan import ManhattanHeuristic

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
 :root{--bg:#14161a;--panel:#1d2026;--line:#2e333d;--ink:#e6e8ec;--dim:#8b93a1;
       --shelf:#343a45;--floor:#232832;--accent:#5b9dd9}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--ink);
      font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
 .wrap{max-width:980px;margin:0 auto;padding:24px}
 h1{font-size:16px;font-weight:600;margin:0 0 2px}
 .sub{color:var(--dim);font-size:12px;margin-bottom:18px}
 .cols{display:flex;gap:24px;align-items:flex-start;flex-wrap:wrap}
 .board{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}
 #grid{display:grid;gap:2px}
 .cell{width:var(--cs);height:var(--cs);background:var(--floor);border-radius:3px;
       position:relative;display:flex;align-items:center;justify-content:center}
 .cell.shelf{background:var(--shelf)}
 .cell.target{outline:2px dashed var(--tc);outline-offset:-3px}
 .box{position:absolute;inset:14%;border-radius:4px;display:flex;align-items:center;
      justify-content:center;font-size:11px;font-weight:700;color:#10131a}
 .box.placed{opacity:.55}
 .agent{position:absolute;inset:22%;border-radius:50%;background:var(--accent);
        border:2px solid #cfe2f5;z-index:2}
 .agent.holding{box-shadow:0 0 0 3px var(--hc)}
 .side{flex:1;min-width:300px}
 .panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;
        padding:14px;margin-bottom:12px}
 .row{display:flex;justify-content:space-between;padding:3px 0}
 .row span:first-child{color:var(--dim)}
 .big{font-size:20px;font-weight:700}
 button,select{background:#262b34;color:var(--ink);border:1px solid var(--line);
   border-radius:6px;padding:7px 13px;font:inherit;cursor:pointer}
 button:hover:not(:disabled){background:#30363f;border-color:#454c58}
 button:disabled{opacity:.35;cursor:default}
 .controls{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px}
 select{width:100%}
 .hint{color:var(--dim);font-size:11px;margin-top:10px}
 .bar{height:4px;background:var(--line);border-radius:2px;margin-top:10px;overflow:hidden}
 .bar div{height:100%;background:var(--accent);width:0;transition:width .12s}
 .warn{color:#e0a458}
</style></head><body><div class="wrap">
<h1>__TITLE__</h1>
<div class="sub" id="meta"></div>
<div class="cols">
  <div class="board"><div id="grid"></div></div>
  <div class="side">
    <div class="panel">
      <select id="pick"></select>
      <div class="controls">
        <button id="back">&larr; Back</button>
        <button id="step">Step &rarr;</button>
        <button id="play">Play</button>
        <button id="reset">Reset</button>
      </div>
      <div class="bar"><div id="prog"></div></div>
      <div class="hint">Arrow keys step, space plays, R resets.</div>
    </div>
    <div class="panel">
      <div class="row"><span>step</span><span class="big" id="t">0</span></div>
      <div class="row"><span>action</span><span id="act">&mdash;</span></div>
      <div class="row"><span>label (steps left)</span><span id="lab">&mdash;</span></div>
      <div class="row"><span>h manhattan</span><span id="h">&mdash;</span></div>
      <div class="row"><span>h &minus; label</span><span id="gap">&mdash;</span></div>
    </div>
    <div class="panel">
      <div class="row"><span>plan cost</span><span id="cost"></span></div>
      <div class="row"><span>expansions</span><span id="exp"></span></div>
      <div class="row"><span>solutions found</span><span id="inc"></span></div>
      <div class="row"><span>proved optimal</span><span id="opt"></span></div>
    </div>
  </div>
</div></div>
<script>
const D = __DATA__;
const PAL = ["#e8b84b","#6fcf97","#df7b7b","#9b8cf0","#4fc3d9","#e08cc0","#b5cc5a","#d9915b"];
const g = document.getElementById("grid"), pick = document.getElementById("pick");
let ti = 0, t = 0, timer = null;

D.traces.forEach((tr,i)=>{
  const o=document.createElement("option"); o.value=i;
  o.textContent=`instance ${tr.instance_id} — cost ${tr.cost}, ${tr.expansions} expansions`;
  pick.appendChild(o);
});

g.style.gridTemplateColumns = `repeat(${D.width}, var(--cs))`;
g.style.setProperty("--cs", Math.max(22, Math.min(46, Math.floor(430/D.width)))+"px");
const cells=[];
for(let c=0;c<D.width*D.height;c++){
  const d=document.createElement("div"); d.className="cell";
  if(D.shelves.includes(c)) d.classList.add("shelf");
  const ti2=D.targets.indexOf(c);
  if(ti2>=0){ d.classList.add("target"); d.style.setProperty("--tc",PAL[ti2%PAL.length]); }
  g.appendChild(d); cells.push(d);
}

function render(){
  const tr=D.traces[ti], f=tr.frames[t];
  cells.forEach(c=>{c.querySelectorAll(".box,.agent").forEach(e=>e.remove());});
  f.boxes.forEach((cell,b)=>{
    if(b===f.carried) return;
    const e=document.createElement("div");
    e.className="box"+(cell===D.targets[b]?" placed":"");
    e.style.background=PAL[b%PAL.length]; e.textContent=b;
    cells[cell].appendChild(e);
  });
  const a=document.createElement("div"); a.className="agent";
  if(f.carried>=0){ a.classList.add("holding");
    a.style.setProperty("--hc",PAL[f.carried%PAL.length]); }
  cells[f.agent].appendChild(a);

  document.getElementById("t").textContent=`${t} / ${tr.cost}`;
  document.getElementById("act").textContent=f.action||"—";
  document.getElementById("lab").textContent=f.label;
  document.getElementById("h").textContent=f.h;
  const gap=f.h-f.label;
  const gEl=document.getElementById("gap");
  gEl.textContent=gap; gEl.className=gap>0?"warn":"";
  gEl.title=gap>0?"h exceeds the label: inadmissible on this path":"";
  document.getElementById("cost").textContent=tr.cost;
  document.getElementById("exp").textContent=tr.expansions;
  document.getElementById("inc").textContent=tr.n_incumbents;
  document.getElementById("opt").textContent=tr.exhausted?"yes":"no";
  document.getElementById("prog").style.width=(100*t/Math.max(1,tr.cost))+"%";
  document.getElementById("back").disabled=(t===0);
  document.getElementById("step").disabled=(t>=tr.cost);
  document.getElementById("meta").textContent=
    `${D.agent} · budget ${D.budget} · weight ${D.weight} · `+
    `${D.width}×${D.height} grid, ${D.n_boxes} boxes · `+
    `${D.traces.length} solved instances`;
}
function stop(){ if(timer){clearInterval(timer);timer=null;
  document.getElementById("play").textContent="Play";} }
function step(d){ const m=D.traces[ti].cost;
  t=Math.max(0,Math.min(m,t+d)); if(t>=m) stop(); render(); }

document.getElementById("step").onclick=()=>{stop();step(1)};
document.getElementById("back").onclick=()=>{stop();step(-1)};
document.getElementById("reset").onclick=()=>{stop();t=0;render()};
document.getElementById("play").onclick=e=>{
  if(timer) return stop();
  if(t>=D.traces[ti].cost) t=0;
  e.target.textContent="Pause"; timer=setInterval(()=>step(1),260);
};
pick.onchange=()=>{stop();ti=+pick.value;t=0;render()};
addEventListener("keydown",e=>{
  if(e.key==="ArrowRight"){stop();step(1)}
  else if(e.key==="ArrowLeft"){stop();step(-1)}
  else if(e.key===" "){e.preventDefault();document.getElementById("play").click()}
  else if(e.key.toLowerCase()==="r"){stop();t=0;render()}
});
render();
</script></body></html>
"""


def build_payload(layout: Layout, traces, agent_name, budget, weight, limit):
    """Pre-render every frame in Python so the page only has to draw."""
    h = ManhattanHeuristic(layout)
    out = []
    for tr in traces[:limit]:
        frames = []
        for i, s in enumerate(tr.states):
            frames.append({
                "agent": s.agent,
                "boxes": [s.box_cell(b) for b in range(layout.n_boxes)],
                "carried": s.carried,
                "action": tr.actions[i - 1].label if i else "",
                "label": tr.cost - i,
                "h": int(h.value(s)),
            })
        out.append({
            "instance_id": tr.instance_id, "cost": tr.cost,
            "expansions": tr.expansions, "n_incumbents": tr.n_incumbents,
            "exhausted": tr.exhausted, "frames": frames,
        })
    return {
        "width": layout.width, "height": layout.height,
        "shelves": sorted(layout.shelves), "targets": list(layout.targets),
        "n_boxes": layout.n_boxes, "agent": agent_name,
        "budget": budget, "weight": weight, "traces": out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="a run file from runs/")
    src.add_argument("--scenario", help="a scenario file; solved on the spot")
    ap.add_argument("--budget", type=int, default=10_000, help="with --scenario")
    ap.add_argument("--weight", type=float, default=2.0, help="with --scenario")
    ap.add_argument("--limit", type=int, default=40, help="instances to embed")
    ap.add_argument("--out", default="runs/visualize.html")
    ap.add_argument("--open", action="store_true", help="open in a browser")
    args = ap.parse_args()

    if args.run:
        run = RunFile.load(args.run)
        layout = Layout.from_json(run.layout)
        traces = run.traces
        name, budget, weight = run.agent_name, run.budget, run.weight
        title = f"{run.scenario} · {run.agent_name}"
    else:
        scenario = Scenario.load(args.scenario)
        layout = scenario.layout
        worker = Agent(ManhattanHeuristic(layout), args.weight, args.budget, "live")
        traces = []
        for i, s in enumerate(scenario.instances[: args.limit]):
            tr = worker.work(layout, s, i)
            if tr:
                traces.append(tr)
        name, budget, weight = "live", args.budget, args.weight
        title = f"{scenario.name} · solved live"

    if not traces:
        sys.exit("nothing to show: no instance was solved")

    payload = build_payload(layout, traces, name, budget, weight, args.limit)
    html = (TEMPLATE
            .replace("__DATA__", json.dumps(payload, separators=(",", ":")))
            .replace("__TITLE__", title))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"{len(payload['traces'])} instances written to {out.resolve()}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    else:
        print("open it in a browser, or re-run with --open")


if __name__ == "__main__":
    main()

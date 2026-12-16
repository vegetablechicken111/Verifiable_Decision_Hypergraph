# -*- coding: utf-8 -*-
"""第六阶段：生成一个不依赖网络的单文件 HTML 可视化页面。

页面可以直接双击打开，不需要 CDN，也不需要前端构建步骤。它提供两种投影：

* **规则依赖视图**：超边 -> 超边，展示通过共享变量形成的依赖和环；
* **超边-变量视图**：超边 -> 变量，展示严格意义上的超图关联关系。

前者回答“规则之间怎么互相影响”，后者回答“为什么一条规则是一个 n 元对象，
而不是一串二元边”。

命令行用法：

    python main.py export
    python -m hgx.可视化

结果写入 ``out/hypergraph.html``。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import 配置 as config, 依赖图 as graph
from .模式定义 import Hyperedge

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>Verifiable Decision Hypergraph</title>
<style>
  :root{
    --bg:#0e1117; --panel:#161b22; --line:#30363d; --fg:#e6edf3; --dim:#8b949e;
    --af:#4e9af1; --hf:#f26d6d; --htn:#5ec26a; --cad:#f2a33c; --iface:#b07aa1;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}
  #app{display:flex;height:100vh}
  #left{flex:1;position:relative}
  canvas{display:block;width:100%;height:100%;cursor:grab}
  canvas:active{cursor:grabbing}
  #hud{position:absolute;top:12px;left:12px;background:rgba(22,27,34,.92);border:1px solid var(--line);
       border-radius:8px;padding:10px 12px;max-width:330px}
  #hud h1{margin:0 0 6px;font-size:14px;font-weight:600}
  #hud .sub{color:var(--dim);font-size:11px;margin-bottom:8px}
  .row{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
  button,select,input{background:#21262d;color:var(--fg);border:1px solid var(--line);
       border-radius:6px;padding:4px 8px;font-size:12px;font-family:inherit}
  button:hover{border-color:#8b949e}
  button.on{background:#1f6feb;border-color:#1f6feb}
  input{flex:1;min-width:110px}
  #legend{position:absolute;bottom:12px;left:12px;background:rgba(22,27,34,.92);border:1px solid var(--line);
       border-radius:8px;padding:8px 10px;font-size:11px}
  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
  #right{width:390px;background:var(--panel);border-left:1px solid var(--line);overflow-y:auto;padding:14px}
  #right h2{font-size:13px;margin:0 0 8px;color:var(--dim);font-weight:600;letter-spacing:.04em;text-transform:uppercase}
  #right h3{font-size:14px;margin:14px 0 4px}
  .kv{margin:3px 0}
  .k{color:var(--dim);display:inline-block;min-width:78px}
  code{background:#21262d;padding:1px 4px;border-radius:4px;font-size:11px}
  .atom{border-left:2px solid var(--line);padding:2px 0 2px 8px;margin:4px 0}
  .atom .q{color:var(--dim);font-size:11px;font-style:italic}
  .tag{display:inline-block;padding:1px 6px;border-radius:10px;font-size:10px;margin-right:4px}
  .muted{color:var(--dim)}
  #stat{position:absolute;top:12px;right:12px;background:rgba(22,27,34,.92);border:1px solid var(--line);
       border-radius:8px;padding:6px 10px;font-size:11px;color:var(--dim)}
</style>
</head>
<body>
<div id="app">
  <div id="left">
    <canvas id="c"></canvas>
    <div id="hud">
      <h1>Verifiable Decision Hypergraph</h1>
      <div class="sub" id="sub"></div>
      <div class="row">
        <button id="modeRule" class="on">规则依赖</button>
        <button id="modeBi">超边-变量</button>
        <button id="relayout">重排</button>
      </div>
      <div class="row">
        <input id="q" placeholder="搜索变量 / 规则 / 药物">
        <button id="clear">清除</button>
      </div>
    </div>
    <div id="stat"></div>
    <div id="legend"></div>
  </div>
  <div id="right"><h2>详情</h2><div id="detail" class="muted">点击一个节点。</div></div>
</div>
<script>
const DATA = __DATA__;
const COLORS = {AF:'#4e9af1',HF:'#f26d6d',HTN:'#5ec26a',CAD:'#f2a33c',IFACE:'#b07aa1'};
const canvas = document.getElementById('c'), ctx = canvas.getContext('2d');
let W=0,H=0,dpr=window.devicePixelRatio||1;
function resize(){ const r=canvas.parentElement.getBoundingClientRect(); W=r.width; H=r.height;
  canvas.width=W*dpr; canvas.height=H*dpr; ctx.setTransform(dpr,0,0,dpr,0,0); }
window.addEventListener('resize',()=>{resize();draw();});

let mode='rule', nodes=[], links=[], byId={}, selected=null, hovered=null, query='';
let view={x:0,y:0,k:1};

function buildRuleView(){
  nodes = DATA.hyperedges.map(h=>({id:h.id,label:h.head.var,kind:'rule',g:h.origin==='interface'?'IFACE':h.guideline,
      size:2.2+Math.min(6,h.tail.length), data:h, deg:0}));
  byId = Object.fromEntries(nodes.map(n=>[n.id,n]));
  links = DATA.dependency.map(d=>({s:d[0],t:d[1],via:d[2],kind:'dep'}));
  nodes.forEach(n=>n.deg=0);
  links.forEach(l=>{ if(byId[l.s])byId[l.s].deg++; if(byId[l.t])byId[l.t].deg++; });
}
function buildBiView(){
  nodes = [];
  DATA.hyperedges.forEach(h=>nodes.push({id:h.id,label:h.head.var,kind:'rule',
      g:h.origin==='interface'?'IFACE':h.guideline, size:3, data:h, deg:h.tail.length}));
  DATA.variables.forEach(v=>nodes.push({id:'V:'+v.name,label:v.name,kind:'var',
      g:'var', size:2, data:v, deg:0}));
  byId = Object.fromEntries(nodes.map(n=>[n.id,n]));
  links = [];
  DATA.hyperedges.forEach(h=>{
    links.push({s:h.id,t:'V:'+h.head.var,kind:'head'});
    h.tail.forEach(a=>links.push({s:h.id,t:'V:'+a.var,kind:'tail'}));
  });
  links.forEach(l=>{ if(byId[l.s])byId[l.s].deg++; if(byId[l.t])byId[l.t].deg++; });
}

function layout(){
  const n=nodes.length;
  nodes.forEach((nd,i)=>{ const a=2*Math.PI*i/n; nd.x=Math.cos(a)*260; nd.y=Math.sin(a)*260; });
  const idx=Object.fromEntries(nodes.map((nd,i)=>[nd.id,i]));
  const iters = n>900?90:160;
  for(let it=0;it<iters;it++){
    const k=1-it/iters;
    // repulsion, sampled for large graphs
    for(let i=0;i<n;i++){
      const a=nodes[i];
      for(let j=i+1;j<n;j++){
        if(n>700 && ((i*31+j*17)%7)!==0) continue;
        const b=nodes[j]; let dx=a.x-b.x, dy=a.y-b.y; let d2=dx*dx+dy*dy;
        if(d2<1){dx=Math.random()-.5;dy=Math.random()-.5;d2=1;}
        if(d2>90000) continue;
        const f=900*k/d2; a.x+=dx*f; a.y+=dy*f; b.x-=dx*f; b.y-=dy*f;
      }
    }
    // springs
    links.forEach(l=>{ const a=byId[l.s],b=byId[l.t]; if(!a||!b)return;
      let dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)||1;
      const target=l.kind==='dep'?70:55, f=(d-target)*0.012*k;
      dx/=d;dy/=d; a.x+=dx*f;a.y+=dy*f;b.x-=dx*f;b.y-=dy*f;
    });
    // centring
    nodes.forEach(nd=>{nd.x*=0.999;nd.y*=0.999;});
  }
  fit();
}
function fit(){
  if(!nodes.length)return;
  const xs=nodes.map(n=>n.x), ys=nodes.map(n=>n.y);
  const minx=Math.min(...xs),maxx=Math.max(...xs),miny=Math.min(...ys),maxy=Math.max(...ys);
  const w=Math.max(1,maxx-minx),h=Math.max(1,maxy-miny);
  const k=Math.min(W/(w+180),H/(h+180));
  view={k, x:W/2-(minx+maxx)/2*k, y:H/2-(miny+maxy)/2*k};
}

function draw(){
  ctx.clearRect(0,0,W,H);
  ctx.save(); ctx.translate(view.x,view.y); ctx.scale(view.k,view.k);
  // links
  ctx.lineWidth=Math.max(.4/view.k, .6);
  links.forEach(l=>{
    const a=byId[l.s], b=byId[l.t]; if(!a||!b)return;
    const hot = selected && (l.s===selected.id||l.t===selected.id);
    if(mode==='bi'){
      ctx.strokeStyle = l.kind==='head' ? 'rgba(242,109,109,.35)' : 'rgba(78,154,241,.22)';
    } else {
      ctx.strokeStyle = hot?'rgba(88,166,255,.9)':'rgba(139,148,158,.16)';
    }
    ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
  });
  // nodes
  nodes.forEach(nd=>{
    const r=nd.size+Math.min(4,Math.sqrt(nd.deg)*.8);
    let col = nd.kind==='var' ? '#8b949e' : (COLORS[nd.g]||'#8b949e');
    if(query && !(nd.label||'').toLowerCase().includes(query) && !(nd.id||'').toLowerCase().includes(query)) col='#2a3038';
    ctx.fillStyle=col;
    ctx.beginPath(); ctx.arc(nd.x,nd.y,r,0,7); ctx.fill();
    if(selected && nd.id===selected.id){ ctx.strokeStyle='#fff';ctx.lineWidth=2/view.k;ctx.stroke(); }
    if(view.k>1.1 || nd.deg>4){
      ctx.fillStyle='rgba(230,237,243,.82)'; ctx.font=`${10/view.k}px sans-serif`;
      ctx.fillText(nd.label.slice(0,26), nd.x+r+2, nd.y+3);
    }
  });
  ctx.restore();
}

canvas.addEventListener('mousedown',e=>{
  const r=canvas.getBoundingClientRect(), mx=e.clientX-r.left, my=e.clientY-r.top;
  const wx=(mx-view.x)/view.k, wy=(my-view.y)/view.k;
  let best=null,bd=1e9;
  nodes.forEach(nd=>{const d=Math.hypot(nd.x-wx,nd.y-wy); if(d<bd){bd=d;best=nd;}});
  if(best && bd < (best.size+8)/Math.max(.4,view.k)){ select(best); }
  else { drag={x:mx,y:my,vx:view.x,vy:view.y}; }
});
let drag=null;
canvas.addEventListener('mousemove',e=>{
  if(!drag)return; const r=canvas.getBoundingClientRect();
  view.x=drag.vx+(e.clientX-r.left-drag.x); view.y=drag.vy+(e.clientY-r.top-drag.y); draw();
});
window.addEventListener('mouseup',()=>drag=null);
canvas.addEventListener('wheel',e=>{
  e.preventDefault(); const r=canvas.getBoundingClientRect();
  const mx=e.clientX-r.left,my=e.clientY-r.top;
  const k=Math.max(.15,Math.min(5,view.k*(e.deltaY<0?1.12:.89)));
  view.x=mx-(mx-view.x)*k/view.k; view.y=my-(my-view.y)*k/view.k; view.k=k; draw();
},{passive:false});

function esc(s){return String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function select(nd){
  selected=nd; draw();
  const el=document.getElementById('detail');
  if(nd.kind==='var'){
    const v=nd.data, users=DATA.hyperedges.filter(h=>h.tail.some(a=>a.var===v.name));
    el.innerHTML=`<h3>${esc(v.name)}</h3>
      <div class="kv"><span class="k">类型</span>${esc(v.vtype)}</div>
      <div class="kv"><span class="k">取值</span>${esc((v.values||[]).join(', ')||'—')}</div>
      <div class="kv"><span class="k">单位</span>${esc(v.unit||'—')}</div>
      <div class="kv"><span class="k">所属</span>${esc(v.domain||'—')}</div>
      <div class="kv"><span class="k">被读取</span>${users.length} 条规则</div>
      <h3>读取它的规则</h3>${users.slice(0,25).map(h=>`<div class="atom">${esc(h.id)} · ${esc(h.head.var)}</div>`).join('')||'<span class="muted">无</span>'}`;
    return;
  }
  const h=nd.data;
  const atoms=h.tail.map(a=>`<div class="atom"><code>${a.negated?'NOT ':''}${esc(a.var)} ${esc(a.op)} ${esc(a.value)}</code>
      <div class="q">“${esc(a.quote||'—')}”</div></div>`).join('');
  el.innerHTML=`<h3>${esc(h.id)}</h3>
    <div><span class="tag" style="background:${COLORS[nd.g]||'#555'}22;color:${COLORS[nd.g]||'#aaa'}">${esc(nd.g)}</span>
    <span class="tag" style="background:#21262d">${esc(h.kind)}</span>
    <span class="tag" style="background:#21262d">risk ${esc(h.risk_level)}</span></div>
    <div class="kv"><span class="k">章节</span>${esc(h.section)}</div>
    <div class="kv"><span class="k">COR/LOE</span>${esc(h.cor||'—')} / ${esc(h.loe||'—')}</div>
    <div class="kv"><span class="k">人群</span>${esc(h.population||'—')}</div>
    <h3>前件 T（合取）</h3>${atoms||'<span class="muted">空</span>'}
    <h3>结论 h</h3><div class="atom"><code>${esc(h.head.var)} = ${esc(h.head.value)}</code>
      <div class="q">“${esc(h.head.quote||'—')}”</div></div>
    <h3>守卫</h3><div class="kv"><span class="k">优先级</span>${esc(h.guard?.priority)}</div>
      <div class="kv"><span class="k">时序</span>${esc(h.guard?.temporality)}</div>
      <div class="kv"><span class="k">例外</span>${esc(h.guard?.exception||'—')}</div>
    <h3>理由</h3><div class="muted">${esc(h.rationale||'—')}</div>
    ${h.citation?`<h3>出处</h3><div class="muted">${esc(h.citation)}</div>`:''}
    <h3>依赖</h3><div class="muted">出边 ${DATA.dependency.filter(d=>d[0]===h.id).length} · 入边 ${DATA.dependency.filter(d=>d[1]===h.id).length}</div>`;
}

function setMode(m){
  mode=m;
  document.getElementById('modeRule').classList.toggle('on',m==='rule');
  document.getElementById('modeBi').classList.toggle('on',m==='bi');
  m==='rule'?buildRuleView():buildBiView();
  selected=null; layout(); draw(); updateStat();
}
function updateStat(){
  document.getElementById('stat').textContent =
    `${nodes.length} 节点 · ${links.length} 边 · 巨 SCC ${DATA.meta.scc.giant_size}/${DATA.meta.scc.nodes}`;
}
document.getElementById('modeRule').onclick=()=>setMode('rule');
document.getElementById('modeBi').onclick=()=>setMode('bi');
document.getElementById('relayout').onclick=()=>{layout();draw();};
document.getElementById('q').oninput=e=>{query=e.target.value.trim().toLowerCase();draw();};
document.getElementById('clear').onclick=()=>{document.getElementById('q').value='';query='';selected=null;
  document.getElementById('detail').innerHTML='<span class="muted">点击一个节点。</span>';draw();};

document.getElementById('legend').innerHTML =
  ['AF','HF','HTN','CAD','IFACE'].map(g=>`<div><span class="dot" style="background:${COLORS[g]}"></span>${
    {AF:'心房颤动',HF:'心力衰竭',HTN:'高血压',CAD:'冠心病',IFACE:'接口层'}[g]}</div>`).join('');
document.getElementById('sub').textContent =
  `${DATA.meta.total} 条超边 · ${DATA.meta.variables} 个变量 · ${DATA.meta.dependency_arcs} 条规则依赖`;

resize(); buildRuleView(); layout(); draw(); updateStat();
</script>
</body>
</html>
"""


def build_payload(graph_data: dict) -> dict:
    edges = [Hyperedge.from_dict(d) for d in graph_data["hyperedges"]]
    adj, via = graph.build_dependency(edges)
    dependency = [[u, v, "|".join(sorted(vars_)[:4])] for (u, v), vars_ in via.items()]
    slim = []
    for e in edges:
        slim.append(
            {
                "id": e.id,
                "guideline": e.guideline,
                "origin": e.origin,
                "section": e.section,
                "cor": e.cor,
                "loe": e.loe,
                "kind": e.kind,
                "risk_level": e.risk_level,
                "population": e.population,
                "rationale": e.rationale,
                "citation": e.citation,
                "head": {"var": e.head.var, "value": e.head.value, "quote": e.head.quote},
                "tail": [
                    {"var": a.var, "op": a.op, "value": a.value, "negated": a.negated, "quote": a.quote}
                    for a in e.tail
                ],
                "guard": {"priority": e.guard.priority, "temporality": e.guard.temporality,
                          "exception": e.guard.exception},
            }
        )
    variables = [
        {"name": v["name"], "vtype": v.get("vtype", ""), "unit": v.get("unit", ""),
         "domain": v.get("domain", ""), "values": v.get("values", [])}
        for v in graph_data["variables"]
    ]
    return {
        "meta": graph_data["meta"],
        "hyperedges": slim,
        "variables": variables,
        "dependency": dependency,
    }


def render(graph_data: dict | None = None, path: Path | None = None) -> Path:
    data = graph_data or json.loads(config.GRAPH_JSON.read_text(encoding="utf-8"))
    payload = build_payload(data)
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    out = path or config.HTML_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(render())

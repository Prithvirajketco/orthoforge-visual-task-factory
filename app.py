"""Interactive FastAPI dashboard for OrthoForge live task generation, proof inspection, and VLM failure analysis."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from orthoforge.dataset import load_dataset
from orthoforge.generators import build_task_stub
from orthoforge.quality_gates import evaluate_quality_gates
from orthoforge.renderer import render_task_image
from orthoforge.schemas import Difficulty, TaskFamily, TaskPackage

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "benchmark"
LIVE_DIR = ROOT / "data" / "live"
RESULTS_PATH = ROOT / "results" / "eval_records.jsonl"
SUMMARY_PATH = ROOT / "results" / "eval_records.summary.json"

app = FastAPI(title="OrthoForge Visual Task Factory")


class GenerateRequest(BaseModel):
    family: TaskFamily
    difficulty: Difficulty
    seed: Optional[int] = None


def _get_all_tasks() -> list[TaskPackage]:
    tasks: list[TaskPackage] = []
    if (DATA_DIR / "tasks.jsonl").exists():
        tasks.extend(load_dataset(DATA_DIR))
    if (LIVE_DIR / "tasks.jsonl").exists():
        tasks.extend(load_dataset(LIVE_DIR))
    return tasks


@app.get("/api/tasks")
def list_tasks(family: Optional[str] = None, difficulty: Optional[str] = None) -> list[dict]:
    tasks = _get_all_tasks()
    out = []
    for t in tasks:
        if family and t.family.value != family:
            continue
        if difficulty and t.difficulty.value != difficulty:
            continue
        out.append(t.model_dump())
    return out


@app.get("/api/image/{task_id}")
def get_image(task_id: str) -> FileResponse:
    for base in (DATA_DIR, LIVE_DIR):
        p = base / "images" / f"{task_id}.png"
        if p.exists():
            return FileResponse(p, media_type="image/png")
    raise HTTPException(status_code=404, detail="Blueprint image not found")


@app.post("/api/generate")
def generate_live_task(req: GenerateRequest) -> dict:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    seed = req.seed if req.seed is not None else random.randint(10000, 999999)

    for attempt in range(15):
        cand_seed = seed + attempt
        task_id = f"LIVE_{req.family.value[:4].upper()}_{req.difficulty.value[:3].upper()}_{cand_seed}"
        rel_img = f"images/{task_id}.png"
        abs_img = LIVE_DIR / rel_img
        stub = build_task_stub(task_id, cand_seed, req.family, req.difficulty, rel_img)
        meta = render_task_image(stub, abs_img)
        gate = evaluate_quality_gates(stub, meta)
        if gate.passed:
            verified = stub.model_copy(update={"quality_gates": gate})
            with (LIVE_DIR / "tasks.jsonl").open("a", encoding="utf-8") as f:
                f.write(verified.model_dump_json() + "\n")
            return verified.model_dump()
        if abs_img.exists():
            abs_img.unlink()

    raise HTTPException(status_code=500, detail="Could not generate a task passing all quality gates")


@app.get("/api/eval")
def get_eval_results() -> dict:
    summary = {}
    records = []
    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return {"summary": summary, "records": records}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OrthoForge — Pantone CAD Visual Task Studio</title>
<style>
  /* Curated Pantone Coated & Textile Palette */
  :root {
    --p-paper: #F4F3EF;       /* PANTONE 11-0601 TCX Bright White Paper */
    --p-white: #FFFFFF;
    --p-ink: #1C1C1B;         /* PANTONE Black 6 C */
    --p-gray-cool: #53565A;   /* PANTONE Cool Gray 11 C */
    --p-gray-warm: #D7D5CE;   /* PANTONE Warm Gray 2 C */
    --p-cobalt: #0033A0;      /* PANTONE 286 C (Engineering Cobalt) */
    --p-orange: #FC4C02;      /* PANTONE 1655 C (Safety Orange) */
    --p-emerald: #00843D;     /* PANTONE 348 C (Precision Green) */
    --p-crimson: #C8102E;     /* PANTONE 186 C (Signal Crimson) */
    --p-amber: #FFB81C;       /* PANTONE 1235 C (Industrial Gold) */
    --p-teal: #00778B;        /* PANTONE 7712 C (Drafting Teal) */
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Helvetica Neue", "Segoe UI", Arial, sans-serif;
    background-color: var(--p-paper);
    background-image:
      linear-gradient(to right, rgba(28, 28, 27, 0.04) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(28, 28, 27, 0.04) 1px, transparent 1px);
    background-size: 28px 28px;
    color: var(--p-ink);
  }
  .pantone-strip {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    height: 8px;
  }
  header {
    padding: 14px 24px;
    border-bottom: 2px solid var(--p-ink);
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--p-white);
    gap: 16px;
    flex-wrap: wrap;
  }
  header h1 {
    margin: 0;
    font-size: 1.3rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    text-transform: uppercase;
  }
  header h1 span {
    background: var(--p-cobalt);
    color: var(--p-white);
    padding: 2px 8px;
    margin-right: 6px;
  }
  .sub {
    color: var(--p-gray-cool);
    font-size: 0.8rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    margin-top: 3px;
  }
  .swatch-legend {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
  }
  .swatch-pill {
    display: flex;
    align-items: center;
    gap: 6px;
    border: 1.5px solid var(--p-ink);
    background: var(--p-white);
    padding: 3px 8px;
    font-size: 0.7rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-weight: 700;
  }
  .swatch-dot {
    width: 11px;
    height: 11px;
    border: 1px solid var(--p-ink);
  }
  .layout {
    display: grid;
    grid-template-columns: 340px 1fr;
    min-height: calc(100vh - 82px);
  }
  .sidebar {
    border-right: 2px solid var(--p-ink);
    padding: 16px;
    background: var(--p-white);
    overflow-y: auto;
    max-height: calc(100vh - 82px);
  }
  .main {
    padding: 22px 28px;
    overflow-y: auto;
    max-height: calc(100vh - 82px);
  }
  .section-label {
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--p-gray-cool);
    margin-bottom: 8px;
  }
  .card {
    background: var(--p-white);
    border: 1.5px solid var(--p-ink);
    padding: 18px;
    margin-bottom: 18px;
    box-shadow: 4px 4px 0 rgba(28, 28, 27, 0.12);
  }
  .controls { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  select, button {
    background: var(--p-white);
    color: var(--p-ink);
    border: 1.5px solid var(--p-ink);
    padding: 7px 10px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
  }
  select:focus { outline: 2px solid var(--p-cobalt); }
  button.primary {
    background: var(--p-orange);
    color: var(--p-white);
    border: 1.5px solid var(--p-ink);
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    box-shadow: 2px 2px 0 var(--p-ink);
  }
  button.primary:hover { background: #E04402; transform: translate(-1px, -1px); }
  .task-item {
    padding: 9px 11px;
    border: 1.5px solid var(--p-gray-warm);
    border-left-width: 5px;
    cursor: pointer;
    margin-bottom: 7px;
    background: var(--p-paper);
    transition: all 0.1s ease;
  }
  .task-item:hover { border-color: var(--p-ink); background: var(--p-white); }
  .task-item.active {
    border-color: var(--p-ink);
    background: #EEF2FF;
    box-shadow: 2px 2px 0 var(--p-ink);
  }
  .fam-tolerance_fit { border-left-color: var(--p-amber); }
  .fam-ortho_projection { border-left-color: var(--p-cobalt); }
  .fam-cross_view_holes { border-left-color: var(--p-emerald); }
  .fam-wall_clearance { border-left-color: var(--p-orange); }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    font-size: 0.72rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border: 1px solid var(--p-ink);
    margin-right: 4px;
  }
  .b-ok { background: var(--p-emerald); color: var(--p-white); }
  .b-bad { background: var(--p-crimson); color: var(--p-white); }
  .b-cobalt { background: var(--p-cobalt); color: var(--p-white); }
  .b-amber { background: var(--p-amber); color: var(--p-ink); }
  .b-orange { background: var(--p-orange); color: var(--p-white); }
  .b-teal { background: var(--p-teal); color: var(--p-white); }
  .pantone-kpi-grid {
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .pantone-chip {
    width: 225px;
    border: 1.5px solid var(--p-ink);
    background: var(--p-white);
    box-shadow: 3px 3px 0 var(--p-ink);
  }
  .pantone-chip-top {
    padding: 12px 14px;
    color: var(--p-white);
    font-size: 1.45rem;
    font-weight: 800;
    border-bottom: 1.5px solid var(--p-ink);
  }
  .pantone-chip-top span { font-size: 0.82rem; font-weight: 600; opacity: 0.9; }
  .pantone-chip-body { padding: 8px 12px; }
  .pantone-code {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    color: var(--p-gray-cool);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  .pantone-label { font-size: 0.8rem; font-weight: 700; margin-top: 2px; }
  .blueprint-img {
    width: 100%;
    max-width: 940px;
    border: 2px solid var(--p-ink);
    background: var(--p-white);
    display: block;
  }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  ul.proof {
    margin: 8px 0 0;
    padding-left: 18px;
    color: var(--p-ink);
    font-size: 0.88rem;
    line-height: 1.55;
  }
  pre {
    background: var(--p-paper);
    border: 1px solid var(--p-gray-warm);
    padding: 10px;
    overflow-x: auto;
    font-size: 0.79rem;
    color: var(--p-ink);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    white-space: pre-wrap;
  }
</style>
</head>
<body>
<div class="pantone-strip">
  <div style="background:#0033A0;"></div>
  <div style="background:#FC4C02;"></div>
  <div style="background:#FFB81C;"></div>
  <div style="background:#00843D;"></div>
  <div style="background:#00778B;"></div>
  <div style="background:#C8102E;"></div>
</div>
<header>
  <div>
    <h1><span>ORTHOFORGE</span> CAD VISUAL TASK FACTORY</h1>
    <div class="sub">PARAMETRIC ENGINEERING BLUEPRINTS · EXACT SOLVER GROUND TRUTH · VLM BENCHMARK</div>
  </div>
  <div class="swatch-legend">
    <div class="swatch-pill"><span class="swatch-dot" style="background:#0033A0;"></span>PMS 286 C</div>
    <div class="swatch-pill"><span class="swatch-dot" style="background:#FC4C02;"></span>PMS 1655 C</div>
    <div class="swatch-pill"><span class="swatch-dot" style="background:#00843D;"></span>PMS 348 C</div>
    <div class="swatch-pill"><span class="swatch-dot" style="background:#FFB81C;"></span>PMS 1235 C</div>
    <div id="headerStats" class="swatch-pill" style="background:#1C1C1B;color:#FFFFFF;">Loading...</div>
  </div>
</header>
<div class="layout">
  <aside class="sidebar">
    <div class="section-label">Live Task Factory</div>
    <div class="controls">
      <select id="genFamily">
        <option value="tolerance_fit">tolerance_fit</option>
        <option value="ortho_projection">ortho_projection</option>
        <option value="cross_view_holes">cross_view_holes</option>
        <option value="wall_clearance">wall_clearance</option>
      </select>
      <select id="genDiff">
        <option value="easy">easy</option>
        <option value="medium" selected>medium</option>
        <option value="hard">hard</option>
      </select>
      <button class="primary" onclick="generateLive()">+ Generate</button>
    </div>
    <hr style="border:none;border-top:1.5px solid var(--p-gray-warm);margin:14px 0;">
    <div class="section-label">Benchmark Task Index</div>
    <div class="controls">
      <select id="filterFam" onchange="renderTaskList()">
        <option value="">All Families</option>
        <option value="tolerance_fit">tolerance_fit</option>
        <option value="ortho_projection">ortho_projection</option>
        <option value="cross_view_holes">cross_view_holes</option>
        <option value="wall_clearance">wall_clearance</option>
      </select>
      <select id="filterDiff" onchange="renderTaskList()">
        <option value="">All Difficulties</option>
        <option value="easy">easy</option>
        <option value="medium">medium</option>
        <option value="hard">hard</option>
      </select>
    </div>
    <div id="taskList"></div>
  </aside>
  <main class="main">
    <div id="evalBanner" class="card" style="display:none;"></div>
    <div id="detailView" class="card">Select a task on the left or click <b>+ Generate</b>.</div>
  </main>
</div>

<script>
let allTasks = [];
let evalData = { summary: {}, records: [] };
let activeId = null;

function famBadgeClass(fam) {
  return {
    tolerance_fit: 'b-amber',
    ortho_projection: 'b-cobalt',
    cross_view_holes: 'b-ok',
    wall_clearance: 'b-orange'
  }[fam] || 'b-teal';
}

async function init() {
  const [tRes, eRes] = await Promise.all([fetch('/api/tasks'), fetch('/api/eval')]);
  allTasks = await tRes.json();
  evalData = await eRes.json();
  document.getElementById('headerStats').innerText = `${allTasks.length} VERIFIED TASKS`;
  renderEvalBanner();
  renderTaskList();
  if (allTasks.length > 0) selectTask(allTasks[0].task_id);
}

function renderEvalBanner() {
  const el = document.getElementById('evalBanner');
  const mc = evalData.summary?.by_model_condition;
  if (!mc || Object.keys(mc).length === 0) return;
  el.style.display = 'block';
  let html = '<div class="section-label">Frontier Model Benchmark Summary · Pantone Color-Coded</div><div class="pantone-kpi-grid">';
  const swatches = [
    { bg: '#0033A0', code: 'PANTONE 286 C' },
    { bg: '#00778B', code: 'PANTONE 7712 C' },
    { bg: '#C8102E', code: 'PANTONE 186 C' }
  ];
  let idx = 0;
  for (const [k, v] of Object.entries(mc)) {
    const pct = (v.accuracy * 100).toFixed(1);
    const isBlind = k.includes('blind_text_only');
    const sw = isBlind ? { bg: '#C8102E', code: 'PANTONE 186 C · ABLATION' } : swatches[idx % 2];
    idx++;
    html += `<div class="pantone-chip">
      <div class="pantone-chip-top" style="background:${sw.bg};">${pct}% <span>(${v.correct}/${v.count})</span></div>
      <div class="pantone-chip-body">
        <div class="pantone-code">${sw.code}</div>
        <div class="pantone-label">${k}</div>
      </div>
    </div>`;
  }
  html += '</div>';

  const byFam = evalData.summary?.by_family || {};
  const byDiff = evalData.summary?.by_difficulty || {};
  const errs = evalData.summary?.error_categories || {};

  if (Object.keys(byFam).length > 0) {
    html += '<div class="grid2" style="margin-top:8px;"><div><div class="section-label">By Model &amp; Family (Multimodal)</div>';
    for (const [k, v] of Object.entries(byFam)) {
      const low = v.accuracy < 0.7;
      html += `<div style="font-size:0.82rem;display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--p-gray-warm);"><span>${k}</span><b style="color:${low ? '#C8102E' : '#00843D'};">${(v.accuracy*100).toFixed(1)}% (${v.correct}/${v.count})</b></div>`;
    }
    html += '</div><div><div class="section-label">By Model &amp; Difficulty (Multimodal)</div>';
    for (const [k, v] of Object.entries(byDiff)) {
      html += `<div style="font-size:0.82rem;display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--p-gray-warm);"><span>${k}</span><b>${(v.accuracy*100).toFixed(1)}% (${v.correct}/${v.count})</b></div>`;
    }
    if (Object.keys(errs).length > 0) {
      html += '<div class="section-label" style="margin-top:10px;color:#C8102E;">Multimodal Failure Modes</div>';
      for (const [k, cnt] of Object.entries(errs)) {
        html += `<span class="badge b-bad" style="margin-right:6px;">${k}: ${cnt}</span>`;
      }
    }
    html += '</div></div>';
  }
  el.innerHTML = html;
}

function renderTaskList() {
  const fam = document.getElementById('filterFam').value;
  const diff = document.getElementById('filterDiff').value;
  const list = document.getElementById('taskList');
  const filtered = allTasks.filter(t => (!fam || t.family === fam) && (!diff || t.difficulty === diff));
  list.innerHTML = filtered.map(t => `
    <div class="task-item fam-${t.family} ${t.task_id === activeId ? 'active' : ''}" onclick="selectTask('${t.task_id}')">
      <div style="font-weight:700;font-size:0.84rem;font-family:monospace;">${t.task_id}</div>
      <div style="font-size:0.74rem;color:var(--p-gray-cool);margin-top:2px;">${t.family} · ${t.difficulty} · ans: <b>${t.reference_answer}</b></div>
    </div>
  `).join('');
}

function selectTask(taskId) {
  activeId = taskId;
  renderTaskList();
  const t = allTasks.find(x => x.task_id === taskId);
  if (!t) return;
  const taskEvals = (evalData.records || []).filter(r => r.task_id === taskId);
  const gates = t.quality_gates;

  let evalHtml = '';
  if (taskEvals.length > 0) {
    evalHtml = '<div style="margin-top:16px;"><div class="section-label">Model Evaluation Runs</div>' + taskEvals.map(r => `
      <div style="margin-bottom:10px;padding:12px;border:1.5px solid var(--p-ink);background:var(--p-white);">
        <div style="margin-bottom:6px;"><b>${r.model}</b> (${r.condition}) &nbsp;
          <span class="badge ${r.is_correct ? 'b-ok' : 'b-bad'}">${r.is_correct ? 'PASS' : 'FAIL: ' + (r.error_category || 'wrong')}</span>
          <span style="float:right;color:var(--p-gray-cool);font-size:0.8rem;font-family:monospace;">Extracted: <b>${r.extracted_answer}</b> · ${r.latency_s}s</span>
        </div>
        <pre>${r.raw_response.replace(/</g, '&lt;')}</pre>
      </div>
    `).join('') + '</div>';
  }

  document.getElementById('detailView').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px;">
      <div>
        <span class="badge ${famBadgeClass(t.family)}">${t.family}</span>
        <span class="badge b-teal">${t.difficulty}</span>
        <span class="badge ${gates.passed ? 'b-ok' : 'b-bad'}">Quality Gates: ${gates.passed ? 'VERIFIED' : 'FAILED'}</span>
      </div>
      <div style="font-size:0.92rem;font-family:monospace;border:1.5px solid var(--p-ink);padding:4px 10px;background:#ECFDF5;">
        REF ANSWER: <b style="color:#00843D;font-size:1.05rem;">${t.reference_answer} ${t.unit || ''}</b>
      </div>
    </div>
    <p style="font-size:0.98rem;line-height:1.5;margin-top:0;font-weight:500;">${t.question}</p>
    <img class="blueprint-img" src="/api/image/${t.task_id}?t=${Date.now()}" alt="${t.task_id}" />
    <div class="grid2" style="margin-top:16px;">
      <div class="card" style="margin-bottom:0;box-shadow:none;background:var(--p-paper);">
        <div class="section-label">Independent Math Proof (From PartSpec)</div>
        <ul class="proof">${t.proof_steps.map(s => `<li>${s}</li>`).join('')}</ul>
      </div>
      <div class="card" style="margin-bottom:0;box-shadow:none;background:var(--p-paper);">
        <div class="section-label">Automated Quality Gate Audit</div>
        <ul class="proof">
          <li>Zero Label Overlap: <b>${gates.label_overlap_passed}</b></li>
          <li>Canvas Bounds Check: <b>${gates.canvas_bounds_passed}</b></li>
          <li>Feature Visibility / Uniqueness: <b>${gates.feature_visibility_passed}</b> (vis ratio: ${gates.minimum_visibility_ratio})</li>
        </ul>
      </div>
    </div>
    ${evalHtml}
  `;
}

async function generateLive() {
  const family = document.getElementById('genFamily').value;
  const difficulty = document.getElementById('genDiff').value;
  const res = await fetch('/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ family, difficulty })
  });
  const newTask = await res.json();
  allTasks.unshift(newTask);
  document.getElementById('headerStats').innerText = `${allTasks.length} VERIFIED TASKS`;
  selectTask(newTask.task_id);
}

init();
</script>
</body>
</html>"""

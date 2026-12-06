# OrthoForge — Parametric CAD & Engineering Drawing Visual Task Factory

**Track:** Visual Task Factory (Innodata AI Hackathon)  
**Domain:** Mechanical Engineering CAD Blueprints, Tolerance Analysis, and 3D-to-2D Spatial Reasoning

---

## 1. Real-World Problem & Why Errors Matter

Engineering teams, manufacturing QA pipelines, and robotics/autonomous assembly systems increasingly rely on multimodal AI copilots to inspect CAD drawings, verify fit tolerances, and interpret multi-view blueprints.

Visual reasoning errors in this domain carry direct physical and financial consequences:
- **Tolerance / Fit Misreads:** Misreading a unilateral deviation (`+0.05 / -0.02 mm`) or mixing up stepped shaft diameters turns a clearance fit into an interference failure, causing assembly-line stoppages or scrapped CNC parts.
- **3D-to-2D Orthographic Errors:** Failing to track dashed hidden edges or flipped features across third-angle projections causes incorrect machining setups.
- **Cross-View Counting & Clearance Violations:** Treating a blind hole as a through-hole (identical in Top View, distinguishable only in Section A-A) or misreading wall-datum clearance causes fastener collisions during assembly.

---

## 2. Four Verifiable Task Families

| Task Family | Visual Challenge | Answer Type | Why Text-Only Models Fail |
| :--- | :--- | :--- | :--- |
| `tolerance_fit` | Locate **Journal A** and **Bore B** across stepped views, read `±` deviations, compute $D_{\min} - d_{\max}$ | Numeric (`±0.005 mm`) | Nominal dimensions and tolerances exist only in the rendered blueprint |
| `ortho_projection` | Map a shaded 3D isometric machined block to its exact third-angle **Front / Top / Right** view (solid + hidden dashed edges) | 4-way MCQ (`A–D`) | Part geometry and candidate views exist only in the image |
| `cross_view_holes` | Align circular bores in **Top View** with **Section View A-A** to distinguish through-holes from blind holes | Exact Integer | Top view looks identical; depth penetration is only visible in Section A-A |
| `wall_clearance` | Read socket diameter $W$, wall thickness $t$, and hole datum distances (`H1–H4`) to spot clearance violations | 4-way MCQ (`H1–H4`) | All dimensions and clearance formula notes exist only in the drawing |

---

## 3. Independent Ground Truth & Quality Gates (Zero VLM Circularity)

Every task is compiled from a single deterministic **`PartSpec`** state graph:
```text
PartSpec JSON ──┬──► CAD Blueprint Renderer (Matplotlib Vector → PNG)
                │         └──► Gate 1: Pixel-Exact Label Overlap & Canvas Bounds Check
                │         └──► Gate 2: Isometric Face Visibility & Feature Spacing Check
                └──► Exact Mathematical Solver ──► Canonical Reference Answer + Proof Steps
```
Reference answers are **never** generated or judged by an AI model. A separate audit script (`scripts/verify_all.py`) recomputes answers from `PartSpec` math and verifies every exported task package.

---

## 4. Quickstart

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Unit Tests
```bash
python -m pytest -v
```

### Generate & Audit Verified Benchmark Dataset
```bash
python scripts/generate_dataset.py --out data/benchmark --per-cell 10
python scripts/verify_all.py --dataset data/benchmark
```

### Evaluate Frontier Gemini Multimodal Models (+ Blind Text-Only Ablation)
Set `GEMINI_API_KEY` in your environment or `.env` file, then run:
```bash
python scripts/run_eval.py --dataset data/benchmark --models gemini-3.5-flash-lite gemini-3.1-flash-lite --max-tasks 24
```

### Observed Benchmark Results (24 Stratified Tasks · 72 Evaluations)

| Model / Condition | Overall Accuracy | `tolerance_fit` | `cross_view_holes` | `wall_clearance` | `ortho_projection` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.1-flash-lite` (Multimodal) | **87.5%** (21/24) | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **50.0%** (3/6) |
| `gemini-3.5-flash-lite` (Multimodal) | **83.3%** (20/24) | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **33.3%** (2/6) |
| `gemini-3.5-flash-lite` (Blind Text-Only) | **29.2%** (7/24) | — | — | — | — |

**Key Diagnostic Finding:**
1. **Visual Evidence Is Strictly Necessary:** Removing the blueprint image drops accuracy from **83.3% → 29.2%** (chance baseline on 4-way MCQs and 0/6 on numeric tolerance problems).
2. **Sharp 3D-to-2D Spatial Bottleneck:** Fast multimodal models score **100%** on 2D dimension reading, tolerance arithmetic, and cross-view section counting, yet **100% of all multimodal failures (7/7)** occur in `ortho_projection` (`spatial_projection_error`)—where tracking occluded edges and hidden dashed lines across 3D-to-2D third-angle views collapses to **33.3%–50.0%**.

### Launch Interactive Demo Dashboard
```bash
uvicorn app:app --reload --port 8000
```
Open `http://127.0.0.1:8000` to inspect verified blueprints, view step-by-step mathematical proofs, generate new tasks live, and browse Gemini evaluation failures.

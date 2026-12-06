"""Build a crisp Pantone-styled PDF solution deck for OrthoForge (< 5 MB)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "OrthoForge_Solution_Deck.pdf"

# Curated Pantone Palette
P_PAPER = "#F4F3EF"
P_WHITE = "#FFFFFF"
P_INK = "#1C1C1B"
P_GRAY = "#53565A"
P_WARM = "#D7D5CE"
P_COBALT = "#0033A0"   # PMS 286 C
P_ORANGE = "#FC4C02"   # PMS 1655 C
P_EMERALD = "#00843D"  # PMS 348 C
P_CRIMSON = "#C8102E"  # PMS 186 C
P_AMBER = "#FFB81C"    # PMS 1235 C
P_TEAL = "#00778B"     # PMS 7712 C


def _new_slide(title: str, subtitle: str, page_num: int, total_pages: int = 6) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(13.333, 7.5), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Warm paper background
    ax.add_patch(Rectangle((0, 0), 100, 100, facecolor=P_PAPER, edgecolor="none"))

    # Top Pantone 6-swatch bar
    swatches = [P_COBALT, P_ORANGE, P_AMBER, P_EMERALD, P_TEAL, P_CRIMSON]
    w = 100.0 / len(swatches)
    for idx, col in enumerate(swatches):
        ax.add_patch(Rectangle((idx * w, 98.2), w, 1.8, facecolor=col, edgecolor="none"))

    # Header band
    ax.add_patch(Rectangle((0, 86), 100, 12.2, facecolor=P_WHITE, edgecolor="none"))
    ax.plot([0, 100], [86, 86], color=P_INK, lw=1.6)

    ax.text(3.2, 93.2, title, fontsize=20, fontweight="bold", color=P_INK, va="center")
    ax.text(3.2, 88.6, subtitle, fontsize=10.5, color=P_GRAY, family="monospace", va="center")
    ax.text(96.8, 91.0, f"ORTHOFORGE  |  {page_num:02d} / {total_pages:02d}", fontsize=9.5, fontweight="bold",
            color=P_INK, family="monospace", ha="right", va="center")
    return fig, ax


def _card(ax: plt.Axes, x: float, y: float, w: float, h: float, accent: str = P_INK, bg: str = P_WHITE) -> None:
    ax.add_patch(Rectangle((x + 0.35, y - 0.55), w, h, facecolor="#1C1C1B", alpha=0.12, edgecolor="none"))
    ax.add_patch(Rectangle((x, y), w, h, facecolor=bg, edgecolor=P_INK, lw=1.4))
    ax.add_patch(Rectangle((x, y + h - 1.2), w, 1.2, facecolor=accent, edgecolor="none"))


def build_deck() -> None:
    summary_path = ROOT / "results" / "eval_records.summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    with PdfPages(OUT_PDF) as pdf:
        # ---------------- SLIDE 1: TITLE ----------------
        fig = plt.figure(figsize=(13.333, 7.5), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 100, 100, facecolor=P_PAPER, edgecolor="none"))

        swatches = [
            (P_COBALT, "PMS 286 C"),
            (P_ORANGE, "PMS 1655 C"),
            (P_AMBER, "PMS 1235 C"),
            (P_EMERALD, "PMS 348 C"),
            (P_TEAL, "PMS 7712 C"),
            (P_CRIMSON, "PMS 186 C"),
        ]
        for i, (col, code) in enumerate(swatches):
            ax.add_patch(Rectangle((i * (100 / 6), 95), 100 / 6, 5, facecolor=col, edgecolor="none"))

        # Main hero card
        ax.add_patch(Rectangle((5.5, 16), 89, 70, facecolor=P_WHITE, edgecolor=P_INK, lw=2.0))
        ax.add_patch(Rectangle((5.5, 76), 24, 10, facecolor=P_COBALT, edgecolor=P_INK, lw=1.5))
        ax.text(17.5, 81, "TRACK 2: VISUAL TASK FACTORY", color=P_WHITE, fontsize=11, fontweight="bold",
                ha="center", va="center", family="monospace")

        ax.text(9.5, 65, "ORTHOFORGE", fontsize=42, fontweight="bold", color=P_INK, va="center")
        ax.text(9.5, 56, "Parametric CAD & Engineering Drawing Visual Task Factory", fontsize=19,
                fontweight="bold", color=P_COBALT, va="center")
        ax.text(
            9.5, 46,
            "Synthesizing verifiable mechanical blueprints, independent mathematical ground truth,\n"
            "and diagnostic capability-cliff evaluations for frontier multimodal AI.",
            fontsize=13, color=P_GRAY, va="center", linespacing=1.55,
        )

        # 3 Pantone KPI chips at bottom of Slide 1
        kpis = [
            ("60 / 60", "VERIFIED TASKS · 0 GATE FAILURES", P_EMERALD, "PMS 348 C"),
            ("83.3% -> 29.2%", "VISUAL vs. BLIND ABLATION DROP", P_CRIMSON, "PMS 186 C"),
            ("33.3% - 50.0%", "3D-TO-2D PROJECTION BOTTLENECK", P_ORANGE, "PMS 1655 C"),
        ]
        for idx, (val, lbl, col, pms) in enumerate(kpis):
            kx = 9.5 + idx * 28.0
            ax.add_patch(Rectangle((kx, 21), 25, 16, facecolor=P_WHITE, edgecolor=P_INK, lw=1.5))
            ax.add_patch(Rectangle((kx, 29), 25, 8, facecolor=col, edgecolor=P_INK, lw=1.2))
            ax.text(kx + 12.5, 33, val, fontsize=15, fontweight="bold", color=P_WHITE, ha="center", va="center")
            ax.text(kx + 1.2, 26.2, pms, fontsize=7.5, fontweight="bold", color=P_GRAY, family="monospace")
            ax.text(kx + 1.2, 23.0, lbl, fontsize=8.0, fontweight="bold", color=P_INK)

        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- SLIDE 2: PROBLEM & 4 FAMILIES ----------------
        fig, ax = _new_slide(
            "Real-World Problem & Benchmark Task Families",
            "WHY ENGINEERING BLUEPRINT ERRORS MATTER IN MANUFACTURING, ROBOTICS & DFM",
            2,
        )

        _card(ax, 3.2, 62, 93.6, 20, accent=P_ORANGE)
        ax.text(5.0, 77.2, "WHY VISUAL UNDERSTANDING ERRORS MATTER", fontsize=12, fontweight="bold", color=P_ORANGE)
        ax.text(
            5.0, 69.2,
            "Engineering copilots and automated manufacturing QA pipelines must read multi-view CAD drawings accurately.\n"
            "• Tolerance Misreads: Confusing unilateral deviations (+0.07/-0.04 mm) causes interference failures and scrapped CNC parts.\n"
            "• 3D-to-2D Projection Errors: Missing hidden dashed edges or flipped steps causes incorrect machining setups.\n"
            "• Cross-View & Clearance Blind Spots: Blind holes look identical to through-holes in Top View; misreading datums causes tool collisions.",
            fontsize=10.5, color=P_INK, va="center", linespacing=1.45,
        )

        fams = [
            ("1. tolerance_fit", P_AMBER, "Numeric (±0.005 mm)",
             "Locate mating Journal A & Bore B across stepped\nviews, read ± deviations, and compute worst-case\nminimum diametral clearance (D_min - d_max)."),
            ("2. ortho_projection", P_COBALT, "4-Way MCQ (A-D)",
             "Map a shaded 3D isometric voxel-CSG machined part\nto its exact third-angle Front/Top/Right projection\nwith analytical hidden dashed edges."),
            ("3. cross_view_holes", P_EMERALD, "Exact Integer",
             "Cross-reference circular bores in Top View with\nSection View A-A (including counterbores) to count\ntrue through-holes vs. blind holes."),
            ("4. wall_clearance", P_ORANGE, "4-Way MCQ (H1-H4)",
             "Extract socket diameter W, wall thickness t, and\nouter-datum distances from the drawing to detect\nfastener wrench-clearance violations."),
        ]
        for idx, (name, col, atype, desc) in enumerate(fams):
            cx = 3.2 + (idx % 2) * 48.0
            cy = 33.5 if idx < 2 else 6.0
            _card(ax, cx, cy, 45.6, 24.5, accent=col)
            ax.text(cx + 1.8, cy + 20.5, name, fontsize=13, fontweight="bold", color=P_INK, family="monospace")
            ax.add_patch(Rectangle((cx + 28.5, cy + 18.8), 15.5, 3.6, facecolor=col, edgecolor=P_INK, lw=1.0))
            txt_col = P_INK if col == P_AMBER else P_WHITE
            ax.text(cx + 36.25, cy + 20.6, atype, fontsize=8.5, fontweight="bold", color=txt_col, ha="center", va="center")
            ax.text(cx + 1.8, cy + 9.8, desc, fontsize=10.2, color=P_GRAY, va="center", linespacing=1.45)

        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- SLIDE 3: GENERATED BLUEPRINTS GALLERY ----------------
        fig, ax = _new_slide(
            "Synthetic Blueprint Gallery (Automated Vector-to-PNG)",
            "CRISP CAD SHEETS GENERATED DETERMINISTICALLY FROM PARAMETRIC PARTSPEC JSON",
            3,
        )
        samples = [
            ("TOLE_HAR_001.png", "tolerance_fit (Hard) | Ref: -0.07 mm", P_AMBER),
            ("ORTH_MED_001.png", "ortho_projection (Medium) | Ref: Option A", P_COBALT),
            ("CROS_HAR_001.png", "cross_view_holes (Hard) | Ref: 5 through-holes", P_EMERALD),
            ("WALL_HAR_001.png", "wall_clearance (Hard) | Ref: H1", P_ORANGE),
        ]
        coords = [
            (0.035, 0.45, 0.45, 0.37),
            (0.515, 0.45, 0.45, 0.37),
            (0.035, 0.04, 0.45, 0.37),
            (0.515, 0.04, 0.45, 0.37),
        ]
        for (fname, caption, col), (lx, ly, lw, lh) in zip(samples, coords):
            img_ax = fig.add_axes([lx, ly, lw, lh])
            img = mpimg.imread(ROOT / "data" / "benchmark" / "images" / fname)
            img_ax.imshow(img)
            img_ax.set_xticks([])
            img_ax.set_yticks([])
            for sp in img_ax.spines.values():
                sp.set_edgecolor(P_INK)
                sp.set_linewidth(1.5)
            img_ax.set_title(caption, fontsize=10, fontweight="bold", color=col, family="monospace", pad=4)

        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- SLIDE 4: ARCHITECTURE & INDEPENDENT VERIFICATION ----------------
        fig, ax = _new_slide(
            "Architecture & Independent Verification (Zero Circularity)",
            "REFERENCE ANSWERS ARE MATHEMATICALLY DERIVED BEFORE RENDERING — NO VLM IN THE LOOP",
            4,
        )

        # Flow boxes
        steps = [
            (4.0, 56, 20, 22, P_COBALT, "1. PartSpec JSON",
             "Seeded parametric\n3D voxel grid, shaft/\nbore deviations,\nhole depths, datums."),
            (28.0, 56, 20, 22, P_TEAL, "2. Dual Compiler",
             "Renderer -> CAD PNG\nExact Solver -> Truth\n+ Step-by-step Proof\n(zero AI judgment)."),
            (52.0, 56, 20, 22, P_EMERALD, "3. Quality Gates",
             "Gate 1: 0 label overlap\nGate 2: Canvas bounds\nGate 3: Visibility &\nunique distractors."),
            (76.0, 56, 20, 22, P_ORANGE, "4. Audit & Eval",
             "verify_all.py: 60/60\nrecomputed math pass\nBlind ablation + Gemini\nerror taxonomy."),
        ]
        for bx, by, bw, bh, col, head, body in steps:
            _card(ax, bx, by, bw, bh, accent=col)
            ax.text(bx + 1.4, by + 17.5, head, fontsize=11.5, fontweight="bold", color=col)
            ax.text(bx + 1.4, by + 8.5, body, fontsize=9.8, color=P_INK, va="center", linespacing=1.45)

        for arrow_x in [24.2, 48.2, 72.2]:
            ax.annotate("", xy=(arrow_x + 3.5, 67), xytext=(arrow_x, 67),
                        arrowprops=dict(arrowstyle="-|>", color=P_INK, lw=2.2))

        _card(ax, 4.0, 10, 44.5, 38, accent=P_EMERALD)
        ax.text(6.0, 43, "INDEPENDENT EVIDENCE & QUALITY GATES", fontsize=12, fontweight="bold", color=P_EMERALD)
        ax.text(
            6.0, 25,
            "• Pixel-Exact Label Collision Gate: Extracts exact rendered\n"
            "  bounding boxes via Matplotlib renderer; rejects any collision.\n"
            "• Analytical Hidden-Edge Uniqueness: Guarantees all 4 options\n"
            "  in ortho_projection have distinct (solid, hidden) edge signatures.\n"
            "• Blind Text-Only Ablation: Proves models score only 29.2%\n"
            "  without the image (visual evidence is strictly required).\n"
            "• Independent Audit: 60/60 tasks generated (0 rejected) & 60/60\n"
            "  mathematically recomputed with 0 failures.",
            fontsize=10, color=P_INK, va="center", linespacing=1.5,
        )

        _card(ax, 51.5, 10, 44.5, 38, accent=P_COBALT)
        ax.text(53.5, 43, "DETERMINISTIC ANSWER CHECKER", fontsize=12, fontweight="bold", color=P_COBALT)
        ax.text(
            53.5, 25,
            "• Rule-based regex & tolerance grading (no LLM-as-a-judge).\n"
            "• NUMERIC_TOLERANCE: ±0.005 mm tolerance band; flags\n"
            "  sign_inversion_error vs. tolerance_arithmetic_or_ocr_error.\n"
            "• EXACT_INT: Exact integer parsing for cross_view_holes.\n"
            "• MCQ: Exact letter/ID match (A-D / H1-H4); classifies\n"
            "  spatial_projection_error vs. datum_clearance_error.\n"
            "• Unit Test Suite: 6/6 pytest checks verify geometry, solvers,\n"
            "  quality gates, evaluator summaries, and FastAPI routes.",
            fontsize=10, color=P_INK, va="center", linespacing=1.5,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- SLIDE 5: EMPIRICAL BENCHMARK RESULTS ----------------
        fig, ax = _new_slide(
            "Frontier Multimodal Evaluation Results (72 Evaluations)",
            "STRATIFIED 24-TASK BENCHMARK: GEMINI 3.1 FLASH-LITE vs. GEMINI 3.5 FLASH-LITE vs. BLIND BASELINE",
            5,
        )

        # Left chart: Overall Multimodal vs Blind Ablation
        ax_left = fig.add_axes([0.07, 0.16, 0.38, 0.58])
        mc = summary["by_model_condition"]
        labels_l = ["Gemini 3.1\nFlash-Lite\n(Multimodal)", "Gemini 3.5\nFlash-Lite\n(Multimodal)", "Gemini 3.5\nFlash-Lite\n(Blind Text-Only)"]
        vals_l = [
            mc["gemini-3.1-flash-lite (multimodal)"]["accuracy"] * 100,
            mc["gemini-3.5-flash-lite (multimodal)"]["accuracy"] * 100,
            mc["gemini-3.5-flash-lite (blind_text_only)"]["accuracy"] * 100,
        ]
        colors_l = [P_COBALT, P_TEAL, P_CRIMSON]
        bars = ax_left.bar(labels_l, vals_l, color=colors_l, edgecolor=P_INK, linewidth=1.5, width=0.55)
        ax_left.set_ylim(0, 112)
        ax_left.set_ylabel("Accuracy (%)", fontweight="bold")
        ax_left.set_title("Visual Evidence Necessity (Overall)", fontweight="bold", pad=10)
        ax_left.set_facecolor(P_WHITE)
        ax_left.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, v in zip(bars, vals_l):
            ax_left.text(bar.get_x() + bar.get_width() / 2, v + 3, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=11)

        # Right chart: Accuracy by Task Family
        ax_right = fig.add_axes([0.53, 0.16, 0.43, 0.58])
        fams = ["tolerance_fit", "cross_view_holes", "wall_clearance", "ortho_projection"]
        by_fam = summary["by_family"]
        v31 = [by_fam[f"gemini-3.1-flash-lite::{f}"]["accuracy"] * 100 for f in fams]
        v35 = [by_fam[f"gemini-3.5-flash-lite::{f}"]["accuracy"] * 100 for f in fams]
        x = np.arange(len(fams))
        w = 0.34
        b1 = ax_right.bar(x - w / 2, v31, width=w, label="gemini-3.1-flash-lite", color=P_COBALT, edgecolor=P_INK, linewidth=1.3)
        b2 = ax_right.bar(x + w / 2, v35, width=w, label="gemini-3.5-flash-lite", color=P_ORANGE, edgecolor=P_INK, linewidth=1.3)
        ax_right.set_xticks(x)
        ax_right.set_xticklabels(["Tolerance\nFit", "Cross-View\nHoles", "Wall\nClearance", "3D-to-2D\nOrtho Proj"], fontweight="bold")
        ax_right.set_ylim(0, 126)
        ax_right.set_ylabel("Accuracy (%)", fontweight="bold")
        ax_right.set_title("Capability Cliff by Task Family", fontweight="bold", pad=10)
        ax_right.set_facecolor(P_WHITE)
        ax_right.grid(axis="y", linestyle="--", alpha=0.4)
        ax_right.legend(frameon=True, edgecolor=P_INK, loc="upper center", ncol=2, fontsize=9.5)
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax_right.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.0f}%", ha="center", fontweight="bold", fontsize=9.5)

        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- SLIDE 6: INSIGHTS & LIVE DEMO ----------------
        fig, ax = _new_slide(
            "Key Diagnostic Findings & Live Pantone Studio",
            "WHERE FRONTIER MULTIMODAL MODELS SUCCEED vs. WHERE THEY FAIL",
            6,
        )

        _card(ax, 3.2, 46, 45.6, 35, accent=P_EMERALD)
        ax.text(5.2, 76, "STRENGTHS OBSERVED (100% ACCURACY)", fontsize=12, fontweight="bold", color=P_EMERALD)
        ax.text(
            5.2, 60,
            "• 2D Dimension & Tolerance Arithmetic (6/6):\n"
            "  Both models accurately link Journal A and Bore B callouts\n"
            "  and compute bilateral worst-case limits (±0.005 mm).\n"
            "• Cross-View Section Tracing (6/6):\n"
            "  Reliably trace hole IDs from Top View into Section A-A.\n"
            "• Datum-Referenced Clearance (6/6):\n"
            "  Correctly subtract wall thickness t and compare to W/2.",
            fontsize=10, color=P_INK, va="center", linespacing=1.45,
        )

        _card(ax, 51.2, 46, 45.6, 35, accent=P_CRIMSON)
        ax.text(53.2, 76, "CRITICAL BOTTLENECK (33.3% - 50.0%)", fontsize=12, fontweight="bold", color=P_CRIMSON)
        ax.text(
            53.2, 60,
            "• 100% of Multimodal Failures (7/7) are Spatial:\n"
            "  Every error occurred on ortho_projection (3D-to-2D).\n"
            "• Root Failure Pattern:\n"
            "  Fast VLMs drop hidden dashed edges or confuse mirrored\n"
            "  stepped faces during 3D mental rotation.\n"
            "• Reasoning-Depth Tradeoff:\n"
            "  Deeper reasoning (gemini-3.8-flash) solved 16/16 tasks in\n"
            "  a partial run, but needed 11s-260s per query vs 2s-8s.",
            fontsize=10, color=P_INK, va="center", linespacing=1.45,
        )

        _card(ax, 3.2, 8, 93.6, 33, accent=P_COBALT)
        ax.text(5.2, 36, "INTERACTIVE PANTONE STUDIO & REPRODUCIBILITY", fontsize=12, fontweight="bold", color=P_COBALT)
        ax.text(
            5.2, 21,
            "• Live 1-Click Generator (FastAPI): Generates fresh verified blueprints, mathematical proofs, and gate audits on demand.\n"
            "• Failure Inspector: Filter all 60 benchmark tasks by family/difficulty and compare model traces against exact ground truth.\n"
            "• Production-Ready Codebase: Modular Python package (orthoforge/), CLI generator & independent auditor (scripts/), 6/6 pytest passing.",
            fontsize=10.5, color=P_INK, va="center", linespacing=1.55,
        )

        pdf.savefig(fig)
        plt.close(fig)

    size_mb = OUT_PDF.stat().st_size / (1024 * 1024)
    print(f"Generated {OUT_PDF} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    build_deck()

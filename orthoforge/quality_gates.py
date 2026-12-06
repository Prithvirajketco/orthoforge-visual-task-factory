"""Automated quality gates and independent deterministic answer verification."""

from __future__ import annotations

import re
from typing import Optional

from orthoforge.renderer import BBox, RenderMetadata
from orthoforge.schemas import AnswerType, QualityGateReport, TaskFamily, TaskPackage


def _boxes_overlap(a: BBox, b: BBox, pad: float = 1.5) -> bool:
    ax0, ay0, ax1, ay1 = a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad
    bx0, by0, bx1, by1 = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def evaluate_quality_gates(task: TaskPackage, meta: RenderMetadata) -> QualityGateReport:
    """Audit rendered blueprint legibility, canvas bounds, and geometric image evidence."""
    notes: list[str] = []

    # Gate 1: Zero label-to-label pixel overlap
    overlap_ok = True
    bboxes = meta.label_bboxes
    for i in range(len(bboxes)):
        lbl_i, box_i = bboxes[i]
        for j in range(i + 1, len(bboxes)):
            lbl_j, box_j = bboxes[j]
            if _boxes_overlap(box_i, box_j, pad=1.0):
                overlap_ok = False
                notes.append(f"Label overlap: '{lbl_i}' vs '{lbl_j}'")

    # Gate 2: All labels strictly inside canvas bounds
    bounds_ok = True
    w, h = meta.image_width_px, meta.image_height_px
    for lbl, (x0, y0, x1, y1) in bboxes:
        if x0 < 2.0 or y0 < 2.0 or x1 > w - 2.0 or y1 > h - 2.0:
            bounds_ok = False
            notes.append(f"Out of bounds: '{lbl}' ({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})")

    # Gate 3: Sufficient visual evidence & unambiguous ground truth
    vis_ok = True
    vis_ratio = 1.0
    spec = task.part_spec

    if task.family == TaskFamily.ORTHO_PROJECTION:
        vis_faces = spec["vis_faces"]
        total_faces = max(1, spec["total_faces"])
        vis_ratio = round(vis_faces / total_faces, 3)
        if vis_ratio < 0.25:
            vis_ok = False
            notes.append(f"Low isometric visibility ratio: {vis_ratio}")
        sigs = set()
        for opt in spec["options"]:
            sig = (tuple(map(tuple, opt["solid_edges"])), tuple(map(tuple, opt["hidden_edges"])))
            sigs.add(str(sig))
        if len(sigs) != 4:
            vis_ok = False
            notes.append("Candidate orthographic options are not strictly unique")

    elif task.family == TaskFamily.CROSS_VIEW_HOLES:
        holes = spec["holes"]
        xs = sorted(h["x"] for h in holes)
        min_gap = min(xs[k + 1] - xs[k] for k in range(len(xs) - 1))
        max_d = max(h["counterbore_diam"] or h["diameter"] for h in holes)
        if min_gap <= max_d + 2.0:
            vis_ok = False
            notes.append(f"Insufficient horizontal spacing between holes: {min_gap:.1f} <= {max_d:.1f}")
        if spec["through_count"] < 1 or spec["through_count"] >= len(holes):
            vis_ok = False
            notes.append("Need at least one through-hole and one blind-hole")

    elif task.family == TaskFamily.WALL_CLEARANCE:
        holes = spec["holes"]
        req = spec["required_center_to_inner_wall"]
        violators = [h for h in holes if h["center_to_inner_wall"] < req]
        if len(violators) != 1:
            vis_ok = False
            notes.append(f"Expected 1 violating hole, found {len(violators)}")
        min_margin = min(abs(h["center_to_inner_wall"] - req) for h in holes)
        if min_margin < 0.8:
            vis_ok = False
            notes.append(f"Ambiguous clearance margin: {min_margin:.2f} mm")

    passed = overlap_ok and bounds_ok and vis_ok
    return QualityGateReport(
        label_overlap_passed=overlap_ok,
        canvas_bounds_passed=bounds_ok,
        feature_visibility_passed=vis_ok,
        minimum_visibility_ratio=vis_ratio,
        passed=passed,
        notes=notes,
    )


def extract_model_answer(task: TaskPackage, raw_text: str) -> Optional[str]:
    """Deterministically extract final answer from model text without an LLM judge."""
    text = (raw_text or "").strip()
    if not text:
        return None

    # Prefer explicit FINAL_ANSWER: <val> marker if present
    marker = re.search(r"FINAL_ANSWER\s*:\s*([^\n\r]+)", text, flags=re.IGNORECASE)
    target = marker.group(1).strip() if marker else text

    if task.answer_type == AnswerType.MCQ:
        valid_keys = list((task.choices or {}).keys())
        # Match longest keys first (e.g. H1..H4 or A..D)
        for key in sorted(valid_keys, key=len, reverse=True):
            # Look in explicit target first, else last line / bold match in full text
            m = re.search(rf"\b{re.escape(key)}\b", target, flags=re.IGNORECASE)
            if m:
                return key
        # Fallback: scan from the end of full text
        last_pos = -1
        best_key = None
        for key in valid_keys:
            for m in re.finditer(rf"\b{re.escape(key)}\b", text, flags=re.IGNORECASE):
                if m.start() > last_pos:
                    last_pos = m.start()
                    best_key = key
        return best_key

    if task.answer_type == AnswerType.EXACT_INT:
        nums = re.findall(r"(?<![\d.])-?\d+(?![\d.])", target)
        if not nums and marker is None:
            nums = re.findall(r"(?<![\d.])-?\d+(?![\d.])", text)
        return nums[-1] if nums else None

    if task.answer_type == AnswerType.NUMERIC_TOLERANCE:
        nums = re.findall(r"[+-]?\d+(?:\.\d+)?", target)
        if not nums and marker is None:
            nums = re.findall(r"[+-]?\d+(?:\.\d+)?", text)
        return nums[-1] if nums else None

    return None


def grade_prediction(
    task: TaskPackage,
    raw_text: str,
) -> tuple[bool, Optional[str], Optional[str]]:
    """Return (is_correct, extracted_answer, error_category)."""
    extracted = extract_model_answer(task, raw_text)
    if extracted is None:
        return False, None, "format_or_no_answer"

    if task.answer_type == AnswerType.MCQ:
        is_ok = extracted.upper() == str(task.reference_answer).upper()
        if is_ok:
            return True, extracted, None
        err = {
            TaskFamily.ORTHO_PROJECTION: "spatial_projection_error",
            TaskFamily.WALL_CLEARANCE: "datum_clearance_error",
        }.get(task.family, "mcq_wrong_choice")
        return False, extracted, err

    if task.answer_type == AnswerType.EXACT_INT:
        try:
            pred_i = int(extracted)
            ref_i = int(task.reference_answer)
        except ValueError:
            return False, extracted, "parse_error"
        if pred_i == ref_i:
            return True, extracted, None
        return False, extracted, "cross_view_counting_error"

    if task.answer_type == AnswerType.NUMERIC_TOLERANCE:
        try:
            pred_f = float(extracted)
            ref_f = float(task.reference_answer)
        except ValueError:
            return False, extracted, "parse_error"
        if abs(pred_f - ref_f) <= max(task.tolerance, 1e-6):
            return True, extracted, None
        if abs(pred_f + ref_f) <= max(task.tolerance, 1e-6) and ref_f != 0:
            return False, extracted, "sign_inversion_error"
        return False, extracted, "tolerance_arithmetic_or_ocr_error"

    return False, extracted, "unknown_type"

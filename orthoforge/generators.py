"""Parametric task generators and exact independent ground-truth solvers."""

from __future__ import annotations

import random
from typing import Any

from orthoforge.geometry import (
    count_visible_isometric_faces,
    generate_distinct_distractor_grids,
    generate_machined_part,
    project_orthographic,
)
from orthoforge.schemas import (
    AnswerType,
    Difficulty,
    QualityGateReport,
    TaskFamily,
    TaskPackage,
)


def _dummy_gate_report() -> QualityGateReport:
    return QualityGateReport(
        label_overlap_passed=True,
        canvas_bounds_passed=True,
        feature_visibility_passed=True,
        minimum_visibility_ratio=1.0,
        passed=True,
        notes=[],
    )


def generate_tolerance_fit_spec(seed: int, difficulty: Difficulty) -> dict[str, Any]:
    """Generate shaft & bore assembly tolerance spec and compute worst-case minimum clearance."""
    rng = random.Random(seed)

    nominal = rng.choice([16.0, 20.0, 24.0, 25.0, 30.0, 32.0, 40.0])

    # Shaft has 2 or 3 stepped diameters; one is the mating journal labeled "Journal A".
    # Housing has a stepped bore; one bore is labeled "Bore B".
    if difficulty == Difficulty.EASY:
        # Clean symmetric or one-sided tolerances, 2 steps
        shaft_tol_plus = rng.choice([0.00, 0.02, 0.04])
        shaft_tol_minus = rng.choice([0.02, 0.04, 0.05])
        bore_tol_plus = rng.choice([0.04, 0.06, 0.08])
        bore_tol_minus = rng.choice([0.00, 0.01, 0.02])
        offset = rng.choice([0.05, 0.10, -0.04, 0.12])
        num_distractor_steps = 1
    elif difficulty == Difficulty.MEDIUM:
        shaft_tol_plus = round(rng.uniform(-0.01, 0.06), 2)
        shaft_tol_minus = round(rng.uniform(0.01, 0.06), 2)
        bore_tol_plus = round(rng.uniform(0.02, 0.09), 2)
        bore_tol_minus = round(rng.uniform(-0.02, 0.03), 2)
        offset = round(rng.choice([-0.08, -0.03, 0.04, 0.09, 0.15]), 2)
        num_distractor_steps = 2
    else:
        # Bilateral / unilateral ISO-style traps (e.g. both upper/lower deviations negative or positive)
        shaft_tol_plus = round(rng.choice([-0.02, -0.01, 0.03, 0.05, 0.07]), 2)
        shaft_tol_minus = round(rng.choice([0.04, 0.06, 0.08]), 2)
        if shaft_tol_plus < 0:
            # Ensure upper >= lower: e.g. -0.02 / -0.06
            shaft_lower = round(shaft_tol_plus - rng.choice([0.02, 0.03, 0.04]), 2)
            shaft_upper = shaft_tol_plus
        else:
            shaft_upper = shaft_tol_plus
            shaft_lower = round(-shaft_tol_minus, 2)

        bore_upper = round(rng.choice([0.05, 0.08, 0.11]), 2)
        bore_lower = round(rng.choice([-0.03, -0.01, 0.01, 0.02]), 2)
        offset = round(rng.choice([-0.06, -0.02, 0.02, 0.06, 0.10]), 2)
        num_distractor_steps = 3

    if difficulty != Difficulty.HARD:
        shaft_upper = round(shaft_tol_plus, 2)
        shaft_lower = round(-shaft_tol_minus, 2)
        bore_upper = round(bore_tol_plus, 2)
        bore_lower = round(-bore_tol_minus, 2)

    shaft_nom = nominal
    bore_nom = round(nominal + offset, 2)

    # Exact mathematical ground truth:
    # Worst-case minimum diametral clearance = D_bore_min - d_shaft_max
    shaft_max = round(shaft_nom + shaft_upper, 4)
    bore_min = round(bore_nom + bore_lower, 4)
    min_diametral_clearance = round(bore_min - shaft_max, 4)

    # Distractor step diameters on shaft and housing so model must locate Journal A & Bore B visually
    shoulder_diam = round(shaft_nom + rng.choice([6.0, 8.0, 10.0]), 1)
    tail_diam = round(shaft_nom - rng.choice([4.0, 5.0, 6.0]), 1)
    housing_od = round(bore_nom + rng.choice([18.0, 22.0, 26.0]), 1)
    housing_counterbore = round(bore_nom + rng.choice([6.0, 8.0]), 1)

    spec = {
        "shaft": {
            "mating_label": "Journal A",
            "nominal": shaft_nom,
            "upper_dev": shaft_upper,
            "lower_dev": shaft_lower,
            "shoulder_diam": shoulder_diam,
            "tail_diam": tail_diam,
            "num_distractor_steps": num_distractor_steps,
        },
        "housing": {
            "mating_label": "Bore B",
            "nominal": bore_nom,
            "upper_dev": bore_upper,
            "lower_dev": bore_lower,
            "outer_diam": housing_od,
            "counterbore_diam": housing_counterbore,
        },
        "computed": {
            "shaft_max": shaft_max,
            "bore_min": bore_min,
            "min_diametral_clearance": min_diametral_clearance,
        },
    }

    proof_steps = [
        f"Read Journal A (Shaft): nominal = {shaft_nom:.2f} mm, upper deviation = {shaft_upper:+.2f} mm, lower deviation = {shaft_lower:+.2f} mm.",
        f"Maximum shaft diameter d_max = {shaft_nom:.2f} + ({shaft_upper:+.2f}) = {shaft_max:.2f} mm.",
        f"Read Bore B (Housing): nominal = {bore_nom:.2f} mm, upper deviation = {bore_upper:+.2f} mm, lower deviation = {bore_lower:+.2f} mm.",
        f"Minimum bore diameter D_min = {bore_nom:.2f} + ({bore_lower:+.2f}) = {bore_min:.2f} mm.",
        f"Worst-case minimum diametral clearance = D_min - d_max = {bore_min:.2f} - {shaft_max:.2f} = {min_diametral_clearance:.2f} mm.",
    ]

    question = (
        "Examine the engineering drawing showing the stepped shaft (Journal A) and mating housing (Bore B). "
        "Calculate the worst-case minimum diametral clearance (in mm) between Bore B and Journal A "
        "(defined as D_bore_min - d_shaft_max; negative values indicate interference). "
        "Respond with the numeric value in mm."
    )

    return {
        "spec": spec,
        "question": question,
        "answer_type": AnswerType.NUMERIC_TOLERANCE,
        "choices": None,
        "reference_answer": round(min_diametral_clearance, 3),
        "tolerance": 0.005,
        "unit": "mm",
        "proof_steps": proof_steps,
    }


def generate_ortho_projection_spec(seed: int, difficulty: Difficulty) -> dict[str, Any]:
    """Generate 3D isometric machined block + 4 orthographic view options (1 true + 3 distinct distractors)."""
    rng = random.Random(seed)
    target_view = rng.choice(["front", "top", "right"])

    for attempt in range(20):
        grid = generate_machined_part(rng, difficulty.value)
        vis_faces, total_faces = count_visible_isometric_faces(grid)
        true_proj = project_orthographic(grid, target_view)
        distractors = generate_distinct_distractor_grids(grid, target_view, rng, count=3)
        # Ensure non-trivial hidden/solid complexity and strictly 3 unique distractors
        if len(distractors) == 3 and (difficulty == Difficulty.EASY or len(true_proj.hidden_edges) >= 1):
            break
    else:
        distractors = generate_distinct_distractor_grids(grid, target_view, rng, count=3)

    options_data = [("true", true_proj, "exact_projection")] + [
        ("distractor", proj, desc) for _, proj, desc in distractors
    ]
    rng.shuffle(options_data)

    labels = ["A", "B", "C", "D"]
    correct_label = None
    choices_map: dict[str, str] = {}
    rendered_options: list[dict[str, Any]] = []

    for lbl, (kind, proj, desc) in zip(labels, options_data):
        if kind == "true":
            correct_label = lbl
        choices_map[lbl] = f"Option {lbl}"
        rendered_options.append(
            {
                "label": lbl,
                "kind": kind,
                "desc": desc,
                "width": proj.width,
                "height": proj.height,
                "solid_edges": [list(map(list, e)) for e in sorted(proj.solid_edges)],
                "hidden_edges": [list(map(list, e)) for e in sorted(proj.hidden_edges)],
            }
        )

    view_name = target_view.upper()
    view_hint = {
        "front": "looking in the FRONT direction (arrow labeled FRONT)",
        "top": "looking straight DOWN from above (+Z, with the FRONT edge at the bottom)",
        "right": "looking from the RIGHT side (arrow labeled RIGHT)",
    }[target_view]

    question = (
        f"Look at the 3D isometric machined component on the left. "
        f"Which candidate orthographic drawing (A, B, C, or D) accurately represents the {view_name} view "
        f"({view_hint}), where solid lines denote visible edges and dashed lines denote hidden edges?"
    )

    proof_steps = [
        f"3D solid grid dimensions: {grid.shape[0]} x {grid.shape[1]} x {grid.shape[2]} units.",
        f"Analytical third-angle projection along '{target_view}' yields {len(true_proj.solid_edges)} merged visible solid edges and {len(true_proj.hidden_edges)} hidden dashed edges.",
        f"Isometric visibility check: {vis_faces}/{total_faces} boundary faces face the isometric camera.",
        f"Candidate {correct_label} uniquely matches the exact (solid_edges, hidden_edges) signature; all 3 distractors have distinct edge signatures.",
    ]

    spec = {
        "grid": grid.astype(int).tolist(),
        "target_view": target_view,
        "options": rendered_options,
        "correct_label": correct_label,
        "vis_faces": vis_faces,
        "total_faces": total_faces,
    }

    return {
        "spec": spec,
        "question": question,
        "answer_type": AnswerType.MCQ,
        "choices": choices_map,
        "reference_answer": correct_label,
        "tolerance": 0.0,
        "unit": None,
        "proof_steps": proof_steps,
    }


def generate_cross_view_holes_spec(seed: int, difficulty: Difficulty) -> dict[str, Any]:
    """Generate Top View + Section A-A Front View of a plate with through-holes and blind holes."""
    rng = random.Random(seed)

    num_holes = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
    plate_len = {"easy": 120.0, "medium": 160.0, "hard": 200.0}[difficulty]
    plate_width = 60.0
    plate_thick = rng.choice([16.0, 20.0, 24.0])

    # Place holes at evenly spaced X locations along the Section A-A centerline (y = plate_width / 2)
    # so every hole is cleanly bisected in Section A-A with zero overlap.
    margin = 18.0
    xs = [
        round(margin + i * (plate_len - 2 * margin) / (num_holes - 1), 1)
        for i in range(num_holes)
    ]

    # Ensure at least 1 through-hole and at least 1 blind hole
    hole_types = ["through"] + ["blind"] + [rng.choice(["through", "blind"]) for _ in range(num_holes - 2)]
    rng.shuffle(hole_types)

    holes: list[dict[str, Any]] = []
    for idx, (x, htype) in enumerate(zip(xs, hole_types), start=1):
        diam = rng.choice([8.0, 10.0, 12.0])
        depth = plate_thick if htype == "through" else round(plate_thick * rng.uniform(0.42, 0.68), 1)
        # In Medium/Hard, add counterbore on top of some holes so model can't use top-view circle count/size alone
        has_cbore = (difficulty != Difficulty.EASY) and (rng.random() < 0.35)
        holes.append(
            {
                "id": f"H{idx}",
                "x": x,
                "y": plate_width / 2.0,
                "diameter": diam,
                "type": htype,
                "depth": depth,
                "counterbore_diam": diam + 5.0 if has_cbore else None,
                "counterbore_depth": round(plate_thick * 0.22, 1) if has_cbore else 0.0,
            }
        )

    # Optionally add off-center decorative/boss features in hard mode? No—keep every hole on Section A-A
    # so Section A-A provides 100% complete visual evidence for every hole!
    through_ids = [h["id"] for h in holes if h["type"] == "through"]
    blind_ids = [h["id"] for h in holes if h["type"] == "blind"]
    through_count = len(through_ids)

    spec = {
        "plate_length": plate_len,
        "plate_width": plate_width,
        "plate_thickness": plate_thick,
        "holes": holes,
        "through_count": through_count,
        "through_ids": through_ids,
        "blind_ids": blind_ids,
    }

    proof_steps = [
        f"Plate contains {num_holes} holes along Section Line A-A (top view shows all {num_holes} circular bores).",
        f"In Section View A-A (plate thickness = {plate_thick:.1f} mm), through-holes extend completely from top face to bottom face without hatching interruption.",
        f"Through-holes identified: {', '.join(through_ids)} (count = {through_count}).",
        f"Blind holes (stopping above bottom face): {', '.join(blind_ids)} (count = {len(blind_ids)}).",
    ]

    question = (
        "Inspect the Top View and Section View A-A of the machined plate. "
        "Note that both through-holes and blind holes appear as circular bores in the Top View. "
        "Using Section View A-A, how many total holes are THROUGH-HOLES that pass completely through the full plate thickness? "
        "Respond with an integer."
    )

    return {
        "spec": spec,
        "question": question,
        "answer_type": AnswerType.EXACT_INT,
        "choices": None,
        "reference_answer": through_count,
        "tolerance": 0.0,
        "unit": None,
        "proof_steps": proof_steps,
    }


def generate_wall_clearance_spec(seed: int, difficulty: Difficulty) -> dict[str, Any]:
    """Generate L-bracket Top View with vertical rib/wall and 4 holes; 1 violates wrench clearance."""
    rng = random.Random(seed)

    wall_thickness = rng.choice([8.0, 10.0, 12.0])
    wrench_diam = rng.choice([16.0, 18.0, 20.0, 22.0])
    extra_clearance = 0.0 if difficulty == Difficulty.EASY else rng.choice([1.0, 2.0])
    required_center_to_inner_wall = round(wrench_diam / 2.0 + extra_clearance, 2)

    bracket_width = 140.0
    bracket_depth = 70.0
    hole_diam = rng.choice([6.0, 8.0])

    # 4 holes at distinct X positions along the bracket
    hole_xs = [24.0, 55.0, 86.0, 117.0]
    bad_idx = rng.randrange(4)

    # Center-to-inner-wall distances (measured upward from inner wall face y = wall_thickness)
    bad_dist = round(required_center_to_inner_wall - rng.choice([1.8, 2.2, 2.8]), 1)
    good_dists = sorted(
        [
            round(required_center_to_inner_wall + rng.choice([1.5, 2.2]), 1),
            round(required_center_to_inner_wall + rng.choice([4.0, 5.5]), 1),
            round(required_center_to_inner_wall + rng.choice([7.5, 9.5]), 1),
        ]
    )
    rng.shuffle(good_dists)

    holes: list[dict[str, Any]] = []
    good_ptr = 0
    for i in range(4):
        if i == bad_idx:
            d_inner = bad_dist
        else:
            d_inner = good_dists[good_ptr]
            good_ptr += 1
        y_center = round(wall_thickness + d_inner, 2)
        dist_from_outer = round(y_center, 2)
        holes.append(
            {
                "id": f"H{i + 1}",
                "x": hole_xs[i],
                "y": y_center,
                "diameter": hole_diam,
                "center_to_inner_wall": d_inner,
                "center_to_outer_edge": dist_from_outer,
                "violates": i == bad_idx,
            }
        )

    bad_id = f"H{bad_idx + 1}"
    dim_mode = {
        Difficulty.EASY: "direct_from_inner_wall",
        Difficulty.MEDIUM: "from_outer_datum",
        Difficulty.HARD: "from_outer_datum_with_margin",
    }[difficulty]

    spec = {
        "bracket_width": bracket_width,
        "bracket_depth": bracket_depth,
        "wall_thickness": wall_thickness,
        "wrench_diameter": wrench_diam,
        "extra_clearance": extra_clearance,
        "required_center_to_inner_wall": required_center_to_inner_wall,
        "dimension_mode": dim_mode,
        "holes": holes,
        "violating_hole": bad_id,
    }

    question = (
        "Inspect the Top View of the L-bracket showing the vertical wall (bottom hatched strip), "
        "the tool-clearance specification note, and the four mounting holes (H1, H2, H3, H4). "
        "Which mounting hole (H1, H2, H3, or H4) violates the required inner-wall clearance?"
    )

    proof_steps = [
        f"Vertical wall thickness = {wall_thickness:.1f} mm; required minimum center-to-inner-wall distance = {required_center_to_inner_wall:.1f} mm.",
    ]
    for h in holes:
        status = "VIOLATION" if h["violates"] else "OK"
        proof_steps.append(
            f"{h['id']}: outer-edge distance = {h['center_to_outer_edge']:.1f} mm -> inner-wall clearance = "
            f"{h['center_to_outer_edge']:.1f} - {wall_thickness:.1f} = {h['center_to_inner_wall']:.1f} mm [{status}]."
        )

    return {
        "spec": spec,
        "question": question,
        "answer_type": AnswerType.MCQ,
        "choices": {f"H{i}": f"Hole H{i}" for i in range(1, 5)},
        "reference_answer": bad_id,
        "tolerance": 0.0,
        "unit": None,
        "proof_steps": proof_steps,
    }


def build_task_stub(
    task_id: str,
    seed: int,
    family: TaskFamily,
    difficulty: Difficulty,
    image_path: str,
) -> TaskPackage:
    """Create a TaskPackage with exact math ground truth prior to rendering and quality gate auditing."""
    if family == TaskFamily.TOLERANCE_FIT:
        payload = generate_tolerance_fit_spec(seed, difficulty)
    elif family == TaskFamily.ORTHO_PROJECTION:
        payload = generate_ortho_projection_spec(seed, difficulty)
    elif family == TaskFamily.CROSS_VIEW_HOLES:
        payload = generate_cross_view_holes_spec(seed, difficulty)
    elif family == TaskFamily.WALL_CLEARANCE:
        payload = generate_wall_clearance_spec(seed, difficulty)
    else:
        raise ValueError(f"Unsupported family: {family}")

    return TaskPackage(
        task_id=task_id,
        seed=seed,
        family=family,
        difficulty=difficulty,
        image_path=image_path,
        question=payload["question"],
        answer_type=payload["answer_type"],
        choices=payload["choices"],
        reference_answer=payload["reference_answer"],
        tolerance=payload["tolerance"],
        unit=payload["unit"],
        part_spec=payload["spec"],
        proof_steps=payload["proof_steps"],
        quality_gates=_dummy_gate_report(),
    )

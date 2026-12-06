"""Unit tests for OrthoForge geometry, deterministic solvers, quality gates, and grading."""

from __future__ import annotations

import numpy as np

from orthoforge.generators import build_task_stub
from orthoforge.geometry import generate_distinct_distractor_grids, project_orthographic
from orthoforge.quality_gates import evaluate_quality_gates, grade_prediction
from orthoforge.renderer import render_task_image
from orthoforge.schemas import Difficulty, TaskFamily


def test_orthographic_hidden_line_detection() -> None:
    """A recessed back notch behind a front wall must produce dashed hidden edges in Front view."""
    grid = np.ones((3, 2, 2), dtype=bool)
    # Carve a recess at back-middle (x=1, y=1, z=1) while keeping front (x=1, y=0, z=1) solid
    grid[1, 1, 1] = False

    proj_front = project_orthographic(grid, "front")
    assert len(proj_front.hidden_edges) >= 1
    assert len(proj_front.solid_edges) >= 4


def test_distractors_have_unique_projection_signatures() -> None:
    """Distractors must never collide with the true projection signature."""
    import random

    rng = random.Random(42)
    grid = np.ones((4, 3, 3), dtype=bool)
    grid[0, 1:, 2] = False
    grid[2, 2, 1:] = False

    true_proj = project_orthographic(grid, "front")
    distractors = generate_distinct_distractor_grids(grid, "front", rng, count=3)
    assert len(distractors) == 3
    sigs = {true_proj.signature()} | {proj.signature() for _, proj, _ in distractors}
    assert len(sigs) == 4


def test_tolerance_fit_solver_and_grading() -> None:
    stub = build_task_stub("TEST_TOL_1", 101, TaskFamily.TOLERANCE_FIT, Difficulty.HARD, "tmp.png")
    ref = float(stub.reference_answer)
    ok, extracted, err = grade_prediction(stub, f"After calculation:\nFINAL_ANSWER: {ref:.2f}")
    assert ok and err is None
    assert float(extracted) == ref

    bad_ok, _, bad_err = grade_prediction(stub, f"FINAL_ANSWER: {ref + 0.50:.2f}")
    assert not bad_ok
    assert bad_err is not None


def test_all_families_render_and_pass_gates(tmp_path) -> None:
    for idx, fam in enumerate(TaskFamily):
        stub = build_task_stub(f"TEST_{fam.value}", 500 + idx, fam, Difficulty.MEDIUM, f"{fam.value}.png")
        img_path = tmp_path / f"{fam.value}.png"
        meta = render_task_image(stub, img_path)
        report = evaluate_quality_gates(stub, meta)
        assert img_path.exists()
        assert report.passed, f"{fam.value} failed gates: {report.notes}"


def test_evaluator_summary_and_prompt_builder() -> None:
    from orthoforge.evaluator import build_prompt, summarize_eval_records
    from orthoforge.schemas import EvalRecord

    stub = build_task_stub("TEST_PROMPT", 77, TaskFamily.CROSS_VIEW_HOLES, Difficulty.EASY, "p.png")
    prompt = build_prompt(stub)
    assert "FINAL_ANSWER:" in prompt

    records = [
        EvalRecord(
            task_id="T1",
            family=TaskFamily.CROSS_VIEW_HOLES,
            difficulty=Difficulty.EASY,
            model="gemini-4-hydrogen",
            condition="multimodal",
            raw_response="FINAL_ANSWER: 2",
            extracted_answer="2",
            is_correct=True,
            latency_s=0.5,
        ),
        EvalRecord(
            task_id="T2",
            family=TaskFamily.CROSS_VIEW_HOLES,
            difficulty=Difficulty.HARD,
            model="gemini-4-hydrogen",
            condition="multimodal",
            raw_response="FINAL_ANSWER: 9",
            extracted_answer="9",
            is_correct=False,
            error_category="cross_view_counting_error",
            latency_s=0.6,
        ),
        EvalRecord(
            task_id="T1",
            family=TaskFamily.CROSS_VIEW_HOLES,
            difficulty=Difficulty.EASY,
            model="gemini-4-hydrogen",
            condition="blind_text_only",
            raw_response="FINAL_ANSWER: 0",
            extracted_answer="0",
            is_correct=False,
            error_category="cross_view_counting_error",
            latency_s=0.3,
        ),
    ]
    summary = summarize_eval_records(records)
    assert summary["by_model_condition"]["gemini-4-hydrogen (multimodal)"]["accuracy"] == 0.5
    assert summary["by_model_condition"]["gemini-4-hydrogen (blind_text_only)"]["accuracy"] == 0.0
    assert summary["error_categories"]["cross_view_counting_error"] == 1


def test_fastapi_dashboard_routes() -> None:
    from fastapi.testclient import TestClient
    import app as dashboard_app

    client = TestClient(dashboard_app.app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "OrthoForge" in r_home.text

    r_tasks = client.get("/api/tasks")
    assert r_tasks.status_code == 200
    tasks = r_tasks.json()
    assert len(tasks) >= 60

    r_img = client.get(f"/api/image/{tasks[0]['task_id']}")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"] == "image/png"


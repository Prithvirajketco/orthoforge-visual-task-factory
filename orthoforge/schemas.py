"""Pydantic schemas for OrthoForge parametric tasks, quality gates, and verification."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class TaskFamily(str, Enum):
    TOLERANCE_FIT = "tolerance_fit"
    ORTHO_PROJECTION = "ortho_projection"
    CROSS_VIEW_HOLES = "cross_view_holes"
    WALL_CLEARANCE = "wall_clearance"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class AnswerType(str, Enum):
    MCQ = "mcq"
    EXACT_INT = "exact_int"
    NUMERIC_TOLERANCE = "numeric_tolerance"


class QualityGateReport(BaseModel):
    """Independent automated checks ensuring image evidence is unambiguous and legible."""

    label_overlap_passed: bool
    canvas_bounds_passed: bool
    feature_visibility_passed: bool
    minimum_visibility_ratio: float = Field(ge=0.0, le=1.0)
    passed: bool
    notes: list[str] = Field(default_factory=list)


class TaskPackage(BaseModel):
    """Complete self-contained visual reasoning benchmark item."""

    task_id: str
    seed: int
    family: TaskFamily
    difficulty: Difficulty
    image_path: str
    question: str
    answer_type: AnswerType
    choices: Optional[dict[str, str]] = None
    reference_answer: Any
    tolerance: float = 0.0
    unit: Optional[str] = None
    part_spec: dict[str, Any]
    proof_steps: list[str]
    quality_gates: QualityGateReport


class EvalRecord(BaseModel):
    """Evaluation output for a single task on a single model/condition."""

    task_id: str
    family: TaskFamily
    difficulty: Difficulty
    model: str
    condition: str  # "multimodal" or "blind_text_only"
    raw_response: str
    extracted_answer: Optional[str] = None
    is_correct: bool
    error_category: Optional[str] = None
    latency_s: float = 0.0

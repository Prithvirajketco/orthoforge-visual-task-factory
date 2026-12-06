"""Multimodal Gemini evaluation harness and blind text-only baseline runner."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import time
from typing import Iterable, Optional

from orthoforge.quality_gates import grade_prediction
from orthoforge.schemas import AnswerType, EvalRecord, TaskPackage


def load_env_file(env_path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE lines from .env into os.environ if not already set."""
    p = Path(env_path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def build_prompt(task: TaskPackage) -> str:
    """Build deterministic evaluation prompt requiring a parseable FINAL_ANSWER line."""
    format_hint = {
        AnswerType.MCQ: f"End your response with exactly one line: FINAL_ANSWER: <option from {list((task.choices or {}).keys())}>",
        AnswerType.EXACT_INT: "End your response with exactly one line: FINAL_ANSWER: <integer>",
        AnswerType.NUMERIC_TOLERANCE: "End your response with exactly one line: FINAL_ANSWER: <number>",
    }[task.answer_type]

    choices_block = ""
    if task.choices:
        choices_block = "\nOptions:\n" + "\n".join(f"- {k}: {v}" for k, v in task.choices.items()) + "\n"

    return (
        "You are an expert mechanical & manufacturing engineer evaluating an engineering drawing.\n"
        f"Question:\n{task.question}\n"
        f"{choices_block}\n"
        "Show concise step-by-step reasoning from the visual evidence, then follow this format strictly:\n"
        f"{format_hint}"
    )


def evaluate_task_gemini(
    client,
    task: TaskPackage,
    dataset_dir: Path,
    model: str,
    condition: str = "multimodal",
    thinking_level: Optional[str] = None,
) -> EvalRecord:
    """Run one TaskPackage through Gemini Interactions API (multimodal or blind_text_only)."""
    prompt = build_prompt(task)
    t0 = time.perf_counter()

    if condition == "multimodal":
        img_bytes = (dataset_dir / task.image_path).read_bytes()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
        input_payload = [
            {"type": "text", "text": prompt},
            {"type": "image", "data": img_b64, "mime_type": "image/png"},
        ]
    elif condition == "blind_text_only":
        input_payload = prompt + "\n(Note: No image is provided; answer using only the text above.)"
    else:
        raise ValueError(f"Unknown condition: {condition}")

    raw_text = ""
    last_err: Optional[Exception] = None
    kwargs = {"model": model, "input": input_payload, "store": False}
    if thinking_level and (model.startswith("gemini-4") or model.startswith("gemini-3.8") or model.startswith("gemini-3.6")):
        kwargs["generation_config"] = {"thinking_level": thinking_level}

    for attempt in range(2):
        try:
            interaction = client.interactions.create(**kwargs)
            raw_text = interaction.output_text or ""
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))

    latency = round(time.perf_counter() - t0, 3)
    if last_err is not None:
        return EvalRecord(
            task_id=task.task_id,
            family=task.family,
            difficulty=task.difficulty,
            model=model,
            condition=condition,
            raw_response=f"API_ERROR: {last_err}",
            extracted_answer=None,
            is_correct=False,
            error_category="api_error",
            latency_s=latency,
        )

    is_ok, extracted, err_cat = grade_prediction(task, raw_text)

    return EvalRecord(
        task_id=task.task_id,
        family=task.family,
        difficulty=task.difficulty,
        model=model,
        condition=condition,
        raw_response=raw_text,
        extracted_answer=extracted,
        is_correct=is_ok,
        error_category=err_cat,
        latency_s=latency,
    )


def _stratified_sample(tasks: list[TaskPackage], max_tasks: Optional[int]) -> list[TaskPackage]:
    """Select tasks evenly across (family, difficulty) cells when max_tasks is bounded."""
    if not max_tasks or max_tasks >= len(tasks):
        return tasks
    buckets: dict[tuple[str, str], list[TaskPackage]] = {}
    for t in tasks:
        buckets.setdefault((t.family.value, t.difficulty.value), []).append(t)
    ordered_keys = sorted(buckets.keys())
    selected: list[TaskPackage] = []
    idx = 0
    while len(selected) < max_tasks:
        added_any = False
        for k in ordered_keys:
            bucket = buckets[k]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_any = True
                if len(selected) >= max_tasks:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def run_benchmark_evaluation(
    tasks: Iterable[TaskPackage],
    dataset_dir: str | Path,
    output_path: str | Path,
    models: list[str],
    include_blind_ablation: bool = True,
    max_tasks: Optional[int] = None,
    thinking_level: Optional[str] = "low",
) -> list[EvalRecord]:
    """Evaluate tasks across specified Gemini models and save JSONL + summary metrics."""
    load_env_file()
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or place it in a .env file before running evaluation."
        )

    from google import genai

    client = genai.Client(http_options={"timeout": 45000})
    ds_dir = Path(dataset_dir)
    task_list = _stratified_sample(list(tasks), max_tasks)
    records: list[EvalRecord] = []
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _flush() -> None:
        with out_p.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(r.model_dump_json() + "\n")
        summary = summarize_eval_records(records)
        out_p.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def _run_batch(model_name: str, condition: str) -> None:
        print(f"[Eval] Running {len(task_list)} {condition} tasks on {model_name} (sequential)...", flush=True)
        for i, task in enumerate(task_list, start=1):
            rec = evaluate_task_gemini(
                client,
                task,
                ds_dir,
                model=model_name,
                condition=condition,
                thinking_level=thinking_level if condition == "multimodal" else "low",
            )
            records.append(rec)
            print(
                f"  [{condition} {i}/{len(task_list)}] {rec.task_id} -> {rec.extracted_answer} "
                f"(ref={task.reference_answer}, ok={rec.is_correct}, {rec.latency_s}s)",
                flush=True,
            )
            _flush()

    for model in models:
        _run_batch(model, "multimodal")

    if include_blind_ablation and models:
        _run_batch(models[0], "blind_text_only")

    return records


def summarize_eval_records(records: list[EvalRecord]) -> dict:
    """Aggregate accuracy by model/condition, task family, difficulty, and error category."""
    if not records:
        return {"total_records": 0, "by_model_condition": {}, "by_family": {}, "by_difficulty": {}, "error_categories": {}}

    def acc(items: list[EvalRecord]) -> dict:
        n = len(items)
        c = sum(1 for r in items if r.is_correct)
        return {"count": n, "correct": c, "accuracy": round(c / n, 4) if n else 0.0}

    by_mc: dict[str, list[EvalRecord]] = {}
    by_fam: dict[str, list[EvalRecord]] = {}
    by_diff: dict[str, list[EvalRecord]] = {}
    errors: dict[str, int] = {}

    for r in records:
        by_mc.setdefault(f"{r.model} ({r.condition})", []).append(r)
        if r.condition == "multimodal":
            by_fam.setdefault(f"{r.model}::{r.family.value}", []).append(r)
            by_diff.setdefault(f"{r.model}::{r.difficulty.value}", []).append(r)
            if not r.is_correct and r.error_category:
                errors[r.error_category] = errors.get(r.error_category, 0) + 1

    return {
        "total_records": len(records),
        "by_model_condition": {k: acc(v) for k, v in by_mc.items()},
        "by_family": {k: acc(v) for k, v in by_fam.items()},
        "by_difficulty": {k: acc(v) for k, v in by_diff.items()},
        "error_categories": errors,
    }

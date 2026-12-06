"""Dataset generator and manifest exporter with automatic quality-gate enforcement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from orthoforge.generators import build_task_stub
from orthoforge.quality_gates import evaluate_quality_gates
from orthoforge.renderer import render_task_image
from orthoforge.schemas import Difficulty, TaskFamily, TaskPackage


def generate_dataset(
    output_dir: str | Path,
    tasks_per_cell: int = 10,
    base_seed: int = 2026,
    families: Iterable[TaskFamily] | None = None,
    difficulties: Iterable[Difficulty] | None = None,
) -> tuple[list[TaskPackage], dict[str, int]]:
    """Generate a balanced benchmark dataset where every emitted task passes all quality gates."""
    out = Path(output_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    fams = list(families or TaskFamily)
    diffs = list(difficulties or Difficulty)

    accepted: list[TaskPackage] = []
    stats = {"attempted": 0, "accepted": 0, "rejected_by_gates": 0}
    seed_cursor = base_seed

    for fam in fams:
        for diff in diffs:
            count_for_cell = 0
            attempts_for_cell = 0
            max_attempts = max(25, tasks_per_cell * 15)
            while count_for_cell < tasks_per_cell:
                attempts_for_cell += 1
                if attempts_for_cell > max_attempts:
                    raise RuntimeError(
                        f"Exceeded {max_attempts} attempts for {fam.value}/{diff.value}; last gate notes: {gate_report.notes}"
                    )
                seed_cursor += 1
                stats["attempted"] += 1
                task_id = f"{fam.value[:4].upper()}_{diff.value[:3].upper()}_{count_for_cell + 1:03d}"
                rel_img = f"images/{task_id}.png"
                abs_img = out / rel_img

                stub = build_task_stub(
                    task_id=task_id,
                    seed=seed_cursor,
                    family=fam,
                    difficulty=diff,
                    image_path=rel_img,
                )
                meta = render_task_image(stub, abs_img)
                gate_report = evaluate_quality_gates(stub, meta)

                if gate_report.passed:
                    verified_task = stub.model_copy(update={"quality_gates": gate_report})
                    accepted.append(verified_task)
                    count_for_cell += 1
                    stats["accepted"] += 1
                else:
                    stats["rejected_by_gates"] += 1
                    if abs_img.exists():
                        abs_img.unlink()

    jsonl_path = out / "tasks.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for t in accepted:
            f.write(t.model_dump_json() + "\n")

    manifest_path = out / "manifest.json"
    manifest = {
        "total_tasks": len(accepted),
        "stats": stats,
        "families": [f.value for f in fams],
        "difficulties": [d.value for d in diffs],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return accepted, stats


def load_dataset(dataset_dir: str | Path) -> list[TaskPackage]:
    """Load TaskPackage records from tasks.jsonl."""
    jsonl_path = Path(dataset_dir) / "tasks.jsonl"
    tasks: list[TaskPackage] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(TaskPackage.model_validate_json(line))
    return tasks

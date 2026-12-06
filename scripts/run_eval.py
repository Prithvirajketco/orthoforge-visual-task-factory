"""CLI script to evaluate OrthoForge tasks using Gemini multimodal models + blind ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orthoforge.dataset import load_dataset
from orthoforge.evaluator import run_benchmark_evaluation, summarize_eval_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OrthoForge tasks with Gemini multimodal models.")
    parser.add_argument("--dataset", type=str, default=str(ROOT / "data" / "benchmark"), help="Dataset directory")
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "eval_records.jsonl"), help="Results JSONL")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        help="Gemini model IDs to evaluate",
    )
    parser.add_argument("--max-tasks", type=int, default=24, help="Max tasks per model (for fast hackathon runs)")
    parser.add_argument("--thinking-level", type=str, default="low", help="Thinking level for Gemini 4 models (low/medium/high)")
    parser.add_argument("--no-blind", action="store_true", help="Skip blind text-only ablation")
    args = parser.parse_args()

    tasks = load_dataset(args.dataset)
    records = run_benchmark_evaluation(
        tasks=tasks,
        dataset_dir=args.dataset,
        output_path=args.out,
        models=args.models,
        include_blind_ablation=not args.no_blind,
        max_tasks=args.max_tasks,
        thinking_level=args.thinking_level,
    )
    summary = summarize_eval_records(records)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

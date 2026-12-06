"""CLI script to generate the OrthoForge verified visual reasoning benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orthoforge.dataset import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verified OrthoForge CAD visual reasoning tasks.")
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "benchmark"), help="Output directory")
    parser.add_argument("--per-cell", type=int, default=10, help="Tasks per (family, difficulty) cell")
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed")
    args = parser.parse_args()

    tasks, stats = generate_dataset(args.out, tasks_per_cell=args.per_cell, base_seed=args.seed)
    print(f"Generated {len(tasks)} verified tasks -> {args.out}")
    print(f"Gate stats: {stats}")


if __name__ == "__main__":
    main()

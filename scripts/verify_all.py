"""Independent dataset audit script: recomputes math ground truth from PartSpec and checks images."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orthoforge.dataset import load_dataset
from orthoforge.quality_gates import grade_prediction
from orthoforge.schemas import TaskFamily


def audit_dataset(dataset_dir: str | Path) -> dict[str, int]:
    ds_dir = Path(dataset_dir)
    tasks = load_dataset(ds_dir)
    audited = 0
    failures = 0

    for t in tasks:
        audited += 1
        img_file = ds_dir / t.image_path
        assert img_file.exists(), f"Missing image: {img_file}"
        assert t.quality_gates.passed, f"Quality gate not passed for {t.task_id}"

        # Independently re-verify reference answer from PartSpec math
        spec = t.part_spec
        if t.family == TaskFamily.TOLERANCE_FIT:
            s_max = spec["shaft"]["nominal"] + spec["shaft"]["upper_dev"]
            b_min = spec["housing"]["nominal"] + spec["housing"]["lower_dev"]
            recomputed = round(b_min - s_max, 3)
            if abs(recomputed - float(t.reference_answer)) > 1e-4:
                failures += 1
        elif t.family == TaskFamily.CROSS_VIEW_HOLES:
            recomputed = sum(1 for h in spec["holes"] if h["type"] == "through")
            if recomputed != int(t.reference_answer):
                failures += 1
        elif t.family == TaskFamily.WALL_CLEARANCE:
            req = spec["required_center_to_inner_wall"]
            bad = [h["id"] for h in spec["holes"] if h["center_to_inner_wall"] < req]
            if bad != [str(t.reference_answer)]:
                failures += 1
        elif t.family == TaskFamily.ORTHO_PROJECTION:
            matches = [o["label"] for o in spec["options"] if o["kind"] == "true"]
            if matches != [str(t.reference_answer)]:
                failures += 1

        # Verify answer grader accepts canonical reference answer
        ok, _, _ = grade_prediction(t, f"FINAL_ANSWER: {t.reference_answer}")
        if not ok:
            failures += 1

    return {"audited": audited, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit generated OrthoForge dataset independently.")
    parser.add_argument("--dataset", type=str, default=str(ROOT / "data" / "benchmark"))
    args = parser.parse_args()
    res = audit_dataset(args.dataset)
    print(f"Audit complete: {res}")
    if res["failures"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

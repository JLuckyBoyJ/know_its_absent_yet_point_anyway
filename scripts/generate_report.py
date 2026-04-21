#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _utc_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a simple report from baseline runs.")
    parser.add_argument("--run-ids", nargs="+", required=True, help="Run ids under runs/baseline_inference.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    runs_root = project_root / "runs" / "baseline_inference"
    report_id = f"baseline_report_{_utc_tag()}"
    report_dir = project_root / "reports" / "generated" / report_id
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_id in args.run_ids:
        run_dir = runs_root / run_id
        status_path = run_dir / "status.json"
        progress_path = run_dir / "progress.json"
        result_path = run_dir / "result.jsonl"
        rows.append(
            {
                "run_id": run_id,
                "status": json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {},
                "progress": json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {},
                "num_results": _count_jsonl(result_path),
            }
        )

    summary = {"report_id": report_id, "runs": rows}
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Report generated at {report_dir}")


if __name__ == "__main__":
    main()

"""Generate `benchmarks/problems/prob_01.json` .. `prob_30.json` and `index.json`."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.catalog import ALL_PROBLEMS
from benchmarks.loader import DEFAULT_PROBLEMS_DIR


def build_problem_files(output_dir: Path | None = None) -> list[Path]:
    """Validate all 30 problems and materialize them as JSON files."""
    target_dir = output_dir or DEFAULT_PROBLEMS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if len(ALL_PROBLEMS) != 30:
        raise ValueError(f"Expected 30 problems in catalog, found {len(ALL_PROBLEMS)}")

    seen_ids: set[str] = set()
    written_paths: list[Path] = []
    index_entries: list[dict[str, str]] = []

    for problem in ALL_PROBLEMS:
        pid = str(problem["problem_id"])
        if pid in seen_ids:
            raise ValueError(f"Duplicate problem_id: {pid}")
        seen_ids.add(pid)

        out_path = target_dir / f"{pid}.json"
        out_path.write_text(
            json.dumps(problem, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written_paths.append(out_path)
        index_entries.append(
            {
                "problem_id": pid,
                "title": str(problem["title"]),
                "category": str(problem["category"]),
                "difficulty": str(problem["difficulty"]),
                "function_name": str(problem["function_name"]),
            }
        )

    index_path = target_dir / "index.json"
    index_path.write_text(
        json.dumps({"count": len(index_entries), "problems": index_entries}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return written_paths


if __name__ == "__main__":
    paths = build_problem_files()
    print(f"Built {len(paths)} benchmark problems in {DEFAULT_PROBLEMS_DIR}")

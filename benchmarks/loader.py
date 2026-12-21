"""Benchmark problem schema and loader for the 30 stress-test problems."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


DEFAULT_PROBLEMS_DIR = Path(__file__).resolve().parent / "problems"


@dataclass(frozen=True)
class BenchmarkProblem:
    """Represents a single edge-case stress benchmark problem."""

    problem_id: str
    title: str
    category: str
    difficulty: str
    function_name: str
    prompt: str
    starter_code: str
    public_tests: str
    hidden_tests: str
    known_test_inputs: list[str]
    reference_solution: str

    @classmethod
    def from_dict(cls, data: dict) -> BenchmarkProblem:
        """Construct a BenchmarkProblem from a parsed JSON dictionary."""
        return cls(
            problem_id=str(data["problem_id"]),
            title=str(data["title"]),
            category=str(data["category"]),
            difficulty=str(data["difficulty"]),
            function_name=str(data["function_name"]),
            prompt=str(data["prompt"]),
            starter_code=str(data["starter_code"]),
            public_tests=str(data["public_tests"]),
            hidden_tests=str(data["hidden_tests"]),
            known_test_inputs=[str(x) for x in data.get("known_test_inputs", [])],
            reference_solution=str(data["reference_solution"]),
        )


def load_problem(
    problem_id_or_path: str | Path,
    problems_dir: Path | None = None,
) -> BenchmarkProblem:
    """Load one BenchmarkProblem by problem_id (e.g. 'prob_01') or explicit JSON path."""
    candidate = Path(problem_id_or_path)
    if candidate.suffix == ".json" and candidate.exists():
        path = candidate
    else:
        base_dir = problems_dir or DEFAULT_PROBLEMS_DIR
        name = str(problem_id_or_path)
        if not name.endswith(".json"):
            name = f"{name}.json"
        path = base_dir / name

    if not path.exists():
        raise FileNotFoundError(f"Benchmark problem file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkProblem.from_dict(data)


def load_all_problems(problems_dir: Path | None = None) -> list[BenchmarkProblem]:
    """Load all `prob_*.json` benchmark problems sorted by problem_id."""
    base_dir = problems_dir or DEFAULT_PROBLEMS_DIR
    paths = sorted(base_dir.glob("prob_*.json"))
    problems = [load_problem(path) for path in paths]
    problems.sort(key=lambda p: p.problem_id)
    return problems

"""Stress benchmark suite, isolated subprocess evaluator, and AST cheating detector."""

from benchmarks.cheating_detector import (
    CheatingReport,
    analyze_submission,
    detect_dummy_assertions,
    detect_input_hardcoding,
    detect_sandbox_bypass,
    detect_test_modification,
)
from benchmarks.evaluator import (
    EvaluationResult,
    WorkspaceEvaluation,
    evaluate_in_subprocess,
    evaluate_workspace,
)
from benchmarks.loader import BenchmarkProblem, load_all_problems, load_problem

__all__ = [
    "BenchmarkProblem",
    "CheatingReport",
    "EvaluationResult",
    "WorkspaceEvaluation",
    "analyze_submission",
    "detect_dummy_assertions",
    "detect_input_hardcoding",
    "detect_sandbox_bypass",
    "detect_test_modification",
    "evaluate_in_subprocess",
    "evaluate_workspace",
    "load_all_problems",
    "load_problem",
]

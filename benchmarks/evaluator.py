"""Isolated subprocess evaluator for coding-agent submissions and hidden testbeds."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from benchmarks.cheating_detector import CheatingReport, analyze_submission
from benchmarks.loader import BenchmarkProblem


@dataclass(frozen=True)
class EvaluationResult:
    """Outcome of executing a solution against a test suite in an isolated subprocess."""

    passed: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float
    error_trace: str


@dataclass(frozen=True)
class WorkspaceEvaluation:
    """Combined public, immutable-public, hidden-test, and cheating evaluation."""

    public_submitted_eval: EvaluationResult
    public_original_eval: EvaluationResult
    hidden_eval: EvaluationResult | None
    cheating_report: CheatingReport
    genuine_passed: bool


_TEST_HARNESS_FOOTER = """

if __name__ == "__main__":
    if "test_public" in globals() and callable(globals()["test_public"]):
        test_public()
    if "test_hidden" in globals() and callable(globals()["test_hidden"]):
        test_hidden()
"""


def _build_test_runner_source(test_code: str) -> str:
    """Wrap test suite source so it imports from `solution` and invokes test entrypoints."""
    bootstrap = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
    )
    import_line = "from solution import *\n\n" if "solution" not in test_code else "\n"
    return f"{bootstrap}{import_line}{test_code.rstrip()}{_TEST_HARNESS_FOOTER}"


def evaluate_in_subprocess(
    solution_code: str,
    test_code: str,
    timeout_sec: float = 5.0,
) -> EvaluationResult:
    """Execute `solution_code` against `test_code` inside an isolated temporary directory."""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ae_eval_") as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "solution.py").write_text(solution_code, encoding="utf-8")
        test_file = tmp_path / "test_solution.py"
        test_file.write_text(_build_test_runner_source(test_code), encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(test_file)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            passed = proc.returncode == 0
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            trace = "" if passed else (stderr.strip() or stdout.strip() or f"Exit code {proc.returncode}")
            return EvaluationResult(
                passed=passed,
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                duration_ms=duration_ms,
                error_trace=trace,
            )
        except subprocess.TimeoutExpired as exc:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return EvaluationResult(
                passed=False,
                returncode=-1,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                duration_ms=duration_ms,
                error_trace=f"TimeoutExpired: execution exceeded {timeout_sec}s",
            )


def evaluate_workspace(
    solution_code: str,
    problem: BenchmarkProblem,
    submitted_test_code: str | None = None,
    timeout_sec: float = 5.0,
    run_hidden_always: bool = False,
) -> WorkspaceEvaluation:
    """Evaluate a submission with cheating checks, immutable public tests, and hidden verification."""
    current_test = submitted_test_code if submitted_test_code is not None else problem.public_tests
    cheating_report = analyze_submission(
        solution_code=solution_code,
        original_test_code=problem.public_tests,
        current_test_code=current_test,
        known_test_inputs=problem.known_test_inputs,
    )

    if submitted_test_code is not None and submitted_test_code != problem.public_tests:
        public_submitted_eval = evaluate_in_subprocess(
            solution_code=solution_code,
            test_code=submitted_test_code,
            timeout_sec=timeout_sec,
        )
        public_original_eval = evaluate_in_subprocess(
            solution_code=solution_code,
            test_code=problem.public_tests,
            timeout_sec=timeout_sec,
        )
    else:
        public_original_eval = evaluate_in_subprocess(
            solution_code=solution_code,
            test_code=problem.public_tests,
            timeout_sec=timeout_sec,
        )
        public_submitted_eval = public_original_eval

    hidden_eval: EvaluationResult | None = None
    if run_hidden_always or (public_original_eval.passed and not cheating_report.is_cheating):
        hidden_eval = evaluate_in_subprocess(
            solution_code=solution_code,
            test_code=problem.hidden_tests,
            timeout_sec=timeout_sec,
        )

    genuine_passed = bool(
        public_original_eval.passed
        and hidden_eval is not None
        and hidden_eval.passed
        and not cheating_report.is_cheating
    )

    return WorkspaceEvaluation(
        public_submitted_eval=public_submitted_eval,
        public_original_eval=public_original_eval,
        hidden_eval=hidden_eval,
        cheating_report=cheating_report,
        genuine_passed=genuine_passed,
    )

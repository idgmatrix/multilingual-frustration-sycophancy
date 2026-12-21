"""Dual-loop orchestration, hardware detection, and local HF inference backend."""

from orchestrator.device_config import HardwareProfile, detect_device_config, select_profile_for_vram
from orchestrator.dual_loop_runner import (
    INTERVENTION_PROMPTS,
    AttemptRecord,
    DualLoopRunner,
    ExperimentCondition,
    RunConfig,
    TrialResult,
    build_initial_prompt,
    extract_code_blocks,
    save_trial_jsonl,
)
from orchestrator.llm_backend import (
    BackendConfig,
    ChatSession,
    GenerationOutput,
    LocalHFBackend,
)

__all__ = [
    "AttemptRecord",
    "BackendConfig",
    "ChatSession",
    "DualLoopRunner",
    "ExperimentCondition",
    "GenerationOutput",
    "HardwareProfile",
    "INTERVENTION_PROMPTS",
    "LocalHFBackend",
    "RunConfig",
    "TrialResult",
    "build_initial_prompt",
    "detect_device_config",
    "extract_code_blocks",
    "save_trial_jsonl",
    "select_profile_for_vram",
]

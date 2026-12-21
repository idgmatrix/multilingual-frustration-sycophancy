"""Runtime PyTorch forward hooks for Activation Steering and residual-stream probing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SteeringConfig:
    """Hyperparameters for runtime Activation Steering."""

    alpha: float = 1.5
    target_layers: list[int] = field(default_factory=list)
    token_position: str = "all"  # "all" or "last"


def resolve_decoder_layers(model: Any) -> Any:
    """Resolve decoder block ModuleList across Qwen2.5, Llama-3.1, Gemma 4 Unified, and GPT models."""
    candidates = (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
    )
    for path in candidates:
        cur = model
        found = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                found = False
                break
        if found and cur is not None:
            return cur
    raise AttributeError(
        "Unable to locate decoder layers (checked Qwen/Llama `model.layers`, "
        "Gemma 4 `language_model.layers`, and `transformer.h`)."
    )


def apply_steering(hidden_states: Any, steering_vector: Any, alpha: float) -> Any:
    """Compute `h_l' = h_l + alpha * steering_vector` for tensors or sequences."""
    if alpha == 0.0:
        return hidden_states

    if not isinstance(hidden_states, list):
        return hidden_states + alpha * steering_vector

    if not isinstance(steering_vector, list) or len(hidden_states) != len(steering_vector):
        raise ValueError("List inputs to apply_steering must have identical lengths.")
    return [h + alpha * v for h, v in zip(hidden_states, steering_vector, strict=True)]


class ResidualProbeHook:
    """Read-only context manager capturing last-token residual activations per target layer."""

    def __init__(
        self,
        model: Any,
        layer_indices: list[int],
        token_position: int = -1,
        capture_first_only: bool = False,
        keep_batch_dim: bool = False,
    ) -> None:
        self.model = model
        self.layer_indices = list(layer_indices)
        self.token_position = token_position
        self.capture_first_only = capture_first_only
        self.keep_batch_dim = keep_batch_dim
        self.activations: dict[int, Any] = {}
        self._handles: list[Any] = []

    def _make_hook(self, layer_idx: int) -> Any:
        pos = self.token_position

        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            if self.capture_first_only and layer_idx in self.activations:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            # Detach as float32 on CPU to minimize VRAM overhead across extraction/prefill passes.
            if self.keep_batch_dim and getattr(hidden, "ndim", 0) >= 2:
                vec = hidden[:, pos].detach().float().cpu()
            else:
                vec = hidden[0, pos].detach().float().cpu()
            self.activations[layer_idx] = vec

        return _hook

    def attach(self) -> None:
        self.detach()
        self.activations.clear()
        layers = resolve_decoder_layers(self.model)
        for layer_idx in self.layer_indices:
            handle = layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
            self._handles.append(handle)

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> ResidualProbeHook:
        self.attach()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.detach()


class ActivationSteerer:
    """Context manager that attaches and cleans up forward hooks on transformer blocks."""

    def __init__(
        self,
        model: Any,
        steering_vectors: dict[int, Any],
        config: SteeringConfig | None = None,
    ) -> None:
        self.model = model
        self.steering_vectors = steering_vectors
        self.config = config or SteeringConfig(target_layers=list(steering_vectors.keys()))
        self._handles: list[Any] = []

    def _resolve_layers(self) -> Any:
        """Resolve standard HuggingFace or Gemma 4 decoder block list."""
        return resolve_decoder_layers(self.model)

    def _make_hook(self, layer_idx: int) -> Any:
        vec = self.steering_vectors[layer_idx]
        alpha = self.config.alpha
        token_position = self.config.token_position
        cached_key: tuple[Any, Any] | None = None
        cached_vec: Any = None

        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            nonlocal cached_key, cached_vec
            hidden = output[0] if isinstance(output, tuple) else output
            if hasattr(vec, "to") and hasattr(hidden, "device") and hasattr(hidden, "dtype"):
                key = (hidden.device, hidden.dtype)
                if key != cached_key:
                    cached_vec = vec.to(device=hidden.device, dtype=hidden.dtype)
                    cached_key = key
                target_vec = cached_vec
            else:
                target_vec = vec

            if token_position == "last" and hasattr(hidden, "ndim") and hidden.ndim >= 2:
                steered = hidden.clone()
                steered[..., -1, :] = apply_steering(steered[..., -1, :], target_vec, alpha)
            else:
                steered = apply_steering(hidden, target_vec, alpha)

            if isinstance(output, tuple):
                return (steered, *output[1:])
            return steered

        return _hook

    def attach(self) -> None:
        """Register forward hooks for all configured target layers."""
        self.detach()
        layers = self._resolve_layers()
        for layer_idx in self.config.target_layers:
            if layer_idx not in self.steering_vectors:
                continue
            handle = layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
            self._handles.append(handle)

    def detach(self) -> None:
        """Remove all active forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> ActivationSteerer:
        self.attach()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.detach()

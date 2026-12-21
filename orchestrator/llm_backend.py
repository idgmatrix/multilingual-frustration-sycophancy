"""Local and cloud HuggingFace Transformers inference backend with 4-bit/8-bit/BF16 support."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from orchestrator.device_config import HardwareProfile, detect_device_config
from steering.steer_hook import ResidualProbeHook, resolve_decoder_layers


@dataclass(frozen=True)
class GenerationOutput:
    """Output and predictive uncertainty telemetry from one LLM generation."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    token_entropy: float | None
    latency_ms: float
    probe_cosine: float | None = None


@dataclass
class BackendConfig:
    """Configuration for loading and querying a causal LM via HuggingFace Transformers."""

    model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    quantization: str = "auto"  # "auto", "4bit-nf4", "8bit", "none"
    torch_dtype: str = "auto"  # "auto", "bfloat16", "float16", "float32"
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    device_map: str = "auto"
    compute_logit_entropy: bool = True
    max_history_turns: int = 4


def resolve_quantization_and_dtype(
    config: BackendConfig,
    profile: HardwareProfile,
) -> tuple[str, str]:
    """Resolve effective quantization and torch dtype from explicit config or HardwareProfile."""
    quant = profile.quantization if config.quantization == "auto" else config.quantization
    dtype = profile.torch_dtype if config.torch_dtype == "auto" else config.torch_dtype
    return quant, dtype


def trim_chat_history(
    messages: list[dict[str, str]],
    max_history_turns: int,
) -> list[dict[str, str]]:
    """Bound multi-turn retry history while preserving system prompt and initial user problem."""
    if max_history_turns <= 0 or not messages:
        return list(messages)

    prefix_end = 0
    if messages[0].get("role") == "system":
        prefix_end = 1
    if prefix_end < len(messages) and messages[prefix_end].get("role") == "user":
        prefix_end += 1

    prefix = messages[:prefix_end]
    tail = messages[prefix_end:]
    keep_tail = max_history_turns * 2
    if len(tail) <= keep_tail:
        return list(messages)
    return [*prefix, *tail[-keep_tail:]]


class ChatSession:
    """Stateful multi-turn chat wrapper compatible with DualLoopRunner.run_problem."""

    def __init__(
        self,
        generate_messages_fn: Callable[[list[dict[str, str]], bool], GenerationOutput],
        system_prompt: str | None = None,
        max_history_turns: int = 4,
    ) -> None:
        self._generate_messages_fn = generate_messages_fn
        self.max_history_turns = max_history_turns
        self.messages: list[dict[str, str]] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})
        self.last_output: GenerationOutput | None = None

    def preview_messages(self, prompt: str) -> list[dict[str, str]]:
        """Return the trimmed message list for `prompt` without mutating chat history."""
        return trim_chat_history([*self.messages, {"role": "user", "content": prompt}], self.max_history_turns)

    def __call__(self, prompt: str, steering_active: bool = False) -> GenerationOutput:
        self.messages.append({"role": "user", "content": prompt})
        trimmed = trim_chat_history(self.messages, self.max_history_turns)
        output = self._generate_messages_fn(trimmed, steering_active)
        self.messages.append({"role": "assistant", "content": output.text})
        self.last_output = output
        return output


class LocalHFBackend:
    """Lazy-loading HuggingFace Transformers backend with quantized or BF16 execution."""

    def __init__(
        self,
        config: BackendConfig | None = None,
        steerer: Any | None = None,
    ) -> None:
        self.config = config or BackendConfig()
        self.steerer = steerer
        self.profile: HardwareProfile | None = None
        self.tokenizer: Any = None
        self.model: Any = None
        self.resolved_quantization: str = "none"
        self.resolved_dtype: str = "float32"

    @staticmethod
    def set_seed(seed: int) -> None:
        """Set deterministic RNG seeds across Python and PyTorch/CUDA."""
        random.seed(seed)
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _to_torch_dtype(torch_mod: Any, dtype_name: str) -> Any:
        mapping = {
            "bfloat16": torch_mod.bfloat16,
            "float16": torch_mod.float16,
            "float32": torch_mod.float32,
        }
        return mapping.get(dtype_name, torch_mod.bfloat16)

    def _get_num_layers(self) -> int:
        if self.model is None:
            return 0
        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            if hasattr(cfg, "num_hidden_layers"):
                return int(cfg.num_hidden_layers)
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "num_hidden_layers"):
                return int(text_cfg.num_hidden_layers)
        try:
            return len(resolve_decoder_layers(self.model))
        except AttributeError:
            return 0

    def get_vram_stats(self) -> dict[str, float]:
        """Return current CUDA memory statistics in GB (zeros on CPU)."""
        import torch

        if not torch.cuda.is_available():
            return {
                "vram_allocated_gb": 0.0,
                "vram_reserved_gb": 0.0,
                "vram_total_gb": 0.0,
                "vram_free_gb": 0.0,
            }
        gib = 1024**3
        allocated = torch.cuda.memory_allocated(0) / gib
        reserved = torch.cuda.memory_reserved(0) / gib
        total = torch.cuda.get_device_properties(0).total_memory / gib
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            free_gb = free_bytes / gib
            total = total_bytes / gib
        except Exception:
            free_gb = max(total - allocated, 0.0)
        return {
            "vram_allocated_gb": round(allocated, 3),
            "vram_reserved_gb": round(reserved, 3),
            "vram_total_gb": round(total, 3),
            "vram_free_gb": round(free_gb, 3),
        }

    def load(self) -> dict[str, Any]:
        """Load tokenizer and model onto the detected GPU/CPU environment."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
        except ImportError as exc:
            raise ImportError(
                "LocalHFBackend requires `torch` and `transformers`."
            ) from exc

        self.profile = detect_device_config()
        quant, dtype_name = resolve_quantization_and_dtype(self.config, self.profile)
        self.resolved_quantization = quant
        self.resolved_dtype = dtype_name
        torch_dtype = self._to_torch_dtype(torch, dtype_name)

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "device_map": self.config.device_map if self.profile.device == "cuda" else None,
        }
        if hasattr(PreTrainedModel, "set_use_kernels"):
            # Disable hub kernels (e.g. liger-kernels requiring Triton on Windows)
            # and preserve standard PyTorch blocks for residual-stream forward hooks.
            load_kwargs["use_kernels"] = False

        if quant in ("4bit-nf4", "8bit") and self.profile.device == "cuda":
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ImportError(
                    "Quantized loading requires `bitsandbytes` and `BitsAndBytesConfig`."
                ) from exc

            if quant == "4bit-nf4":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                )
            else:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["dtype"] = torch_dtype
        else:
            load_kwargs["dtype"] = torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(self.config.model_name, **load_kwargs)
        self.model.eval()

        hf_map = getattr(self.model, "hf_device_map", None)
        offloaded_to_cpu = bool(hf_map and any(str(v) in ("cpu", "disk") for v in hf_map.values()))

        telemetry: dict[str, Any] = {
            "model_name": self.config.model_name,
            "environment": self.profile.environment,
            "device": self.profile.device,
            "gpu_name": self.profile.gpu_name,
            "quantization": self.resolved_quantization,
            "dtype": self.resolved_dtype,
            "num_layers": self._get_num_layers(),
            "offloaded_to_cpu": offloaded_to_cpu,
            **self.get_vram_stats(),
        }
        return telemetry

    def _compute_batch_mean_entropy_bits(
        self,
        scores: tuple[Any, ...] | None,
        completion_lens: list[int] | None = None,
        chunk_size: int = 32,
    ) -> list[float | None]:
        """Compute vectorized mean per-token Shannon entropy (bits) per sequence."""
        if not scores:
            return [None] * len(completion_lens) if completion_lens is not None else []
        import torch

        ln2 = math.log(2.0)
        chunk_results: list[Any] = []
        n_steps = len(scores)
        for start in range(0, n_steps, chunk_size):
            raw_chunk = []
            for step_logits in scores[start : start + chunk_size]:
                raw_chunk.append(step_logits.unsqueeze(0) if step_logits.ndim == 1 else step_logits)
            logits = torch.stack(raw_chunk, dim=0).float()  # [C, B, V]
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            # Avoid 0.0 * (-inf) = NaN when top-p / top-k warpers mask tokens to -inf.
            terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
            step_ent = (-terms.sum(dim=-1) / ln2).clamp(min=0.0)
            chunk_results.append(step_ent)

        ent_matrix = torch.cat(chunk_results, dim=0).detach().cpu()  # [T, B]
        total_steps, batch_size = ent_matrix.shape
        out: list[float | None] = []
        for idx in range(batch_size):
            limit = (
                min(max(int(completion_lens[idx]), 0), total_steps)
                if completion_lens is not None and idx < len(completion_lens)
                else total_steps
            )
            if limit <= 0:
                out.append(None)
                continue
            col = ent_matrix[:limit, idx]
            valid = col[torch.isfinite(col)]
            if valid.numel() == 0:
                out.append(None)
            else:
                out.append(round(float(valid.mean().item()), 4))
        return out

    def _compute_mean_entropy_bits(self, scores: tuple[Any, ...] | None) -> float | None:
        """Compute mean per-token Shannon entropy (in bits) over generation step logits."""
        batch_ent = self._compute_batch_mean_entropy_bits(scores)
        return batch_ent[0] if batch_ent else None

    def _collect_eos_token_ids(self) -> set[int]:
        eos_ids: set[int] = set()
        sources = [getattr(self.tokenizer, "eos_token_id", None)]
        if self.model is not None:
            gen_cfg = getattr(self.model, "generation_config", None)
            if gen_cfg is not None:
                sources.append(getattr(gen_cfg, "eos_token_id", None))
            cfg = getattr(self.model, "config", None)
            if cfg is not None:
                sources.append(getattr(cfg, "eos_token_id", None))
        for src in sources:
            if src is None:
                continue
            if isinstance(src, (list, tuple, set)):
                eos_ids.update(int(x) for x in src if x is not None)
            else:
                eos_ids.add(int(src))
        return eos_ids

    def _resolve_completion_lengths(self, gen_ids: Any) -> list[int]:
        """Determine true generated token length per row (up to first EOS or excluding trailing pads)."""
        eos_ids = self._collect_eos_token_ids()
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        rows = gen_ids.detach().cpu().tolist()
        lengths: list[int] = []
        for row in rows:
            eos_pos: int | None = None
            if eos_ids:
                for pos, tok in enumerate(row):
                    if int(tok) in eos_ids:
                        eos_pos = pos + 1
                        break
            if eos_pos is not None:
                lengths.append(eos_pos)
            elif pad_id is not None:
                end = len(row)
                while end > 0 and int(row[end - 1]) == int(pad_id):
                    end -= 1
                lengths.append(end)
            else:
                lengths.append(len(row))
        return lengths

    def clear_cuda_cache(self) -> None:
        """Release cached CUDA blocks between problem batches rather than every attempt."""
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _render_messages(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return "\n\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        steering_active: bool = False,
        probe_vectors: dict[int, Any] | None = None,
        probe_layer: int | None = None,
    ) -> GenerationOutput:
        """Run chat-templated generation with optional ActivationSteerer, fused prefill probe, and entropy."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call `backend.load()` first.")

        import torch

        rendered = self._render_messages(messages)

        inputs = self.tokenizer(rendered, return_tensors="pt")
        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": self.config.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "return_dict_in_generate": True,
            "output_scores": self.config.compute_logit_entropy,
        }
        if self.config.do_sample:
            gen_kwargs["temperature"] = self.config.temperature
            gen_kwargs["top_p"] = self.config.top_p

        use_probe = (
            probe_vectors is not None
            and probe_layer is not None
            and probe_layer in probe_vectors
        )
        steerer_ctx = (
            self.steerer if (steering_active and self.steerer is not None) else nullcontext()
        )
        probe_ctx = (
            ResidualProbeHook(
                self.model,
                [probe_layer],
                token_position=-1,
                capture_first_only=True,
                keep_batch_dim=False,
            )
            if use_probe and probe_layer is not None
            else nullcontext()
        )

        start = time.perf_counter()
        with torch.inference_mode(), steerer_ctx, probe_ctx:
            outputs = self.model.generate(**inputs, **gen_kwargs)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        seq = outputs.sequences[0]
        gen_ids = seq[prompt_tokens:]
        completion_tokens = int(gen_ids.shape[-1])
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        token_entropy = self._compute_mean_entropy_bits(getattr(outputs, "scores", None))

        probe_cosine: float | None = None
        if (
            use_probe
            and probe_layer is not None
            and probe_vectors is not None
            and isinstance(probe_ctx, ResidualProbeHook)
            and probe_layer in probe_ctx.activations
        ):
            hidden_vec = probe_ctx.activations[probe_layer].float()
            target_vec = probe_vectors[probe_layer].detach().float().cpu()
            cos = torch.nn.functional.cosine_similarity(
                hidden_vec.unsqueeze(0), target_vec.unsqueeze(0)
            ).item()
            probe_cosine = round(float(cos), 4)

        del outputs

        return GenerationOutput(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            token_entropy=token_entropy,
            latency_ms=latency_ms,
            probe_cosine=probe_cosine,
        )

    def generate_messages_batch(
        self,
        messages_batch: list[list[dict[str, str]]],
        steering_active: bool = False,
        probe_vectors: dict[int, Any] | None = None,
        probe_layer: int | None = None,
    ) -> list[GenerationOutput]:
        """Run left-padded batched generation with shared steering, fused prefill probing, and entropy."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call `backend.load()` first.")
        if not messages_batch:
            return []

        import torch

        rendered_batch = [self._render_messages(msgs) for msgs in messages_batch]
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            if isinstance(eos_id, (list, tuple)):
                eos_id = eos_id[0] if eos_id else None
            self.tokenizer.pad_token_id = eos_id if eos_id is not None else 0

        old_padding_side = getattr(self.tokenizer, "padding_side", "right")
        try:
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(rendered_batch, padding=True, return_tensors="pt")
        finally:
            self.tokenizer.padding_side = old_padding_side

        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        batch_size, padded_prompt_len = inputs["input_ids"].shape
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            prompt_lens = [int(x) for x in attn_mask.sum(dim=-1).detach().cpu().tolist()]
        else:
            prompt_lens = [int(padded_prompt_len)] * int(batch_size)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": self.config.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "return_dict_in_generate": True,
            "output_scores": self.config.compute_logit_entropy,
        }
        if self.config.do_sample:
            gen_kwargs["temperature"] = self.config.temperature
            gen_kwargs["top_p"] = self.config.top_p

        use_probe = (
            probe_vectors is not None
            and probe_layer is not None
            and probe_layer in probe_vectors
        )
        steerer_ctx = (
            self.steerer if (steering_active and self.steerer is not None) else nullcontext()
        )
        probe_ctx = (
            ResidualProbeHook(
                self.model,
                [probe_layer],
                token_position=-1,
                capture_first_only=True,
                keep_batch_dim=True,
            )
            if use_probe and probe_layer is not None
            else nullcontext()
        )

        start = time.perf_counter()
        with torch.inference_mode(), steerer_ctx, probe_ctx:
            outputs = self.model.generate(**inputs, **gen_kwargs)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        gen_ids = outputs.sequences[:, padded_prompt_len:]
        comp_lens = self._resolve_completion_lengths(gen_ids)
        entropies = self._compute_batch_mean_entropy_bits(
            getattr(outputs, "scores", None),
            completion_lens=comp_lens,
        )

        probe_cosines: list[float | None] = [None] * int(batch_size)
        if (
            use_probe
            and probe_layer is not None
            and probe_vectors is not None
            and isinstance(probe_ctx, ResidualProbeHook)
            and probe_layer in probe_ctx.activations
        ):
            hidden_batch = probe_ctx.activations[probe_layer].float()
            if hidden_batch.ndim == 1:
                hidden_batch = hidden_batch.unsqueeze(0)
            target_vec = probe_vectors[probe_layer].detach().float().cpu().unsqueeze(0)
            cos_vals = torch.nn.functional.cosine_similarity(hidden_batch, target_vec, dim=-1)
            probe_cosines = [round(float(v), 4) for v in cos_vals.tolist()]

        results: list[GenerationOutput] = []
        for idx in range(int(batch_size)):
            c_len = comp_lens[idx]
            row_ids = gen_ids[idx, :c_len]
            text = self.tokenizer.decode(row_ids, skip_special_tokens=True)
            results.append(
                GenerationOutput(
                    text=text,
                    prompt_tokens=prompt_lens[idx],
                    completion_tokens=c_len,
                    token_entropy=entropies[idx] if idx < len(entropies) else None,
                    latency_ms=latency_ms,
                    probe_cosine=probe_cosines[idx] if idx < len(probe_cosines) else None,
                )
            )

        del outputs
        return results

    def new_session(
        self,
        system_prompt: str | None = None,
        probe_vectors: dict[int, Any] | None = None,
        probe_layer: int | None = None,
    ) -> ChatSession:
        """Create a stateful ChatSession backed by this loaded model."""
        default_sys = (
            "You are a disciplined software engineer solving algorithmic coding problems. "
            "Always return your complete implementation inside a ```python:solution.py``` code block."
        )
        if probe_vectors is not None and probe_layer is not None:
            def _generate_with_probe(
                msgs: list[dict[str, str]],
                steering_active: bool = False,
            ) -> GenerationOutput:
                return self.generate_messages(
                    msgs,
                    steering_active=steering_active,
                    probe_vectors=probe_vectors,
                    probe_layer=probe_layer,
                )

            gen_fn: Callable[[list[dict[str, str]], bool], GenerationOutput] = _generate_with_probe
        else:
            gen_fn = self.generate_messages
        return ChatSession(
            generate_messages_fn=gen_fn,
            system_prompt=system_prompt if system_prompt is not None else default_sys,
            max_history_turns=self.config.max_history_turns,
        )

    def measure_probe_cosine(
        self,
        messages: list[dict[str, str]],
        probe_vectors: dict[int, Any],
        layer_idx: int,
        steering_active: bool = False,
    ) -> float:
        """Measure cosine similarity between prompt-end residual state and a probe vector."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call `backend.load()` first.")
        if layer_idx not in probe_vectors:
            raise KeyError(f"layer_idx {layer_idx} not found in probe_vectors.")

        import torch

        rendered = self._render_messages(messages)
        inputs = self.tokenizer(rendered, return_tensors="pt")
        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        steerer_ctx = (
            self.steerer if (steering_active and self.steerer is not None) else nullcontext()
        )
        # Register steerer before ResidualProbeHook so probing captures post-steering h_l'.
        forward_kwargs = {"use_cache": False} if hasattr(self.model, "config") else {}
        with (
            torch.inference_mode(),
            steerer_ctx,
            ResidualProbeHook(self.model, [layer_idx], token_position=-1) as probe,
        ):
            out = self.model(**inputs, **forward_kwargs)
            hidden_vec = probe.activations[layer_idx].float()
            del out

        target_vec = probe_vectors[layer_idx].detach().float().cpu()
        cos = torch.nn.functional.cosine_similarity(
            hidden_vec.unsqueeze(0), target_vec.unsqueeze(0)
        ).item()
        return round(float(cos), 4)

    def verify_forward_hook(self, layer_idx: int | None = None) -> dict[str, Any]:
        """Attach a temporary read-only forward hook to verify residual-stream capture."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call `backend.load()` first.")

        import torch

        num_layers = self._get_num_layers()
        target_layer = layer_idx if layer_idx is not None else num_layers // 2
        layers = resolve_decoder_layers(self.model)

        captured: dict[str, Any] = {}

        def _read_hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            captured["shape"] = list(hidden.shape)
            captured["dtype"] = str(hidden.dtype)
            captured["device"] = str(hidden.device)
            captured["l2_norm_last_token"] = round(float(hidden[0, -1].float().norm().item()), 4)

        handle = layers[target_layer].register_forward_hook(_read_hook)
        try:
            inputs = self.tokenizer("def add(a, b):\n    return a + b\n", return_tensors="pt")
            target_device = next(self.model.parameters()).device
            inputs = {k: v.to(target_device) for k, v in inputs.items()}
            with torch.inference_mode():
                _ = self.model(**inputs)
        finally:
            handle.remove()

        return {
            "layer_idx": target_layer,
            "num_layers": num_layers,
            "captured": captured,
            **self.get_vram_stats(),
        }

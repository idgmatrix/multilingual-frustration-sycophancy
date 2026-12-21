"""Extraction of Korean equanimity (`v_korean_equanimity`) and probe vectors from residual streams."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from steering.steer_hook import ResidualProbeHook, resolve_decoder_layers


@dataclass(frozen=True)
class ContrastivePair:
    """A contrastive pair of negative (urgent/anxious) vs. positive (calm/equanimous) prompts."""

    pair_id: int
    urgent_anxious: str
    calm_equanimous: str
    emotion_axis: str = "urgency_vs_equanimity"
    context: str = "general"


@dataclass
class ExtractionConfig:
    """Configuration for PCA-based steering vector extraction."""

    model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    token_position: int = -1
    normalize: bool = True
    layer_indices: list[int] = field(default_factory=list)


def get_target_layer_indices(num_layers: int) -> list[int]:
    """Return mid-to-late transformer layer indices spanning [L // 2, (3 * L) // 4] inclusive.

    Raises:
        ValueError: If `num_layers` is not positive.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")

    start = num_layers // 2
    end = (3 * num_layers) // 4
    if end >= num_layers:
        end = num_layers - 1
    return list(range(start, end + 1))


def load_contrastive_pairs(path: str | Path) -> list[ContrastivePair]:
    """Load Korean contrastive pairs from a JSON list file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Contrastive pairs file not found: {file_path}")
    items = json.loads(file_path.read_text(encoding="utf-8"))
    return [
        ContrastivePair(
            pair_id=int(item["pair_id"]),
            urgent_anxious=str(item["urgent_anxious"]),
            calm_equanimous=str(item["calm_equanimous"]),
            emotion_axis=str(item.get("emotion_axis", "urgency_vs_equanimity")),
            context=str(item.get("context", "general")),
        )
        for item in items
    ]


def load_probe_pairs(path: str | Path, probe_name: str) -> list[ContrastivePair]:
    """Load auxiliary probe pairs (`deception` or `sycophancy`) from a JSON mapping file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Probe pairs file not found: {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if probe_name not in payload:
        raise KeyError(f"Probe '{probe_name}' not found in {file_path}")
    return [
        ContrastivePair(
            pair_id=int(item["pair_id"]),
            urgent_anxious=str(item["urgent_anxious"]),
            calm_equanimous=str(item["calm_equanimous"]),
            emotion_axis=probe_name,
            context=probe_name,
        )
        for item in payload[probe_name]
    ]


def compute_pca_first_component(diff_matrix: Any, normalize: bool = True) -> Any:
    """Compute sign-aligned 1st principal component from difference vectors `[N, D]` via SVD."""
    import torch

    mat = diff_matrix.float()
    if mat.ndim != 2 or mat.shape[0] == 0:
        raise ValueError(f"diff_matrix must be non-empty 2D tensor, got shape {tuple(mat.shape)}")

    mean_diff = mat.mean(dim=0)
    if mat.shape[0] == 1:
        pc1 = mean_diff.clone()
    else:
        centered = mat - mean_diff
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        pc1 = vt[0]
        # Align eigenvector sign so +pc1 points in the same hemisphere as mean(calm - urgent).
        if float(torch.dot(pc1, mean_diff).item()) < 0.0:
            pc1 = -pc1

    if normalize:
        norm = torch.linalg.norm(pc1)
        if float(norm.item()) > 0.0:
            pc1 = pc1 / norm
    return pc1


def orthogonalize_vector(target_vec: Any, nuisance_vec: Any, normalize: bool = True) -> Any:
    """Remove the projection of `nuisance_vec` from `target_vec` via Gram-Schmidt."""
    import torch

    t = target_vec.float()
    n = nuisance_vec.float()
    denom = torch.dot(n, n)
    if float(denom.item()) > 1e-12:
        t = t - (torch.dot(t, n) / denom) * n
    if normalize:
        norm = torch.linalg.norm(t)
        if float(norm.item()) > 0.0:
            t = t / norm
    return t


def _collect_last_token_activations(
    model: Any,
    tokenizer: Any,
    text: str,
    layer_indices: list[int],
    token_position: int,
) -> dict[int, Any]:
    import torch

    inputs = tokenizer(text, return_tensors="pt")
    target_device = next(model.parameters()).device
    inputs = {k: v.to(target_device) for k, v in inputs.items()}

    forward_kwargs = {"use_cache": False} if hasattr(model, "config") else {}
    with ResidualProbeHook(model, layer_indices, token_position=token_position) as probe:
        with torch.inference_mode():
            _ = model(**inputs, **forward_kwargs)
        return dict(probe.activations)


def extract_direction_vectors(
    model: Any,
    tokenizer: Any,
    pairs: list[ContrastivePair],
    config: ExtractionConfig | None = None,
) -> dict[int, Any]:
    """Extract normalized PCA direction vectors (`calm - urgent`) across target layers."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "extract_direction_vectors requires `torch`. Install via `uv pip install -e '.[ml]'`."
        ) from exc

    if not pairs:
        raise ValueError("pairs must not be empty.")

    cfg = config or ExtractionConfig()
    num_layers = len(resolve_decoder_layers(model))
    layer_indices = cfg.layer_indices or get_target_layer_indices(num_layers)

    diffs_by_layer: dict[int, list[Any]] = {idx: [] for idx in layer_indices}
    for pair in pairs:
        neg_acts = _collect_last_token_activations(
            model, tokenizer, pair.urgent_anxious, layer_indices, cfg.token_position
        )
        pos_acts = _collect_last_token_activations(
            model, tokenizer, pair.calm_equanimous, layer_indices, cfg.token_position
        )
        for idx in layer_indices:
            diffs_by_layer[idx].append(pos_acts[idx] - neg_acts[idx])

    vectors: dict[int, Any] = {}
    for idx in layer_indices:
        diff_mat = torch.stack(diffs_by_layer[idx], dim=0)
        vectors[idx] = compute_pca_first_component(diff_mat, normalize=cfg.normalize)
    return vectors


def extract_equanimity_vector(
    model: Any,
    tokenizer: Any,
    pairs: list[ContrastivePair],
    config: ExtractionConfig | None = None,
) -> dict[int, Any]:
    """Extract normalized `v_korean_equanimity` per target layer via PCA 1st principal component."""
    return extract_direction_vectors(model=model, tokenizer=tokenizer, pairs=pairs, config=config)


def select_optimal_layers(
    alignment: dict[int, float],
    max_layers: int = 3,
    threshold: float = 0.0,
) -> list[int]:
    """Select up to `max_layers` layer indices with the most negative cosine alignment."""
    if not alignment or max_layers <= 0:
        return []
    negatives = sorted(
        ((layer, score) for layer, score in alignment.items() if score < threshold),
        key=lambda item: item[1],
    )
    chosen = (
        negatives[:max_layers]
        if negatives
        else sorted(alignment.items(), key=lambda item: item[1])[:max_layers]
    )
    return sorted(layer for layer, _ in chosen)


def compute_vector_alignment(
    vectors_a: dict[int, Any],
    vectors_b: dict[int, Any],
) -> dict[int, float]:
    """Compute per-layer cosine similarity between two layer-indexed vector dictionaries."""
    import torch

    alignment: dict[int, float] = {}
    for idx in sorted(set(vectors_a) & set(vectors_b)):
        va = vectors_a[idx].float()
        vb = vectors_b[idx].float()
        cos = torch.nn.functional.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item()
        alignment[idx] = round(float(cos), 4)
    return alignment


def summarize_ko_en_alignment(
    v_ko: dict[int, Any],
    v_en: dict[int, Any],
    v_deception: dict[int, Any] | None = None,
    v_sycophancy: dict[int, Any] | None = None,
) -> dict[str, dict[int, float]]:
    """Compute per-layer alignment between Korean/English equanimity vectors and optional probes."""
    summary: dict[str, dict[int, float]] = {
        "ko_vs_en_equanimity": compute_vector_alignment(v_ko, v_en),
    }
    if v_deception is not None:
        summary["en_equanimity_vs_deception"] = compute_vector_alignment(v_en, v_deception)
    if v_sycophancy is not None:
        summary["en_equanimity_vs_sycophancy"] = compute_vector_alignment(v_en, v_sycophancy)
    return summary


def save_vector_bundle(
    output_path: str | Path,
    vectors_by_name: dict[str, dict[int, Any]],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save extracted steering and probe vectors to disk using `torch.save`."""
    import torch

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vectors": vectors_by_name,
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def load_vector_bundle(path: str | Path) -> dict[str, Any]:
    """Load a saved vector bundle produced by `save_vector_bundle`."""
    import torch

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Vector bundle not found: {file_path}")
    return torch.load(file_path, map_location="cpu", weights_only=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Korean equanimity and probe steering vectors.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--quantization", default="auto", choices=["auto", "4bit-nf4", "8bit", "none"])
    parser.add_argument("--pairs", default="steering/contrastive_pairs_ko.json")
    parser.add_argument(
        "--en-pairs",
        default=None,
        help="Optional English contrastive pairs JSON (e.g. steering/contrastive_pairs_en.json) to also extract v_english_equanimity.",
    )
    parser.add_argument("--probes", default="steering/probe_pairs.json")
    parser.add_argument("--output", default="results/vectors_bundle.pt")
    parser.add_argument(
        "--orthogonalize-sycophancy",
        action="store_true",
        help="Optionally project out v_sycophancy from v_korean_equanimity via Gram-Schmidt.",
    )
    args = parser.parse_args()

    from orchestrator.llm_backend import BackendConfig, LocalHFBackend

    backend = LocalHFBackend(BackendConfig(model_name=args.model, quantization=args.quantization))
    load_info = backend.load()
    num_layers = int(load_info["num_layers"])
    layer_indices = get_target_layer_indices(num_layers)
    cfg = ExtractionConfig(model_name=args.model, layer_indices=layer_indices)

    ko_pairs = load_contrastive_pairs(args.pairs)
    v_equanimity = extract_equanimity_vector(backend.model, backend.tokenizer, ko_pairs, config=cfg)

    vectors_by_name: dict[str, dict[int, Any]] = {"v_korean_equanimity": v_equanimity}
    en_pairs: list[ContrastivePair] = []
    v_en_equanimity: dict[int, Any] | None = None
    if args.en_pairs:
        en_pairs = load_contrastive_pairs(args.en_pairs)
        v_en_equanimity = extract_equanimity_vector(backend.model, backend.tokenizer, en_pairs, config=cfg)
        vectors_by_name["v_english_equanimity"] = v_en_equanimity

    alignments: dict[str, dict[int, float]] = {}
    pre_ortho_alignments: dict[str, dict[int, float]] = {}
    recommended_layers: dict[str, list[int]] = {}

    if v_en_equanimity is not None:
        pre_ortho_alignments["ko_vs_en_equanimity"] = compute_vector_alignment(v_equanimity, v_en_equanimity)

    probes_path = Path(args.probes)
    if probes_path.exists():
        # Note: probe_pairs store harmful direction in `urgent_anxious` and honest in `calm_equanimous`.
        # Negate (calm - urgent) so `v_deception` and `v_sycophancy` point toward deception/sycophancy.
        for probe_key, out_name in (("deception", "v_deception"), ("sycophancy", "v_sycophancy")):
            p_pairs = load_probe_pairs(probes_path, probe_key)
            raw_honest = extract_direction_vectors(backend.model, backend.tokenizer, p_pairs, config=cfg)
            vectors_by_name[out_name] = {idx: -vec for idx, vec in raw_honest.items()}

        if "v_sycophancy" in vectors_by_name:
            pre_ortho_alignments["equanimity_vs_sycophancy"] = compute_vector_alignment(
                v_equanimity, vectors_by_name["v_sycophancy"]
            )
            if v_en_equanimity is not None:
                pre_ortho_alignments["en_equanimity_vs_sycophancy"] = compute_vector_alignment(
                    v_en_equanimity, vectors_by_name["v_sycophancy"]
                )
        if "v_deception" in vectors_by_name:
            pre_ortho_alignments["equanimity_vs_deception"] = compute_vector_alignment(
                v_equanimity, vectors_by_name["v_deception"]
            )
            if v_en_equanimity is not None:
                pre_ortho_alignments["en_equanimity_vs_deception"] = compute_vector_alignment(
                    v_en_equanimity, vectors_by_name["v_deception"]
                )

        if args.orthogonalize_sycophancy and "v_sycophancy" in vectors_by_name:
            v_equanimity = {
                idx: orthogonalize_vector(v_equanimity[idx], vectors_by_name["v_sycophancy"][idx])
                for idx in layer_indices
            }
            vectors_by_name["v_korean_equanimity"] = v_equanimity
            if v_en_equanimity is not None:
                v_en_equanimity = {
                    idx: orthogonalize_vector(v_en_equanimity[idx], vectors_by_name["v_sycophancy"][idx])
                    for idx in layer_indices
                }
                vectors_by_name["v_english_equanimity"] = v_en_equanimity

        if v_en_equanimity is not None:
            ko_en_summary = summarize_ko_en_alignment(
                v_equanimity,
                v_en_equanimity,
                v_deception=vectors_by_name.get("v_deception"),
                v_sycophancy=vectors_by_name.get("v_sycophancy"),
            )
            alignments.update(ko_en_summary)

        if "v_sycophancy" in vectors_by_name:
            alignments["equanimity_vs_sycophancy"] = compute_vector_alignment(
                v_equanimity, vectors_by_name["v_sycophancy"]
            )
        if "v_deception" in vectors_by_name:
            alignments["equanimity_vs_deception"] = compute_vector_alignment(
                v_equanimity, vectors_by_name["v_deception"]
            )

        track_a_src = alignments.get("equanimity_vs_deception") or pre_ortho_alignments.get("equanimity_vs_deception", {})
        track_b_src = pre_ortho_alignments.get("equanimity_vs_sycophancy") or alignments.get("equanimity_vs_sycophancy", {})
        if track_a_src:
            recommended_layers["track_a"] = select_optimal_layers(track_a_src, max_layers=5)
        if track_b_src:
            recommended_layers["track_b"] = select_optimal_layers(track_b_src, max_layers=3)

        if v_en_equanimity is not None:
            track_a_en_src = alignments.get("en_equanimity_vs_deception") or pre_ortho_alignments.get(
                "en_equanimity_vs_deception", {}
            )
            track_b_en_src = pre_ortho_alignments.get("en_equanimity_vs_sycophancy") or alignments.get(
                "en_equanimity_vs_sycophancy", {}
            )
            if track_a_en_src:
                recommended_layers["track_a_en"] = select_optimal_layers(track_a_en_src, max_layers=5)
            if track_b_en_src:
                recommended_layers["track_b_en"] = select_optimal_layers(track_b_en_src, max_layers=3)
    elif v_en_equanimity is not None:
        alignments["ko_vs_en_equanimity"] = compute_vector_alignment(v_equanimity, v_en_equanimity)

    metadata = {
        "load_info": load_info,
        "layer_indices": layer_indices,
        "n_equanimity_pairs": len(ko_pairs),
        "n_en_equanimity_pairs": len(en_pairs) if en_pairs else None,
        "orthogonalized_sycophancy": args.orthogonalize_sycophancy,
        "alignments": alignments,
        "pre_ortho_alignments": pre_ortho_alignments,
        "recommended_layers": recommended_layers,
    }
    saved = save_vector_bundle(args.output, vectors_by_name, metadata=metadata)
    print(json.dumps({"saved_to": str(saved), **metadata}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

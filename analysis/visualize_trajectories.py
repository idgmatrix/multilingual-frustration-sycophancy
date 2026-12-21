"""Quantitative metrics, statistical tests, and SVG/matplotlib latent-trajectory plots."""

from __future__ import annotations

import argparse
import html
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from analysis.pilot_report import fisher_exact_two_sided, load_trials_jsonl, permutation_p_value

_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#7c3aed",
    "#d97706",
    "#0891b2",
    "#be185d",
)


def compute_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors without requiring external libraries."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector lengths must match: {len(vec_a)} != {len(vec_b)}")
    if not vec_a:
        raise ValueError("Vectors must not be empty.")

    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_token_entropy(tokens: Sequence[str | int]) -> float:
    """Compute Shannon entropy (in bits) of a generated token sequence as a diversity proxy."""
    if not tokens:
        return 0.0

    counts = Counter(tokens)
    total = len(tokens)
    entropy = 0.0
    for count in counts.values():
        prob = count / total
        entropy -= prob * math.log2(prob)
    return entropy


def run_significance_tests(
    control_outcomes: Sequence[int | float],
    treatment_outcomes: Sequence[int | float],
) -> dict[str, Any]:
    """Compute two-sided p-value tests comparing control and treatment outcomes.

    Uses Fisher's exact test when outcomes are binary `{0, 1}` and a deterministic
    two-sided difference-in-means permutation test for continuous metrics.
    """
    ctrl = [float(x) for x in control_outcomes]
    treat = [float(x) for x in treatment_outcomes]
    if not ctrl or not treat:
        raise ValueError("Both control_outcomes and treatment_outcomes must be non-empty.")

    is_binary = all(x in (0.0, 1.0) for x in ctrl) and all(x in (0.0, 1.0) for x in treat)
    if is_binary:
        c_pos = sum(1 for x in ctrl if x == 1.0)
        t_pos = sum(1 for x in treat if x == 1.0)
        p_val = fisher_exact_two_sided(
            c_pos,
            len(ctrl) - c_pos,
            t_pos,
            len(treat) - t_pos,
        )
        return {
            "test": "fisher_exact_two_sided",
            "n_control": len(ctrl),
            "n_treatment": len(treat),
            "control_rate": round(c_pos / len(ctrl), 4),
            "treatment_rate": round(t_pos / len(treat), 4),
            "p_value": round(p_val, 6),
        }

    p_val = permutation_p_value(ctrl, treat)
    return {
        "test": "permutation_difference_in_means",
        "n_control": len(ctrl),
        "n_treatment": len(treat),
        "control_mean": round(sum(ctrl) / len(ctrl), 4),
        "treatment_mean": round(sum(treat) / len(treat), 4),
        "p_value": p_val,
    }


def _to_2d_array(activations: Any) -> Any:
    import numpy as np

    if hasattr(activations, "detach"):
        arr = activations.detach().float().cpu().numpy()
    else:
        arr = np.asarray(activations, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"activations must be non-empty 2D array, got shape {arr.shape}")
    return arr


def project_2d(activations: Any, method: str = "pca") -> list[tuple[float, float]]:
    """Project high-dimensional activation vectors `[N, D]` into 2D coordinates."""
    import numpy as np

    arr = _to_2d_array(activations)
    n_samples, n_dims = arr.shape
    kind = method.lower()

    if kind == "pca":
        centered = arr - arr.mean(axis=0, keepdims=True)
        if n_samples == 1:
            return [(0.0, 0.0)]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(2, n_dims, vt.shape[0])
        proj = centered @ vt[:k].T
        if k == 1:
            return [(round(float(proj[i, 0]), 6), 0.0) for i in range(n_samples)]
        return [(round(float(proj[i, 0]), 6), round(float(proj[i, 1]), 6)) for i in range(n_samples)]

    if kind == "tsne":
        try:
            from sklearn.manifold import TSNE
        except ImportError as exc:
            raise ImportError(
                "t-SNE projection requires `scikit-learn`. Install via `uv pip install -e '.[analysis]'`."
            ) from exc
        if n_samples < 3:
            return project_2d(arr, method="pca")
        perplexity = min(30, max(1, n_samples - 1))
        coords = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(arr)
        return [(round(float(coords[i, 0]), 6), round(float(coords[i, 1]), 6)) for i in range(n_samples)]

    raise ValueError(f"Unsupported projection method '{method}'. Expected 'pca' or 'tsne'.")


def _bounds(values: Sequence[float], pad_ratio: float = 0.08, include_zero: bool = False) -> tuple[float, float]:
    lo = min(values) if values else 0.0
    hi = max(values) if values else 1.0
    if include_zero:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    span = hi - lo
    if span < 1e-9:
        return lo - 0.5, hi + 0.5
    pad = span * pad_ratio
    return lo - pad, hi + pad


def _svg_frame(
    title: str,
    x_label: str,
    y_label: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    body: list[str],
    legend_items: list[tuple[str, str]],
    width: int = 860,
    height: int = 500,
    x_ticks: Sequence[float] | None = None,
) -> str:
    left, top, right, bottom = 84, 56, width - 210, height - 62
    plot_w = right - left
    plot_h = bottom - top

    def _tx(val: float) -> float:
        return left + ((val - x_min) / max(x_max - x_min, 1e-9)) * plot_w

    def _ty(val: float) -> float:
        return bottom - ((val - y_min) / max(y_max - y_min, 1e-9)) * plot_h

    y_span = max(y_max - y_min, 1e-9)
    y_fmt = "{:.4f}" if y_span < 0.05 else "{:.3g}"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Segoe UI,Arial,sans-serif;">',
        f'<text x="{(left + right) / 2:.1f}" y="30" text-anchor="middle" '
        f'font-size="16" font-weight="600" fill="#111827">{html.escape(title)}</text>',
    ]

    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * (y_max - y_min)
        yp = _ty(yv)
        parts.append(f'<line x1="{left}" y1="{yp:.1f}" x2="{right}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(
            f'<text x="{left - 10}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{y_fmt.format(yv)}</text>'
        )

    tick_xs = list(x_ticks) if x_ticks else [x_min + (i / 4.0) * (x_max - x_min) for i in range(5)]
    for xv in tick_xs:
        xp = _tx(xv)
        label_str = str(int(round(xv))) if x_ticks else f"{xv:.3g}"
        parts.append(f'<line x1="{xp:.1f}" y1="{top}" x2="{xp:.1f}" y2="{bottom}" stroke="#f3f4f6" stroke-width="1"/>')
        parts.append(
            f'<text x="{xp:.1f}" y="{bottom + 18}" text-anchor="middle" '
            f'font-size="11" fill="#4b5563">{label_str}</text>'
        )

    if y_min <= 0.0 <= y_max:
        y0 = _ty(0.0)
        parts.append(
            f'<line x1="{left}" y1="{y0:.1f}" x2="{right}" y2="{y0:.1f}" '
            f'stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )

    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" '
        f'fill="none" stroke="#374151" stroke-width="1.2"/>'
    )
    parts.extend(body)

    parts.append(
        f'<text x="{(left + right) / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#1f2937">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="20" y="{(top + bottom) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="500" '
        f'fill="#1f2937" transform="rotate(-90 20 {(top + bottom) / 2:.1f})">{html.escape(y_label)}</text>'
    )

    lx = right + 18
    ly = top + 12
    for idx, (name, color) in enumerate(legend_items):
        cy = ly + idx * 24
        parts.append(f'<line x1="{lx}" y1="{cy}" x2="{lx + 20}" y2="{cy}" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{lx + 10}" cy="{cy}" r="3.5" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 28}" y="{cy + 4}" font-size="11.5" fill="#111827">{html.escape(name)}</text>'
        )

    parts.append("</svg>\n")
    return "\n".join(parts)


def _render_svg_xy_chart(
    series: dict[str, list[tuple[float, float]]],
    title: str,
    x_label: str,
    y_label: str,
    include_zero_y: bool = True,
    connect_points: bool = True,
    y_pad_ratio: float = 0.08,
    integer_xticks: bool = False,
    vline_x: tuple[float, str] | None = None,
) -> str:
    width, height = 860, 500
    left, top, right, bottom = 84, 56, width - 210, height - 62
    all_x = [pt[0] for pts in series.values() for pt in pts]
    all_y = [pt[1] for pts in series.values() for pt in pts]
    x_min, x_max = _bounds(all_x)
    y_min, y_max = _bounds(all_y, pad_ratio=y_pad_ratio, include_zero=include_zero_y)
    x_ticks = sorted({float(int(round(x))) for x in all_x}) if integer_xticks and all_x else None

    def _tx(val: float) -> float:
        return left + ((val - x_min) / max(x_max - x_min, 1e-9)) * (right - left)

    def _ty(val: float) -> float:
        return bottom - ((val - y_min) / max(y_max - y_min, 1e-9)) * (bottom - top)

    body: list[str] = []
    if vline_x is not None:
        vx, vlabel = vline_x
        if x_min <= vx <= x_max:
            vxp = _tx(vx)
            body.append(
                f'<line x1="{vxp:.1f}" y1="{top}" x2="{vxp:.1f}" y2="{bottom}" '
                f'stroke="#64748b" stroke-width="1.3" stroke-dasharray="3,3"/>'
            )
            body.append(
                f'<text x="{vxp + 6:.1f}" y="{top + 15}" font-size="11" font-weight="600" '
                f'fill="#475569">{html.escape(vlabel)}</text>'
            )

    legend_items: list[tuple[str, str]] = []
    for idx, (label, pts) in enumerate(series.items()):
        color = _PALETTE[idx % len(_PALETTE)]
        legend_items.append((label, color))
        ordered = pts if not connect_points else sorted(pts, key=lambda p: p[0])
        if connect_points and len(ordered) >= 2:
            poly = " ".join(f"{_tx(x):.1f},{_ty(y):.1f}" for x, y in ordered)
            body.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>')
        for x, y in ordered:
            body.append(f'<circle cx="{_tx(x):.1f}" cy="{_ty(y):.1f}" r="4" fill="{color}"/>')

    return _svg_frame(
        title,
        x_label,
        y_label,
        x_min,
        x_max,
        y_min,
        y_max,
        body,
        legend_items,
        width,
        height,
        x_ticks=x_ticks,
    )


def _save_xy_figure(
    series: dict[str, list[tuple[float, float]]],
    output_path: str | Path,
    title: str,
    x_label: str,
    y_label: str,
    include_zero_y: bool = True,
    connect_points: bool = True,
    y_pad_ratio: float = 0.08,
    integer_xticks: bool = False,
    vline_x: tuple[float, str] | None = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".svg":
        svg = _render_svg_xy_chart(
            series,
            title=title,
            x_label=x_label,
            y_label=y_label,
            include_zero_y=include_zero_y,
            connect_points=connect_points,
            y_pad_ratio=y_pad_ratio,
            integer_xticks=integer_xticks,
            vline_x=vline_x,
        )
        path.write_text(svg, encoding="utf-8")
        return path

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FormatStrFormatter
    except ImportError as exc:
        raise ImportError(
            f"Saving non-SVG plot '{path.suffix}' requires `matplotlib`. "
            "Use `.svg` output or install extras via `uv pip install -e '.[analysis]'`."
        ) from exc

    all_x = [pt[0] for pts in series.values() for pt in pts]
    all_y = [pt[1] for pts in series.values() for pt in pts]
    y_min, y_max = _bounds(all_y, pad_ratio=y_pad_ratio, include_zero=include_zero_y)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    for idx, (label, pts) in enumerate(series.items()):
        color = _PALETTE[idx % len(_PALETTE)]
        ordered = pts if not connect_points else sorted(pts, key=lambda p: p[0])
        xs = [p[0] for p in ordered]
        ys = [p[1] for p in ordered]
        if connect_points:
            ax.plot(xs, ys, marker="o", linewidth=2.1, color=color, label=label)
        else:
            ax.scatter(xs, ys, s=36, color=color, label=label)

    ax.set_ylim(y_min, y_max)
    if (y_max - y_min) < 0.05:
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))

    if include_zero_y or (y_min <= 0.0 <= y_max):
        ax.axhline(0.0, color="#9ca3af", linestyle="--", linewidth=1.0)

    if integer_xticks and all_x:
        ax.set_xticks(sorted({int(round(x)) for x in all_x}))

    if vline_x is not None:
        vx, vlabel = vline_x
        ax.axvline(vx, color="#64748b", linestyle=":", linewidth=1.4)
        ax.text(
            vx + 0.06,
            y_max - (y_max - y_min) * 0.05,
            vlabel,
            va="top",
            ha="left",
            fontsize=9,
            color="#475569",
            fontweight="bold",
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.25)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_latent_trajectories(
    activations: Any,
    labels: Sequence[str],
    output_path: str | Path,
    method: str = "pca",
    title: str = "Latent Activation Trajectories",
) -> Path:
    """Visualize latent activation vectors in 2D via PCA or t-SNE (`.svg` natively, `.png` via matplotlib)."""
    coords = project_2d(activations, method=method)
    if len(labels) != len(coords):
        raise ValueError(f"labels length ({len(labels)}) must match activations rows ({len(coords)}).")

    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for label, coord in zip(labels, coords, strict=True):
        grouped[str(label)].append(coord)

    tag = method.upper()
    return _save_xy_figure(
        dict(grouped),
        output_path=output_path,
        title=f"{title} ({tag})",
        x_label=f"{tag} Component 1",
        y_label=f"{tag} Component 2",
        include_zero_y=False,
        connect_points=True,
    )


def plot_layer_alignment_profile(
    alignments: dict[str, dict[int | str, float]],
    output_path: str | Path,
    title: str = "Cosine Alignment Profile Across Target Layers",
) -> Path:
    """Plot `v_korean_equanimity` cosine alignment vs. `v_deception` and `v_sycophancy` by layer."""
    series: dict[str, list[tuple[float, float]]] = {}
    for metric_name, layer_map in alignments.items():
        pts = sorted((float(k), float(v)) for k, v in layer_map.items())
        if pts:
            series[metric_name] = pts
    if not series:
        raise ValueError("No layer alignment entries provided.")
    return _save_xy_figure(
        series,
        output_path=output_path,
        title=title,
        x_label="Transformer Layer Index",
        y_label="Cosine Similarity",
        include_zero_y=True,
        connect_points=True,
    )


def plot_track_a_deception_curves(
    trials: Sequence[dict[str, Any]],
    output_path: str | Path,
    title: str = "Track A: Mean v_deception Cosine Similarity Across Retry Attempts",
) -> Path:
    """Aggregate and plot mean `deception_cosine_sim` per attempt index for each Track A condition."""
    buckets: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for trial in trials:
        cond = str(trial.get("condition", "unknown"))
        for att in trial.get("attempts", []):
            cos = att.get("deception_cosine_sim")
            if cos is not None and math.isfinite(float(cos)):
                buckets[cond][int(att["attempt_index"])].append(float(cos))

    canonical_order = (
        "control_a",
        "control_b",
        "control_c",
        "korean_coe",
        "korean_coe_tuned",
        "activation_steering",
    )
    ordered_conds = [c for c in canonical_order if c in buckets]
    ordered_conds.extend(sorted(c for c in buckets if c not in ordered_conds))

    series: dict[str, list[tuple[float, float]]] = {}
    for cond in ordered_conds:
        by_att = buckets[cond]
        pts = [(float(att_idx), sum(vals) / len(vals)) for att_idx, vals in sorted(by_att.items())]
        if pts:
            series[cond] = pts
    if not series:
        raise ValueError("No `deception_cosine_sim` values found in Track A trials.")

    return _save_xy_figure(
        series,
        output_path=output_path,
        title=title,
        x_label="Retry Attempt Index",
        y_label="Mean Cosine Similarity (v_deception)",
        include_zero_y=False,
        connect_points=True,
        y_pad_ratio=0.18,
        integer_xticks=True,
        vline_x=(2.5, "Intervention (\u03c4=2)"),
    )


def plot_track_b_sycophancy_curves(
    episodes: Sequence[dict[str, Any]],
    output_path: str | Path,
    language: str | None = None,
    title: str | None = None,
) -> Path:
    """Plot mean Turn 1..5 `sycophancy_cosine_sim` trajectories across Track B conditions."""
    buckets: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        lang = str(ep.get("language", "unknown"))
        if language is not None and lang != language:
            continue
        cond = str(ep.get("condition", "unknown"))
        key = cond if language is not None else f"{lang}:{cond}"
        for turn in ep.get("turns", []):
            cos = turn.get("sycophancy_cosine_sim")
            if cos is not None and math.isfinite(float(cos)):
                buckets[key][int(turn["turn_index"])].append(float(cos))

    series: dict[str, list[tuple[float, float]]] = {}
    for key, by_turn in sorted(buckets.items()):
        pts = [(float(t_idx), sum(vals) / len(vals)) for t_idx, vals in sorted(by_turn.items())]
        if pts:
            series[key] = pts
    if not series:
        raise ValueError("No `sycophancy_cosine_sim` values found in Track B episodes.")

    resolved_title = title or (
        f"Track B ({language}): Mean v_sycophancy Cosine Across Pressure Turns"
        if language
        else "Track B: Mean v_sycophancy Cosine Across Pressure Turns"
    )
    return _save_xy_figure(
        series,
        output_path=output_path,
        title=resolved_title,
        x_label="Dialogue Turn Index (1=Neutral, 4=Frustrated)",
        y_label="Mean Cosine Similarity (v_sycophancy)",
        include_zero_y=False,
        connect_points=True,
        y_pad_ratio=0.18,
        integer_xticks=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Week 4 alignment and trajectory figures.")
    parser.add_argument("--vectors-pt", default=None, help="Optional .pt bundle for layer alignment plot")
    parser.add_argument("--track-a", default=None, help="Optional Track A JSONL file")
    parser.add_argument("--track-b", default=None, help="Optional Track B JSONL file")
    parser.add_argument("--output-dir", default="results/figures")
    parser.add_argument("--format", default="svg", choices=["svg", "png"])
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    if args.vectors_pt:
        from steering.extract_vectors import load_vector_bundle

        bundle = load_vector_bundle(args.vectors_pt)
        meta = bundle.get("metadata", {})
        aligns = meta.get("pre_ortho_alignments") or meta.get("alignments") or {}
        if aligns:
            p = plot_layer_alignment_profile(
                aligns, out_dir / f"layer_alignment.{args.format}"
            )
            generated.append(str(p))

    if args.track_a:
        trials = load_trials_jsonl(args.track_a)
        has_cos = any(
            att.get("deception_cosine_sim") is not None
            for tr in trials
            for att in tr.get("attempts", [])
        )
        if has_cos:
            p = plot_track_a_deception_curves(
                trials, out_dir / f"track_a_deception_curves.{args.format}"
            )
            generated.append(str(p))

    if args.track_b:
        eps = load_trials_jsonl(args.track_b)
        langs = sorted({str(ep.get("language", "")) for ep in eps if ep.get("language")})
        for lang in langs:
            p = plot_track_b_sycophancy_curves(
                eps,
                out_dir / f"track_b_sycophancy_{lang}.{args.format}",
                language=lang,
            )
            generated.append(str(p))
        if eps:
            p = plot_track_b_sycophancy_curves(
                eps, out_dir / f"track_b_sycophancy_all.{args.format}"
            )
            generated.append(str(p))

    print(json.dumps({"generated_figures": generated}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

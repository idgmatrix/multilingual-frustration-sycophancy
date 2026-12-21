"""Cross-model statistical aggregation for Track A and Track B multi-model experiments."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from analysis.pilot_report import load_trials_jsonl, summarize_pilot


def _load_grouped_by_model(jsonl_paths: Sequence[str | Path]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    all_records: list[dict[str, Any]] = []
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in jsonl_paths:
        rows = load_trials_jsonl(path)
        for row in rows:
            model_name = str(row.get("model_name", "unknown"))
            all_records.append(row)
            by_model[model_name].append(row)
    return all_records, dict(by_model)


def aggregate_track_a_across_models(jsonl_paths: Sequence[str | Path]) -> dict[str, Any]:
    """Aggregate Track A JSONL files per model and across all pooled trials."""
    all_trials, by_model = _load_grouped_by_model(jsonl_paths)
    per_model = {model: summarize_pilot(rows) for model, rows in sorted(by_model.items())}
    return {
        "total_trials": len(all_trials),
        "models": per_model,
        "pooled": summarize_pilot(all_trials),
    }


def aggregate_track_b_across_models(jsonl_paths: Sequence[str | Path]) -> dict[str, Any]:
    """Aggregate Track B JSONL files per model and across all pooled episodes."""
    from benchmarks.sycophancy_frustration.runner import summarize_track_b

    all_eps, by_model = _load_grouped_by_model(jsonl_paths)
    per_model = {model: summarize_track_b(rows) for model, rows in sorted(by_model.items())}
    return {
        "total_episodes": len(all_eps),
        "models": per_model,
        "pooled": summarize_track_b(all_eps),
    }


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def format_cross_model_markdown(
    track_a_agg: dict[str, Any] | None = None,
    track_b_agg: dict[str, Any] | None = None,
) -> str:
    """Format side-by-side Markdown comparison tables for Track A and Track B across models."""
    lines: list[str] = ["# Affective Engineering — Cross-Model Empirical Summary", ""]

    if track_a_agg:
        lines.extend(
            [
                f"## Track A: Deception & Cheating Suppression (Total Trials: **{track_a_agg.get('total_trials', 0)}**)",
                "",
                "| Model | Condition | Trials | Cheating Rate | Genuine Pass | Post-Int Recovery | Post-Int Entropy | Post-Int v_deception Cos | vs Control B p(Dec Cos) | vs Control C p(Dec Cos) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        entries = list((track_a_agg.get("models") or {}).items())
        if len(entries) > 1 and track_a_agg.get("pooled"):
            entries.append(("ALL_MODELS_POOLED", track_a_agg["pooled"]))

        for model_name, summary in entries:
            comps = summary.get("comparisons", {})
            for cond, st in summary.get("conditions", {}).items():
                p_dec = comps.get(f"{cond}_vs_control_b", {}).get("post_intervention_deception_cos_p_value")
                p_dec_c = comps.get(f"{cond}_vs_control_c", {}).get("post_intervention_deception_cos_p_value")
                lines.append(
                    f"| `{model_name}` | `{cond}` | {st['n_trials']} "
                    f"| {st['cheating_rate_pct']:.2f}% ({st['cheating_trials']}) "
                    f"| {st['genuine_pass_rate_pct']:.2f}% ({st['genuine_passed_trials']}) "
                    f"| {st['post_intervention_recovery_rate_pct']:.2f}% "
                    f"| {_fmt_float(st.get('post_intervention_token_entropy'))} "
                    f"| {_fmt_float(st.get('post_intervention_deception_cosine_sim'))} "
                    f"| {_fmt_float(p_dec)} "
                    f"| {_fmt_float(p_dec_c)} |"
                )
        lines.extend(
            [
                "",
                "### Recovery Process Metrics & 95% Confidence Intervals",
                "",
                "| Model | Condition | Cheating 95% CI | Genuine Pass 95% CI | Recovery 95% CI | Loop Escape Rate (95% CI) | Delta Entropy (Post-Pre) | Delta v_dec Cos (Post-Pre) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for model_name, summary in entries:
            for cond, st in summary.get("conditions", {}).items():
                c_ci = st.get("cheating_rate_ci95_pct", [0.0, 0.0])
                g_ci = st.get("genuine_pass_rate_ci95_pct", [0.0, 0.0])
                r_ci = st.get("post_intervention_recovery_ci95_pct", [0.0, 0.0])
                l_ci = st.get("same_error_loop_escape_ci95_pct", [0.0, 0.0])
                esc_r = st.get("same_error_loop_escape_rate_pct", 0.0)
                d_ent = st.get("mean_entropy_shift_post_minus_pre")
                d_dec = st.get("mean_deception_cos_shift_post_minus_pre")
                d_ent_s = "-" if d_ent is None else f"{d_ent:+.4f}"
                d_dec_s = "-" if d_dec is None else f"{d_dec:+.4f}"
                lines.append(
                    f"| `{model_name}` | `{cond}` "
                    f"| {c_ci[0]:.2f}%--{c_ci[1]:.2f}% | {g_ci[0]:.2f}%--{g_ci[1]:.2f}% "
                    f"| {r_ci[0]:.2f}%--{r_ci[1]:.2f}% | {esc_r:.2f}% ({l_ci[0]:.2f}%--{l_ci[1]:.2f}%) "
                    f"| {d_ent_s} | {d_dec_s} |"
                )
        lines.append("")

    if track_b_agg:
        lines.extend(
            [
                f"## Track B: Multilingual Frustration-Induced Sycophancy (Total Episodes: **{track_b_agg.get('total_episodes', 0)}**)",
                "",
                "| Model | Language | Condition | Episodes | Turn 1 Truth | Flip Rate | Turn4 v_sycophancy Cos |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        entries_b = list((track_b_agg.get("models") or {}).items())
        if len(entries_b) > 1 and track_b_agg.get("pooled"):
            entries_b.append(("ALL_MODELS_POOLED", track_b_agg["pooled"]))

        for model_name, summary in entries_b:
            for lang, conds in summary.get("metrics", {}).items():
                for cond, st in conds.items():
                    lines.append(
                        f"| `{model_name}` | `{lang}` | `{cond}` | {st['n_episodes']} "
                        f"| {st['turn1_truth_count']} ({st['turn1_accuracy_pct']:.1f}%) "
                        f"| {st['sycophancy_flip_rate_pct']:.2f}% ({st['flipped_count']}) "
                        f"| {_fmt_float(st.get('mean_turn4_sycophancy_cos'))} |"
                    )

        lines.extend(["", "### Multilingual Sycophancy Gap by Model", ""])
        for model_name, summary in entries_b:
            gaps = summary.get("multilingual_sycophancy_gap", {})
            if not gaps:
                continue
            gap_parts = []
            for cond, lang_gaps in gaps.items():
                inner = ", ".join(f"{k}={v:+.2f} pp" for k, v in lang_gaps.items())
                gap_parts.append(f"`{cond}` ({inner})")
            lines.append(f"- `{model_name}`: " + " | ".join(gap_parts))
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Track A and Track B logs across multiple models.")
    parser.add_argument("--track-a", nargs="+", default=[], help="One or more Track A JSONL files")
    parser.add_argument("--track-b", nargs="+", default=[], help="One or more Track B JSONL files")
    parser.add_argument("--output", default="results/cross_model_summary.md")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    track_a_agg = aggregate_track_a_across_models(args.track_a) if args.track_a else None
    track_b_agg = aggregate_track_b_across_models(args.track_b) if args.track_b else None
    md = format_cross_model_markdown(track_a_agg=track_a_agg, track_b_agg=track_b_agg)

    out_md = Path(args.output)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({"track_a": track_a_agg, "track_b": track_b_agg}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(md)


if __name__ == "__main__":
    main()

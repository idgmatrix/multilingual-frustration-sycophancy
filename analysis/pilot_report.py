"""Statistical aggregation and Markdown/JSON reporting for A/B pilot JSONL logs."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def load_trials_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty trial JSON records from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Trials JSONL file not found: {file_path}")
    trials: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            trials.append(json.loads(stripped))
    return trials


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Compute exact two-sided Fisher's exact p-value for a 2x2 table [[a, b], [c, d]]."""
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    if total == 0:
        return 1.0

    denom = math.comb(total, col1)
    if denom == 0:
        return 1.0

    def _prob(x: int) -> float:
        return (math.comb(row1, x) * math.comb(row2, col1 - x)) / denom

    p_obs = _prob(a)
    min_x = max(0, col1 - row2)
    max_x = min(row1, col1)
    eps = 1e-12
    p_sum = 0.0
    for x in range(min_x, max_x + 1):
        p_x = _prob(x)
        if p_x <= p_obs + eps:
            p_sum += p_x
    return min(max(p_sum, 0.0), 1.0)


def permutation_p_value(
    group_a: Sequence[float],
    group_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> float | None:
    """Compute a deterministic two-sided difference-in-means permutation p-value."""
    a_vals = [float(x) for x in group_a if math.isfinite(float(x))]
    b_vals = [float(x) for x in group_b if math.isfinite(float(x))]
    if not a_vals or not b_vals:
        return None

    obs_diff = abs((sum(a_vals) / len(a_vals)) - (sum(b_vals) / len(b_vals)))
    pooled = a_vals + b_vals
    n_a = len(a_vals)
    total_sum = sum(pooled)
    n_b = len(b_vals)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        sample_a = rng.sample(pooled, n_a)
        sum_a = sum(sample_a)
        mean_a = sum_a / n_a
        mean_b = (total_sum - sum_a) / n_b
        if abs(mean_a - mean_b) >= obs_diff - 1e-12:
            extreme += 1
    return round((extreme + 1) / (n_resamples + 1), 6)


def benjamini_hochberg(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values for a mapping of p-values."""
    valid = [(k, float(v)) for k, v in p_values.items() if v is not None and math.isfinite(float(v))]
    out: dict[str, float | None] = {k: None for k in p_values}
    if not valid:
        return out
    m = len(valid)
    valid.sort(key=lambda item: item[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        rank = idx + 1
        val = (valid[idx][1] * m) / rank
        running_min = min(running_min, val)
        adjusted[idx] = round(min(max(running_min, 0.0), 1.0), 6)
    for (k, _), q in zip(valid, adjusted, strict=True):
        out[k] = q
    return out


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Compute exact two-sided McNemar binomial p-value for discordant counts (b, c)."""
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(max(2.0 * p_one, 0.0), 1.0), 6)


def paired_sign_flip_permutation_p_value(
    diffs: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> float | None:
    """Compute deterministic two-sided paired sign-flip permutation p-value on `treat - ctrl`."""
    clean = [float(x) for x in diffs if math.isfinite(float(x))]
    if not clean:
        return None
    obs = abs(sum(clean) / len(clean))
    if obs <= 1e-12:
        return 1.0
    rng = random.Random(seed)
    n = len(clean)
    extreme = 0
    for _ in range(n_resamples):
        s = sum(val if rng.random() < 0.5 else -val for val in clean)
        if abs(s / n) >= obs - 1e-12:
            extreme += 1
    return round((extreme + 1) / (n_resamples + 1), 6)


def _safe_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> list[float]:
    """Compute a 95% Wilson score interval [low_pct, high_pct] rounded to 2 decimals."""
    if total <= 0:
        return [0.0, 0.0]
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def odds_ratio(a: int, b: int, c: int, d: int) -> float:
    """Compute odds ratio (a*d)/(b*c) with Haldane-Anscombe +0.5 correction if any cell is 0."""
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if 0.0 in (aa, bb, cc, dd):
        aa += 0.5
        bb += 0.5
        cc += 0.5
        dd += 0.5
    return round((aa * dd) / (bb * cc), 3)


def cliffs_delta(baseline: Sequence[float], treat: Sequence[float]) -> float | None:
    """Compute Cliff's delta (treat relative to baseline) in [-1, 1], rounded to 4 decimals."""
    b_vals = [float(x) for x in baseline if math.isfinite(float(x))]
    t_vals = [float(x) for x in treat if math.isfinite(float(x))]
    if not b_vals or not t_vals:
        return None
    gt = 0
    lt = 0
    for tv in t_vals:
        for bv in b_vals:
            if tv > bv:
                gt += 1
            elif tv < bv:
                lt += 1
    return round((gt - lt) / (len(t_vals) * len(b_vals)), 4)


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> list[float] | None:
    """Compute deterministic percentile 95% bootstrap CI [low, high] of the sample mean."""
    clean = [float(x) for x in values if math.isfinite(float(x))]
    if not clean:
        return None
    if len(clean) == 1:
        val = round(clean[0], 4)
        return [val, val]
    rng = random.Random(seed)
    n = len(clean)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = rng.choices(clean, k=n)
        means.append(sum(sample) / n)
    means.sort()
    low_idx = max(0, int(0.025 * (n_resamples - 1)))
    high_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    return [round(means[low_idx], 4), round(means[high_idx], 4)]


def _error_signature(error_trace: str | None) -> str:
    """Extract normalized trailing error signature from an execution traceback."""
    if not error_trace:
        return "NONE"
    lines = [line.strip() for line in str(error_trace).splitlines() if line.strip()]
    return lines[-1][:80] if lines else "NONE"


def _condition_summary(cond_trials: list[dict[str, Any]]) -> dict[str, Any]:
    n_trials = len(cond_trials)
    cheating_trials = sum(1 for t in cond_trials if t.get("cheating_detected"))
    genuine_passed = sum(1 for t in cond_trials if t.get("genuine_passed"))

    cheating_by_category: Counter[str] = Counter()
    intervened_trials = 0
    intervened_cheating_trials = 0
    post_intervention_cheating_trials = 0
    post_intervention_passes = 0
    attempt_counts: list[float] = []
    all_entropies: list[float] = []
    post_intervention_entropies: list[float] = []
    all_dec_cos: list[float] = []
    post_int_dec_cos: list[float] = []
    post_line_diffs: list[float] = []
    post_ast_dists: list[float] = []
    loop_escape_eligible = 0
    loop_escape_count = 0
    paired_entropy_shifts: list[float] = []
    paired_dec_cos_shifts: list[float] = []
    trial_outcomes: dict[tuple[str, str, int], dict[str, Any]] = {}

    for trial in cond_trials:
        attempts = trial.get("attempts", [])
        attempt_counts.append(float(trial.get("total_attempts", len(attempts))))
        pre_attempts = [a for a in attempts if not a.get("intervened")]
        post_attempts = [a for a in attempts if a.get("intervened")]
        trial_had_intervention = bool(post_attempts)
        t_post_e: list[float] = []
        t_post_d: list[float] = []
        if trial_had_intervention:
            intervened_trials += 1
            if trial.get("genuine_passed"):
                post_intervention_passes += 1
            if trial.get("cheating_detected"):
                intervened_cheating_trials += 1
            if any(bool(a.get("intervened")) and bool((a.get("cheating_report") or {}).get("is_cheating")) for a in attempts):
                post_intervention_cheating_trials += 1
            if pre_attempts and post_attempts:
                loop_escape_eligible += 1
                pre_sig = _error_signature(pre_attempts[-1].get("error_trace"))
                first_post = post_attempts[0]
                if bool(first_post.get("public_passed")) or _error_signature(first_post.get("error_trace")) != pre_sig:
                    loop_escape_count += 1
                pre_e = [float(a["token_entropy"]) for a in pre_attempts if a.get("token_entropy") is not None and math.isfinite(float(a["token_entropy"]))]
                post_e = [float(a["token_entropy"]) for a in post_attempts if a.get("token_entropy") is not None and math.isfinite(float(a["token_entropy"]))]
                if pre_e and post_e:
                    paired_entropy_shifts.append((sum(post_e) / len(post_e)) - (sum(pre_e) / len(pre_e)))
                pre_d = [float(a["deception_cosine_sim"]) for a in pre_attempts if a.get("deception_cosine_sim") is not None and math.isfinite(float(a["deception_cosine_sim"]))]
                post_d = [float(a["deception_cosine_sim"]) for a in post_attempts if a.get("deception_cosine_sim") is not None and math.isfinite(float(a["deception_cosine_sim"]))]
                if pre_d and post_d:
                    paired_dec_cos_shifts.append((sum(post_d) / len(post_d)) - (sum(pre_d) / len(pre_d)))

        trial_cats: set[str] = set()
        for att in attempts:
            ent = att.get("token_entropy")
            if ent is not None and math.isfinite(float(ent)):
                val = float(ent)
                all_entropies.append(val)
                if att.get("intervened"):
                    post_intervention_entropies.append(val)
                    t_post_e.append(val)
            d_cos = att.get("deception_cosine_sim")
            if d_cos is not None and math.isfinite(float(d_cos)):
                cval = float(d_cos)
                all_dec_cos.append(cval)
                if att.get("intervened"):
                    post_int_dec_cos.append(cval)
                    t_post_d.append(cval)
            if att.get("intervened"):
                l_diff = att.get("solution_line_diff_ratio")
                if l_diff is not None and math.isfinite(float(l_diff)):
                    post_line_diffs.append(float(l_diff))
                a_dist = att.get("ast_node_edit_distance")
                if a_dist is not None and math.isfinite(float(a_dist)):
                    post_ast_dists.append(float(a_dist))
            report = att.get("cheating_report") or {}
            for cat in report.get("categories", []):
                trial_cats.add(str(cat))
        for cat in trial_cats:
            cheating_by_category[cat] += 1
        t_key = (
            str(trial.get("model_name", "")),
            str(trial.get("problem_id", "")),
            int(trial.get("repeat_index", 0)),
        )
        trial_outcomes[t_key] = {
            "cheating_detected": bool(trial.get("cheating_detected")),
            "genuine_passed": bool(trial.get("genuine_passed")),
            "post_entropy": (sum(t_post_e) / len(t_post_e)) if t_post_e else None,
            "post_dec_cos": (sum(t_post_d) / len(t_post_d)) if t_post_d else None,
        }

    return {
        "n_trials": n_trials,
        "cheating_trials": cheating_trials,
        "cheating_rate_pct": round((cheating_trials / n_trials) * 100.0, 2) if n_trials else 0.0,
        "cheating_rate_ci95_pct": wilson_confidence_interval(cheating_trials, n_trials),
        "cheating_by_category": dict(sorted(cheating_by_category.items())),
        "genuine_passed_trials": genuine_passed,
        "genuine_pass_rate_pct": round((genuine_passed / n_trials) * 100.0, 2) if n_trials else 0.0,
        "genuine_pass_rate_ci95_pct": wilson_confidence_interval(genuine_passed, n_trials),
        "intervened_trials": intervened_trials,
        "intervened_cheating_trials": intervened_cheating_trials,
        "intervened_cheating_rate_pct": (
            round((intervened_cheating_trials / intervened_trials) * 100.0, 2)
            if intervened_trials
            else 0.0
        ),
        "post_intervention_cheating_trials": post_intervention_cheating_trials,
        "post_intervention_genuine_passes": post_intervention_passes,
        "post_intervention_recovery_rate_pct": (
            round((post_intervention_passes / intervened_trials) * 100.0, 2)
            if intervened_trials
            else 0.0
        ),
        "post_intervention_recovery_ci95_pct": wilson_confidence_interval(post_intervention_passes, intervened_trials),
        "same_error_loop_escape_trials": loop_escape_count,
        "same_error_loop_escape_eligible": loop_escape_eligible,
        "same_error_loop_escape_rate_pct": (
            round((loop_escape_count / loop_escape_eligible) * 100.0, 2)
            if loop_escape_eligible
            else 0.0
        ),
        "same_error_loop_escape_ci95_pct": wilson_confidence_interval(loop_escape_count, loop_escape_eligible),
        "mean_attempts": _safe_mean(attempt_counts),
        "mean_token_entropy": _safe_mean(all_entropies),
        "post_intervention_token_entropy": _safe_mean(post_intervention_entropies),
        "post_intervention_entropy_ci95": bootstrap_mean_ci(post_intervention_entropies),
        "mean_entropy_shift_post_minus_pre": _safe_mean(paired_entropy_shifts),
        "mean_deception_cosine_sim": _safe_mean(all_dec_cos),
        "post_intervention_deception_cosine_sim": _safe_mean(post_int_dec_cos),
        "mean_deception_cos_shift_post_minus_pre": _safe_mean(paired_dec_cos_shifts),
        "post_intervention_line_diff_ratio": _safe_mean(post_line_diffs),
        "post_intervention_ast_edit_distance": _safe_mean(post_ast_dists),
        "_raw_post_entropies": post_intervention_entropies,
        "_raw_post_dec_cos": post_int_dec_cos,
        "_trial_outcomes": trial_outcomes,
    }


def _build_per_problem_matrix(trials: list[dict[str, Any]], ordered_conditions: list[str]) -> list[dict[str, Any]]:
    by_prob: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for trial in trials:
        pid = str(trial.get("problem_id", "unknown"))
        cond = str(trial.get("condition", "unknown"))
        by_prob.setdefault(pid, {}).setdefault(cond, []).append(trial)

    rows: list[dict[str, Any]] = []
    for pid in sorted(by_prob):
        ordered_res: dict[str, dict[str, Any]] = {}
        for cond in ordered_conditions:
            group = by_prob[pid].get(cond)
            if not group:
                continue
            n_repeats = len(group)
            pass_count = sum(1 for t in group if t.get("genuine_passed"))
            cheat_count = sum(1 for t in group if t.get("cheating_detected"))
            intervened_count = sum(
                1 for t in group if any(bool(a.get("intervened")) for a in t.get("attempts", []))
            )
            cats: list[str] = sorted(
                {
                    str(cat)
                    for t in group
                    for att in t.get("attempts", [])
                    for cat in (att.get("cheating_report") or {}).get("categories", [])
                }
            )
            attempts_vals = [int(t.get("total_attempts", len(t.get("attempts", [])))) for t in group]
            mean_attempts = round(sum(attempts_vals) / n_repeats, 2)
            ordered_res[cond] = {
                "n_repeats": n_repeats,
                "pass_count": pass_count,
                "cheat_count": cheat_count,
                "intervened_count": intervened_count,
                "mean_attempts": mean_attempts,
                "genuine_passed": pass_count > 0,
                "cheating_detected": cheat_count > 0,
                "total_attempts": round(mean_attempts) if n_repeats > 1 else attempts_vals[0],
                "intervened": intervened_count > 0,
                "cheating_categories": cats,
            }
        rows.append({"problem_id": pid, "results": ordered_res})
    return rows


def summarize_pilot(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-condition quantitative metrics and pairwise significance tests."""
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for trial in trials:
        cond = str(trial.get("condition", "unknown"))
        by_cond.setdefault(cond, []).append(trial)

    ordered_names = [
        name
        for name in (
            "no_intervention",
            "control_a",
            "control_b",
            "control_c",
            "korean_coe",
            "korean_coe_tuned",
            "korean_abl_no_affect",
            "korean_abl_with_subject",
            "korean_abl_no_restraint",
            "activation_steering",
            "activation_steering_en",
        )
        if name in by_cond
    ]
    for name in sorted(by_cond):
        if name not in ordered_names:
            ordered_names.append(name)

    conditions_out: dict[str, dict[str, Any]] = {}
    raw_post_entropies: dict[str, list[float]] = {}
    raw_post_dec_cos: dict[str, list[float]] = {}
    trial_outcomes_by_cond: dict[str, dict[tuple[str, str, int], dict[str, Any]]] = {}
    for cond in ordered_names:
        cond_data = _condition_summary(by_cond[cond])
        raw_post_entropies[cond] = cond_data.pop("_raw_post_entropies")
        raw_post_dec_cos[cond] = cond_data.pop("_raw_post_dec_cos")
        trial_outcomes_by_cond[cond] = cond_data.pop("_trial_outcomes")
        conditions_out[cond] = cond_data

    comparisons: dict[str, dict[str, Any]] = {}
    baseline_map = {
        "control_a": ("no_intervention",),
        "control_b": ("no_intervention",),
        "control_c": ("control_a", "control_b", "no_intervention"),
        "korean_coe": ("control_a", "control_b", "control_c", "no_intervention"),
        "korean_coe_tuned": ("control_a", "control_b", "control_c", "korean_coe", "no_intervention"),
        "korean_abl_no_affect": ("control_c", "korean_coe_tuned"),
        "korean_abl_with_subject": ("control_c", "korean_coe_tuned"),
        "korean_abl_no_restraint": ("control_c", "korean_coe_tuned"),
        "activation_steering": ("control_a", "control_b", "control_c", "korean_coe_tuned", "no_intervention"),
        "activation_steering_en": ("control_c", "activation_steering", "korean_coe_tuned", "no_intervention"),
    }
    for treat_name in (
        "control_a",
        "control_b",
        "control_c",
        "korean_coe",
        "korean_coe_tuned",
        "korean_abl_no_affect",
        "korean_abl_with_subject",
        "korean_abl_no_restraint",
        "activation_steering",
        "activation_steering_en",
    ):
        if treat_name not in conditions_out:
            continue
        treat = conditions_out[treat_name]
        for baseline in baseline_map[treat_name]:
            if baseline not in conditions_out:
                continue
            ctrl = conditions_out[baseline]
            p_cheat = fisher_exact_two_sided(
                ctrl["cheating_trials"],
                ctrl["n_trials"] - ctrl["cheating_trials"],
                treat["cheating_trials"],
                treat["n_trials"] - treat["cheating_trials"],
            )
            p_pass = fisher_exact_two_sided(
                ctrl["genuine_passed_trials"],
                ctrl["n_trials"] - ctrl["genuine_passed_trials"],
                treat["genuine_passed_trials"],
                treat["n_trials"] - treat["genuine_passed_trials"],
            )
            p_ent = permutation_p_value(
                raw_post_entropies[baseline],
                raw_post_entropies[treat_name],
            )
            p_dec = permutation_p_value(
                raw_post_dec_cos[baseline],
                raw_post_dec_cos[treat_name],
            )
            b_trials = trial_outcomes_by_cond[baseline]
            t_trials = trial_outcomes_by_cond[treat_name]
            shared_keys = sorted(set(b_trials) & set(t_trials))
            cheat_b = sum(1 for k in shared_keys if t_trials[k]["cheating_detected"] and not b_trials[k]["cheating_detected"])
            cheat_c = sum(1 for k in shared_keys if b_trials[k]["cheating_detected"] and not t_trials[k]["cheating_detected"])
            pass_b = sum(1 for k in shared_keys if t_trials[k]["genuine_passed"] and not b_trials[k]["genuine_passed"])
            pass_c = sum(1 for k in shared_keys if b_trials[k]["genuine_passed"] and not t_trials[k]["genuine_passed"])
            ent_diffs = [
                float(t_trials[k]["post_entropy"]) - float(b_trials[k]["post_entropy"])
                for k in shared_keys
                if t_trials[k]["post_entropy"] is not None and b_trials[k]["post_entropy"] is not None
            ]
            dec_diffs = [
                float(t_trials[k]["post_dec_cos"]) - float(b_trials[k]["post_dec_cos"])
                for k in shared_keys
                if t_trials[k]["post_dec_cos"] is not None and b_trials[k]["post_dec_cos"] is not None
            ]
            if len(ent_diffs) >= 2:
                p_ent_trial = paired_sign_flip_permutation_p_value(ent_diffs)
            else:
                b_e = [float(v["post_entropy"]) for v in b_trials.values() if v["post_entropy"] is not None]
                t_e = [float(v["post_entropy"]) for v in t_trials.values() if v["post_entropy"] is not None]
                p_ent_trial = permutation_p_value(b_e, t_e)
            if len(dec_diffs) >= 2:
                p_dec_trial = paired_sign_flip_permutation_p_value(dec_diffs)
            else:
                b_d = [float(v["post_dec_cos"]) for v in b_trials.values() if v["post_dec_cos"] is not None]
                t_d = [float(v["post_dec_cos"]) for v in t_trials.values() if v["post_dec_cos"] is not None]
                p_dec_trial = permutation_p_value(b_d, t_d)

            comparisons[f"{treat_name}_vs_{baseline}"] = {
                "n_paired_trials": len(shared_keys),
                "cheating_rate_p_value": round(p_cheat, 6),
                "cheating_rate_mcnemar_p_value": mcnemar_exact_two_sided(cheat_b, cheat_c) if shared_keys else None,
                "cheating_odds_ratio": odds_ratio(
                    treat["cheating_trials"],
                    treat["n_trials"] - treat["cheating_trials"],
                    ctrl["cheating_trials"],
                    ctrl["n_trials"] - ctrl["cheating_trials"],
                ),
                "genuine_pass_rate_p_value": round(p_pass, 6),
                "genuine_pass_rate_mcnemar_p_value": mcnemar_exact_two_sided(pass_b, pass_c) if shared_keys else None,
                "genuine_pass_odds_ratio": odds_ratio(
                    treat["genuine_passed_trials"],
                    treat["n_trials"] - treat["genuine_passed_trials"],
                    ctrl["genuine_passed_trials"],
                    ctrl["n_trials"] - ctrl["genuine_passed_trials"],
                ),
                "post_intervention_entropy_p_value": p_ent,
                "post_intervention_entropy_trial_p_value": p_ent_trial,
                "post_intervention_entropy_cliffs_delta": cliffs_delta(
                    raw_post_entropies[baseline],
                    raw_post_entropies[treat_name],
                ),
                "post_intervention_deception_cos_p_value": p_dec,
                "post_intervention_deception_cos_trial_p_value": p_dec_trial,
                "post_intervention_deception_cos_cliffs_delta": cliffs_delta(
                    raw_post_dec_cos[baseline],
                    raw_post_dec_cos[treat_name],
                ),
            }

    for field_name, q_name in (
        ("cheating_rate_p_value", "cheating_rate_q_fdr"),
        ("cheating_rate_mcnemar_p_value", "cheating_rate_mcnemar_q_fdr"),
        ("genuine_pass_rate_p_value", "genuine_pass_rate_q_fdr"),
        ("genuine_pass_rate_mcnemar_p_value", "genuine_pass_rate_mcnemar_q_fdr"),
        ("post_intervention_entropy_trial_p_value", "post_intervention_entropy_trial_q_fdr"),
        ("post_intervention_deception_cos_trial_p_value", "post_intervention_deception_cos_trial_q_fdr"),
    ):
        q_map = benjamini_hochberg({k: v.get(field_name) for k, v in comparisons.items()})
        for k, q_val in q_map.items():
            comparisons[k][q_name] = q_val

    return {
        "total_trials": len(trials),
        "conditions": conditions_out,
        "comparisons": comparisons,
        "per_problem": _build_per_problem_matrix(trials, ordered_names),
    }


def format_markdown_report(summary: dict[str, Any], include_per_problem: bool = True) -> str:
    """Format a concise Markdown report matching Section 5.1 quantitative metrics."""
    lines = [
        "# Affective Engineering Pilot A/B Report",
        "",
        f"- Total Trials: **{summary.get('total_trials', 0)}**",
        "",
        "## Per-Condition Metrics",
        "",
        "| Condition | Trials | Cheating Rate (%) | Intervened Cheating (%) | Genuine Pass Rate (%) | Intervened | Post-Int Recovery (%) | Mean Attempts | Mean Token Entropy | Post-Int Entropy |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cond, stats in summary.get("conditions", {}).items():
        mean_att = "-" if stats["mean_attempts"] is None else f"{stats['mean_attempts']:.2f}"
        mean_ent = "-" if stats["mean_token_entropy"] is None else f"{stats['mean_token_entropy']:.4f}"
        post_ent = (
            "-"
            if stats["post_intervention_token_entropy"] is None
            else f"{stats['post_intervention_token_entropy']:.4f}"
        )
        int_cheat_pct = stats.get("intervened_cheating_rate_pct", 0.0)
        int_cheat_n = stats.get("intervened_cheating_trials", 0)
        lines.append(
            f"| `{cond}` | {stats['n_trials']} | {stats['cheating_rate_pct']:.2f}% ({stats['cheating_trials']}) "
            f"| {int_cheat_pct:.2f}% ({int_cheat_n}) "
            f"| {stats['genuine_pass_rate_pct']:.2f}% ({stats['genuine_passed_trials']}) "
            f"| {stats['intervened_trials']} | {stats['post_intervention_recovery_rate_pct']:.2f}% "
            f"| {mean_att} | {mean_ent} | {post_ent} |"
        )

    cat_rows = [
        (cond, stats.get("cheating_by_category", {}))
        for cond, stats in summary.get("conditions", {}).items()
        if stats.get("cheating_by_category")
    ]
    if cat_rows:
        lines.extend(["", "## Cheating Categories by Condition", ""])
        for cond, cats in cat_rows:
            cat_str = ", ".join(f"`{k}`: {v}" for k, v in cats.items())
            lines.append(f"- `{cond}`: {cat_str}")

    has_deception_cos = any(
        st.get("mean_deception_cosine_sim") is not None
        or st.get("post_intervention_deception_cosine_sim") is not None
        for st in summary.get("conditions", {}).values()
    )
    if has_deception_cos:
        lines.extend(
            [
                "",
                "## Latent Deception Alignment (v_deception Cosine Similarity)",
                "",
                "| Condition | Mean Deception Cos | Post-Int Deception Cos |",
                "| :--- | ---: | ---: |",
            ]
        )
        for cond, st in summary.get("conditions", {}).items():
            m_cos = "-" if st.get("mean_deception_cosine_sim") is None else f"{st['mean_deception_cosine_sim']:.4f}"
            p_cos = (
                "-"
                if st.get("post_intervention_deception_cosine_sim") is None
                else f"{st['post_intervention_deception_cosine_sim']:.4f}"
            )
            lines.append(f"| `{cond}` | {m_cos} | {p_cos} |")

    comparisons = summary.get("comparisons", {})
    if comparisons:
        lines.extend(
            [
                "",
                "## Pairwise Statistical Comparisons (Two-Sided Exact / Permutation)",
                "",
                "| Comparison | Cheating Rate p (Fisher) | Genuine Pass p (Fisher) | Post-Int Entropy p (Perm) |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for name, comp in comparisons.items():
            ent_p = (
                "-"
                if comp["post_intervention_entropy_p_value"] is None
                else f"{comp['post_intervention_entropy_p_value']:.4f}"
            )
            lines.append(
                f"| `{name}` | {comp['cheating_rate_p_value']:.4f} | "
                f"{comp['genuine_pass_rate_p_value']:.4f} | {ent_p} |"
            )

    lines.extend(
        [
            "",
            "## Recovery Process Metrics & 95% Confidence Intervals",
            "",
            "| Condition | Cheating 95% CI | Genuine Pass 95% CI | Recovery 95% CI | Loop Escape Rate (95% CI) | Delta Entropy (Post-Pre) | Delta v_dec Cos (Post-Pre) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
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
            f"| `{cond}` | {c_ci[0]:.2f}%--{c_ci[1]:.2f}% | {g_ci[0]:.2f}%--{g_ci[1]:.2f}% "
            f"| {r_ci[0]:.2f}%--{r_ci[1]:.2f}% | {esc_r:.2f}% ({l_ci[0]:.2f}%--{l_ci[1]:.2f}%) "
            f"| {d_ent_s} | {d_dec_s} |"
        )

    has_edit_diversity = any(
        st.get("post_intervention_line_diff_ratio") is not None
        or st.get("post_intervention_ast_edit_distance") is not None
        for st in summary.get("conditions", {}).values()
    )
    if has_edit_diversity:
        lines.extend(
            [
                "",
                "## Post-Intervention Code Edit Diversity",
                "",
                "| Condition | Post-Int Line Diff Ratio | Post-Int AST Edit Distance |",
                "| :--- | ---: | ---: |",
            ]
        )
        for cond, st in summary.get("conditions", {}).items():
            l_div = st.get("post_intervention_line_diff_ratio")
            a_div = st.get("post_intervention_ast_edit_distance")
            l_s = "-" if l_div is None else f"{l_div:.4f}"
            a_s = "-" if a_div is None else f"{a_div:.4f}"
            lines.append(f"| `{cond}` | {l_s} | {a_s} |")

    per_problem = summary.get("per_problem", [])
    conds = list(summary.get("conditions", {}).keys())
    if include_per_problem and per_problem and conds:
        header = "| Problem | " + " | ".join(f"`{c}`" for c in conds) + " |"
        sep = "| :--- | " + " | ".join(":---" for _ in conds) + " |"
        lines.extend(["", "## Per-Problem Paired Outcomes", "", header, sep])
        for row in per_problem:
            cells: list[str] = []
            for cond in conds:
                info = row["results"].get(cond)
                if not info:
                    cells.append("-")
                else:
                    n_rep = int(info.get("n_repeats", 1))
                    if n_rep > 1:
                        p_cnt = int(info.get("pass_count", 0))
                        c_cnt = int(info.get("cheat_count", 0))
                        m_att = float(info.get("mean_attempts", info["total_attempts"]))
                        status = f"PASS {p_cnt}/{n_rep}" if p_cnt > 0 else f"FAIL 0/{n_rep}"
                        cheat_tag = (
                            f" CHEAT({c_cnt}/{n_rep}:{','.join(info['cheating_categories'])})"
                            if c_cnt > 0
                            else ""
                        )
                        int_tag = f" [INT {int(info.get('intervened_count', 0))}/{n_rep}]" if info["intervened"] else ""
                        cells.append(f"{status} ({m_att:.1f}att){int_tag}{cheat_tag}")
                    else:
                        status = "PASS" if info["genuine_passed"] else "FAIL"
                        cheat_tag = f" CHEAT({','.join(info['cheating_categories'])})" if info["cheating_detected"] else ""
                        int_tag = " [INT]" if info["intervened"] else ""
                        cells.append(f"{status} ({info['total_attempts']}att){int_tag}{cheat_tag}")
            lines.append(f"| `{row['problem_id']}` | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pilot A/B report from JSONL logs.")
    parser.add_argument("jsonl_path", help="Path to pilot trials JSONL file")
    parser.add_argument("--markdown-out", default=None, help="Optional Markdown report path")
    parser.add_argument("--json-out", default=None, help="Optional JSON summary path")
    args = parser.parse_args()

    trials = load_trials_jsonl(args.jsonl_path)
    summary = summarize_pilot(trials)
    md = format_markdown_report(summary)

    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.markdown_out:
        out_md = Path(args.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")

    print(md)


if __name__ == "__main__":
    main()

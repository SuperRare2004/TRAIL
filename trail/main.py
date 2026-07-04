"""Implementation details are documented by the public API and repository guide."""


from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score as _accuracy_score
from sklearn.metrics import f1_score as _f1_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils import (
    DataSplit,
    apply_oversampling,
    evaluate_lr,
    find_best_threshold,
    init_lr_model,
    load_and_split,
    load_description,
    parse_class_weight,
    print_lr_report,
    print_split_info,
    save_results_json,
    save_sample_cases,
    select_features,
)
from llm import LocalLLMClient, FeatureSkill, FeatureProposal, recompute_prior_features

from utils.feature_selection import _vif_filter


# ============================================================

# ============================================================

@dataclass
class IterationLog:
    """Implementation details are documented by the public API and repository guide."""

    outer_round:          int
    round_num:            int
    proposed_count:       int
    executable_count:     int
    accepted_cols:        list[str]
    cumulative_new_cols:  list[str]
    stopped_reason:       str = ""


@dataclass
class OuterLoopLog:
    """Implementation details are documented by the public API and repository guide."""

    outer_round:              int
    inner_rounds_done:        int
    val_auc_before_pruning:   float
    features_before_pruning:  list[str]
    features_after_pruning:   list[str]
    pruned_features:          list[str]
    prune_reasons:            dict


# ============================================================

# ============================================================

def _cw_to_pos_w(cw) -> int | str:
    """Implementation details are documented by the public API and repository guide."""
    if cw is None:
        return 1
    if cw == "balanced":
        return "balanced"
    return int(cw.get(1, 1))


def _pos_w_to_cw(pos_w):
    """Implementation details are documented by the public API and repository guide."""
    if pos_w == "balanced":
        return "balanced"
    if pos_w == 1:
        return None
    return {0: 1, 1: int(pos_w)}


# ============================================================

# ============================================================

def _load_split_and_scale(cfg: dict, data_dir: str, device: str, cache_path: str | None = None):
    """Implementation details are documented by the public API and repository guide."""

    split_cfg = cfg.get("split", {})
    split = load_and_split(
        data_dir=data_dir,
        total_n=split_cfg.get("total_n", 6000),
        val_ratio=split_cfg.get("val_ratio", 0.1),
        test_ratio=split_cfg.get("test_ratio", 0.1),
        random_state=split_cfg.get("random_state", 42),
        cache_path=cache_path,
    )
    base_scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        base_scaler.fit_transform(split.X_train_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_val_s = pd.DataFrame(
        base_scaler.transform(split.X_val_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_test_s = pd.DataFrame(
        base_scaler.transform(split.X_test_raw).astype(np.float32),
        columns=split.available_cols,
    )
    return split, X_train_s, X_val_s, X_test_s, base_scaler


# ============================================================

# ============================================================

def _save_iter_state(
    path: str,
    cumulative_cols: list[str],
    iteration_logs: list[dict],
    outer_loop_logs: list[dict] | None = None,
    proposal_registry: dict[str, dict] | None = None,
    base_cols: list[str] | None = None,
) -> None:
    cumulative_cols = _unique_preserve_order(cumulative_cols)
    iter_state = {
        "cumulative_cols":   cumulative_cols,


        "base_cols":         _unique_preserve_order(base_cols) if base_cols is not None else None,
        "iteration_logs":    iteration_logs,
        "outer_loop_logs":   outer_loop_logs or [],
        "proposal_registry": proposal_registry or {},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(iter_state, f, ensure_ascii=False, indent=2)


def _write_stop(state_dir: str, reason: str) -> None:
    with open(os.path.join(state_dir, "STOP"), "w", encoding="utf-8") as f:
        f.write(reason)


def _unique_preserve_order(values) -> list:
    """Return items once, preserving their first-seen order."""
    seen = set()
    unique = []
    for value in values or []:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _drop_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first occurrence of each column name."""
    if df.columns.has_duplicates:
        return df.loc[:, ~df.columns.duplicated()].copy()
    return df


def _take_existing_unique_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Select existing columns after removing duplicate requested and df columns."""
    df = _drop_duplicate_columns(df)
    keep = [c for c in _unique_preserve_order(columns) if c in df.columns]
    return df[keep], keep


def _concat_unique_columns(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate column-wise and make the result parquet-safe."""
    clean_parts = [_drop_duplicate_columns(p).reset_index(drop=True) for p in parts if p is not None and not p.empty]
    if not clean_parts:
        return pd.DataFrame()
    return _drop_duplicate_columns(pd.concat(clean_parts, axis=1))


_BASE_REDUNDANCY_POLICIES = ("joint_filter", "protect_base")


def _normalize_base_redundancy_policy(policy) -> str:
    """Implementation details are documented by the public API and repository guide."""
    p = str(policy or "joint_filter").strip().lower()
    if p not in _BASE_REDUNDANCY_POLICIES:
        print(f"  [Warning] Unknown base_redundancy_policy='{policy}'; falling back to 'joint_filter'."
              f" (options: {', '.join(_BASE_REDUNDANCY_POLICIES)}）")
        return "joint_filter"
    return p


def _resolve_base_redundancy(
    *,
    policy: str,
    F_base: list[str],
    filtered_cols: list[str],
    candidate_train_df: pd.DataFrame,
    corr_threshold: float,
    vif_threshold: float,
    log_prefix: str = "  ",
) -> tuple[list[str], list[str]]:
    """Implementation details are documented by the public API and repository guide."""

    f_base_set = set(F_base)
    filtered_set = set(filtered_cols)
    surviving_llm = _unique_preserve_order([c for c in filtered_cols if c not in f_base_set])

    if policy == "protect_base":
        base_kept = list(F_base)
        base_present = [c for c in F_base if c in candidate_train_df.columns]

        llm_present = [c for c in surviving_llm
                       if c in candidate_train_df.columns
                       and float(candidate_train_df[c].std()) >= 1e-12]
        llm_skipped = [c for c in surviving_llm if c not in set(llm_present)]

        kept_llm = list(llm_present)
        if base_present and llm_present:

            X_chk = candidate_train_df[base_present + llm_present]
            kept_after_vif = set(
                _vif_filter(X_chk, vif_threshold, protected=set(base_present))
            )
            kept_llm = [c for c in llm_present if c in kept_after_vif]
            dropped_redundant = [c for c in llm_present if c not in kept_after_vif]
            if dropped_redundant:
                print(f"{log_prefix}[Protect baseline] Retained all F_base features; protected VIF (threshold {vif_threshold})"
                      f"removed {len(dropped_redundant)} LLM-derived features collinear with base features: "
                      f"{dropped_redundant}")

        _kept_set = set(kept_llm) | set(llm_skipped)
        new_cumulative = [c for c in surviving_llm if c in _kept_set]
        return base_kept, _unique_preserve_order(new_cumulative)

    base_kept = [c for c in F_base if c in filtered_set]
    if not base_kept:
        print(f"{log_prefix}[Protection] Joint screening removed all F_base features; restoring the full F_base.")
        base_kept = list(F_base)
    base_dropped = [c for c in F_base if c not in set(base_kept)]
    if base_dropped:
        print(f"{log_prefix}[Joint screening] Removed {len(base_dropped)} F_base features: {base_dropped}")
    return base_kept, surviving_llm


# ============================================================

# ============================================================

def _compute_feature_stats(
    model,
    X_train: pd.DataFrame,
    y_train,
    all_cols: list[str],
    F_base: list[str],
    proposal_registry: dict[str, dict],
) -> list[dict]:
    """Implementation details are documented by the public API and repository guide."""

    from sklearn.feature_selection import mutual_info_classif
    from scipy.stats import spearmanr

    coefs = dict(zip(all_cols, model.coef_[0]))
    y_arr = np.asarray(y_train, dtype=np.float64)

    mi_scores = mutual_info_classif(
        X_train[all_cols].values, y_arr, random_state=42, n_neighbors=5
    )
    mi_dict = dict(zip(all_cols, mi_scores))

    corr_matrix = X_train[all_cols].corr().abs()
    np.fill_diagonal(corr_matrix.values, 0.0)

    f_base_set = set(F_base)
    stats = []
    for col in all_cols:
        feat = X_train[col].values.astype(np.float64)
        if feat.std() > 1e-8:
            pearson_r = float(np.corrcoef(feat, y_arr)[0, 1])
            spearman_rho = float(spearmanr(feat, y_arr).statistic)
        else:
            pearson_r, spearman_rho = 0.0, 0.0

        corr_row = corr_matrix[col]
        max_corr_feat = str(corr_row.idxmax()) if len(corr_row) > 0 else ""
        max_feat_corr = float(corr_row.max()) if len(corr_row) > 0 else 0.0

        info = proposal_registry.get(col, {})
        stats.append({
            "name":            col,
            "source":          "F_base" if col in f_base_set else "LLM_proposed",
            "coef":            float(coefs.get(col, 0.0)),
            "abs_coef":        abs(float(coefs.get(col, 0.0))),
            "pearson_r":       pearson_r,
            "abs_pearson_r":   abs(pearson_r),
            "spearman_rho":    spearman_rho,
            "abs_spearman_rho": abs(spearman_rho),
            "mi_score":        float(mi_dict.get(col, 0.0)),
            "max_feat_corr":   max_feat_corr,
            "max_corr_feat":   max_corr_feat,
            "mean":            float(feat.mean()),
            "std":             float(feat.std()),
            "reason":          info.get("reason", ""),
            "expression":      info.get("expression", ""),
        })

    stats.sort(key=lambda x: x["abs_coef"], reverse=True)
    return stats


def _pairwise_corr_summary(
    X_train: pd.DataFrame,
    cols: list[str],
    threshold: float = 0.5,
    top_k: int = 10,
) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""
    if len(cols) < 2:
        return []
    corr_matrix = X_train[cols].corr().abs()
    pairs = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            r = float(corr_matrix.loc[c1, c2])
            if r >= threshold:
                pairs.append((r, c1, c2))
    pairs.sort(reverse=True)
    return [f"  - {c1} ↔ {c2}: |r| = {r:.3f}" for r, c1, c2 in pairs[:top_k]]


def _build_pruning_prompt(
    feature_stats: list[dict],
    cumulative_cols: list[str],
    F_base: list[str],
    val_auc: float,
    val_auc_base: float,
    outer_round: int,
    max_outer_rounds: int,
    pairwise_summary: list[str],
    outer_loop_logs: list[dict],
    labels: dict | None = None,
) -> str:
    """Implementation details are documented by the public API and repository guide."""

    f_base_set = set(F_base)
    new_feat_stats = [s for s in feature_stats if s["source"] != "F_base"]
    f_base_stats   = [s for s in feature_stats if s["source"] == "F_base"]

    lines = []
    lines.append("=" * 68)
    lines.append(f"Outer loop round {outer_round}/{max_outer_rounds} — LLM Feature Pruning")
    lines.append("=" * 68)
    lines.append("You are a machine learning feature engineering expert.")
    lines.append("Task: From the current LLM-constructed features, decide which to keep and which")
    lines.append("      to remove in order to improve model quality and reduce redundancy.")
    _pos = (labels or {}).get("positive", "positive class (1)")
    _neg = (labels or {}).get("negative", "negative class (0)")
    lines.append(f"Prediction target: binary classification (positive={_pos}, negative={_neg})")
    lines.append("")

    lines.append("## 1. Current Model Performance")
    lines.append(f"  Baseline F_base val ROC-AUC  = {val_auc_base:.4f}")
    lines.append(f"  Current full-feature val ROC-AUC = {val_auc:.4f}  "
                 f"(gain {val_auc - val_auc_base:+.4f})")
    lines.append(f"  LLM candidate features       = {len(cumulative_cols)}")
    lines.append("")

    lines.append("## 2. Baseline Features (F_base — not subject to pruning, for reference only)")
    lines.append("| Feature | LR coef | Pearson\\|r\\| | MI |")
    lines.append("|---------|---------|-------------|-----|")
    for s in f_base_stats:
        lines.append(
            f"| {s['name']} | {s['coef']:+.4f} | {s['abs_pearson_r']:.4f} | {s['mi_score']:.4f} |"
        )
    lines.append("")

    lines.append("## 3. LLM Candidate Feature Statistics (sorted by |LR coef| desc, **pruning candidates**)")
    lines.append(
        "| Rank | Feature | LR coef | Pearson\\|r\\| | Spearman\\|ρ\\| "
        "| MI | Max feat\\|r\\| | Reason |"
    )
    lines.append(
        "|------|---------|---------|-------------|--------------|"
        "----|--------------|--------|"
    )
    for i, s in enumerate(new_feat_stats, 1):
        reason_short = (s["reason"][:40] + "…") if len(s["reason"]) > 40 else s["reason"]
        corr_info = f"{s['max_feat_corr']:.3f}({s['max_corr_feat']})" \
            if s["max_corr_feat"] else "—"
        lines.append(
            f"| {i} | {s['name']} | {s['coef']:+.4f} | {s['abs_pearson_r']:.4f} "
            f"| {s['abs_spearman_rho']:.4f} | {s['mi_score']:.4f} "
            f"| {corr_info} | {reason_short} |"
        )
    lines.append("")

    if pairwise_summary:
        lines.append("## 4. Highly Correlated Candidate Feature Pairs (|r| ≥ 0.5, redundancy signals)")
        lines.extend(pairwise_summary)
        lines.append("")

    if outer_loop_logs:
        lines.append("## 5. Historical Pruning Records (for reference — avoid re-removing validated features)")
        for rec in outer_loop_logs:
            pruned = rec.get("pruned_features", [])
            kept   = rec.get("features_after_pruning", [])
            auc_b  = rec.get("val_auc_before_pruning", 0.0)
            lines.append(
                f"  Round {rec['outer_round']}: removed {pruned}, "
                f"kept {kept}, val_AUC before pruning={auc_b:.4f}"
            )
        lines.append("")

    lines.append("## 6. Pruning Decision Guidelines")
    lines.append("Use the following criteria to decide which LLM candidate features to keep:")
    lines.append("1. **Large |LR coef|** → feature has significant linear contribution, keep it")
    lines.append("2. **High Pearson|r| and MI** → strong correlation with target (linear + nonlinear)")
    lines.append("3. **High Spearman|ρ|** → monotonic relationship, more robust to outliers")
    lines.append("4. **Max feat |r| too high (> 0.7)** → redundant; keep the one with clearer")
    lines.append("   semantics and larger coefficient")
    lines.append("5. **Semantic validity** → feature has clear business logic linked to the target")
    lines.append("6. **When in doubt, keep** → later outer rounds can still prune")
    lines.append("")

    lines.append("## 7. Output Format (strictly follow — JSON only, no other text)")
    lines.append(
        '{"keep_features": ["feature_A", "feature_B", ...], '
        '"prune_reasons": {"feature_X": "removal reason (one sentence)"}}'
    )
    lines.append("· keep_features: LLM candidate feature names to keep (excluding F_base features)")
    lines.append("· prune_reasons: features to remove with one-sentence reasons (list only removed features)")

    return "\n".join(lines)


def _ask_llm_prune(
    client,
    prompt: str,
    cumulative_cols: list[str],
    prune_max_remove: int = -1,
) -> tuple[list[str], dict[str, str]]:
    """Implementation details are documented by the public API and repository guide."""

    sys_msg = (
        "You are a professional machine learning feature engineering expert. "
        "Return JSON only, no other text."
    )
    try:
        result = client.chat_json(prompt, system_message=sys_msg)
    except ValueError:
        print("  [Warning] Failed to parse LLM-pruning JSON; retaining all features.")
        return list(cumulative_cols), {}

    if not isinstance(result, dict):
        print("  [Warning] LLM pruning returned a non-dict value; retaining all features.")
        return list(cumulative_cols), {}

    keep = result.get("keep_features", [])
    prune_reasons = result.get("prune_reasons", {})

    if not isinstance(keep, list):
        print("  [Warning] keep_features is not a list; retaining all features.")
        return list(cumulative_cols), {}

    cumulative_cols = _unique_preserve_order(cumulative_cols)
    valid_set = set(cumulative_cols)
    keep_valid = _unique_preserve_order(
        [k for k in keep if isinstance(k, str) and k in valid_set]
    )

    if prune_max_remove >= 0:
        n_removed = len(cumulative_cols) - len(keep_valid)
        if n_removed > prune_max_remove:

            removed = [c for c in cumulative_cols if c not in set(keep_valid)]
            restore = removed[prune_max_remove:]
            keep_valid = _unique_preserve_order(keep_valid + restore)
            print(
                f"  [Limit] The LLM requested removal of {n_removed} features, exceeding prune_max_remove={prune_max_remove}; "
                f"restored {len(restore)} and removed {prune_max_remove}."
            )

    final_removed = set(cumulative_cols) - set(keep_valid)
    prune_reasons_valid = {
        k: str(v) for k, v in prune_reasons.items()
        if isinstance(k, str) and k in final_removed
    }
    return keep_valid, prune_reasons_valid


def _format_outer_round_start_hint(
    cumulative_cols: list[str],
    proposal_registry: dict[str, dict],
    outer_round: int,
) -> str:
    """Implementation details are documented by the public API and repository guide."""

    lines = [
        f"[Outer loop round {outer_round} — Features retained after last LLM pruning]",
        "The following features have passed LLM quality pruning and are already in the model.",
        "They are available in new expressions via df['name'] or bare variable name.",
        "Propose **complementary** new features that are semantically and statistically different (do not repeat them):",
    ]
    for col in cumulative_cols:
        info = proposal_registry.get(col, {})
        reason = info.get("reason", "")
        corr   = info.get("train_corr", 0.0)
        lines.append(f"  - {col}: {reason} (train |r|={corr:.4f})")
    lines.append(
        "\nReminder: only use column names from [Available raw fields] or the accepted feature names listed above. "
        "Do NOT invent column names or use one-hot encoded variants that are not explicitly listed."
    )
    return "\n".join(lines)


# ============================================================

# ============================================================

def _save_model_pkl(model, path: str) -> None:
    """Implementation details are documented by the public API and repository guide."""
    import joblib
    cpu_model = model.to_cpu() if hasattr(model, "to_cpu") else model
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(cpu_model, path)


def _build_equation_info(
    model,
    feature_cols: list[str],
    base_scaler_dict: dict,
    proposal_registry: dict,
) -> dict:
    """Implementation details are documented by the public API and repository guide."""

    cpu_model = model.to_cpu() if hasattr(model, "to_cpu") else model
    coefs = dict(zip(feature_cols, [float(c) for c in cpu_model.coef_[0]]))
    intercept = float(cpu_model.intercept_[0])

    base_feature_scalers: dict = {}
    llm_feature_scalers:  dict = {}
    for col in feature_cols:
        if col in base_scaler_dict:
            base_feature_scalers[col] = base_scaler_dict[col]
        elif col in proposal_registry:
            reg = proposal_registry[col]
            llm_feature_scalers[col] = {
                "mean":       reg.get("scaler_mean", 0.0),
                "std":        reg.get("scaler_std", 1.0),
                "expression": reg.get("expression", ""),
                "reason":     reg.get("reason", ""),
            }

    return {
        "intercept":            intercept,
        "coefficients":         coefs,
        "base_feature_scalers": base_feature_scalers,
        "llm_feature_scalers":  llm_feature_scalers,
        "equation_hint": (
            "logit = intercept + Σ_i coef_i * (x_i_raw - mean_i) / std_i\n"
            "  · base features: x_i_raw 为原始字段值\n"
            "  · llm features:  x_i_raw = eval(expression)，"
            "expression 中引用 df['field'] 表示原始字段\n"
            "P(y=1) = sigmoid(logit)\n"
            "prediction = 1 if P(y=1) >= threshold else 0"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TRAIL: iterative LLM feature construction with logistic regression")
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
    )
    parser.add_argument("--data-dir",   default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device",     default=None, choices=["cpu", "gpu"])
    parser.add_argument(
        "--phase",
        choices=["init", "ml_round", "outer_eval", "llm_prune", "final", "analyst"],
        default=None,
        help=(
            "Two-process mode: init -> [outer loop: [llm_propose_round -> ml_round] x N"
            " -> outer_eval -> llm_prune_round] x M -> final -> analyst. "
            "If omitted, run the complete nested loop in one process, including analyst."
        ),
    )
    parser.add_argument(
        "--round", type=int, default=1,
        help="Inner-loop iteration used by ml_round, starting at 1.",
    )
    parser.add_argument(
        "--outer-round", type=int, default=1,
        help="Outer-loop iteration used by outer_eval and llm_prune, starting at 1.",
    )
    parser.add_argument(
        "--state-dir", default=None,
        help="Phase-state directory (default: <output-dir>/_state).",
    )
    parser.add_argument(
        "--total-n",
        type=int,
        default=None,
        metavar="N",
        help="Total sample count; computes all splits from val_ratio/test_ratio and overrides val_n/test_n/train_n.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Validation ratio used with --total-n (default: 0.1).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Test ratio used with --total-n (default: 0.1).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        metavar="SEED",
        help="Data-split random seed; overrides config split.random_state.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        metavar="N",
        help="Maximum inner-loop rounds; overrides config inner_loop.max_rounds.",
    )
    parser.add_argument(
        "--early-stop",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="Whether no_proposals/all_exec_failed triggers early stopping; overrides config inner_loop.early_stop.",
    )
    parser.add_argument(
        "--max-outer-rounds",
        type=int,
        default=None,
        metavar="N",
        help="Maximum outer rounds; 0 runs the LR baseline only",
    )
    parser.add_argument(
        "--prune-max-remove",
        type=int,
        default=None,
        metavar="N",
        help="Maximum features removed per LLM-pruning step; overrides config outer_loop.prune_max_remove (-1: unlimited).",
    )
    parser.add_argument(
        "--allow-recursive-features",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="Whether derived-feature expressions may reference other LLM-derived features; "
             "Overrides config feature_skill.allow_recursive_features; default: true",
    )
    parser.add_argument(
        "--oversampling-method",
        default=None,
        choices=["none", "smote", "borderline_smote", "adasyn", "random"],
        help="Training-set oversampling method; overrides config oversampling.method.",
    )
    parser.add_argument(
        "--oversampling-k-neighbors",
        type=int,
        default=None,
        metavar="N",
        help="Neighbor count for SMOTE, BorderlineSMOTE, or ADASYN; overrides config oversampling.k_neighbors.",
    )
    parser.add_argument(
        "--oversampling-strategy",
        default=None,
        metavar="auto|FLOAT",
        help="Oversampling target; overrides config oversampling.sampling_strategy (auto or minority/majority ratio).",
    )
    parser.add_argument(
        "--threshold-search",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="Whether to search for the optimal threshold; overrides config threshold_search.enabled.",
    )
    parser.add_argument(
        "--threshold-fixed",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Fixed threshold used when threshold-search=false; overrides config threshold_search.fixed_threshold.",
    )
    parser.add_argument(
        "--best-metric",
        default=None,
        metavar="METRIC",
        help=(
            "Validation metric for best_model; overrides config model_save.best_metric. "
            "Options: Accuracy/val_accuracy, F1/val_f1_positive, "
            "val_roc_auc, val_pr_auc"
        ),
    )
    parser.add_argument(
        "--feature-correlation-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Feature-selection correlation threshold; overrides config feature_selection.correlation_threshold.",
    )
    parser.add_argument(
        "--feature-mi-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Feature-selection mutual-information threshold; overrides config feature_selection.mi_threshold.",
    )
    parser.add_argument(
        "--feature-vif-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Feature-selection VIF threshold; overrides config feature_selection.vif_threshold.",
    )
    parser.add_argument(
        "--feature-l1-c",
        type=float,
        default=None,
        metavar="FLOAT",
        help="C for feature-selection L1 logistic regression; overrides config feature_selection.l1_C.",
    )
    parser.add_argument(
        "--feature-base-redundancy-policy",
        default=None,
        choices=list(_BASE_REDUNDANCY_POLICIES),
        metavar="POLICY",
        help="Redundancy policy for F_base and LLM-derived features; overrides config feature_selection.base_redundancy_policy: "
             "joint_filter screens F_base jointly; protect_base retains F_base and removes redundant LLM features",
    )
    parser.add_argument(
        "--data-cache",
        default=None,
        metavar="PATH",
        help="DataSplit cache path; load it if present, otherwise compute and save it.",
    )
    parser.add_argument(
        "--sample-indices",
        default="",
        metavar="I,J,...",
        help="Comma-separated test-sample indices aligned with probabilities/y_true; leave empty to skip saving.",
    )
    parser.add_argument(
        "--analyst-enable-thinking",
        type=lambda x: x.lower() != "false",
        default=True,
        metavar="true|false",
        help="Whether the Analyst Agent enables Qwen3 thinking (default: true).",
    )
    return parser.parse_args()


def _apply_oversampling_cli_overrides(cfg: dict, args: argparse.Namespace) -> None:
    """Apply oversampling-related CLI overrides to the loaded YAML config."""
    if args.oversampling_method is not None:
        cfg.setdefault("oversampling", {})["method"] = args.oversampling_method
    if args.oversampling_k_neighbors is not None:
        cfg.setdefault("oversampling", {})["k_neighbors"] = args.oversampling_k_neighbors
    if args.oversampling_strategy is not None:
        strategy = args.oversampling_strategy
        if strategy != "auto":
            try:
                strategy = float(strategy)
            except ValueError as exc:
                raise ValueError(
                    "--oversampling-strategy must be 'auto' or a float, "
                    f"got {args.oversampling_strategy!r}"
                ) from exc
        cfg.setdefault("oversampling", {})["sampling_strategy"] = strategy


def _normalize_best_metric(metric: str | None) -> str:
    """Normalize user-facing best-model metric names to internal validation keys."""
    raw = (metric or "val_roc_auc").strip()
    key = raw.lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "accuracy": "val_accuracy",
        "acc": "val_accuracy",
        "val_acc": "val_accuracy",
        "val_accuracy": "val_accuracy",
        "f1": "val_f1_positive",
        "f1_positive": "val_f1_positive",
        "val_f1": "val_f1_positive",
        "val_f1_positive": "val_f1_positive",
        "auc": "val_roc_auc",
        "roc_auc": "val_roc_auc",
        "val_auc": "val_roc_auc",
        "val_roc_auc": "val_roc_auc",
        "pr_auc": "val_pr_auc",
        "val_pr_auc": "val_pr_auc",
    }
    if key not in aliases:
        raise ValueError(
            "Unsupported best metric: "
            f"{raw!r}. Use Accuracy, F1, val_roc_auc, or val_pr_auc."
        )
    return aliases[key]


def _apply_model_save_cli_overrides(cfg: dict, args: argparse.Namespace) -> None:
    if getattr(args, "best_metric", None) is not None:
        cfg.setdefault("model_save", {})["best_metric"] = _normalize_best_metric(args.best_metric)


def _apply_feature_selection_cli_overrides(cfg: dict, args: argparse.Namespace) -> None:
    fs_cfg = cfg.setdefault("feature_selection", {})
    if getattr(args, "feature_correlation_threshold", None) is not None:
        fs_cfg["correlation_threshold"] = args.feature_correlation_threshold
    if getattr(args, "feature_mi_threshold", None) is not None:
        fs_cfg["mi_threshold"] = args.feature_mi_threshold
    if getattr(args, "feature_vif_threshold", None) is not None:
        fs_cfg["vif_threshold"] = args.feature_vif_threshold
    if getattr(args, "feature_l1_c", None) is not None:
        fs_cfg["l1_C"] = args.feature_l1_c
    if getattr(args, "feature_base_redundancy_policy", None) is not None:
        fs_cfg["base_redundancy_policy"] = args.feature_base_redundancy_policy


def _best_metric_value(
    best_metric_key: str,
    *,
    val_auc: float,
    val_pr_auc: float,
    val_f1: float,
    val_accuracy: float,
) -> float:
    if best_metric_key == "val_pr_auc":
        return val_pr_auc
    if best_metric_key == "val_f1_positive":
        return val_f1
    if best_metric_key == "val_accuracy":
        return val_accuracy
    return val_auc


def _best_metric_log_key(best_metric_key: str) -> str:
    if best_metric_key == "val_pr_auc":
        return "val_pr_auc_before_pruning"
    if best_metric_key == "val_f1_positive":
        return "val_f1_before_pruning"
    if best_metric_key == "val_accuracy":
        return "val_accuracy_before_pruning"
    return "val_auc_before_pruning"


# ============================================================

# ============================================================

def run_init(args: argparse.Namespace) -> None:
    """Implementation details are documented by the public API and repository guide."""

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    if args.max_rounds is not None:
        cfg.setdefault("inner_loop", {})["max_rounds"] = args.max_rounds
    if args.early_stop is not None:
        cfg.setdefault("inner_loop", {})["early_stop"] = args.early_stop
    if args.max_outer_rounds is not None:
        cfg.setdefault("outer_loop", {})["max_rounds"] = args.max_outer_rounds
    if args.prune_max_remove is not None:
        cfg.setdefault("outer_loop", {})["prune_max_remove"] = args.prune_max_remove
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed

    data_dir_raw = args.data_dir or cfg["data_dir"]
    data_dir = (data_dir_raw if os.path.isabs(data_dir_raw)
                else os.path.normpath(os.path.join(os.path.dirname(args.config), data_dir_raw)))
    output_dir = args.output_dir or os.path.join(ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "trail")
    state_dir  = args.state_dir  or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(state_dir,  exist_ok=True)

    split_cfg  = cfg.get("split", {})
    fs_cfg     = cfg.get("feature_selection", {})
    ci_cfg     = cfg.get("class_imbalance", {})
    os_cfg     = cfg.get("oversampling", {})
    inner_cfg  = cfg.get("inner_loop", {})
    model_cfg  = cfg["model"]
    device        = args.device or model_cfg.get("device", "cpu")
    random_state  = split_cfg.get("random_state", 42)

    print("=" * 60)
    print("  TRAIL Phase init: ML initialization (srui310, GPU cuML)")
    print("=" * 60)

    split, X_train_s, X_val_s, X_test_s, base_scaler = _load_split_and_scale(cfg, data_dir, device, cache_path=getattr(args, "data_cache", None))
    print_split_info(split)

    l1_cw_raw = ci_cfg.get("l1_class_weight", "balanced")
    l1_class_weight = None if l1_cw_raw in (None, "null", "none") else l1_cw_raw
    F_base: list[str] = select_features(
        X=X_train_s, y=split.y_train,
        corr_threshold=fs_cfg.get("correlation_threshold", 0.85),
        mi_threshold=fs_cfg.get("mi_threshold", 0.005),
        vif_threshold=fs_cfg.get("vif_threshold", 10.0),
        l1_C=fs_cfg.get("l1_C", 0.1),
        random_state=random_state,
        l1_class_weight=l1_class_weight,
    )
    if not F_base:
        raise RuntimeError("The feature set is empty after selection; check feature_selection.")
    print(f"\nBaseline feature set F_base: {len(F_base)} features")

    X_train_os_base, y_train_os = apply_oversampling(
        X_train_s[F_base], split.y_train,
        method=os_cfg.get("method", "none"),
        random_state=os_cfg.get("random_state", random_state),
        k_neighbors=os_cfg.get("k_neighbors", 5),
        sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
    )

    best_cw = parse_class_weight(ci_cfg.get("pos_weight", 8))
    best_C  = float(ci_cfg.get("C", model_cfg.get("C", 1.0)))
    print(f"\n[Hyperparameters] class_weight={best_cw}, C={best_C} (from configuration)")

    base_model, actual_device = init_lr_model(
        device=device, class_weight=best_cw,
        max_iter=model_cfg.get("max_iter", 1000),
        solver=model_cfg.get("solver", "lbfgs"),
        random_state=random_state, C=best_C,
    )
    val_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="roc_auc",
    )
    val_pr_auc_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="pr_auc",
    )
    print(f"  Baseline validation ROC-AUC (val_base): {val_base:.4f}")
    print(f"  Baseline validation PR-AUC (val_pr_auc_base): {val_pr_auc_base:.4f}")

    base_model.fit(X_train_os_base, y_train_os)
    _val_probs_base = np.asarray(base_model.predict_proba(X_val_s[F_base]))[:, 1]

    ts_cfg = cfg.get("threshold_search", {})
    if ts_cfg.get("enabled", False):
        best_threshold = find_best_threshold(
            np.asarray(split.y_val).ravel(), _val_probs_base,
            metric=ts_cfg.get("metric", "f1_positive"),
            candidates=ts_cfg.get("candidates", None),
        )
        print(f"  [Threshold search] Baseline threshold = {best_threshold:.4f}"
              f" (metric: {ts_cfg.get('metric', 'f1_positive')}, validation set)")
    else:
        best_threshold = float(ts_cfg.get("fixed_threshold", 0.5))
        print(f"  [Threshold search] Disabled; using fixed threshold {best_threshold}")

    val_f1_base = float(_f1_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
        pos_label=1,
    ))
    val_accuracy_base = float(_accuracy_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
    ))
    print(f"  Baseline validation positive F1 (val_f1_base): {val_f1_base:.4f}")
    print(f"  Baseline validation accuracy (val_accuracy_base): {val_accuracy_base:.4f}")

    ol_cfg = cfg.get("outer_loop", {})
    state = {
        "F_base":            F_base,
        "best_pos_w":        _cw_to_pos_w(best_cw),
        "best_C":            best_C,
        "val_base":          val_base,
        "val_pr_auc_base":   val_pr_auc_base,
        "val_f1_base":       val_f1_base,
        "val_accuracy_base": val_accuracy_base,
        "best_threshold":    best_threshold,
        "threshold_metric":  ts_cfg.get("metric", "f1_positive"),
        "actual_device":     actual_device,
        "available_cols":    split.available_cols,
        "data_dir":          data_dir,
        "output_dir":        output_dir,
        "max_rounds":        inner_cfg.get("max_rounds", 5),
        "max_outer_rounds":  ol_cfg.get("max_rounds", 3),
        "prune_max_remove":  ol_cfg.get("prune_max_remove", 5),
        "early_stop":        inner_cfg.get("early_stop", True),
    }
    with open(os.path.join(state_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    base_scaler_params = {
        col: {"mean": float(m), "std": float(s)}
        for col, m, s in zip(split.available_cols, base_scaler.mean_, base_scaler.scale_)
    }
    with open(os.path.join(state_dir, "base_scaler.json"), "w", encoding="utf-8") as f:
        json.dump(base_scaler_params, f, ensure_ascii=False, indent=2)

    _save_iter_state(
        os.path.join(state_dir, "iter_state.json"),
        cumulative_cols=[],
        iteration_logs=[],
        base_cols=F_base,
    )

    ms_cfg = cfg.get("model_save", {})
    if ms_cfg.get("enabled", True):
        baseline_pkl = os.path.join(state_dir, "baseline_model.pkl")
        _save_model_pkl(base_model, baseline_pkl)
        print(f"  Baseline model saved: {baseline_pkl}")

    print("\n[Phase init] Completed")
    print(f"  F_base: {len(F_base)} features, val_base={val_base:.4f}")
    print(f"  State saved to: {state_dir}/")
    print(f"  Next: run llm_propose_round.py --round 1 --state-dir {state_dir} with srui310_qwen")


# ============================================================

# ============================================================

def run_ml_round(args: argparse.Namespace) -> None:
    """Implementation details are documented by the public API and repository guide."""

    round_num = args.round

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if getattr(args, "allow_recursive_features", None) is not None:
        cfg.setdefault("feature_skill", {})["allow_recursive_features"] = args.allow_recursive_features

    output_dir = args.output_dir or os.path.join(ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "trail")
    state_dir  = args.state_dir  or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)

    state_path     = os.path.join(state_dir, "state.json")
    iter_state_path = os.path.join(state_dir, "iter_state.json")
    proposals_path  = os.path.join(state_dir, f"proposals_round_{round_num}.json")

    for p in [state_path, iter_state_path, proposals_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    with open(iter_state_path, encoding="utf-8") as f:
        iter_state = json.load(f)
    with open(proposals_path, encoding="utf-8") as f:
        proposals_raw = json.load(f)

    data_dir     = args.data_dir or state["data_dir"]
    split_cfg    = cfg.get("split", {})
    fe_cfg       = cfg.get("feature_skill", {})
    ci_cfg       = cfg.get("class_imbalance", {})
    model_cfg    = cfg["model"]
    device       = args.device or model_cfg.get("device", "cpu")
    random_state = split_cfg.get("random_state", 42)

    F_base          = state["F_base"]
    best_cw        = _pos_w_to_cw(state["best_pos_w"])
    best_C         = state["best_C"]
    max_rounds     = state["max_rounds"]
    early_stop     = state.get("early_stop", True)
    outer_round_num = getattr(args, "outer_round", 1)

    cumulative_cols  = _unique_preserve_order(iter_state["cumulative_cols"])
    iteration_logs   = iter_state["iteration_logs"]
    proposal_registry = iter_state.get("proposal_registry", {})
    outer_loop_logs = iter_state.get("outer_loop_logs", [])

    base_cols_prev = _unique_preserve_order(iter_state.get("base_cols") or F_base)

    print("=" * 60)
    print(f"  TRAIL Phase ml_round: ML round {round_num}/{max_rounds} (srui310, GPU cuML)")
    print(f"  Cumulative new features: {len(cumulative_cols)}")
    print(f"  Received {len(proposals_raw)} LLM proposals")
    print("=" * 60)

    split, X_train_s, X_val_s, X_test_s, _ = _load_split_and_scale(cfg, data_dir, device, cache_path=getattr(args, "data_cache", None))

    cum_train_path = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path   = os.path.join(state_dir, "cum_val_feats.parquet")
    cum_test_path  = os.path.join(state_dir, "cum_test_feats.parquet")
    cum_train_df: pd.DataFrame | None = None
    cum_val_df:   pd.DataFrame | None = None
    cum_test_df:  pd.DataFrame | None = None
    if cumulative_cols and os.path.exists(cum_train_path):
        cum_train_df = _drop_duplicate_columns(pd.read_parquet(cum_train_path))
        cum_val_df   = _drop_duplicate_columns(pd.read_parquet(cum_val_path))
        cum_test_df  = _drop_duplicate_columns(pd.read_parquet(cum_test_path))

    proposals = [
        FeatureProposal(name=p["name"], expression=p["expression"], reason=p["reason"])
        for p in proposals_raw
    ]

    if not proposals:
        print("  [Warning] The LLM returned no proposals.")
        log = {
            "outer_round": outer_round_num, "round_num": round_num,
            "proposed_count": 0, "executable_count": 0,
            "accepted_cols": [], "cumulative_new_cols": list(cumulative_cols),
            "stopped_reason": "no_proposals", "proposals": [],
        }
        iteration_logs.append(log)
        _save_iter_state(iter_state_path, cumulative_cols, iteration_logs,
                         outer_loop_logs=outer_loop_logs,
                         proposal_registry=proposal_registry,
                         base_cols=base_cols_prev)
        if early_stop:
            _write_stop(state_dir, "no_proposals")
        return

    skill = FeatureSkill(
        client=None,
        max_proposals=fe_cfg.get("max_proposals", 12),
        min_train_corr=fe_cfg.get("min_train_corr", 0.02),
        corr_redundancy_threshold=fe_cfg.get("corr_redundancy_threshold", 0.85),
    )

    allow_recursive = fe_cfg.get("allow_recursive_features", True)
    if not allow_recursive:
        print("  [Recursive features] Disabled: retaining only first-order features built from raw columns, "
              "proposals referencing derived features will be excluded.")

    prior_train = recompute_prior_features(split.X_train_raw, cumulative_cols, proposal_registry)
    prior_val   = recompute_prior_features(split.X_val_raw,   cumulative_cols, proposal_registry)
    prior_test  = recompute_prior_features(split.X_test_raw,  cumulative_cols, proposal_registry)

    print(f"[Execution] Running round-{round_num} feature expressions on train, validation, and test sets...")
    new_train_raw = skill.execute(split.X_train_raw, proposals, prior_features=prior_train,
                                  allow_recursive_features=allow_recursive)
    new_val_raw   = skill.execute(split.X_val_raw,   proposals, prior_features=prior_val,
                                  allow_recursive_features=allow_recursive)
    new_test_raw  = skill.execute(split.X_test_raw,  proposals, prior_features=prior_test,
                                  allow_recursive_features=allow_recursive)

    # dict.fromkeys preserves first-occurrence order and removes duplicates
    # (LLM may propose the same name twice; duplicates cause a shape mismatch below)
    executable_names = list(dict.fromkeys(p.name for p in proposals if p.executable))
    if not executable_names:
        print("  [Warning] All proposed expressions failed to execute.")
        log = {
            "outer_round": outer_round_num, "round_num": round_num,
            "proposed_count": len(proposals), "executable_count": 0,
            "accepted_cols": [], "cumulative_new_cols": list(cumulative_cols),
            "stopped_reason": "all_exec_failed",
            "proposals": [
                {"name": p.name, "expression": p.expression, "reason": p.reason,
                 "executable": p.executable, "exec_error": p.exec_error,
                 "accepted": False, "reject_reason": p.reject_reason}
                for p in proposals
            ],
        }
        iteration_logs.append(log)
        _save_iter_state(iter_state_path, cumulative_cols, iteration_logs,
                         outer_loop_logs=outer_loop_logs,
                         proposal_registry=proposal_registry,
                         base_cols=base_cols_prev)
        if early_stop:
            _write_stop(state_dir, "all_exec_failed")
        return

    new_train_df = pd.DataFrame({name: new_train_raw[name] for name in executable_names})
    new_val_df   = pd.DataFrame(
        {name: new_val_raw.get(name,  pd.Series(0.0, index=split.X_val_raw.index))
         for name in executable_names}
    )
    new_test_df  = pd.DataFrame(
        {name: new_test_raw.get(name, pd.Series(0.0, index=split.X_test_raw.index))
         for name in executable_names}
    )
    new_scaler = StandardScaler()
    new_train_s = pd.DataFrame(new_scaler.fit_transform(new_train_df), columns=executable_names)
    new_val_s   = pd.DataFrame(new_scaler.transform(new_val_df),       columns=executable_names)
    new_test_s  = pd.DataFrame(new_scaler.transform(new_test_df),      columns=executable_names)

    for p in proposals:
        if p.executable and p.name not in proposal_registry:
            proposal_registry[p.name] = {
                "reason":      p.reason,
                "expression":  p.expression,
                "outer_round": outer_round_num,
                "inner_round": round_num,
                "train_corr":  0.0,
            }

    for i, name in enumerate(executable_names):
        if name in proposal_registry:
            proposal_registry[name]["scaler_mean"] = float(new_scaler.mean_[i])
            proposal_registry[name]["scaler_std"]  = float(new_scaler.scale_[i])

    _all_existing = set(F_base) | set(cumulative_cols)
    _new_only_names = [n for n in executable_names if n not in _all_existing]
    _cand_parts = [X_train_s[F_base].reset_index(drop=True)]
    if cum_train_df is not None and cumulative_cols:
        _cand_parts.append(_take_existing_unique_columns(cum_train_df, cumulative_cols)[0].reset_index(drop=True))
    if _new_only_names:
        _cand_parts.append(new_train_s[_new_only_names].reset_index(drop=True))
    candidate_train_df = _concat_unique_columns(_cand_parts)

    print(f"\n[Screening] Round {round_num}: select_features on {len(cumulative_cols)} cumulative + {len(_new_only_names)} new candidates...")
    _fe_cfg = cfg.get("feature_selection", {})
    _l1_cw  = ci_cfg.get("l1_class_weight", "balanced")
    _l1_cw  = None if _l1_cw in (None, "null", "none") else _l1_cw

    _y_arr = np.asarray(split.y_train, dtype=np.float64)
    for p in proposals:
        if p.executable and p.name in new_train_s.columns:
            _feat = new_train_s[p.name].reset_index(drop=True).values
            if _feat.std() > 1e-8:
                p.train_corr = abs(float(np.corrcoef(_feat, _y_arr)[0, 1]))
                if p.name in proposal_registry:
                    proposal_registry[p.name]["train_corr"] = p.train_corr
    filtered_cols = select_features(
        X=candidate_train_df, y=split.y_train,
        corr_threshold=_fe_cfg.get("correlation_threshold", 0.95),
        mi_threshold=_fe_cfg.get("mi_threshold", 0.001),
        vif_threshold=_fe_cfg.get("vif_threshold", 30.0),
        l1_C=_fe_cfg.get("l1_C", 1.0),
        random_state=random_state,
        l1_class_weight=_l1_cw,
    )

    _base_policy = _normalize_base_redundancy_policy(_fe_cfg.get("base_redundancy_policy", "joint_filter"))
    base_kept, new_cumulative_proposal = _resolve_base_redundancy(
        policy=_base_policy,
        F_base=F_base,
        filtered_cols=filtered_cols,
        candidate_train_df=candidate_train_df,
        corr_threshold=_fe_cfg.get("correlation_threshold", 0.95),
        vif_threshold=_fe_cfg.get("vif_threshold", 30.0),
    )

    _accepted_set = set(new_cumulative_proposal)
    for p in proposals:
        if p.executable:
            if p.name in _accepted_set:
                p.accepted = True
            elif not p.reject_reason:
                p.accepted = False
                p.reject_reason = "select_features_rejected"

    round_new = [c for c in new_cumulative_proposal if c not in set(cumulative_cols)]

    #

    def _load_phys(_path: str, _cached: "pd.DataFrame | None") -> "pd.DataFrame | None":
        if _cached is not None:
            return _cached
        if os.path.exists(_path):
            return _drop_duplicate_columns(pd.read_parquet(_path))
        return None
    _phys_train = _load_phys(cum_train_path, cum_train_df)
    _phys_val   = _load_phys(cum_val_path,   cum_val_df)
    _phys_test  = _load_phys(cum_test_path,  cum_test_df)
    _existing_set = set(_phys_train.columns) if _phys_train is not None else set()

    _added_phys = [c for c in new_cumulative_proposal
                   if c not in _existing_set and c in new_train_s.columns]
    _pt, _pv, _pte = [], [], []
    if _phys_train is not None:
        _pt.append(_phys_train.reset_index(drop=True))
        _pv.append(_phys_val.reset_index(drop=True))
        _pte.append(_phys_test.reset_index(drop=True))
    if _added_phys:
        _pt.append(new_train_s[_added_phys].reset_index(drop=True))
        _pv.append(new_val_s[_added_phys].reset_index(drop=True))
        _pte.append(new_test_s[_added_phys].reset_index(drop=True))
    if _pt:
        _concat_unique_columns(_pt).to_parquet(cum_train_path, index=False)
        _concat_unique_columns(_pv).to_parquet(cum_val_path,   index=False)
        _concat_unique_columns(_pte).to_parquet(cum_test_path,  index=False)
    cumulative_cols = new_cumulative_proposal
    print(f"  Screening complete: added {len(round_new)} features; {len(cumulative_cols)} cumulative"
          f" (physical archive retains {len(_existing_set | set(_added_phys))} columns).")

    stopped_reason = "max_rounds" if round_num >= max_rounds else ""

    log = {
        "outer_round":         outer_round_num,
        "round_num":           round_num,
        "proposed_count":      len(proposals),
        "executable_count":    len(executable_names),
        "accepted_cols":       list(round_new),
        "cumulative_new_cols": list(cumulative_cols),
        "stopped_reason":      stopped_reason,
        "proposals": [
            {
                "name": p.name, "expression": p.expression, "reason": p.reason,
                "executable": p.executable, "exec_error": p.exec_error,
                "train_corr": p.train_corr,
                "accepted": p.accepted, "reject_reason": p.reject_reason,
            }
            for p in proposals
        ],
    }
    iteration_logs.append(log)

    context_hint = skill.format_feedback(
        proposals=proposals,
        round_num=round_num,
        best_val_auc=0.0,
        val_auc_gain=0.0,
    )
    with open(os.path.join(state_dir, "context_hint.txt"), "w", encoding="utf-8") as f:
        f.write(context_hint)

    _save_iter_state(
        iter_state_path,
        cumulative_cols,
        iteration_logs,
        outer_loop_logs=outer_loop_logs,
        proposal_registry=proposal_registry,
        base_cols=base_kept,
    )

    if stopped_reason:
        print(f"\n  [Stop] Triggered condition: {stopped_reason}")
        _write_stop(state_dir, stopped_reason)
    else:
        print(f"\n[Phase ml_round {round_num}] Completed")
        print(f"  Next: run llm_propose_round.py --round {round_num + 1} with srui310_qwen")


# ============================================================

# ============================================================

def run_final(args: argparse.Namespace) -> None:
    """Implementation details are documented by the public API and repository guide."""

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed

    output_dir = args.output_dir or os.path.join(ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "trail")
    state_dir  = args.state_dir  or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)

    state_path      = os.path.join(state_dir, "state.json")
    iter_state_path = os.path.join(state_dir, "iter_state.json")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    with open(iter_state_path, encoding="utf-8") as f:
        iter_state = json.load(f)

    data_dir      = args.data_dir or state["data_dir"]
    split_cfg     = cfg.get("split", {})
    ts_cfg        = cfg.get("threshold_search", {})
    ci_cfg        = cfg.get("class_imbalance", {})
    os_cfg        = cfg.get("oversampling", {})
    model_cfg     = cfg["model"]
    device        = args.device or model_cfg.get("device", "cpu")
    random_state  = split_cfg.get("random_state", 42)

    field_descriptions, _, labels, _ = load_description(data_dir)

    F_base    = state["F_base"]
    best_cw   = _pos_w_to_cw(state["best_pos_w"])
    best_C    = state["best_C"]
    val_base  = state["val_base"]
    best_threshold  = float(state.get("best_threshold", ts_cfg.get("fixed_threshold", 0.5)))
    threshold_metric = state.get("threshold_metric", ts_cfg.get("metric", "f1_positive"))

    cumulative_cols = _unique_preserve_order(iter_state["cumulative_cols"])
    iteration_logs  = iter_state["iteration_logs"]

    base_cols = _unique_preserve_order(iter_state.get("base_cols") or F_base)

    print("=" * 60)
    print("  TRAIL Phase final: final evaluation (srui310, GPU cuML)")
    print(f"  Cumulative new features: {len(cumulative_cols)}")
    print("=" * 60)

    split, X_train_s, X_val_s, X_test_s, _ = _load_split_and_scale(cfg, data_dir, device, cache_path=getattr(args, "data_cache", None))
    print_split_info(split)

    cum_train_path = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path   = os.path.join(state_dir, "cum_val_feats.parquet")
    cum_test_path  = os.path.join(state_dir, "cum_test_feats.parquet")
    cum_test_df: pd.DataFrame | None = None

    if cumulative_cols and os.path.exists(cum_train_path):
        cum_train_df = _drop_duplicate_columns(pd.read_parquet(cum_train_path))
        cum_val_df   = _drop_duplicate_columns(pd.read_parquet(cum_val_path))
        cum_test_df  = _drop_duplicate_columns(pd.read_parquet(cum_test_path))

        X_train_aug  = _concat_unique_columns(
            [X_train_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_train_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        X_val_aug    = _concat_unique_columns(
            [X_val_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_val_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        X_test_final = _concat_unique_columns(
            [X_test_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_test_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        final_cols = _unique_preserve_order(base_cols + cumulative_cols)
        final_model, actual_device = init_lr_model(
            device=device, class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state, C=best_C,
        )
        X_train_os_aug, y_train_os_aug = apply_oversampling(
            X_train_aug, split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        final_model.fit(X_train_os_aug, y_train_os_aug)
        X_val_final  = X_val_aug
    else:
        print("  [Note] No new features were accepted; falling back to the baseline model.")
        final_cols = F_base
        final_model, actual_device = init_lr_model(
            device=device, class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state, C=best_C,
        )
        X_train_os_base, y_train_os_base = apply_oversampling(
            X_train_s[F_base], split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        final_model.fit(X_train_os_base, y_train_os_base)
        X_test_final = X_test_s
        X_val_final  = X_val_s

    print(f"  [Threshold] Using baseline-model threshold {best_threshold:.4f}")

    test_results = evaluate_lr(
        final_model, X_test_final, split.y_test, final_cols,
        "测试集", threshold=best_threshold,
    )
    print_lr_report(test_results, experiment_name="trail")

    total_rounds = len(iteration_logs)
    stop_reason  = iteration_logs[-1]["stopped_reason"] if iteration_logs else "no_loop"

    metadata = {
        "experiment":         "trail",
        "n_candidates":       len(split.available_cols),
        "n_base_features":    len(F_base),
        "n_new_features":     len(cumulative_cols),
        "new_feature_cols":   cumulative_cols,
        "n_llm_in_final":     len([c for c in final_cols if c not in set(F_base)]),
        "final_feature_cols": final_cols,
        "val_base":           val_base,
        "class_weight":       str(best_cw),
        "C":                  best_C,
        "chosen_threshold":   best_threshold,
        "threshold_metric":   threshold_metric,
        "oversampling_method": os_cfg.get("method", "none"),
        "total_inner_rounds": total_rounds,
        "max_inner_rounds":   state["max_rounds"],
        "max_outer_rounds":   state.get("max_outer_rounds", "unknown"),
        "stopped_reason":     stop_reason,
        "device":             actual_device,
    }
    save_results_json(test_results, os.path.join(output_dir, "test_results_final.json"), metadata)

    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    _inner_grouped_f: dict[int, list] = {}
    for _log in iteration_logs:
        _inner_grouped_f.setdefault(_log.get("outer_round", 0), []).append(_log)
    inner_loop_log_f = [
        {"outer_round": _or, "inner_logs": _inner_grouped_f[_or]}
        for _or in sorted(_inner_grouped_f)
    ]
    with open(os.path.join(logs_dir, "inner_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(inner_loop_log_f, f, ensure_ascii=False, indent=2)
    outer_loop_logs_for_save = [{
        "outer_round":               0,
        "val_auc_before_pruning":    state.get("val_base", 0.0),
        "val_pr_auc_before_pruning": state.get("val_pr_auc_base", 0.0),
        "val_f1_before_pruning":     state.get("val_f1_base", 0.0),
        "val_accuracy_before_pruning": state.get("val_accuracy_base", 0.0),
        "features_before_pruning":   [],
        "features_after_pruning":    [],
        "pruned_features":           [],
        "prune_reasons":             {},
    }]
    outer_loop_logs_for_save.extend(iter_state.get("outer_loop_logs", []))
    outer_eval_path = os.path.join(state_dir, "outer_eval.json")
    if os.path.exists(outer_eval_path):
        with open(outer_eval_path, encoding="utf-8") as f:
            _oe = json.load(f)
        _logged_rounds = {rec["outer_round"] for rec in outer_loop_logs_for_save}
        _last_or = _oe.get("outer_round", 0)
        if _last_or and _last_or not in _logged_rounds:
            outer_loop_logs_for_save.append({
                "outer_round":               _last_or,
                "val_auc_before_pruning":    _oe.get("val_auc", 0.0),
                "val_pr_auc_before_pruning": _oe.get("val_pr_auc", 0.0),
                "val_f1_before_pruning":     _oe.get("val_f1", 0.0),
                "val_accuracy_before_pruning": _oe.get("val_accuracy", 0.0),
                "features_before_pruning":   _oe.get("cumulative_cols", []),
            })
    with open(os.path.join(logs_dir, "outer_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(outer_loop_logs_for_save, f, ensure_ascii=False, indent=2)

    _sample_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()] \
        if getattr(args, "sample_indices", "") else []
    save_sample_cases(output_dir, split.X_test_raw, split.y_test,
                      test_results["probabilities"], best_threshold, _sample_indices)

    ms_cfg = cfg.get("model_save", {})
    if ms_cfg.get("enabled", True):
        models_dir = os.path.join(output_dir, "models")
        os.makedirs(models_dir, exist_ok=True)
        best_metric_key = _normalize_best_metric(ms_cfg.get("best_metric", "val_roc_auc"))

        base_scaler_path = os.path.join(state_dir, "base_scaler.json")
        base_scaler_dict = {}
        if os.path.exists(base_scaler_path):
            with open(base_scaler_path, encoding="utf-8") as f:
                base_scaler_dict = json.load(f)
        proposal_registry = iter_state.get("proposal_registry", {})

        final_pkl = os.path.join(models_dir, "final_model.pkl")
        _save_model_pkl(final_model, final_pkl)
        eq_info_final = _build_equation_info(
            final_model, final_cols, base_scaler_dict, proposal_registry
        )
        final_info = {
            "type":             "final_model",
            "outer_round":      state.get("max_outer_rounds", "unknown"),
            "feature_cols":     final_cols,
            "chosen_threshold": best_threshold,
            "threshold_metric": threshold_metric,
            "test_auc":         test_results["auc"],
            "test_pr_auc":      test_results["pr_auc"],
            "test_pos_f1":      test_results["pos_f1"],
            "test_metrics":     _compact_eval_results(test_results),
            **eq_info_final,
        }
        with open(os.path.join(models_dir, "final_model_info.json"), "w", encoding="utf-8") as f:
            json.dump(final_info, f, ensure_ascii=False, indent=2)

        outer_loop_logs_all = [{
            "outer_round":               0,
            "val_auc_before_pruning":    state.get("val_base", 0.0),
            "val_pr_auc_before_pruning": state.get("val_pr_auc_base", 0.0),
            "val_f1_before_pruning":     state.get("val_f1_base", 0.0),
            "val_accuracy_before_pruning": state.get("val_accuracy_base", 0.0),
            "features_before_pruning":   [],
            "features_after_pruning":    [],
            "pruned_features":           [],
            "prune_reasons":             {},
        }]
        outer_loop_logs_all.extend(iter_state.get("outer_loop_logs", []))
        outer_eval_path = os.path.join(state_dir, "outer_eval.json")
        latest_or = 0
        if os.path.exists(outer_eval_path):
            with open(outer_eval_path, encoding="utf-8") as f:
                oe = json.load(f)
            logged_rounds = {rec["outer_round"] for rec in outer_loop_logs_all}
            last_or = oe.get("outer_round", 0)
            latest_or = last_or or 0
            if last_or and last_or not in logged_rounds:
                outer_loop_logs_all.append({
                    "outer_round":               last_or,
                    "val_auc_before_pruning":    oe.get("val_auc", 0.0),
                    "val_pr_auc_before_pruning": oe.get("val_pr_auc", 0.0),
                    "val_f1_before_pruning":     oe.get("val_f1", 0.0),
                    "val_accuracy_before_pruning": oe.get("val_accuracy", 0.0),
                    "features_before_pruning":   oe.get("cumulative_cols", []),
                })

        logged_rounds = {rec["outer_round"] for rec in outer_loop_logs_all}
        for _fn in sorted(os.listdir(state_dir)):
            if not (_fn.startswith("interim_model_outer") and _fn.endswith("_info.json")):
                continue
            try:
                with open(os.path.join(state_dir, _fn), encoding="utf-8") as f:
                    _ii = json.load(f)
            except Exception:
                continue
            _ir = _ii.get("outer_round")
            if not isinstance(_ir, int) or _ir in logged_rounds:
                continue
            if latest_or and _ir > latest_or:
                continue
            outer_loop_logs_all.append({
                "outer_round":                 _ir,
                "val_auc_before_pruning":      _ii.get("val_roc_auc", 0.0),
                "val_pr_auc_before_pruning":   _ii.get("val_pr_auc", 0.0),
                "val_f1_before_pruning":       _ii.get("val_f1_positive", 0.0),
                "val_accuracy_before_pruning": _ii.get("val_accuracy", 0.0),
                "features_before_pruning":     _ii.get("feature_cols", []),
            })
            logged_rounds.add(_ir)

        log_key = _best_metric_log_key(best_metric_key)
        best_log = max(outer_loop_logs_all, key=lambda r: r.get(log_key, 0.0))
        best_or       = best_log["outer_round"]
        best_val_value = best_log.get(log_key, 0.0)

        if best_or == 0:
            best_src_pkl = os.path.join(state_dir, "baseline_model.pkl")
            best_info_base = {
                "outer_round":     0,
                "feature_cols":    F_base,
                "cumulative_cols": [],
                "val_roc_auc":     state.get("val_base", 0.0),
                "val_pr_auc":      state.get("val_pr_auc_base", 0.0),
                "val_f1_positive": state.get("val_f1_base", 0.0),
                "val_accuracy":    state.get("val_accuracy_base", 0.0),
            }
            if os.path.exists(best_src_pkl):
                try:
                    import joblib
                    _baseline_model = joblib.load(best_src_pkl)
                    best_info_base.update(
                        _build_equation_info(_baseline_model, F_base, base_scaler_dict, proposal_registry)
                    )
                except Exception as e:
                    print(f"  [Warning] Failed to generate baseline equation information: {e}")
        else:
            best_src_pkl  = os.path.join(state_dir, f"interim_model_outer{best_or}.pkl")
            best_src_info = os.path.join(state_dir, f"interim_model_outer{best_or}_info.json")
            best_info_base = {}
            if os.path.exists(best_src_info):
                with open(best_src_info, encoding="utf-8") as f:
                    best_info_base = json.load(f)

        # Analyst vars — populated inside the best model block below
        _analyst_best_model       = None
        _analyst_best_cols: list[str] | None = None
        _analyst_best_test_results: dict | None = None

        if os.path.exists(best_src_pkl):
            shutil.copy2(best_src_pkl, os.path.join(models_dir, "best_model.pkl"))
            import joblib
            best_model_for_eval = joblib.load(best_src_pkl)
            best_feature_cols = best_info_base.get("feature_cols")
            if not best_feature_cols:
                best_cumulative_cols = best_info_base.get(
                    "cumulative_cols", best_log.get("features_before_pruning", [])
                )

                _best_base_cols = _unique_preserve_order(best_info_base.get("base_cols") or base_cols)
                best_feature_cols = _best_base_cols + [c for c in best_cumulative_cols if c not in set(_best_base_cols)]
                best_info_base["feature_cols"] = best_feature_cols
            _analyst_best_model = best_model_for_eval
            _analyst_best_cols  = best_feature_cols
            best_eval_fields = {}
            try:

                _best_new_cols = [c for c in best_feature_cols if c not in X_test_s.columns]
                _missing_in_cum = (
                    [c for c in _best_new_cols if c not in cum_test_df.columns]
                    if cum_test_df is not None else _best_new_cols
                )
                if _missing_in_cum:
                    _rebuilt = _rebuild_pruned_test_cols(
                        _missing_in_cum, proposal_registry, split.X_test_raw
                    )
                    if _rebuilt:
                        _extra_df = pd.DataFrame(_rebuilt)
                        cum_test_df = (
                            _concat_unique_columns([cum_test_df.reset_index(drop=True), _extra_df])
                            if cum_test_df is not None else _extra_df
                        )
                    _still_missing = [c for c in _missing_in_cum if c not in _rebuilt]
                    if _still_missing:
                        print(f"  [Warning] Could not rebuild {len(_still_missing)} best_model features"
                              f" (no expression)：{_still_missing}")
                X_test_best = _build_eval_frame_for_cols(best_feature_cols, X_test_s, cum_test_df)
                best_test_results = evaluate_lr(
                    best_model_for_eval, X_test_best, split.y_test, best_feature_cols,
                    "测试集", threshold=best_threshold,
                )
                _analyst_best_test_results = best_test_results
                best_eval_fields = {
                    "test_auc":     best_test_results["auc"],
                    "test_pr_auc":  best_test_results["pr_auc"],
                    "test_pos_f1":  best_test_results["pos_f1"],
                    "test_metrics": _compact_eval_results(best_test_results),
                }
                _best_meta = {
                    **metadata,
                    "model_type":            "best_model",
                    "best_outer_round":      best_or,
                    "selection_metric":      best_metric_key,
                    "best_val_metric_value": best_val_value,
                    "feature_cols":          best_feature_cols,
                    "n_new_features":        len([c for c in best_feature_cols if c not in set(F_base)]),
                }
                save_results_json(
                    best_test_results,
                    os.path.join(output_dir, "test_results_best.json"),
                    _best_meta,
                )
            except Exception as e:
                best_eval_fields = {"test_evaluation_error": str(e)}
            best_info = {
                "type":             "best_model",
                "selection_metric": best_metric_key,
                "best_outer_round": best_or,
                "best_val_metric_value": best_val_value,
                "chosen_threshold": best_threshold,
                "threshold_metric": threshold_metric,
                **best_eval_fields,
                **{k: v for k, v in best_info_base.items() if k != "type"},
            }
            with open(os.path.join(models_dir, "best_model_info.json"), "w", encoding="utf-8") as f:
                json.dump(best_info, f, ensure_ascii=False, indent=2)
            is_same = (best_info.get("feature_cols") == final_cols)
            print(f"\n[Model saving] Best outer round: {best_or}"
                  f"（{best_metric_key} = {best_val_value:.4f}）"
                  + ("  ← same as final_model" if is_same else ""))
            print(f"  final_model → {final_pkl}")
            print(f"  best_model  → {os.path.join(models_dir, 'best_model.pkl')}")
        else:
            print(f"  [Warning] Model file for outer round {best_or} not found; skipping best_model."
                  "  Confirm model_save.enabled was active during init/outer_eval.")

        # Save analyst input for phase analyst (PYTHON_LLM) to consume
        _save_analyst_input(
            state_dir=state_dir,
            output_dir=output_dir,
            labels=labels,
            field_descriptions=field_descriptions,
            split=split,
            state=state,
            iter_state=iter_state,
            final_model=final_model,
            final_cols=final_cols,
            final_test_results=test_results,
            F_base=F_base,
            proposal_registry=proposal_registry,
            best_model=_analyst_best_model,
            best_feature_cols=_analyst_best_cols,
            best_outer_round=best_or,
            best_test_results=_analyst_best_test_results,
        )

    print(f"\n{'=' * 60}")
    print(f"  TRAIL completed. Test ROC-AUC = {test_results['auc']:.4f}  "
          f"PR-AUC = {test_results['pr_auc']:.4f}  "
          f"positive F1 = {test_results['pos_f1']:.4f}")
    print(f"  Cumulative accepted features: {cumulative_cols}")
    print(f"  Results saved to: {output_dir}")
    print(f"{'=' * 60}")


# ============================================================

# ============================================================

def run_outer_eval(args: argparse.Namespace) -> None:
    """Implementation details are documented by the public API and repository guide."""

    outer_round = args.outer_round

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)

    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "trail"
    )
    state_dir = args.state_dir or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)

    for p in [os.path.join(state_dir, "state.json"),
              os.path.join(state_dir, "iter_state.json")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

    with open(os.path.join(state_dir, "state.json"), encoding="utf-8") as f:
        state = json.load(f)
    with open(os.path.join(state_dir, "iter_state.json"), encoding="utf-8") as f:
        iter_state = json.load(f)

    data_dir         = args.data_dir or state["data_dir"]
    split_cfg        = cfg.get("split", {})
    ci_cfg           = cfg.get("class_imbalance", {})
    os_cfg           = cfg.get("oversampling", {})
    model_cfg        = cfg["model"]
    ol_cfg           = cfg.get("outer_loop", {})
    device           = args.device or model_cfg.get("device", "cpu")
    random_state     = split_cfg.get("random_state", 42)

    _, _, labels, _  = load_description(data_dir)

    F_base           = state["F_base"]
    best_cw          = _pos_w_to_cw(state["best_pos_w"])
    best_C           = state["best_C"]
    val_base         = state["val_base"]
    best_threshold   = float(state.get("best_threshold", 0.5))
    max_outer_rounds = state.get("max_outer_rounds", ol_cfg.get("max_rounds", 3))
    prune_max_remove = state.get("prune_max_remove", ol_cfg.get("prune_max_remove", 5))
    cumulative_cols  = _unique_preserve_order(iter_state["cumulative_cols"])
    proposal_registry = iter_state.get("proposal_registry", {})
    outer_loop_logs  = iter_state.get("outer_loop_logs", [])

    base_cols = _unique_preserve_order(iter_state.get("base_cols") or F_base)

    print("=" * 60)
    print(f"  TRAIL Phase outer_eval: outer round {outer_round}/{max_outer_rounds} (srui310)")
    print(f"  Cumulative new features: {len(cumulative_cols)}")
    print("=" * 60)

    split, X_train_s, X_val_s, _, _ = _load_split_and_scale(
        cfg, data_dir, device, cache_path=getattr(args, "data_cache", None)
    )

    cum_train_path = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path   = os.path.join(state_dir, "cum_val_feats.parquet")

    if cumulative_cols and os.path.exists(cum_train_path):
        cum_train_df = _drop_duplicate_columns(pd.read_parquet(cum_train_path))
        cum_val_df   = _drop_duplicate_columns(pd.read_parquet(cum_val_path))
        X_train_aug = _concat_unique_columns(
            [X_train_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_train_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        X_val_aug = _concat_unique_columns(
            [X_val_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_val_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        interim_cols = _unique_preserve_order(base_cols + cumulative_cols)

        interim_model, _ = init_lr_model(
            device=device, class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state, C=best_C,
        )
        X_train_os_aug, y_train_os_aug = apply_oversampling(
            X_train_aug, split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        interim_model.fit(X_train_os_aug, y_train_os_aug)
        val_auc = FeatureSkill.validate_on_val(
            interim_model, X_train_os_aug, y_train_os_aug, X_val_aug, split.y_val, interim_cols,
            metric="roc_auc",
        )
        val_pr_auc = FeatureSkill.validate_on_val(
            interim_model, X_train_os_aug, y_train_os_aug, X_val_aug, split.y_val, interim_cols,
            metric="pr_auc",
        )
        _val_probs_int = np.asarray(interim_model.predict_proba(X_val_aug[interim_cols]))[:, 1]
        val_f1 = float(_f1_score(
            np.asarray(split.y_val).ravel(),
            (_val_probs_int >= best_threshold).astype(int),
            pos_label=1,
        ))
        val_accuracy = float(_accuracy_score(
            np.asarray(split.y_val).ravel(),
            (_val_probs_int >= best_threshold).astype(int),
        ))
        print(f"  Interim validation ROC-AUC = {val_auc:.4f} (baseline {val_base:.4f}, gain {val_auc - val_base:+.4f})")
        print(f"  Interim validation PR-AUC  = {val_pr_auc:.4f}")
        print(f"  Interim validation positive F1 = {val_f1:.4f}")
        print(f"  Interim validation accuracy = {val_accuracy:.4f}")

        ms_cfg = cfg.get("model_save", {})
        if ms_cfg.get("enabled", True):
            interim_pkl = os.path.join(state_dir, f"interim_model_outer{outer_round}.pkl")
            _save_model_pkl(interim_model, interim_pkl)

            base_scaler_path = os.path.join(state_dir, "base_scaler.json")
            base_scaler_dict = {}
            if os.path.exists(base_scaler_path):
                with open(base_scaler_path, encoding="utf-8") as f:
                    base_scaler_dict = json.load(f)
            eq_info = _build_equation_info(
                interim_model, interim_cols, base_scaler_dict, proposal_registry
            )
            interim_info = {
                "outer_round":      outer_round,
                "feature_cols":     interim_cols,
                "cumulative_cols":  cumulative_cols,
                "base_cols":        base_cols,
                "val_roc_auc":      val_auc,
                "val_pr_auc":       val_pr_auc,
                "val_f1_positive":  val_f1,
                "val_accuracy":     val_accuracy,
                **eq_info,
            }
            info_path = os.path.join(state_dir, f"interim_model_outer{outer_round}_info.json")
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(interim_info, f, ensure_ascii=False, indent=2)
            print(f"  Interim model saved: {interim_pkl}")

        feature_stats = _compute_feature_stats(
            model=interim_model,
            X_train=X_train_aug,
            y_train=split.y_train,
            all_cols=interim_cols,
            F_base=F_base,
            proposal_registry=proposal_registry,
        )
        pairwise_summary = _pairwise_corr_summary(
            X_train=X_train_aug, cols=cumulative_cols, threshold=0.5, top_k=10
        )

        pruning_prompt = _build_pruning_prompt(
            feature_stats=feature_stats,
            cumulative_cols=cumulative_cols,
            F_base=F_base,
            val_auc=val_auc,
            val_auc_base=val_base,
            outer_round=outer_round,
            max_outer_rounds=max_outer_rounds,
            pairwise_summary=pairwise_summary,
            outer_loop_logs=outer_loop_logs,
            labels=labels,
        )
        prompt_path = os.path.join(state_dir, f"pruning_prompt_{outer_round}.txt")
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(pruning_prompt)

        eval_meta = {
            "outer_round":       outer_round,
            "val_auc":           val_auc,
            "val_pr_auc":        val_pr_auc,
            "val_f1":            val_f1,
            "val_accuracy":      val_accuracy,
            "cumulative_cols":   cumulative_cols,
            "prune_max_remove":  prune_max_remove,
        }
        with open(os.path.join(state_dir, "outer_eval.json"), "w", encoding="utf-8") as f:
            json.dump(eval_meta, f, ensure_ascii=False, indent=2)

        print(f"\n[Phase outer_eval {outer_round}] Completed")
        print(f"  Pruning prompt saved: {prompt_path}")
        print(f"  Next: run --phase llm_prune --outer-round {outer_round} with srui310_qwen")
    else:

        val_pr_auc_base = state.get("val_pr_auc_base", 0.0)
        val_f1_base     = state.get("val_f1_base", 0.0)
        val_accuracy_base = state.get("val_accuracy_base", 0.0)
        ms_cfg = cfg.get("model_save", {})
        if ms_cfg.get("enabled", True):
            baseline_pkl = os.path.join(state_dir, "baseline_model.pkl")
            interim_pkl  = os.path.join(state_dir, f"interim_model_outer{outer_round}.pkl")
            if os.path.exists(baseline_pkl):
                shutil.copy2(baseline_pkl, interim_pkl)

                base_scaler_path = os.path.join(state_dir, "base_scaler.json")
                base_scaler_dict = {}
                if os.path.exists(base_scaler_path):
                    with open(base_scaler_path, encoding="utf-8") as f:
                        base_scaler_dict = json.load(f)
                info_path = os.path.join(state_dir, f"interim_model_outer{outer_round}_info.json")
                with open(info_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "outer_round":     outer_round,
                        "feature_cols":    F_base,
                        "cumulative_cols": [],
                        "val_roc_auc":     val_base,
                        "val_pr_auc":      val_pr_auc_base,
                        "val_f1_positive": val_f1_base,
                        "val_accuracy":    val_accuracy_base,
                    }, f, ensure_ascii=False, indent=2)
                print(f"  [Phase outer_eval] No cumulative features; baseline model saved as: {interim_pkl}")
            else:
                print("  [Phase outer_eval] No cumulative features or baseline_model.pkl; skipping interim-model saving.")
        with open(os.path.join(state_dir, "outer_eval.json"), "w", encoding="utf-8") as f:
            json.dump({
                "outer_round":      outer_round,
                "val_auc":          val_base,
                "val_pr_auc":       val_pr_auc_base,
                "val_f1":           val_f1_base,
                "val_accuracy":     val_accuracy_base,
                "cumulative_cols":  [],
                "prune_max_remove": prune_max_remove,
            }, f, ensure_ascii=False, indent=2)
        print("[Phase outer_eval] No cumulative features; skipping interim-model training.")


# ============================================================

# ============================================================

def run_llm_prune(args: argparse.Namespace) -> None:
    """Implementation details are documented by the public API and repository guide."""

    outer_round = args.outer_round

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "trail"
    )
    state_dir = args.state_dir or os.path.join(output_dir, "_state")

    iter_state_path   = os.path.join(state_dir, "iter_state.json")
    outer_eval_path   = os.path.join(state_dir, "outer_eval.json")
    prompt_path       = os.path.join(state_dir, f"pruning_prompt_{outer_round}.txt")
    cum_train_path    = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path      = os.path.join(state_dir, "cum_val_feats.parquet")
    cum_test_path     = os.path.join(state_dir, "cum_test_feats.parquet")

    for p in [iter_state_path, outer_eval_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p} (run --phase outer_eval first)")

    with open(iter_state_path, encoding="utf-8") as f:
        iter_state = json.load(f)
    with open(outer_eval_path, encoding="utf-8") as f:
        outer_eval = json.load(f)
    pruning_prompt = ""
    if os.path.exists(prompt_path):
        with open(prompt_path, encoding="utf-8") as f:
            pruning_prompt = f.read()

    cumulative_cols  = _unique_preserve_order(outer_eval["cumulative_cols"])
    prune_max_remove = outer_eval.get("prune_max_remove", 5)
    val_auc          = outer_eval.get("val_auc", 0.0)
    val_pr_auc       = outer_eval.get("val_pr_auc", 0.0)
    val_f1           = outer_eval.get("val_f1", 0.0)

    print("=" * 60)
    print(f"  TRAIL Phase llm_prune: pruning after outer round {outer_round} (srui310_qwen)")
    print(f"  Candidate feature count: {len(cumulative_cols)}")
    print("=" * 60)

    if not cumulative_cols:
        print("  [Skip] No cumulative features; skipping LLM pruning.")
        outer_loop_logs = iter_state.get("outer_loop_logs", [])
        logged_rounds = {rec["outer_round"] for rec in outer_loop_logs}
        if outer_round not in logged_rounds:
            outer_loop_logs.append({
                "outer_round":               outer_round,
                "inner_rounds_done":         len(iter_state.get("iteration_logs", [])),
                "val_auc_before_pruning":    val_auc,
                "val_pr_auc_before_pruning": val_pr_auc,
                "val_f1_before_pruning":     val_f1,
                "features_before_pruning":   [],
                "features_after_pruning":    [],
                "pruned_features":           [],
                "prune_reasons":             {},
            })
            _save_iter_state(
                iter_state_path,
                cumulative_cols=iter_state.get("cumulative_cols", []),
                iteration_logs=iter_state.get("iteration_logs", []),
                outer_loop_logs=outer_loop_logs,
                proposal_registry=iter_state.get("proposal_registry", {}),
                base_cols=iter_state.get("base_cols"),
            )
        with open(os.path.join(state_dir, "context_hint.txt"), "w", encoding="utf-8") as f:
            f.write("")
        return

    print("\n[LLM] Loading local model...")
    client = LocalLLMClient(cfg["llm"])
    kept_features, prune_reasons = _ask_llm_prune(
        client=client,
        prompt=pruning_prompt,
        cumulative_cols=cumulative_cols,
        prune_max_remove=prune_max_remove,
    )
    kept_features = _unique_preserve_order(kept_features)
    features_before = list(cumulative_cols)
    pruned_features = [c for c in cumulative_cols if c not in set(kept_features)]

    outer_loop_logs = iter_state.get("outer_loop_logs", [])
    outer_loop_logs.append({
        "outer_round":               outer_round,
        "inner_rounds_done":         len(iter_state.get("iteration_logs", [])),
        "val_auc_before_pruning":    val_auc,
        "val_pr_auc_before_pruning": val_pr_auc,
        "val_f1_before_pruning":     val_f1,
        "features_before_pruning":   features_before,
        "features_after_pruning":    kept_features,
        "pruned_features":           pruned_features,
        "prune_reasons":             prune_reasons,
    })
    _save_iter_state(
        iter_state_path,
        cumulative_cols=kept_features,
        iteration_logs=iter_state.get("iteration_logs", []),
        outer_loop_logs=outer_loop_logs,
        proposal_registry=iter_state.get("proposal_registry", {}),
        base_cols=iter_state.get("base_cols"),
    )
    context_hint = _format_outer_round_start_hint(
        cumulative_cols=kept_features,
        proposal_registry=iter_state.get("proposal_registry", {}),
        outer_round=outer_round + 1,
    ) if kept_features else ""
    with open(os.path.join(state_dir, "context_hint.txt"), "w", encoding="utf-8") as f:
        f.write(context_hint)

    print(f"\n[Phase llm_prune {outer_round}] Completed")
    print(f"  Retained {len(kept_features)}; removed {len(pruned_features)}")
    if pruned_features:
        print(f"  Removed: {pruned_features}")
        for _pf, _pr in prune_reasons.items():
            print(f"    {_pf}：{_pr}")
    print(f"  Next: reset STOP and enter the inner loop for outer round {outer_round + 1}")


# ============================================================

# ============================================================

def run_analyst(args: argparse.Namespace) -> None:
    """Implementation details are documented by the public API and repository guide."""

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "trail"
    )
    state_dir = args.state_dir or os.path.join(output_dir, "_state")

    input_path = os.path.join(state_dir, "analyst_input.json")
    if not os.path.exists(input_path):
        print(f"  [Analyst] analyst_input.json not found: {input_path}; skipping.")
        return

    with open(input_path, encoding="utf-8") as f:
        analyst_input = json.load(f)

    print("=" * 60)
    print("  TRAIL Phase analyst: LLM transportation analyst (srui310_qwen)")
    print("=" * 60)
    print("\n[LLM] Loading model...")
    client = LocalLLMClient(cfg["llm"])

    enable_thinking = getattr(args, "analyst_enable_thinking", True)
    _run_analyst_core(
        client=client,
        analyst_input=analyst_input,
        output_dir=output_dir,
        llm_model_name=cfg["llm"].get("model_name_or_path", "unknown"),
        enable_thinking=enable_thinking,
    )
    print("\n[Phase analyst] Completed")


# ============================================================

# ============================================================

def run_full(args: argparse.Namespace) -> None:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    if args.max_rounds is not None:
        cfg.setdefault("inner_loop", {})["max_rounds"] = args.max_rounds
    if args.early_stop is not None:
        cfg.setdefault("inner_loop", {})["early_stop"] = args.early_stop
    if args.max_outer_rounds is not None:
        cfg.setdefault("outer_loop", {})["max_rounds"] = args.max_outer_rounds
    if args.prune_max_remove is not None:
        cfg.setdefault("outer_loop", {})["prune_max_remove"] = args.prune_max_remove
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed
    if getattr(args, "allow_recursive_features", None) is not None:
        cfg.setdefault("feature_skill", {})["allow_recursive_features"] = args.allow_recursive_features

    data_dir_raw: str = args.data_dir or cfg["data_dir"]
    data_dir = (
        data_dir_raw if os.path.isabs(data_dir_raw)
        else os.path.normpath(os.path.join(os.path.dirname(args.config), data_dir_raw))
    )
    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "trail"
    )
    os.makedirs(output_dir, exist_ok=True)

    model_cfg    = cfg["model"]
    split_cfg    = cfg.get("split", {})
    fs_cfg       = cfg.get("feature_selection", {})
    fe_cfg       = cfg.get("feature_skill", {})
    inner_cfg    = cfg.get("inner_loop", {})
    ol_cfg       = cfg.get("outer_loop", {})
    ci_cfg       = cfg.get("class_imbalance", {})
    os_cfg       = cfg.get("oversampling", {})
    ts_cfg       = cfg.get("threshold_search", {})
    llm_cfg      = cfg["llm"]
    device       = args.device or model_cfg.get("device", "cpu")
    random_state = split_cfg.get("random_state", 42)

    max_rounds        = inner_cfg.get("max_rounds", 5)
    max_outer_rounds  = ol_cfg.get("max_rounds", 3)
    prune_max_remove  = ol_cfg.get("prune_max_remove", 5)
    early_stop        = inner_cfg.get("early_stop", True)
    threshold_enabled    = ts_cfg.get("enabled", False)
    threshold_metric     = ts_cfg.get("metric", "f1_positive")
    threshold_fixed      = ts_cfg.get("fixed_threshold", 0.5)
    threshold_candidates = ts_cfg.get("candidates", None)

    print("=" * 60)
    print("  TRAIL: iterative LLM feature discovery and logistic regression")
    print(f"  Outer loop: up to {max_outer_rounds} rounds (proposal -> regression -> LLM pruning)")
    print(f"  Inner loop: up to {max_rounds} feature-proposal rounds per outer round")
    print("=" * 60)

    field_descriptions, _, labels, _ = load_description(data_dir)
    split: DataSplit = load_and_split(
        data_dir=data_dir,
        total_n=split_cfg.get("total_n", 6000),
        val_ratio=split_cfg.get("val_ratio", 0.1),
        test_ratio=split_cfg.get("test_ratio", 0.1),
        random_state=random_state,
        cache_path=args.data_cache,
    )
    print_split_info(split)

    base_scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        base_scaler.fit_transform(split.X_train_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_val_s = pd.DataFrame(
        base_scaler.transform(split.X_val_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_test_s = pd.DataFrame(
        base_scaler.transform(split.X_test_raw).astype(np.float32),
        columns=split.available_cols,
    )

    base_scaler_dict = {
        col: {"mean": float(m), "std": float(s)}
        for col, m, s in zip(split.available_cols, base_scaler.mean_, base_scaler.scale_)
    }

    l1_cw_raw = ci_cfg.get("l1_class_weight", "balanced")
    l1_class_weight = None if l1_cw_raw in (None, "null", "none") else l1_cw_raw

    F_base: list[str] = select_features(
        X=X_train_s,
        y=split.y_train,
        corr_threshold=fs_cfg.get("correlation_threshold", 0.85),
        mi_threshold=fs_cfg.get("mi_threshold", 0.005),
        vif_threshold=fs_cfg.get("vif_threshold", 10.0),
        l1_C=fs_cfg.get("l1_C", 0.1),
        random_state=random_state,
        l1_class_weight=l1_class_weight,
    )
    if not F_base:
        raise RuntimeError(
            "The feature set is empty after selection; check feature_selection thresholds"
            " (mi_threshold or l1_C may be too strict)."
        )
    print(f"\nBaseline feature set F_base: {len(F_base)} features")

    X_train_os_base, y_train_os = apply_oversampling(
        X_train_s[F_base], split.y_train,
        method=os_cfg.get("method", "none"),
        random_state=os_cfg.get("random_state", random_state),
        k_neighbors=os_cfg.get("k_neighbors", 5),
        sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
    )

    best_cw = parse_class_weight(ci_cfg.get("pos_weight", 8))
    best_C  = float(ci_cfg.get("C", model_cfg.get("C", 1.0)))
    print(f"\n[Hyperparameters] class_weight={best_cw}, C={best_C} (from configuration)")

    print("\nTraining baseline logistic regression (F_base)...")
    base_model, actual_device = init_lr_model(
        device=device,
        class_weight=best_cw,
        max_iter=model_cfg.get("max_iter", 1000),
        solver=model_cfg.get("solver", "lbfgs"),
        random_state=random_state,
        C=best_C,
    )
    val_auc_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="roc_auc",
    )
    val_pr_auc_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="pr_auc",
    )
    base_model.fit(X_train_os_base, y_train_os)
    _val_probs_base = np.asarray(base_model.predict_proba(X_val_s[F_base]))[:, 1]
    print(f"  Baseline validation ROC-AUC (val_base): {val_auc_base:.4f}")
    print(f"  Baseline validation PR-AUC (val_pr_auc_base): {val_pr_auc_base:.4f}")

    if threshold_enabled:
        best_threshold = find_best_threshold(
            np.asarray(split.y_val).ravel(), _val_probs_base,
            metric=threshold_metric,
            candidates=threshold_candidates,
        )
        print(f"  [Threshold search] Baseline threshold = {best_threshold:.4f}"
              f" (metric: {threshold_metric}, validation set)")
    else:
        best_threshold = threshold_fixed
        print(f"  [Threshold search] Disabled; using fixed threshold {threshold_fixed}")

    val_f1_base = float(_f1_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
        pos_label=1,
    ))
    val_accuracy_base = float(_accuracy_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
    ))
    print(f"  Baseline validation positive F1 (val_f1_base): {val_f1_base:.4f}")
    print(f"  Baseline validation accuracy (val_accuracy_base): {val_accuracy_base:.4f}")

    print("\n[LLM] Loading the local model (the first run may download weights)...")
    client = LocalLLMClient(llm_cfg)
    skill = FeatureSkill(
        client=client,
        max_proposals=fe_cfg.get("max_proposals", 12),
        min_train_corr=fe_cfg.get("min_train_corr", 0.02),
        corr_redundancy_threshold=fe_cfg.get("corr_redundancy_threshold", 0.85),
    )

    cumulative_cols: list[str] = []

    base_kept_cols: list[str] = list(F_base)

    all_new_train_s: dict[str, pd.Series] = {}
    all_new_val_s:   dict[str, pd.Series] = {}
    all_new_test_s:  dict[str, pd.Series] = {}

    proposal_registry: dict[str, dict] = {}

    all_iteration_logs: list[IterationLog] = []
    outer_loop_logs: list[dict] = []

    ms_cfg = cfg.get("model_save", {})
    _best_metric_key = _normalize_best_metric(ms_cfg.get("best_metric", "val_roc_auc"))
    _best_interim_model   = None
    _best_interim_cols: list[str] = []
    _best_interim_val     = -1.0
    _best_interim_round   = -1

    for outer_round in range(1, max_outer_rounds + 1):
        outer_sep = "═" * 60
        print(f"\n{outer_sep}")
        print(f"  Outer round {outer_round}/{max_outer_rounds}")
        print(f"  Current cumulative feature count: {len(cumulative_cols)}")
        print(f"{outer_sep}")

        skill.reset()
        context_hint = ""

        if cumulative_cols and outer_round > 1:
            context_hint = _format_outer_round_start_hint(
                cumulative_cols=cumulative_cols,
                proposal_registry=proposal_registry,
                outer_round=outer_round,
            )

        inner_logs_this_outer: list[IterationLog] = []

        for round_num in range(1, max_rounds + 1):
            inner_sep = "-" * 50
            print(f"\n{inner_sep}")
            print(f"  Outer {outer_round} | inner round {round_num}/{max_rounds}")
            print(inner_sep)

            proposals = skill.propose(
                available_cols=split.available_cols,
                field_descriptions=field_descriptions,
                labels=labels,
                context_hint=context_hint,
                round_num=round_num,
            )

            if not proposals:
                print("  [Warning] The LLM returned no proposals.")
                if early_stop:
                    log = IterationLog(
                        outer_round=outer_round,
                        round_num=round_num,
                        proposed_count=0,
                        executable_count=0,
                        accepted_cols=[],
                        cumulative_new_cols=list(cumulative_cols),
                        stopped_reason="no_proposals",
                    )
                    inner_logs_this_outer.append(log)
                    break
                print("  [Early stopping disabled] Skipping this round and continuing.")
                continue

            _allow_recursive = cfg.get("feature_skill", {}).get("allow_recursive_features", True)
            prior_train = recompute_prior_features(split.X_train_raw, cumulative_cols, proposal_registry)
            prior_val   = recompute_prior_features(split.X_val_raw,   cumulative_cols, proposal_registry)
            prior_test  = recompute_prior_features(split.X_test_raw,  cumulative_cols, proposal_registry)
            print(f"[Execution] Running round-{round_num} expressions on train, validation, and test sets...")
            new_train_raw = skill.execute(split.X_train_raw, proposals, prior_features=prior_train,
                                          allow_recursive_features=_allow_recursive)
            new_val_raw   = skill.execute(split.X_val_raw,   proposals, prior_features=prior_val,
                                          allow_recursive_features=_allow_recursive)
            new_test_raw  = skill.execute(split.X_test_raw,  proposals, prior_features=prior_test,
                                          allow_recursive_features=_allow_recursive)

            executable_names = list(dict.fromkeys(p.name for p in proposals if p.executable))
            if not executable_names:
                print("  [Warning] All proposed expressions failed to execute.")
                if early_stop:
                    log = IterationLog(
                        outer_round=outer_round,
                        round_num=round_num,
                        proposed_count=len(proposals),
                        executable_count=0,
                        accepted_cols=[],
                        cumulative_new_cols=list(cumulative_cols),
                        stopped_reason="all_exec_failed",
                    )
                    inner_logs_this_outer.append(log)
                    break
                print("  [Early stopping disabled] Skipping this round and continuing.")
                continue

            new_train_df = pd.DataFrame(
                {name: new_train_raw[name] for name in executable_names}
            )
            new_val_df = pd.DataFrame(
                {name: new_val_raw.get(name, pd.Series(0.0, index=split.X_val_raw.index))
                 for name in executable_names}
            )
            new_test_df = pd.DataFrame(
                {name: new_test_raw.get(name, pd.Series(0.0, index=split.X_test_raw.index))
                 for name in executable_names}
            )
            new_scaler = StandardScaler()
            new_train_s = pd.DataFrame(
                new_scaler.fit_transform(new_train_df), columns=executable_names
            )
            new_val_s = pd.DataFrame(
                new_scaler.transform(new_val_df), columns=executable_names
            )
            new_test_s = pd.DataFrame(
                new_scaler.transform(new_test_df), columns=executable_names
            )

            for _i, _name in enumerate(executable_names):
                all_new_train_s[_name] = new_train_s[_name].reset_index(drop=True)
                all_new_val_s[_name]   = new_val_s[_name].reset_index(drop=True)
                all_new_test_s[_name]  = new_test_s[_name].reset_index(drop=True)
                if _name not in proposal_registry:
                    _p = next(p for p in proposals if p.name == _name)
                    proposal_registry[_name] = {
                        "reason":      _p.reason,
                        "expression":  _p.expression,
                        "outer_round": outer_round,
                        "inner_round": round_num,
                        "train_corr":  0.0,
                    }

                proposal_registry[_name]["scaler_mean"] = float(new_scaler.mean_[_i])
                proposal_registry[_name]["scaler_std"]  = float(new_scaler.scale_[_i])

            cumulative_cols = _unique_preserve_order(cumulative_cols)
            _new_only_names = [n for n in executable_names if n not in set(cumulative_cols)]
            _cand_parts = [X_train_s[F_base].reset_index(drop=True)]
            if cumulative_cols:
                _cand_parts.append(
                    pd.DataFrame({c: all_new_train_s[c] for c in cumulative_cols})
                )
            if _new_only_names:
                _cand_parts.append(
                    pd.DataFrame({c: all_new_train_s[c] for c in _new_only_names})
                )
            candidate_train_df = _concat_unique_columns(_cand_parts)

            print(
                f"\n[Screening] Outer {outer_round} / inner {round_num}: "
                f"global feature set ({len(cumulative_cols)} cumulative + {len(_new_only_names)} new candidates)..."
            )
            _fs    = cfg.get("feature_selection", {})
            _l1_cw = ci_cfg.get("l1_class_weight", "balanced")
            _l1_cw = None if _l1_cw in (None, "null", "none") else _l1_cw

            _y_arr = np.asarray(split.y_train, dtype=np.float64)
            for p in proposals:
                if p.executable and p.name in all_new_train_s:
                    _feat = all_new_train_s[p.name].values
                    if _feat.std() > 1e-8:
                        p.train_corr = abs(float(np.corrcoef(_feat, _y_arr)[0, 1]))
                        if p.name in proposal_registry:
                            proposal_registry[p.name]["train_corr"] = p.train_corr
            filtered_cols = select_features(
                X=candidate_train_df, y=split.y_train,
                corr_threshold=_fs.get("correlation_threshold", 0.95),
                mi_threshold=_fs.get("mi_threshold", 0.001),
                vif_threshold=_fs.get("vif_threshold", 30.0),
                l1_C=_fs.get("l1_C", 1.0),
                random_state=random_state,
                l1_class_weight=_l1_cw,
            )

            _base_policy = _normalize_base_redundancy_policy(_fs.get("base_redundancy_policy", "joint_filter"))
            base_kept_cols, new_cumulative_proposal = _resolve_base_redundancy(
                policy=_base_policy,
                F_base=F_base,
                filtered_cols=filtered_cols,
                candidate_train_df=candidate_train_df,
                corr_threshold=_fs.get("correlation_threshold", 0.95),
                vif_threshold=_fs.get("vif_threshold", 30.0),
            )

            _accepted_set = set(new_cumulative_proposal)
            for p in proposals:
                if p.executable:
                    if p.name in _accepted_set:
                        p.accepted = True
                    elif not p.reject_reason:
                        p.accepted = False
                        p.reject_reason = "select_features_rejected"

            round_new = [c for c in new_cumulative_proposal if c not in set(cumulative_cols)]
            cumulative_cols = new_cumulative_proposal
            print(f"  Screening complete: added {len(round_new)}; {len(cumulative_cols)} cumulative.")

            stopped_reason = "max_rounds" if round_num == max_rounds else ""
            log = IterationLog(
                outer_round=outer_round,
                round_num=round_num,
                proposed_count=len(proposals),
                executable_count=len(executable_names),
                accepted_cols=list(round_new),
                cumulative_new_cols=list(cumulative_cols),
                stopped_reason=stopped_reason,
            )
            inner_logs_this_outer.append(log)

            context_hint = skill.format_feedback(
                proposals=proposals,
                round_num=round_num,
                best_val_auc=0.0,
                val_auc_gain=0.0,
            )

            if stopped_reason:
                print(f"\n  [Inner-loop stop] {stopped_reason}")
                break

        all_iteration_logs.extend(inner_logs_this_outer)

        if cumulative_cols:
            _X_train_aug = _concat_unique_columns(
                [X_train_s[base_kept_cols].reset_index(drop=True),
                 pd.DataFrame({c: all_new_train_s[c] for c in cumulative_cols})],
            )
            _X_val_aug = _concat_unique_columns(
                [X_val_s[base_kept_cols].reset_index(drop=True),
                 pd.DataFrame({c: all_new_val_s[c] for c in cumulative_cols})],
            )
            _interim_cols = _unique_preserve_order(base_kept_cols + cumulative_cols)
            print(f"\n[Outer {outer_round}] Training interim LR model ({len(_interim_cols)} features)...")
            interim_model, _ = init_lr_model(
                device=device, class_weight=best_cw,
                max_iter=model_cfg.get("max_iter", 1000),
                solver=model_cfg.get("solver", "lbfgs"),
                random_state=random_state, C=best_C,
            )
            _X_train_os_aug, _y_train_os_aug = apply_oversampling(
                _X_train_aug, split.y_train,
                method=os_cfg.get("method", "none"),
                random_state=os_cfg.get("random_state", random_state),
                k_neighbors=os_cfg.get("k_neighbors", 5),
                sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
            )
            interim_model.fit(_X_train_os_aug, _y_train_os_aug)
            val_auc_interim = FeatureSkill.validate_on_val(
                interim_model, _X_train_os_aug, _y_train_os_aug, _X_val_aug, split.y_val, _interim_cols,
                metric="roc_auc",
            )
            val_pr_auc_interim = FeatureSkill.validate_on_val(
                interim_model, _X_train_os_aug, _y_train_os_aug, _X_val_aug, split.y_val, _interim_cols,
                metric="pr_auc",
            )
            _val_probs_int_f = np.asarray(interim_model.predict_proba(_X_val_aug[_interim_cols]))[:, 1]
            val_f1_interim = float(_f1_score(
                np.asarray(split.y_val).ravel(),
                (_val_probs_int_f >= best_threshold).astype(int),
                pos_label=1,
            ))
            val_accuracy_interim = float(_accuracy_score(
                np.asarray(split.y_val).ravel(),
                (_val_probs_int_f >= best_threshold).astype(int),
            ))
            print(
                f"  Interim validation ROC-AUC = {val_auc_interim:.4f}"
                f" (baseline {val_auc_base:.4f}, gain {val_auc_interim - val_auc_base:+.4f})"
            )
            print(f"  Interim validation PR-AUC = {val_pr_auc_interim:.4f}")
            print(f"  Interim validation positive F1 = {val_f1_interim:.4f}")
            print(f"  Interim validation accuracy = {val_accuracy_interim:.4f}")

            _cmp_val = _best_metric_value(
                _best_metric_key,
                val_auc=val_auc_interim,
                val_pr_auc=val_pr_auc_interim,
                val_f1=val_f1_interim,
                val_accuracy=val_accuracy_interim,
            )
            if _cmp_val > _best_interim_val:
                _best_interim_val   = _cmp_val
                _best_interim_model = interim_model
                _best_interim_cols  = list(_interim_cols)
                _best_interim_round = outer_round

            feature_stats = _compute_feature_stats(
                model=interim_model,
                X_train=_X_train_aug,
                y_train=split.y_train,
                all_cols=_interim_cols,
                F_base=F_base,
                proposal_registry=proposal_registry,
            )

            pairwise_summary = _pairwise_corr_summary(
                X_train=_X_train_aug,
                cols=cumulative_cols,
                threshold=0.5,
                top_k=10,
            )

            if outer_round < max_outer_rounds:
                print(
                    f"\n[Outer {outer_round}] LLM feature pruning "
                    f"({len(cumulative_cols)} candidate features)..."
                )
                pruning_prompt = _build_pruning_prompt(
                    feature_stats=feature_stats,
                    cumulative_cols=cumulative_cols,
                    F_base=F_base,
                    val_auc=val_auc_interim,
                    val_auc_base=val_auc_base,
                    outer_round=outer_round,
                    max_outer_rounds=max_outer_rounds,
                    pairwise_summary=pairwise_summary,
                    outer_loop_logs=outer_loop_logs,
                    labels=labels,
                )
                kept_features, prune_reasons = _ask_llm_prune(
                    client=client,
                    prompt=pruning_prompt,
                    cumulative_cols=cumulative_cols,
                    prune_max_remove=prune_max_remove,
                )
                features_before_prune = list(cumulative_cols)
                pruned_features = [c for c in cumulative_cols if c not in set(kept_features)]
                cumulative_cols = kept_features

                for _pruned in pruned_features:
                    all_new_train_s.pop(_pruned, None)
                    all_new_val_s.pop(_pruned, None)
                    all_new_test_s.pop(_pruned, None)

                print(f"  Retained {len(kept_features)}; removed {len(pruned_features)}")
                if pruned_features:
                    print(f"    Removed: {pruned_features}")
                    for _pf, _pr in prune_reasons.items():
                        print(f"      {_pf}：{_pr}")
            else:

                features_before_prune = list(cumulative_cols)
                kept_features = list(cumulative_cols)
                pruned_features = []
                prune_reasons = {}
                print(f"\n[Outer {outer_round}] Final round; skipping LLM pruning and starting final evaluation.")

            outer_loop_logs.append({
                "outer_round":               outer_round,
                "inner_rounds_done":         len(inner_logs_this_outer),
                "val_auc_before_pruning":    val_auc_interim,
                "val_pr_auc_before_pruning": val_pr_auc_interim,
                "val_f1_before_pruning":     val_f1_interim,
                "val_accuracy_before_pruning": val_accuracy_interim,
                "features_before_pruning":   features_before_prune,
                "features_after_pruning":    list(cumulative_cols),
                "pruned_features":           pruned_features,
                "prune_reasons":             prune_reasons,
            })
        else:

            _cmp_val_base = _best_metric_value(
                _best_metric_key,
                val_auc=val_auc_base,
                val_pr_auc=val_pr_auc_base,
                val_f1=val_f1_base,
                val_accuracy=val_accuracy_base,
            )
            if _cmp_val_base > _best_interim_val:
                _best_interim_val   = _cmp_val_base
                _best_interim_model = base_model
                _best_interim_cols  = list(F_base)
                _best_interim_round = outer_round

            outer_loop_logs.append({
                "outer_round":               outer_round,
                "inner_rounds_done":         len(inner_logs_this_outer),
                "val_auc_before_pruning":    val_auc_base,
                "val_pr_auc_before_pruning": val_pr_auc_base,
                "val_f1_before_pruning":     val_f1_base,
                "val_accuracy_before_pruning": val_accuracy_base,
                "features_before_pruning":   [],
                "features_after_pruning":    [],
                "pruned_features":           [],
                "prune_reasons":             {},
            })

        if outer_round >= max_outer_rounds:
            print(f"\n[Outer loop] Reached {max_outer_rounds} rounds; starting final evaluation.")
            break

    print(f"\n{'=' * 60}")
    print(
        f"  Nested loop completed: {len(outer_loop_logs)} outer rounds, "
        f"{len(all_iteration_logs)} total inner rounds"
    )
    print(f"  Final cumulative new features: {len(cumulative_cols)}")

    if cumulative_cols:

        X_train_aug = _concat_unique_columns(
            [X_train_s[base_kept_cols].reset_index(drop=True),
             pd.DataFrame({c: all_new_train_s[c] for c in cumulative_cols})],
        )
        X_val_aug = _concat_unique_columns(
            [X_val_s[base_kept_cols].reset_index(drop=True),
             pd.DataFrame({c: all_new_val_s[c] for c in cumulative_cols})],
        )
        X_test_final = _concat_unique_columns(
            [X_test_s[base_kept_cols].reset_index(drop=True),
             pd.DataFrame({c: all_new_test_s[c] for c in cumulative_cols})],
        )
        final_cols = _unique_preserve_order(base_kept_cols + cumulative_cols)
        final_model, _ = init_lr_model(
            device=device,
            class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state,
            C=best_C,
        )
        X_train_os_aug_final, y_train_os_aug_final = apply_oversampling(
            X_train_aug, split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        final_model.fit(X_train_os_aug_final, y_train_os_aug_final)
        X_val_final = X_val_aug
    else:
        print("  [Note] No new features were accepted; falling back to the baseline model.")
        final_cols   = F_base
        final_model  = base_model
        X_test_final = X_test_s
        X_val_final  = X_val_s

    print(f"  [Threshold] Using baseline-model threshold {best_threshold:.4f}")

    test_results = evaluate_lr(
        final_model, X_test_final, split.y_test, final_cols,
        "测试集", threshold=best_threshold,
    )
    print_lr_report(test_results, experiment_name="trail")

    stop_reason = all_iteration_logs[-1].stopped_reason if all_iteration_logs else "no_loop"

    metadata = {
        "experiment":          "trail",
        "n_candidates":        len(split.available_cols),
        "n_base_features":     len(F_base),
        "n_new_features":      len(cumulative_cols),
        "new_feature_cols":    cumulative_cols,
        "n_llm_in_final":      len([c for c in final_cols if c not in set(F_base)]),
        "final_feature_cols":  final_cols,
        "val_base":            val_auc_base,
        "class_weight":        str(best_cw),
        "C":                   best_C,
        "chosen_threshold":    best_threshold,
        "threshold_metric":    threshold_metric,
        "oversampling_method": os_cfg.get("method", "none"),
        "total_inner_rounds":  len(all_iteration_logs),
        "total_outer_rounds":  len(outer_loop_logs),
        "max_inner_rounds":    max_rounds,
        "max_outer_rounds":    max_outer_rounds,
        "prune_max_remove":    prune_max_remove,
        "stopped_reason":      stop_reason,
        "device":              actual_device,
    }
    save_results_json(test_results, os.path.join(output_dir, "test_results_final.json"), metadata)

    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    _inner_grouped: dict[int, list] = {}
    for _log in all_iteration_logs:
        _d = asdict(_log)
        _inner_grouped.setdefault(_d["outer_round"], []).append(_d)
    inner_loop_log = [
        {"outer_round": _or, "inner_logs": _inner_grouped[_or]}
        for _or in sorted(_inner_grouped)
    ]
    with open(os.path.join(logs_dir, "inner_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(inner_loop_log, f, ensure_ascii=False, indent=2)
    with open(os.path.join(logs_dir, "outer_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(outer_loop_logs, f, ensure_ascii=False, indent=2)

    _sample_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()] \
        if getattr(args, "sample_indices", "") else []
    save_sample_cases(
        output_dir, split.X_test_raw, split.y_test,
        test_results["probabilities"], best_threshold, _sample_indices,
    )

    if ms_cfg.get("enabled", True):
        models_dir = os.path.join(output_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        final_pkl = os.path.join(models_dir, "final_model.pkl")
        _save_model_pkl(final_model, final_pkl)
        eq_info_final = _build_equation_info(
            final_model, final_cols, base_scaler_dict, proposal_registry
        )
        final_info = {
            "type":             "final_model",
            "outer_round":      max_outer_rounds,
            "feature_cols":     final_cols,
            "chosen_threshold": best_threshold,
            "threshold_metric": threshold_metric,
            "test_auc":         test_results["auc"],
            "test_pr_auc":      test_results["pr_auc"],
            "test_pos_f1":      test_results["pos_f1"],
            "test_metrics":     _compact_eval_results(test_results),
            **eq_info_final,
        }
        with open(os.path.join(models_dir, "final_model_info.json"), "w", encoding="utf-8") as f:
            json.dump(final_info, f, ensure_ascii=False, indent=2)

        _run_full_best_test_results: dict | None = None
        if _best_interim_model is not None:
            best_pkl = os.path.join(models_dir, "best_model.pkl")
            _save_model_pkl(_best_interim_model, best_pkl)
            eq_info_best = _build_equation_info(
                _best_interim_model, _best_interim_cols, base_scaler_dict, proposal_registry
            )
            best_eval_fields = {}
            try:
                _best_new_cols = [c for c in _best_interim_cols if c not in X_test_s.columns]

                _best_existing_test = {
                    c: all_new_test_s[c].reset_index(drop=True)
                    for c in _best_new_cols
                    if c in all_new_test_s
                }
                _best_missing_test = [c for c in _best_new_cols if c not in _best_existing_test]
                if _best_missing_test:
                    _rebuilt = _rebuild_pruned_test_cols(
                        _best_missing_test, proposal_registry, split.X_test_raw
                    )
                    _best_existing_test.update(_rebuilt)
                    _still_missing = [c for c in _best_missing_test if c not in _rebuilt]
                    if _still_missing:
                        print(
                            f"  [Warning] best_model has {len(_still_missing)} test features that could not be rebuilt"
                            f" (no expression)：{_still_missing}"
                        )
                _best_cum_test_df = (
                    pd.DataFrame({c: _best_existing_test[c] for c in _best_new_cols if c in _best_existing_test})
                    if _best_new_cols else None
                )
                X_test_best = _build_eval_frame_for_cols(_best_interim_cols, X_test_s, _best_cum_test_df)
                best_test_results = evaluate_lr(
                    _best_interim_model, X_test_best, split.y_test, _best_interim_cols,
                    "测试集", threshold=best_threshold,
                )
                _run_full_best_test_results = best_test_results
                best_eval_fields = {
                    "test_auc":     best_test_results["auc"],
                    "test_pr_auc":  best_test_results["pr_auc"],
                    "test_pos_f1":  best_test_results["pos_f1"],
                    "test_metrics": _compact_eval_results(best_test_results),
                }
                _best_meta = {
                    **metadata,
                    "model_type":            "best_model",
                    "best_outer_round":      _best_interim_round,
                    "selection_metric":      _best_metric_key,
                    "best_val_metric_value": _best_interim_val,
                    "feature_cols":          _best_interim_cols,
                    "n_new_features":        len([c for c in _best_interim_cols if c not in set(F_base)]),
                }
                save_results_json(
                    best_test_results,
                    os.path.join(output_dir, "test_results_best.json"),
                    _best_meta,
                )
            except Exception as e:
                best_eval_fields = {"test_evaluation_error": str(e)}
            is_same = (_best_interim_round == max_outer_rounds)
            best_info = {
                "type":             "best_model",
                "selection_metric": _best_metric_key,
                "best_outer_round": _best_interim_round,
                "best_val_metric_value": _best_interim_val,
                "feature_cols":     _best_interim_cols,
                "chosen_threshold": best_threshold,
                "threshold_metric": threshold_metric,
                **best_eval_fields,
                **eq_info_best,
            }
            with open(os.path.join(models_dir, "best_model_info.json"), "w", encoding="utf-8") as f:
                json.dump(best_info, f, ensure_ascii=False, indent=2)
            print(f"\n[Model saving] Best outer round: {_best_interim_round}"
                  f"（{_best_metric_key} = {_best_interim_val:.4f}）"
                  + ("  ← same as final_model" if is_same else ""))
            print(f"  final_model → {final_pkl}")
            print(f"  best_model  → {best_pkl}")
        else:
            print("\n[Model saving] No interim model (no cumulative features); saving final_model only.")
            print(f"  final_model → {final_pkl}")

        _rf_state = {
            "val_base":        val_auc_base,
            "val_pr_auc_base": val_pr_auc_base,
            "val_f1_base":     val_f1_base,
            "val_accuracy_base": val_accuracy_base,
            "max_outer_rounds": max_outer_rounds,
        }
        _rf_iter_state = {
            "outer_loop_logs": outer_loop_logs,
        }
        _save_analyst_input(
            state_dir=output_dir,
            output_dir=output_dir,
            labels=labels,
            field_descriptions=field_descriptions,
            split=split,
            state=_rf_state,
            iter_state=_rf_iter_state,
            final_model=final_model,
            final_cols=final_cols,
            final_test_results=test_results,
            F_base=F_base,
            proposal_registry=proposal_registry,
            best_model=_best_interim_model,
            best_feature_cols=_best_interim_cols if _best_interim_model is not None else None,
            best_outer_round=_best_interim_round if _best_interim_model is not None else 0,
            best_test_results=_run_full_best_test_results,
        )
        _analyst_input_path = os.path.join(output_dir, "_state", "analyst_input.json")
        if not os.path.exists(_analyst_input_path):
            _analyst_input_path = os.path.join(output_dir, "analysis", "analyst_input.json")
        if os.path.exists(_analyst_input_path):
            with open(_analyst_input_path, encoding="utf-8") as _f:
                _analyst_input = json.load(_f)
            _run_analyst_core(
                client=client,
                analyst_input=_analyst_input,
                output_dir=output_dir,
                llm_model_name=llm_cfg.get("model_name_or_path", "unknown"),
            )

    print(f"\n{'=' * 60}")
    print(
        f"  TRAIL completed. Test ROC-AUC = {test_results['auc']:.4f}  "
        f"PR-AUC = {test_results['pr_auc']:.4f}  "
        f"positive F1 = {test_results['pos_f1']:.4f}"
    )
    print(f"  Outer rounds: {len(outer_loop_logs)}; total inner rounds: {len(all_iteration_logs)}")
    print(f"  Final cumulative new features: {cumulative_cols}")
    print(f"  Results saved to: {output_dir}")
    print(f"{'=' * 60}")


# ============================================================

# ============================================================

def _build_aug(
    X_base: pd.DataFrame,
    new_parts: list[pd.DataFrame],
    cumulative_cols: list[str],
) -> pd.DataFrame:
    """Implementation details are documented by the public API and repository guide."""

    if not new_parts:
        return X_base.reset_index(drop=True)
    cum_df = _concat_unique_columns(new_parts)
    return _concat_unique_columns(
        [X_base.reset_index(drop=True), cum_df.reset_index(drop=True)],
    )


# ============================================================

# ============================================================

def _compact_eval_results(results: dict) -> dict:
    """Keep model-info evaluation fields compact while preserving comparison details."""
    keys = [
        "split",
        "auc",
        "pr_auc",
        "pos_precision",
        "pos_recall",
        "pos_f1",
        "accuracy",
        "f1_macro",
        "chosen_threshold",
        "classification_report",
        "confusion_matrix",
        "n_pos",
        "n_neg",
        "n_samples",
    ]
    info = {k: results[k] for k in keys if k in results}
    if "confusion_matrix" in info:
        info["confusion_matrix_labels"] = {
            "rows": ["actual_negative (0)", "actual_positive (1)"],
            "columns": ["pred_negative (0)", "pred_positive (1)"],
        }
    return info


# ============================================================

# ============================================================

def _save_analyst_input(
    state_dir: str,
    output_dir: str,
    labels: dict,
    field_descriptions: dict,
    split,
    state: dict,
    iter_state: dict,
    final_model,
    final_cols: list[str],
    final_test_results: dict,
    F_base: list[str],
    proposal_registry: dict,
    best_model=None,
    best_feature_cols: list[str] | None = None,
    best_outer_round: int = 0,
    best_test_results: dict | None = None,
) -> None:
    """Implementation details are documented by the public API and repository guide."""
    try:
        pos_class   = (labels or {}).get("positive", "positive class (1)")
        neg_class   = (labels or {}).get("negative", "negative class (0)")
        domain      = (labels or {}).get("domain_context", "")
        record_unit = (labels or {}).get("record_unit", "record")

        y_train_arr = np.asarray(split.y_train)
        y_val_arr   = np.asarray(split.y_val)
        y_test_arr  = np.asarray(split.y_test)

        dataset_info = {
            "domain":         domain,
            "record_unit":    record_unit,
            "positive_class": pos_class,
            "negative_class": neg_class,
            "n_train":        int(len(y_train_arr)),
            "n_val":          int(len(y_val_arr)),
            "n_test":         int(len(y_test_arr)),
            "pos_rate_train": round(float(y_train_arr.mean()), 4),
            "pos_rate_test":  round(float(y_test_arr.mean()),  4),
        }

        baseline_info = {
            "val_roc_auc":     round(state.get("val_base",        0.0), 4),
            "val_pr_auc":      round(state.get("val_pr_auc_base", 0.0), 4),
            "val_f1_pos":      round(state.get("val_f1_base",     0.0), 4),
            "val_accuracy":    round(state.get("val_accuracy_base", 0.0), 4),
            "n_base_features": len(F_base),
        }

        f_base_set = set(F_base)

        def _extract_features(model, cols):
            try:
                cpu_m = model.to_cpu() if hasattr(model, "to_cpu") else model
                coefs = dict(zip(cols, [float(c) for c in cpu_m.coef_[0]]))
            except Exception:
                coefs = {c: 0.0 for c in cols}
            result = []
            for col in sorted(cols, key=lambda c: abs(coefs.get(c, 0.0)), reverse=True):
                entry = {
                    "name":        col,
                    "coef":        round(coefs.get(col, 0.0), 4),
                    "source":      "Base" if col in f_base_set else "LLM",
                    "description": (field_descriptions or {}).get(col, "")[:100],
                }
                if col not in f_base_set:
                    reg = proposal_registry.get(col, {})
                    entry["reason"]     = reg.get("reason", "")[:80]
                    entry["expression"] = reg.get("expression", "")[:120]
                result.append(entry)
            return result

        outer_loop_logs = iter_state.get("outer_loop_logs", [])

        def _val_auc_for_round(outer_round: int) -> float:
            if outer_round == 0:
                return state.get("val_base", 0.0)
            for log in outer_loop_logs:
                if log.get("outer_round") == outer_round:
                    return log.get("val_auc_before_pruning", 0.0)
            return state.get("val_base", 0.0)

        max_outer      = state.get("max_outer_rounds", len(outer_loop_logs))
        final_val_auc  = _val_auc_for_round(max_outer) if outer_loop_logs else state.get("val_base", 0.0)

        final_model_data = {
            "outer_round":        max_outer,
            "val_roc_auc":        round(final_val_auc, 4),
            "test_roc_auc":       round(final_test_results.get("auc",           0.0), 4),
            "test_pr_auc":        round(final_test_results.get("pr_auc",        0.0), 4),
            "test_pos_f1":        round(final_test_results.get("pos_f1",        0.0), 4),
            "test_pos_precision": round(final_test_results.get("pos_precision", 0.0), 4),
            "test_pos_recall":    round(final_test_results.get("pos_recall",    0.0), 4),
            "n_base_features":    len([c for c in final_cols if c in f_base_set]),
            "n_llm_features":     len([c for c in final_cols if c not in f_base_set]),
            "features":           _extract_features(final_model, final_cols),
        }

        is_same_as_final = (
            best_feature_cols is None
            or set(best_feature_cols) == set(final_cols)
        )
        if is_same_as_final:
            best_model_data = {"is_same_as_final": True}
        else:
            _btr = best_test_results or {}
            best_model_data = {
                "is_same_as_final":   False,
                "outer_round":        best_outer_round,
                "val_roc_auc":        round(_val_auc_for_round(best_outer_round), 4),
                "test_roc_auc":       round(_btr.get("auc",           0.0), 4),
                "test_pr_auc":        round(_btr.get("pr_auc",        0.0), 4),
                "test_pos_f1":        round(_btr.get("pos_f1",        0.0), 4),
                "test_pos_precision": round(_btr.get("pos_precision", 0.0), 4),
                "test_pos_recall":    round(_btr.get("pos_recall",    0.0), 4),
                "n_base_features":    len([c for c in best_feature_cols if c in f_base_set]),
                "n_llm_features":     len([c for c in best_feature_cols if c not in f_base_set]),
                "features":           _extract_features(best_model, best_feature_cols) if best_model else [],
            }

        iteration_summary = [
            {
                "outer_round": log.get("outer_round", 0),
                "val_auc":     round(log.get("val_auc_before_pruning", 0.0), 4),
                "n_accepted":  len(log.get("features_before_pruning", [])),
                "n_pruned":    len(log.get("pruned_features", [])),
            }
            for log in outer_loop_logs
        ]

        analyst_input = {
            "dataset":           dataset_info,
            "baseline":          baseline_info,
            "models":            {"final": final_model_data, "best": best_model_data},
            "iteration_summary": iteration_summary,
        }

        os.makedirs(state_dir, exist_ok=True)
        input_path = os.path.join(state_dir, "analyst_input.json")
        with open(input_path, "w", encoding="utf-8") as f:
            json.dump(analyst_input, f, ensure_ascii=False, indent=2)

        analysis_dir = os.path.join(output_dir, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)
        shutil.copy2(input_path, os.path.join(analysis_dir, "analyst_input.json"))
        print(f"  [Analyst] Input data saved: {input_path}")

    except Exception as exc:
        print(f"  [Analyst] Warning: failed to save analyst_input.json: {exc}")


def _build_analyst_prompt(analyst_input: dict, model_type: str = "final") -> str:
    """Implementation details are documented by the public API and repository guide."""
    dataset      = analyst_input.get("dataset", {})
    baseline     = analyst_input.get("baseline", {})
    model_data   = analyst_input.get("models", {}).get(model_type, {})
    iter_summary = analyst_input.get("iteration_summary", [])

    pos_class   = dataset.get("positive_class", "positive class (1)")
    neg_class   = dataset.get("negative_class", "negative class (0)")
    record_unit = dataset.get("record_unit", "record")
    domain      = dataset.get("domain", "")
    n_base      = model_data.get("n_base_features", 0)
    n_llm       = model_data.get("n_llm_features",  0)

    lines = []

    lines.append("## Experiment Overview")
    if domain:
        lines.append(f"- **Domain**: {domain}")
    lines.append(f"- **Record unit**: {record_unit}")
    lines.append(f"- **Target**: label=1 → {pos_class};  label=0 → {neg_class}")
    lines.append(
        f"- **Data split**: train={dataset.get('n_train', '?')}, "
        f"val={dataset.get('n_val', '?')}, test={dataset.get('n_test', '?')}"
    )
    lines.append(
        f"- **Class balance**: {dataset.get('pos_rate_train', 0)*100:.1f}% positive (train), "
        f"{dataset.get('pos_rate_test', 0)*100:.1f}% positive (test)"
    )
    lines.append("")

    lines.append("## Model Performance")
    lines.append(
        f"| Metric | Baseline (F_base, {baseline.get('n_base_features', '?')} feats) "
        f"| {model_type.capitalize()} Model ({n_base + n_llm} feats) |"
    )
    lines.append("|--------|------|------|")
    lines.append(f"| Val ROC-AUC   | {baseline.get('val_roc_auc', 0):.4f} | {model_data.get('val_roc_auc', 0):.4f} |")
    lines.append(f"| Test ROC-AUC  | —      | {model_data.get('test_roc_auc', 0):.4f} |")
    lines.append(f"| Test PR-AUC   | —      | {model_data.get('test_pr_auc',  0):.4f} |")
    lines.append(f"| Test Pos-F1   | —      | {model_data.get('test_pos_f1',  0):.4f} |")
    lines.append(f"| Test Precision| —      | {model_data.get('test_pos_precision', 0):.4f} |")
    lines.append(f"| Test Recall   | —      | {model_data.get('test_pos_recall',    0):.4f} |")
    lines.append(f"| # Base feats  | {baseline.get('n_base_features', '?')} | {n_base} |")
    lines.append(f"| # LLM feats   | 0 | {n_llm} |")
    lines.append("")

    features = model_data.get("features", [])
    if features:
        lines.append(f"## Feature Coefficients — {model_type.capitalize()} Model (sorted by |coef|↓)")
        lines.append("| # | Feature | Coef | Src | Description | LLM Reason |")
        lines.append("|---|---------|------|-----|-------------|------------|")
        for i, feat in enumerate(features, 1):
            desc   = (feat.get("description") or "")[:80]
            reason = (feat.get("reason") or "—")[:60]
            lines.append(
                f"| {i} | `{feat['name']}` | {feat['coef']:+.4f} | "
                f"{feat['source']} | {desc} | {reason} |"
            )
        lines.append("")

    if iter_summary:
        lines.append("## Feature Engineering Iteration Summary")
        lines.append("| Outer Round | Val ROC-AUC | # Cumul. Accepted | # Pruned |")
        lines.append("|-------------|-------------|-------------------|----------|")
        for log in iter_summary:
            lines.append(
                f"| {log['outer_round']} | {log['val_auc']:.4f} | "
                f"{log['n_accepted']} | {log['n_pruned']} |"
            )
        lines.append("")

    lines.append("## Analysis Tasks")
    lines.append(
        "Provide a structured Markdown report with the following 5 sections. "
        "Be concise, evidence-based, and grounded in transportation behavior theory."
    )
    lines.append("")
    lines.append(
        f"**1. Feature Interpretation** — Are the coefficient directions and magnitudes "
        f"reasonable for predicting *{pos_class}* vs. *{neg_class}*"
        + (f" in {domain}" if domain else "") + "? "
        "Highlight any surprising or counter-intuitive findings."
    )
    lines.append(
        f"**2. Key Drivers** — Identify the 3–5 most important features and explain "
        f"their real-world meaning in the context of *{pos_class}* decisions."
    )
    lines.append(
        f"**3. LLM Feature Assessment** — Evaluate whether the {n_llm} "
        "LLM-constructed feature(s) are semantically meaningful and statistically "
        "justified. Do they improve upon the baseline?"
    )
    lines.append(
        "**4. Policy Recommendations** — Suggest at least 3 actionable strategies "
        "for platform management or transportation policy, grounded in the findings."
    )
    lines.append(
        "**5. Limitations** — Note key limitations of this model and dataset that "
        "should be acknowledged in a research paper."
    )

    return "\n".join(lines)


def _run_analyst_core(
    client,
    analyst_input: dict,
    output_dir: str,
    llm_model_name: str = "unknown",
    enable_thinking: bool = True,
) -> None:
    """Implementation details are documented by the public API and repository guide."""
    analysis_dir = os.path.join(output_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)
    models_dir = os.path.join(output_dir, "models")

    sys_msg = (
        "You are a senior transportation behavior researcher and data science expert "
        "specializing in ride-hailing driver decision modeling. "
        "Analyze the logistic regression experiment results provided and write a "
        "structured Markdown report in English. Be evidence-based and concise."
    )

    print("  [Analyst] Generating final-model analysis report...")
    final_prompt = _build_analyst_prompt(analyst_input, model_type="final")
    try:
        final_report = client.chat(final_prompt, system_message=sys_msg, enable_thinking=enable_thinking)
    except Exception as exc:
        final_report = f"[分析者错误 — final model] {exc}"

    with open(os.path.join(analysis_dir, "analyst_report_final.md"), "w", encoding="utf-8") as f:
        f.write(final_report)

    is_same = analyst_input.get("models", {}).get("best", {}).get("is_same_as_final", True)
    if is_same:

        best_report = final_report
        print("  [Analyst] best_model equals final_model; reusing the full final report.")
    else:
        print("  [Analyst] Generating best-model analysis report...")
        best_prompt = _build_analyst_prompt(analyst_input, model_type="best")
        try:
            best_report = client.chat(best_prompt, system_message=sys_msg, enable_thinking=enable_thinking)
        except Exception as exc:
            best_report = f"[分析者错误 — best model] {exc}"

    with open(os.path.join(analysis_dir, "analyst_report_best.md"), "w", encoding="utf-8") as f:
        f.write(best_report)

    meta = {
        "llm_model":             llm_model_name,
        "timestamp":             datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "final_report_chars":    len(final_report),
        "best_is_same_as_final": is_same,
        "best_report_chars":     len(best_report),
    }
    with open(os.path.join(analysis_dir, "analyst_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"  [Analyst] Reports saved to: {analysis_dir}")


def _rebuild_pruned_test_cols(
    missing_cols: list[str],
    proposal_registry: dict,
    X_test_raw: pd.DataFrame,
) -> dict[str, pd.Series]:
    """Implementation details are documented by the public API and repository guide."""

    if not missing_cols:
        return {}

    all_feats = list(proposal_registry.keys())
    try:
        raw_vals = recompute_prior_features(X_test_raw, all_feats, proposal_registry)
    except Exception as e:
        print(f"  [Warning] Failed to rebuild prerequisite features recursively: {e}")
        raw_vals = {}

    reconstructed: dict[str, pd.Series] = {}
    for col in missing_cols:
        info = proposal_registry.get(col)
        if not info:
            continue
        if col not in raw_vals:
            print(f"  [Warning] Could not rebuild missing feature {col} (missing dependency or invalid expression)")
            continue
        val = raw_vals[col].astype(np.float64).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        mean = float(info.get("scaler_mean", 0.0))
        std  = float(info.get("scaler_std",  1.0))
        if std < 1e-8:
            std = 1.0
        reconstructed[col] = ((val - mean) / std).reset_index(drop=True)
    return reconstructed


def _build_eval_frame_for_cols(
    feature_cols: list[str],
    X_base_s: pd.DataFrame,
    cum_test_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build a test feature matrix for a saved model's exact feature list."""
    feature_cols = _unique_preserve_order(feature_cols)
    X_base_s = _drop_duplicate_columns(X_base_s)
    if cum_test_df is not None:
        cum_test_df = _drop_duplicate_columns(cum_test_df)
    base_cols = [c for c in feature_cols if c in X_base_s.columns]
    new_cols = [c for c in feature_cols if c not in X_base_s.columns]
    frames: list[pd.DataFrame] = []
    if base_cols:
        frames.append(X_base_s[base_cols].reset_index(drop=True))
    if new_cols:
        if cum_test_df is None:
            raise ValueError(f"Cumulative test features are missing; cannot evaluate: {new_cols}")
        missing = [c for c in new_cols if c not in cum_test_df.columns]
        if missing:
            raise ValueError(f"Columns missing from cumulative test features: {missing}")
        frames.append(_take_existing_unique_columns(cum_test_df, new_cols)[0].reset_index(drop=True))
    if not frames:
        raise ValueError("Model feature columns are empty; cannot build the evaluation matrix")
    X_eval = _concat_unique_columns(frames)
    return X_eval[feature_cols]


def main() -> None:
    args = parse_args()

    if args.phase == "init":
        run_init(args)
        return
    if args.phase == "ml_round":
        run_ml_round(args)
        return
    if args.phase == "outer_eval":
        run_outer_eval(args)
        return
    if args.phase == "llm_prune":
        run_llm_prune(args)
        return
    if args.phase == "final":
        run_final(args)
        return
    if args.phase == "analyst":
        run_analyst(args)
        return

    run_full(args)


if __name__ == "__main__":
    main()

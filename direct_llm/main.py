"""Implementation details are documented by the public API and repository guide."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils import (
    DataSplit,
    find_best_threshold,
    load_and_split,
    load_description,
    print_split_info,
    save_results_json,
    save_sample_cases,
)
from llm import LocalLLMClient, KnowledgeBase


# ============================================================

# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct LLM baseline")
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
    )
    parser.add_argument("--data-dir",   default=None)
    parser.add_argument("--output-dir", default=None)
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
        "--feature-selection",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="Whether to enable prompt feature selection; overrides config feature_selection.enabled.",
    )
    parser.add_argument(
        "--feature-top-k",
        type=int,
        default=None,
        metavar="N",
        help="Number of prompt features to retain; overrides config feature_selection.top_k.",
    )
    return parser.parse_args()


# ============================================================

# ============================================================

def _format_sample(
    row: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
) -> str:
    """Format one sample row into a natural-language description for LLM prompts."""
    lines = ["[Sample Features]"]
    for col in feature_cols:
        if col not in row.index:
            continue
        val = row[col]
        desc = field_descriptions.get(col, col)
        if isinstance(val, float):
            val_str = f"{val:.2f}"
        else:
            val_str = str(val)
        lines.append(f"  - {desc}: {val_str}")
    return "\n".join(lines)


# ============================================================

# ============================================================

def select_prompt_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    available_cols: list[str],
    top_k: int,
    method: str = "mutual_info",
) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""

    if top_k >= len(available_cols):
        print(f"  [Feature selection] top_k={top_k} >= total features {len(available_cols)}; skipping selection")
        return available_cols

    X = X_train[available_cols].fillna(0)
    y = y_train.values

    if method == "mutual_info":
        from sklearn.feature_selection import mutual_info_classif
        scores = mutual_info_classif(X, y, random_state=42)
    else:  # pearson
        scores = np.array([
            abs(float(np.corrcoef(X[c].values, y)[0, 1]))
            for c in available_cols
        ])
        scores = np.nan_to_num(scores, nan=0.0)

    top_indices = set(np.argsort(scores)[::-1][:top_k].tolist())
    selected = [col for i, col in enumerate(available_cols) if i in top_indices]

    print(f"  [Feature selection] {method}: {len(available_cols)} features -> top {len(selected)} sent to the prompt")
    print(f"  Retained features (first 5): {selected[:5]}{'...' if len(selected) > 5 else ''}")
    return selected


# ============================================================

# ============================================================

def build_few_shot_examples(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
    frac: float,
) -> list[dict]:
    """Implementation details are documented by the public API and repository guide."""

    n = max(1, round(frac * len(X_train_raw)))
    X_few = X_train_raw.iloc[:n]
    y_few = y_train.iloc[:n]

    examples = [
        {
            "desc": _format_sample(X_few.iloc[i], feature_cols, field_descriptions),
            "label": int(y_few.iloc[i]),
        }
        for i in range(len(X_few))
    ]
    n_pos = int(y_few.sum())
    print(f"  [Few-shot] Built (frac={frac}): {n_pos} positive + {len(examples) - n_pos} negative = {len(examples)} examples")
    return examples


def _format_few_shot_context(
    examples: list[dict],
    labels: dict[str, str],
    target_col: str,
) -> str:
    """Implementation details are documented by the public API and repository guide."""
    if not examples:
        return ""
    pos_lbl  = labels.get("positive",    "positive class")
    neg_lbl  = labels.get("negative",    "negative class")
    rec_unit = labels.get("record_unit", "sample")
    lines = [
        "[Reference Historical Cases (Few-shot)]",
        f"The following are historical {rec_unit}s with known outcomes to help you understand patterns:",
    ]
    for i, ex in enumerate(examples, 1):
        label_str = f"{pos_lbl} ✓" if ex["label"] == 1 else f"{neg_lbl} ✗"
        outcome   = (
            f"{pos_lbl} ({target_col}=1)"
            if ex["label"] == 1
            else f"{neg_lbl} ({target_col}=0)"
        )
        lines.append(f"\n--- Case {i} (actual outcome: {label_str}) ---")
        lines.append(ex["desc"])
        lines.append(f"→ Actual outcome: {outcome}")
    return "\n".join(lines)


# ============================================================

# ============================================================

def _parse_prob_from_reply(reply: str) -> tuple[float | None, str]:
    """Implementation details are documented by the public API and repository guide."""

    def _from_dict(d: dict):
        for key in ["probability", "prob", "p", "score", "prediction"]:
            if key in d:
                return max(0.0, min(1.0, float(d[key]))), str(d.get("reason", d.get("分析", "")))
        return None, ""

    try:
        result = json.loads(reply)
        if isinstance(result, dict):
            prob, reason = _from_dict(result)
            if prob is not None:
                return prob, reason
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", reply)
    if m:
        try:
            result = json.loads(m.group(1).strip())
            if isinstance(result, dict):
                prob, reason = _from_dict(result)
                if prob is not None:
                    return prob, reason
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    m = re.search(r"(\{[^{}]*\})", reply)
    if m:
        try:
            result = json.loads(m.group(1))
            if isinstance(result, dict):
                prob, reason = _from_dict(result)
                if prob is not None:
                    return prob, reason
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    m = re.search(
        r'(?:probability|prob|接单概率|概率)[^\d]*([01](?:\.\d+)?|\.\d+)',
        reply, re.IGNORECASE,
    )
    if m:
        try:
            return max(0.0, min(1.0, float(m.group(1)))), ""
        except ValueError:
            pass

    m = re.search(r'\b(0\.\d{1,4}|1\.0+|0\.0+)\b', reply)
    if m:
        try:
            return max(0.0, min(1.0, float(m.group(1)))), ""
        except ValueError:
            pass

    return None, ""


def predict_one(
    client: LocalLLMClient,
    sample: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
    labels: dict[str, str],
    target_col: str,
    few_shot_examples: list[dict],
    stats_context: str,
    rag_context: str,
    slice_context: str = "",
    percentile_context: str = "",
    system_message: str = "",
) -> dict:
    """Implementation details are documented by the public API and repository guide."""

    sample_desc   = _format_sample(sample, feature_cols, field_descriptions)
    few_shot_text = _format_few_shot_context(few_shot_examples, labels, target_col)
    pos_lbl = labels.get("positive", "positive class")

    sections = [labels.get("task_context", "请根据以下信息进行预测。")]
    if stats_context:
        sections.append(stats_context)
    if slice_context:
        sections.append(slice_context)
    if rag_context:
        sections.append(rag_context)
    if few_shot_text:
        sections.append(few_shot_text)
    if percentile_context:
        sections.append(percentile_context)

    sections.append(sample_desc)
    sections.append(
        "[Task]\n"
        "Please provide:\n"
        f"1. Probability of {pos_lbl} (0.0 = definitely not, 1.0 = definitely yes)\n"
        "2. A one-sentence analysis citing the 1-2 most critical factors\n\n"
        "Return strictly in JSON format, no other text:\n"
        '{"probability": <0.00~1.00>, "reason": "<1-2 key factors>"}'
    )
    prompt = "\n\n".join(sections)

    try:
        reply = client.chat(prompt, system_message=system_message)
    except Exception as e:
        return {"probability": 0.5, "reason": f"API call failed: {e}"}

    prob, reason = _parse_prob_from_reply(reply)
    if prob is None:

        return {
            "probability": 0.5,
            "reason": f"Parse failed | raw reply: {reply[:200]}",
        }
    return {"probability": prob, "reason": reason}


# ============================================================

# ============================================================

def evaluate_split(
    client: LocalLLMClient,
    X_raw: pd.DataFrame,
    y_true: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
    labels: dict[str, str],
    target_col: str,
    few_shot_examples: list[dict],
    stats_context: str,
    kb: Optional[KnowledgeBase],
    rag_top_k: int,
    n_samples: int,
    eval_random_state: int,
    split_name: str,
    threshold: float = 0.5,
    system_message: str = "",
    progress_interval: int = 20,
) -> dict:
    """Implementation details are documented by the public API and repository guide."""

    if n_samples > 0 and n_samples < len(X_raw):
        rng = np.random.default_rng(eval_random_state)
        sel_idx = rng.choice(X_raw.index, size=n_samples, replace=False)
        X_eval = X_raw.loc[sel_idx]
        y_eval = y_true.loc[sel_idx]
    else:
        X_eval = X_raw
        y_eval = y_true

    print(f"\n[Inference] {split_name}: running inference on {len(X_eval)} samples...")

    probs:        list[float] = []
    reasons:      list[str]  = []
    parse_fails:  int        = 0
    _first_fail_reason: str  = ""

    for i, (_, row) in enumerate(X_eval.iterrows()):

        if kb is not None:

            rag_ctx = kb.format_context(
                kb.build_retrieval_query(row), top_k=rag_top_k
            )

            slice_ctx = kb.get_sample_slice_context(row)

            pct_ctx = kb.get_sample_percentile_context(row)
        else:
            rag_ctx   = ""
            slice_ctx = ""
            pct_ctx   = ""

        res = predict_one(
            client, row, feature_cols, field_descriptions, labels, target_col,
            few_shot_examples, stats_context, rag_ctx,
            slice_context=slice_ctx,
            percentile_context=pct_ctx,
            system_message=system_message,
        )
        probs.append(res["probability"])
        reasons.append(res["reason"])
        if res["reason"].startswith("Parse failed") or res["reason"].startswith("API call failed"):
            parse_fails += 1
            if not _first_fail_reason:
                _first_fail_reason = res["reason"]

        done = i + 1
        if done % progress_interval == 0 or done == len(X_eval):
            print(f"  Progress: {done}/{len(X_eval)}", flush=True)

    if parse_fails > 0:
        pct = 100.0 * parse_fails / len(X_eval)
        print(f"  [Warning] {parse_fails}/{len(X_eval)} samples failed to parse ({pct:.1f}%); using probability 0.5")
        print(f"  [Diagnostic] First failure: {_first_fail_reason[:300]}")

    probs_arr = np.array(probs)
    preds_arr = (probs_arr >= threshold).astype(int)
    y_arr     = np.array(y_eval)

    auc      = float(roc_auc_score(y_arr, probs_arr))
    pr_auc   = float(average_precision_score(y_arr, probs_arr))
    acc      = float((preds_arr == y_arr).mean())
    f1_macro = float(f1_score(y_arr, preds_arr, average="macro", zero_division=0))
    pos_prec = float(precision_score(y_arr, preds_arr, pos_label=1, zero_division=0))
    pos_rec  = float(recall_score(y_arr, preds_arr, pos_label=1, zero_division=0))
    pos_f1   = float(f1_score(y_arr, preds_arr, pos_label=1, zero_division=0))
    neg_lbl_r = labels.get("negative", "neg")
    pos_lbl_r = labels.get("positive", "pos")
    report   = classification_report(y_arr, preds_arr, target_names=[f"{neg_lbl_r}(0)", f"{pos_lbl_r}(1)"], zero_division=0)
    cm       = confusion_matrix(y_arr, preds_arr).tolist()

    print(f"[Result] {split_name} AUC={auc:.4f}  PR-AUC={pr_auc:.4f}  positive F1={pos_f1:.4f}  threshold={threshold:.3f}")

    return {
        "split":       split_name,
        "n_samples":   int(len(X_eval)),
        "n_pos":       int(y_arr.sum()),
        "n_neg":       int((y_arr == 0).sum()),
        "auc":         auc,
        "pr_auc":      pr_auc,
        "pos_precision": pos_prec,
        "pos_recall":    pos_rec,
        "pos_f1":        pos_f1,
        "accuracy":      acc,
        "f1_macro":      f1_macro,
        "chosen_threshold": threshold,
        "classification_report": report,
        "confusion_matrix":      cm,
        "probabilities": probs_arr.tolist(),
        "y_true":        y_arr.tolist(),
        "reasons":       reasons,
    }


# ============================================================

# ============================================================

def main() -> None:
    args = parse_args()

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
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed

    data_dir_raw: str = args.data_dir or cfg["data_dir"]
    data_dir = (
        data_dir_raw if os.path.isabs(data_dir_raw)
        else os.path.normpath(os.path.join(os.path.dirname(args.config), data_dir_raw))
    )
    _run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(ROOT, "results", _run_ts, "direct_llm")
    os.makedirs(output_dir, exist_ok=True)

    split_cfg    = cfg.get("split", {})
    llm_cfg      = cfg["llm"]
    few_shot_cfg = cfg.get("few_shot", {})
    rag_cfg      = cfg.get("rag", {})
    random_state = split_cfg.get("random_state", 42)
    eval_rs           = cfg.get("eval_random_state", 123)
    n_test            = cfg.get("n_test_samples", 200)
    progress_interval = cfg.get("progress_interval", 20)

    fs_cfg       = cfg.get("feature_selection", {})
    use_few_shot: bool = bool(cfg.get("use_few_shot", False))
    use_rag:      bool = bool(cfg.get("use_rag", False))
    ts_cfg       = cfg.get("threshold_search", {})
    threshold_enabled = bool(ts_cfg.get("enabled", False))
    threshold_metric  = ts_cfg.get("metric", "f1_positive")
    threshold_fixed   = ts_cfg.get("fixed_threshold", 0.5)

    if use_few_shot and use_rag:
        mode_name = "few_shot_rag"
    elif use_few_shot:
        mode_name = "few_shot"
    elif use_rag:
        mode_name = "rag"
    else:
        mode_name = "zero_shot"

    print("=" * 60)
    print("  Direct LLM baseline")
    print("=" * 60)
    print(f"  use_few_shot = {use_few_shot}")
    print(f"  use_rag      = {use_rag}")
    print(f"  Mode              = {mode_name}")
    print(f"  Test sample count = {n_test or 'all'}")

    field_descriptions, domain_knowledge, labels, rag_config = load_description(data_dir)
    sys_msg: str = labels.get("system_message", "")
    split: DataSplit = load_and_split(
        data_dir=data_dir,
        total_n=split_cfg.get("total_n", 6000),
        val_ratio=split_cfg.get("val_ratio", 0.1),
        test_ratio=split_cfg.get("test_ratio", 0.1),
        random_state=random_state,
        cache_path=args.data_cache,
    )
    print_split_info(split)

    fs_enabled = fs_cfg.get("enabled", False)
    if args.feature_selection is not None:
        fs_enabled = args.feature_selection
    fs_top_k = fs_cfg.get("top_k", 30)
    if args.feature_top_k is not None:
        fs_top_k = args.feature_top_k
    fs_method = fs_cfg.get("method", "mutual_info")

    if fs_enabled:
        print(f"\n[Feature selection] Computing training importance ({fs_method}); sending top-{fs_top_k} features to the prompt...")
        prompt_feature_cols = select_prompt_features(
            X_train=split.X_train_raw,
            y_train=split.y_train,
            available_cols=split.available_cols,
            top_k=fs_top_k,
            method=fs_method,
        )
    else:
        prompt_feature_cols = split.available_cols
        print(f"\n[Feature selection] Disabled; sending all {len(prompt_feature_cols)} features to the prompt")

    print("\n[LLM] Loading the local model (the first run may download weights)...")
    client = LocalLLMClient(llm_cfg)

    #

    train_df = split.X_train_raw.copy()
    train_df[split.target_col] = split.y_train.values

    retrieval_method = rag_cfg.get("retrieval_method", "tfidf")
    embedding_model  = rag_cfg.get("embedding_model", "BAAI/bge-small-zh-v1.5")

    kb_stats = KnowledgeBase(
        max_features=rag_cfg.get("max_features", 500),
        retrieval_method=retrieval_method,
        embedding_model=embedding_model,
    )
    if use_rag:
        print(f"\n[RAG] Building the knowledge base (backend: {retrieval_method}; training set only)...")
        kb_stats.build(
            df=train_df,
            feature_cols=split.available_cols,
            target_col=split.target_col,
            domain_knowledge=domain_knowledge,
            field_descriptions=field_descriptions,
            labels=labels,
            rag_config=rag_config,
        )
    else:
        print("\n[Statistics] Building the training-set summary and prior positive rate...")
        kb_stats.build(
            df=train_df,
            feature_cols=split.available_cols,
            target_col=split.target_col,
            build_tfidf=False,
            domain_knowledge=domain_knowledge,
            field_descriptions=field_descriptions,
            labels=labels,
            rag_config=rag_config,
        )

    stats_context: str = kb_stats.format_always_include()
    kb: Optional[KnowledgeBase] = kb_stats if use_rag else None

    few_shot_examples: list[dict] = []
    if use_few_shot:
        print("\n[Few-shot] Sampling examples from the training set...")
        few_shot_examples = build_few_shot_examples(
            X_train_raw=split.X_train_raw,
            y_train=split.y_train,
            feature_cols=prompt_feature_cols,
            field_descriptions=field_descriptions,
            frac=few_shot_cfg.get("frac", 0.01),
        )

    rag_top_k = rag_cfg.get("top_k", 3)

    if threshold_enabled:
        n_val_thresh = ts_cfg.get("n_val_samples", 0)
        thresh_rs    = ts_cfg.get("random_state", 77)
        print(f"\n[Threshold search] Running validation inference for calibration (n={n_val_thresh or 'all'})...")
        thresh_result = evaluate_split(
            client=client,
            X_raw=split.X_val_raw,
            y_true=split.y_val,
            feature_cols=prompt_feature_cols,
            field_descriptions=field_descriptions,
            labels=labels,
            target_col=split.target_col,
            few_shot_examples=few_shot_examples,
            stats_context=stats_context,
            kb=kb,
            rag_top_k=rag_top_k,
            n_samples=n_val_thresh,
            eval_random_state=thresh_rs,
            split_name="验证集(阈值标定)",
            threshold=0.5,
            system_message=sys_msg,
            progress_interval=progress_interval,
        )
        best_threshold = find_best_threshold(
            np.array(thresh_result["y_true"]),
            np.array(thresh_result["probabilities"]),
            metric=threshold_metric,
        )
        print(f"  [Threshold search] Best threshold = {best_threshold:.4f} (metric: {threshold_metric}, validation set)")
    else:
        best_threshold = threshold_fixed
        print(f"\n[Threshold search] Disabled; using fixed threshold {threshold_fixed}")

    test_result = evaluate_split(
        client=client,
        X_raw=split.X_test_raw,
        y_true=split.y_test,
        feature_cols=prompt_feature_cols,
        field_descriptions=field_descriptions,
        labels=labels,
        target_col=split.target_col,
        few_shot_examples=few_shot_examples,
        stats_context=stats_context,
        kb=kb,
        rag_top_k=rag_top_k,
        n_samples=n_test,
        eval_random_state=eval_rs + 1,
        split_name="测试集",
        threshold=best_threshold,
        system_message=sys_msg,
        progress_interval=progress_interval,
    )

    print(f"\nTest classification report (threshold = {best_threshold:.3f}):")
    print(test_result["classification_report"])

    metadata = {
        "experiment":              "direct_llm",
        "mode":                    mode_name,
        "use_few_shot":            use_few_shot,
        "use_rag":                 use_rag,
        "n_test_samples":          test_result["n_samples"],
        "chosen_threshold":        best_threshold,
        "threshold_metric":        threshold_metric if threshold_enabled else "none",
        "prompt_feature_selection": fs_enabled,
        "prompt_feature_method":   fs_method if fs_enabled else "none",
        "prompt_feature_n_total":  len(split.available_cols),
        "prompt_feature_n_used":   len(prompt_feature_cols),
        "prompt_feature_cols":     prompt_feature_cols,
    }
    save_results_json(test_result, os.path.join(output_dir, "test_results.json"), metadata)

    _sample_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()] \
        if getattr(args, "sample_indices", "") else []
    if _sample_indices:
        if n_test > 0 and n_test < len(split.X_test_raw):
            _rng = np.random.default_rng(eval_rs + 1)
            _sel = _rng.choice(split.X_test_raw.index, size=n_test, replace=False)
            _X_eval = split.X_test_raw.loc[_sel].reset_index(drop=True)
        else:
            _X_eval = split.X_test_raw.reset_index(drop=True)
        save_sample_cases(output_dir, _X_eval, np.array(test_result["y_true"]),
                          test_result["probabilities"], best_threshold, _sample_indices)

    print(f"\n{'=' * 60}")
    print(f"  Direct LLM completed. mode={mode_name}")
    print(f"  AUC={test_result['auc']:.4f}  PR-AUC={test_result['pr_auc']:.4f}"
          f"  positive F1={test_result['pos_f1']:.4f}  threshold={best_threshold:.4f}")
    print(f"  Results saved to: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

"""Implementation details are documented by the public API and repository guide."""













from __future__ import annotations

import json
import os
from itertools import product as _iterproduct

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================

# ============================================================

def init_lr_model(
    device: str = "cpu",
    class_weight="balanced",
    max_iter: int = 1000,
    solver: str = "lbfgs",
    random_state: int = 42,
    C: float = 1.0,
) -> tuple:
    """Implementation details are documented by the public API and repository guide."""









    if device == "gpu":
        try:
            from cuml.linear_model import LogisticRegression as CuLR  # noqa: PLC0415
            model = CuLR(
                penalty="l2",
                C=C,
                class_weight=class_weight,
                max_iter=max_iter,
            )
            print("  训练设备：GPU（RAPIDS cuML）")
            return model, "gpu"
        except ImportError:
            print("  [警告] 未检测到 RAPIDS cuML，自动回退到 CPU 模式（sklearn）")

    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    model = LogisticRegression(
        class_weight=class_weight,
        max_iter=max_iter,
        solver=solver,
        random_state=random_state,
        C=C,
    )
    print("  训练设备：CPU（sklearn）")
    return model, "cpu"


# ============================================================

# ============================================================

THRESHOLD_METRICS = (
    "f1_positive",
    "recall_positive",
    "precision_positive",
    "f_beta2_positive",
    "f1_macro",
)


def _score_at_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
) -> float:
    """Implementation details are documented by the public API and repository guide."""
    if metric == "f1_positive":
        return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    if metric == "recall_positive":
        return float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    if metric == "precision_positive":
        return float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    if metric == "f_beta2_positive":
        return float(fbeta_score(y_true, y_pred, beta=2, pos_label=1, zero_division=0))
    if metric == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    raise ValueError(
        f"未知 threshold_metric: {metric!r}。"
        f"可选：{list(THRESHOLD_METRICS)}"
    )


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1_positive",
    candidates: list | None = None,
    n_steps: int = 199,
) -> float:
    """Implementation details are documented by the public API and repository guide."""





















    if candidates is not None:
        thresholds = [float(t) for t in candidates]
    else:
        thresholds = np.linspace(0.01, 0.99, n_steps).tolist()
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        score = _score_at_threshold(y_true, y_pred, metric)
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t


def parse_class_weight(pos_weight) -> None | str | dict:
    """Implementation details are documented by the public API and repository guide."""








    if pos_weight in (None, "null", "none", "None"):
        return None
    if isinstance(pos_weight, str) and pos_weight.lower() == "balanced":
        return "balanced"
    pw = int(pos_weight) if isinstance(pos_weight, float) and pos_weight == int(pos_weight) else pos_weight
    if pw == 1:
        return None
    return {0: 1, 1: pw}


# ============================================================

# ============================================================

def search_best_hparams(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_cols: list[str],
    pos_weight_grid: list,
    C_grid: list[float],
    hparam_metric: str = "pr_auc",
    device: str = "cpu",
    max_iter: int = 1000,
    solver: str = "lbfgs",
    random_state: int = 42,
) -> tuple:
    """Implementation details are documented by the public API and repository guide."""























    try:
        from tqdm import tqdm as _tqdm  # noqa: PLC0415
        _has_tqdm = True
    except ImportError:
        _has_tqdm = False

    if hparam_metric not in ("pr_auc", "roc_auc"):
        raise ValueError(f"hparam_metric 须为 'pr_auc' 或 'roc_auc'，got {hparam_metric!r}")

    X_tr  = X_train[feature_cols]
    y_tr  = np.asarray(y_train).ravel()
    X_vl  = X_val[feature_cols]
    y_vl  = np.asarray(y_val).ravel()

    best_score = -1.0
    best_cw = "balanced"
    best_C = C_grid[0] if C_grid else 1.0

    total = len(pos_weight_grid) * len(C_grid)
    print(f"\n[超参搜索] {total} 组候选（pos_weight × C），验证集评分指标：{hparam_metric}")
    print(f"  {'pos_weight':<14}{'C':<10}{'val_' + hparam_metric}")
    print(f"  {'-'*40}")

    grid_iter = _iterproduct(pos_weight_grid, C_grid)
    if _has_tqdm:
        grid_iter = _tqdm(list(grid_iter), total=total, desc="  超参搜索", ncols=72, leave=False)

    for pos_w, C_val in grid_iter:
        if pos_w == "balanced":
            cw = "balanced"
        elif pos_w == 1:
            cw = None
        else:
            cw = {0: 1, 1: (int(pos_w) if isinstance(pos_w, float) and pos_w.is_integer() else pos_w)}

        model, _ = init_lr_model(
            device=device, class_weight=cw, max_iter=max_iter,
            solver=solver, random_state=random_state, C=C_val,
        )
        model.fit(X_tr, y_tr)
        y_prob = np.asarray(model.predict_proba(X_vl))[:, 1]
        if hparam_metric == "pr_auc":
            from sklearn.metrics import average_precision_score  # noqa: PLC0415
            score = float(average_precision_score(y_vl, y_prob))
        else:
            from sklearn.metrics import roc_auc_score  # noqa: PLC0415
            score = float(roc_auc_score(y_vl, y_prob))

        cw_label = str(pos_w) if pos_w != "balanced" else "balanced"
        mark = " ← best" if score > best_score else ""
        row = f"  {cw_label:<14}{C_val:<10.3g}{score:.4f}{mark}"
        if _has_tqdm:
            _tqdm.write(row)
        else:
            print(row)

        if score > best_score:
            best_score, best_cw, best_C = score, cw, float(C_val)

    cw_label = (
        "balanced" if best_cw == "balanced"
        else ("None" if best_cw is None
              else f"{{0:1, 1:{best_cw[1]}}}")
    )
    print(f"\n  → 最优：class_weight={cw_label}，C={best_C}，val_{hparam_metric}={best_score:.4f}")
    return best_cw, best_C, best_score


# ============================================================

# ============================================================

def evaluate_lr(
    model,
    X_s: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
    split_name: str = "",
    threshold: float = 0.5,
) -> dict:
    """Implementation details are documented by the public API and repository guide."""
























    X_feat = X_s[feature_cols] if isinstance(X_s, pd.DataFrame) else X_s
    y_prob = np.asarray(model.predict_proba(X_feat))[:, 1]
    y_true = np.asarray(y).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    auc      = float(roc_auc_score(y_true, y_prob))
    pr_auc   = float(average_precision_score(y_true, y_prob))
    accuracy = float((y_pred == y_true).mean())
    f1_mac   = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    pos_prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    pos_rec  = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    pos_f1   = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    report   = classification_report(
        y_true, y_pred, target_names=["负类(0)", "正类(1)"], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    coef_df = None
    if hasattr(model, "coef_"):
        coef_df = (
            pd.DataFrame({"特征": feature_cols, "系数": np.asarray(model.coef_).ravel()})
            .sort_values("系数", ascending=False)
            .reset_index(drop=True)
        )

    return {
        "split":                   split_name,
        "auc":                     auc,
        "pr_auc":                  pr_auc,
        "pos_precision":           pos_prec,
        "pos_recall":              pos_rec,
        "pos_f1":                  pos_f1,
        "accuracy":                accuracy,
        "f1_macro":                f1_mac,
        "chosen_threshold":        threshold,
        "classification_report":   report,
        "confusion_matrix":        cm,
        "n_pos":                   int(y_true.sum()),
        "n_neg":                   int(len(y_true) - y_true.sum()),
        "n_samples":               int(len(y_true)),
        "feature_cols":            feature_cols,
        "coef_df":                 coef_df,
        "probabilities":           y_prob.tolist(),
        "y_true":                  y_true.tolist(),
    }


# ============================================================

# ============================================================

def print_lr_report(results: dict, experiment_name: str = "") -> None:
    """Implementation details are documented by the public API and repository guide."""
    split = results.get("split", "")
    title = (
        f"  评估结果 - {experiment_name} / {split}"
        if experiment_name else f"  评估结果 - {split}"
    )

    thr = results.get("chosen_threshold", 0.5)
    print(f"\n{'=' * 60}")
    print(title)
    print(f"{'=' * 60}")
    print(f"\n分类报告（阈值 = {thr:.3f}）：")
    print(results["classification_report"])
    print(f"ROC-AUC            : {results['auc']:.4f}  （排序能力，阈值无关）")
    print(f"PR-AUC / Avg Prec  : {results['pr_auc']:.4f}  （正类稀少时更敏感）")
    print(f"正类 Precision     : {results['pos_precision']:.4f}")
    print(f"正类 Recall        : {results['pos_recall']:.4f}")
    print(f"正类 F1            : {results['pos_f1']:.4f}")
    print(f"Accuracy           : {results['accuracy']:.4f}")
    print(f"F1 (macro)         : {results['f1_macro']:.4f}")
    print(f"决策阈值           : {thr:.4f}")

    cm = results["confusion_matrix"]
    print(f"\n混淆矩阵：")
    print(f"               预测负类(0)   预测正类(1)")
    print(f"实际负类(0)      {cm[0][0]:>8,}   {cm[0][1]:>6,}")
    print(f"实际正类(1)        {cm[1][0]:>8,}   {cm[1][1]:>6,}")

    coef_df = results.get("coef_df")
    if coef_df is not None:
        print(f"\n特征系数（正值→更可能为正类，共 {len(coef_df)} 个特征）：")
        print(coef_df.to_string(index=False))


# ============================================================

# ============================================================

def save_results_json(
    results: dict,
    output_path: str,
    extra_metadata: dict | None = None,
) -> None:
    """Implementation details are documented by the public API and repository guide."""





    def _convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        if isinstance(obj, pd.Series):
            return obj.tolist()
        return str(obj)

    serializable: dict = {}
    for k, v in results.items():
        if k == "coef_df":
            serializable["coef"] = (
                v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else None
            )
        else:
            serializable[k] = v

    if extra_metadata:
        serializable.update(extra_metadata)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2, default=_convert)

    print(f"  结果已保存：{output_path}")


def save_sample_cases(
    output_dir: str,
    X_raw: "pd.DataFrame",
    y_true: "np.ndarray",
    probabilities: "list | np.ndarray",
    threshold: float,
    sample_indices: "list[int]",
) -> None:
    """Implementation details are documented by the public API and repository guide."""





    import pandas as pd
    if not sample_indices:
        return

    probs_arr = np.asarray(probabilities)
    y_arr     = np.asarray(y_true)

    rows = []
    for idx in sample_indices:
        if idx not in X_raw.index:
            print(f"[sample_cases] 警告：索引 {idx} 不在测试集中（共 {len(X_raw)} 条），跳过")
            continue
        row = X_raw.loc[idx].to_dict()
        row["sample_idx"]  = idx
        row["y_true"]      = int(y_arr[idx])
        row["probability"] = float(probs_arr[idx])
        row["y_pred"]      = int(probs_arr[idx] >= threshold)
        rows.append(row)

    if not rows:
        return

    df   = pd.DataFrame(rows)

    cols = ["sample_idx"] + [c for c in df.columns if c != "sample_idx"]
    df[cols].to_csv(os.path.join(output_dir, "sample_cases.csv"), index=False)
    print(f"[sample_cases] 已保存 {len(df)} 条样本至：{os.path.join(output_dir, 'sample_cases.csv')}")

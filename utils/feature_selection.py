"""Implementation details are documented by the public API and repository guide."""















import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression, LogisticRegression


# ============================================================

# ============================================================

def _compute_vif(X: pd.DataFrame, col: str) -> float:
    """Implementation details are documented by the public API and repository guide."""





    other_cols = [c for c in X.columns if c != col]
    if not other_cols:
        return 1.0

    reg = LinearRegression()
    reg.fit(X[other_cols], X[col])

    r2 = min(reg.score(X[other_cols], X[col]), 1.0 - 1e-10)
    return 1.0 / (1.0 - r2)


# ============================================================

# ============================================================

def _correlation_filter(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""



    feature_cols = X.columns.tolist()

    target_corr = X.corrwith(y.astype(np.float64)).abs()
    corr_matrix = X.corr().abs()

    to_drop: set[str] = set()
    for i in range(len(feature_cols)):
        if feature_cols[i] in to_drop:
            continue
        for j in range(i + 1, len(feature_cols)):
            if feature_cols[j] in to_drop:
                continue
            if corr_matrix.loc[feature_cols[i], feature_cols[j]] > threshold:

                if target_corr[feature_cols[i]] >= target_corr[feature_cols[j]]:
                    to_drop.add(feature_cols[j])
                else:
                    to_drop.add(feature_cols[i])
                    break

    kept = [c for c in feature_cols if c not in to_drop]
    if to_drop:
        print(f"\n[步骤1 相关性过滤] 阈值 {threshold}，剔除 {len(to_drop)} 个：{sorted(to_drop)}")
    else:
        print(f"\n[步骤1 相关性过滤] 阈值 {threshold}，无特征被剔除")
    print(f"  剩余 {len(kept)} 个特征")
    return kept


# ============================================================

# ============================================================

def _univariate_filter(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
    random_state: int,
) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""





    feature_cols = X.columns.tolist()
    mi_scores = mutual_info_classif(X, y, random_state=random_state)

    kept, dropped = [], []
    for col, mi in zip(feature_cols, mi_scores):
        if mi >= threshold:
            kept.append(col)
        else:
            dropped.append((col, mi))

    if dropped:
        print(f"\n[步骤2 显著性过滤] MI 阈值 {threshold}，剔除 {len(dropped)} 个：")
        for col, mi in dropped:
            print(f"  {col}（MI={mi:.4f}）")
    else:
        print(f"\n[步骤2 显著性过滤] MI 阈值 {threshold}，无特征被剔除")
    print(f"  剩余 {len(kept)} 个特征")
    return kept


# ============================================================

# ============================================================

def _vif_filter(
    X: pd.DataFrame,
    threshold: float,
    protected: set[str] | None = None,
) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""










    protected = protected or set()
    remaining = X.columns.tolist()
    X_work = X.copy()

    round_num = 0
    while True:

        candidates = [c for c in remaining if c not in protected]
        if not candidates:
            break
        vif_values = {col: _compute_vif(X_work, col) for col in candidates}
        max_col = max(vif_values, key=lambda c: vif_values[c])
        max_vif = vif_values[max_col]

        if max_vif <= threshold:
            break

        round_num += 1
        print(f"  [第{round_num}轮] 剔除 '{max_col}'（VIF={max_vif:.2f} > {threshold}）")
        remaining.remove(max_col)
        X_work = X_work.drop(columns=[max_col])

        if len(remaining) <= 1:
            break

    if round_num == 0:
        print(f"\n[步骤3 VIF 过滤] 阈值 {threshold}，所有特征满足要求，无特征被剔除")
    else:
        print(f"[步骤3 VIF 过滤] 阈值 {threshold}，共剔除 {round_num} 个，剩余 {len(remaining)} 个")
    return remaining


# ============================================================

# ============================================================

def _direct_llm_l1_filter(
    X: pd.DataFrame,
    y: pd.Series,
    C: float,
    random_state: int,
    class_weight="balanced",
) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""











    model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=C,
        class_weight=class_weight,
        max_iter=1000,
        random_state=random_state,
    )
    model.fit(X, y)

    feature_cols = X.columns.tolist()
    coefs = np.abs(model.coef_[0])
    kept = [col for col, coef in zip(feature_cols, coefs) if coef > 0]
    dropped = [col for col, coef in zip(feature_cols, coefs) if coef == 0]

    if dropped:
        print(f"\n[步骤4 L1 精筛] C={C}，系数为零，剔除 {len(dropped)} 个：{dropped}")
    else:
        print(f"\n[步骤4 L1 精筛] C={C}，所有特征系数非零，无特征被剔除")
    print(f"  剩余 {len(kept)} 个特征")
    return kept


# ============================================================

# ============================================================

def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    corr_threshold: float = 0.85,
    mi_threshold: float = 0.005,
    vif_threshold: float = 10.0,
    l1_C: float = 0.1,
    random_state: int = 42,
    l1_class_weight="balanced",
) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""



























    print("\n" + "=" * 55)
    print("  自动特征选择（五步流程）")
    print("=" * 55)
    feature_cols = X.columns.tolist()


    seen: set = set()
    dedup: list = []
    for c in feature_cols:
        if c in seen:
            print(f"  [警告] 跳过重复列名：'{c}'")
        else:
            seen.add(c)
            dedup.append(c)
    feature_cols = dedup
    X = X[feature_cols]
    print(f"初始候选特征：{len(feature_cols)} 个")



    zero_var = [c for c in feature_cols if float(X[c].std()) == 0.0]
    if zero_var:
        print(f"\n[步骤0 零方差剔除] 剔除 {len(zero_var)} 个：{zero_var}")
        feature_cols = [c for c in feature_cols if c not in zero_var]
    else:
        print("\n[步骤0 零方差剔除] 无常量特征")
    X = X[feature_cols]


    feature_cols = _correlation_filter(X, y, corr_threshold)
    X = X[feature_cols]


    feature_cols = _univariate_filter(X, y, mi_threshold, random_state)
    X = X[feature_cols]


    print(f"\n[步骤3 VIF 过滤] 阈值 {vif_threshold}，开始迭代...")
    feature_cols = _vif_filter(X, vif_threshold)
    X = X[feature_cols]


    feature_cols = _direct_llm_l1_filter(X, y, l1_C, random_state, l1_class_weight)

    print(f"\n最终入模特征（{len(feature_cols)} 个）：{feature_cols}")
    print("=" * 55)
    return feature_cols

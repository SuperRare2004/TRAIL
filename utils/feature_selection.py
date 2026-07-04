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
        print(f"\n[Step 1: correlation] threshold={threshold}; removed {len(to_drop)}: {sorted(to_drop)}")
    else:
        print(f"\n[Step 1: correlation] threshold={threshold}; no features removed")
    print(f"  Remaining features: {len(kept)}")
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
        print(f"\n[Step 2: significance] MI threshold={threshold}; removed {len(dropped)}:")
        for col, mi in dropped:
            print(f"  {col}（MI={mi:.4f}）")
    else:
        print(f"\n[Step 2: significance] MI threshold={threshold}; no features removed")
    print(f"  Remaining features: {len(kept)}")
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
        print(f"  [Round {round_num}] Removed '{max_col}' (VIF={max_vif:.2f} > {threshold})")
        remaining.remove(max_col)
        X_work = X_work.drop(columns=[max_col])

        if len(remaining) <= 1:
            break

    if round_num == 0:
        print(f"\n[Step 3: VIF] threshold={threshold}; all features satisfy the criterion")
    else:
        print(f"[Step 3: VIF] threshold={threshold}; removed {round_num}, remaining {len(remaining)}")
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
        print(f"\n[Step 4: L1] C={C}; removed {len(dropped)} zero-coefficient features: {dropped}")
    else:
        print(f"\n[Step 4: L1] C={C}; all coefficients are nonzero")
    print(f"  Remaining features: {len(kept)}")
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
    print("  Automatic feature selection (five-step workflow)")
    print("=" * 55)
    feature_cols = X.columns.tolist()

    seen: set = set()
    dedup: list = []
    for c in feature_cols:
        if c in seen:
            print(f"  [Warning] Skipping duplicate column name: '{c}'")
        else:
            seen.add(c)
            dedup.append(c)
    feature_cols = dedup
    X = X[feature_cols]
    print(f"Initial candidate features: {len(feature_cols)}")

    zero_var = [c for c in feature_cols if float(X[c].std()) == 0.0]
    if zero_var:
        print(f"\n[Step 0: zero variance] Removed {len(zero_var)}: {zero_var}")
        feature_cols = [c for c in feature_cols if c not in zero_var]
    else:
        print("\n[Step 0: zero variance] No constant features")
    X = X[feature_cols]

    feature_cols = _correlation_filter(X, y, corr_threshold)
    X = X[feature_cols]

    feature_cols = _univariate_filter(X, y, mi_threshold, random_state)
    X = X[feature_cols]

    print(f"\n[Step 3: VIF] threshold={vif_threshold}; starting iterations...")
    feature_cols = _vif_filter(X, vif_threshold)
    X = X[feature_cols]

    feature_cols = _direct_llm_l1_filter(X, y, l1_C, random_state, l1_class_weight)

    print(f"\nFinal model features ({len(feature_cols)}): {feature_cols}")
    print("=" * 55)
    return feature_cols

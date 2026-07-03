"""
utils/feature_selection.py —— 自动特征选择（五步流程）
========================================================

对外暴露唯一入口 select_features()，在其内部按顺序执行：

  步骤 0：零方差剔除     —— 常量列，对模型无任何信息量
  步骤 1：相关性过滤     —— 剔除高度冗余的特征对（保留与 y 相关性更高的）
  步骤 2：显著性过滤     —— 互信息（MI）< 阈值，说明与目标几乎无依赖关系
  步骤 3：VIF 过滤       —— 方差膨胀因子，消除多重共线性
  步骤 4：L1 正则化精筛  —— 模型驱动，系数被压缩为 0 的特征直接剔除

重要：调用前请确保 X 已完成 StandardScaler 标准化。
      步骤 2 的互信息和步骤 4 的 L1 均需标准化数据以保证正确性。
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression, LogisticRegression


# ============================================================
# 内部辅助：VIF 计算
# ============================================================

def _compute_vif(X: pd.DataFrame, col: str) -> float:
    """
    计算单个特征的 VIF（方差膨胀因子）。

    VIF = 1 / (1 - R²)，R² 为用其余所有特征对该特征做线性回归的决定系数。
    VIF 越高，说明该特征与其他特征的共线性越严重（VIF > 10 通常视为严重）。
    """
    other_cols = [c for c in X.columns if c != col]
    if not other_cols:
        return 1.0  # 只剩一个特征时 VIF 定义为 1

    reg = LinearRegression()
    reg.fit(X[other_cols], X[col])
    # 防止数值精度导致 r2 略超 1.0
    r2 = min(reg.score(X[other_cols], X[col]), 1.0 - 1e-10)
    return 1.0 / (1.0 - r2)


# ============================================================
# 步骤 1：特征间相关性过滤
# ============================================================

def _step1_correlation_filter(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
) -> list[str]:
    """
    对每一对 |Pearson r| > threshold 的特征，保留与 y 相关性更高的那个，剔除另一个。
    主要用于处理 _total/_day/_shift 等同指标不同粒度的冗余特征。
    """
    feature_cols = X.columns.tolist()
    # 计算各特征与目标变量的相关性（绝对值，越高越重要）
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
                # 保留与目标相关性更高的特征，剔除另一个
                if target_corr[feature_cols[i]] >= target_corr[feature_cols[j]]:
                    to_drop.add(feature_cols[j])
                else:
                    to_drop.add(feature_cols[i])
                    break  # feature_cols[i] 已被标记剔除，跳出内层循环

    kept = [c for c in feature_cols if c not in to_drop]
    if to_drop:
        print(f"\n[步骤1 相关性过滤] 阈值 {threshold}，剔除 {len(to_drop)} 个：{sorted(to_drop)}")
    else:
        print(f"\n[步骤1 相关性过滤] 阈值 {threshold}，无特征被剔除")
    print(f"  剩余 {len(kept)} 个特征")
    return kept


# ============================================================
# 步骤 2：单变量显著性过滤（互信息）
# ============================================================

def _step2_univariate_filter(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
    random_state: int,
) -> list[str]:
    """
    计算每个特征与目标变量的互信息（MI），剔除 MI < threshold 的特征。

    互信息衡量非线性统计依赖性，值为 0 表示特征与目标完全独立。
    标准化后特征量纲统一，MI 的 KNN 距离计算更加可靠。
    """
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
# 步骤 3：VIF 过滤
# ============================================================

def _step3_vif_filter(
    X: pd.DataFrame,
    threshold: float,
    protected: set[str] | None = None,
) -> list[str]:
    """
    迭代剔除 VIF 最高的特征，直到所有【非保护】特征 VIF ≤ threshold。

    每轮只剔除一个（VIF 最大的），然后重新计算剩余特征的 VIF，
    因为剔除一个特征会改变其他特征的 VIF。

    protected：永不删除的列集合（如 protect_base 模式下的 F_base）。保护列
    仍参与每一列 VIF 的回归（作为共线性来源），但自身不会被剔除；停止条件改为
    “所有非保护列 VIF ≤ threshold”。VIF 是多元共线性度量（用其余全部列回归该列的
    R²），因此能识别“某列 ≈ 多个其他列的线性组合”这类成对相关看不出的共线性。
    """
    protected = protected or set()
    remaining = X.columns.tolist()
    X_work = X.copy()

    round_num = 0
    while True:
        # 只在“非保护”列中挑选 VIF 最大的候选删除；保护列照常参与回归但不被删
        candidates = [c for c in remaining if c not in protected]
        if not candidates:
            break
        vif_values = {col: _compute_vif(X_work, col) for col in candidates}
        max_col = max(vif_values, key=lambda c: vif_values[c])
        max_vif = vif_values[max_col]

        if max_vif <= threshold:
            break  # 所有非保护特征均满足要求

        round_num += 1
        print(f"  [第{round_num}轮] 剔除 '{max_col}'（VIF={max_vif:.2f} > {threshold}）")
        remaining.remove(max_col)
        X_work = X_work.drop(columns=[max_col])

        if len(remaining) <= 1:
            break  # 只剩一个特征则停止

    if round_num == 0:
        print(f"\n[步骤3 VIF 过滤] 阈值 {threshold}，所有特征满足要求，无特征被剔除")
    else:
        print(f"[步骤3 VIF 过滤] 阈值 {threshold}，共剔除 {round_num} 个，剩余 {len(remaining)} 个")
    return remaining


# ============================================================
# 步骤 4：L1 正则化精筛
# ============================================================

def _step4_l1_filter(
    X: pd.DataFrame,
    y: pd.Series,
    C: float,
    random_state: int,
    class_weight="balanced",
) -> list[str]:
    """
    用 L1 正则化逻辑回归拟合，保留系数非零的特征。

    L1 正则化会将不重要特征的系数压缩到 0，相当于内置特征选择。
    C 越小，正则化越强，被剔除的特征越多。

    class_weight 建议与最终模型保持一致，避免特征筛选目标与训练目标不一致。
    默认 "balanced" 以保证在不平衡数据下不过早剔除正类相关特征。

    重要：此步骤必须在 StandardScaler 之后执行，否则不同量纲的特征
    系数不可比，导致正则化效果失准。
    """
    model = LogisticRegression(
        penalty="l1",
        solver="liblinear",   # liblinear 是唯一原生支持 L1 的求解器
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
# 对外入口：select_features()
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
    """
    自动特征选择，五步流程。

    注意：调用前请确保 X 已完成 StandardScaler 标准化（步骤2 互信息和
    步骤4 L1 均需标准化数据以保证正确性）。

      步骤 0：零方差剔除     —— 常量列，标准化后方差依然为 0
      步骤 1：相关性过滤     —— |Pearson r| > corr_threshold 的冗余特征对
      步骤 2：显著性过滤     —— 互信息 < mi_threshold，与目标几乎无关
      步骤 3：VIF 过滤       —— VIF > vif_threshold，存在严重多重共线性
      步骤 4：L1 正则化精筛  —— L1 系数为零，模型认为该特征无贡献

    参数
    ----
    X              : 已标准化的特征矩阵（DataFrame，保留列名）。
    y              : 目标变量（Series）。
    corr_threshold : 步骤1 特征对相关性阈值，默认 0.85。
    mi_threshold   : 步骤2 互信息阈值，默认 0.005。
    vif_threshold  : 步骤3 VIF 阈值，默认 10.0。
    l1_C              : 步骤4 L1 正则化强度倒数，越小越稀疏，默认 0.1。
    random_state      : 随机种子（影响步骤2 MI 估计和步骤4 LR 求解）。
    l1_class_weight   : 步骤4 L1 LR 的 class_weight，建议与最终模型保持一致，
                        默认 "balanced"。可传 None 或 {0:1, 1:N}。

    返回
    ----
    最终入模特征列表（字符串列表）。
    """
    print("\n" + "=" * 55)
    print("  自动特征选择（五步流程）")
    print("=" * 55)
    feature_cols = X.columns.tolist()

    # LLM 偶尔提出与已有列同名的特征，concat 后会产生重复列名；在此统一去重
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

    # ---------- 步骤 0：零方差剔除 ----------
    # float() 强制转为标量，防止 cuML/pandas 在某些后端返回 Series 导致 bool 判断歧义
    zero_var = [c for c in feature_cols if float(X[c].std()) == 0.0]
    if zero_var:
        print(f"\n[步骤0 零方差剔除] 剔除 {len(zero_var)} 个：{zero_var}")
        feature_cols = [c for c in feature_cols if c not in zero_var]
    else:
        print("\n[步骤0 零方差剔除] 无常量特征")
    X = X[feature_cols]

    # ---------- 步骤 1：特征间相关性过滤 ----------
    feature_cols = _step1_correlation_filter(X, y, corr_threshold)
    X = X[feature_cols]

    # ---------- 步骤 2：单变量显著性过滤（互信息） ----------
    feature_cols = _step2_univariate_filter(X, y, mi_threshold, random_state)
    X = X[feature_cols]

    # ---------- 步骤 3：VIF 过滤 ----------
    print(f"\n[步骤3 VIF 过滤] 阈值 {vif_threshold}，开始迭代...")
    feature_cols = _step3_vif_filter(X, vif_threshold)
    X = X[feature_cols]

    # ---------- 步骤 4：L1 正则化精筛 ----------
    feature_cols = _step4_l1_filter(X, y, l1_C, random_state, l1_class_weight)

    print(f"\n最终入模特征（{len(feature_cols)} 个）：{feature_cols}")
    print("=" * 55)
    return feature_cols

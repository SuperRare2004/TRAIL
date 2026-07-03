"""
utils/sampling.py —— 训练集过采样（数据层面处理类别不平衡）
============================================================

过采样规则
----------
· 只对训练集调用，验证集和测试集绝对不允许过采样
· 在特征选择完成后、模型训练前调用
· 特征选择始终在原始训练集上做（避免合成样本污染 MI / 相关性统计）

对外接口
--------
apply_oversampling(X_train, y_train, method, ...)
    method='none'             → 直接返回原始数据（默认，无任何改变）
    method='smote'            → SMOTE（随机插值合成少数类样本）
    method='borderline_smote' → Borderline-SMOTE（仅对边界样本插值）
    method='adasyn'           → ADASYN（自适应合成，难分类区域多生成）
    method='random'           → 简单随机过采样（重复少数类样本）
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_oversampling(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str = "none",
    random_state: int = 42,
    k_neighbors: int = 5,
    sampling_strategy: str | float = "auto",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    对训练集应用过采样，返回增强后的 (X, y)。

    Parameters
    ----------
    X_train           : 标准化后的训练集（仅含模型实际使用的特征列）
    y_train           : 训练集标签
    method            : 过采样方法（none / smote / borderline_smote / adasyn / random）
    random_state      : 随机种子（与 split.random_state 保持一致可提高可复现性）
    k_neighbors       : SMOTE / BorderlineSMOTE / ADASYN 的邻居数；
                        实际值取 min(k_neighbors, n_minority - 1)，避免少数类样本不足
    sampling_strategy : 目标采样比例：
                        "auto" → 将少数类上采样至多数类数量（1:1）；
                        float  → 少数类 / 多数类的目标比例（如 0.5 表示 1:2）

    Returns
    -------
    X_res : pd.DataFrame，列名与 X_train 相同，行数 ≥ len(X_train)
    y_res : pd.Series，与 X_res 行对齐
    """
    if method in (None, "none", ""):
        return X_train, y_train

    cols   = X_train.columns.tolist()
    X_np   = X_train.values.astype(np.float32)
    y_np   = np.asarray(y_train, dtype=np.int32).ravel()

    n_minority = int((y_np == 1).sum())
    n_majority = int((y_np == 0).sum())
    if n_minority == 0:
        print("[过采样] 正类样本数为 0，跳过过采样。")
        return X_train, y_train

    print(
        f"[过采样] 方法={method}，采样前：正类={n_minority}，"
        f"负类={n_majority}，比例={n_minority / len(y_np):.3f}"
    )

    try:
        from imblearn.over_sampling import (  # noqa: PLC0415
            ADASYN,
            BorderlineSMOTE,
            RandomOverSampler,
            SMOTE,
        )
    except ImportError as exc:
        raise ImportError(
            "过采样依赖 imbalanced-learn，请安装：pip install imbalanced-learn"
        ) from exc

    # k_neighbors 不能 ≥ 少数类样本数，否则 SMOTE 无法运行
    safe_k = min(k_neighbors, max(1, n_minority - 1))

    try:
        if method == "smote":
            sampler = SMOTE(
                k_neighbors=safe_k,
                sampling_strategy=sampling_strategy,
                random_state=random_state,
            )
        elif method == "borderline_smote":
            sampler = BorderlineSMOTE(
                k_neighbors=safe_k,
                sampling_strategy=sampling_strategy,
                random_state=random_state,
            )
        elif method == "adasyn":
            sampler = ADASYN(
                n_neighbors=safe_k,
                sampling_strategy=sampling_strategy,
                random_state=random_state,
            )
        elif method == "random":
            sampler = RandomOverSampler(
                sampling_strategy=sampling_strategy,
                random_state=random_state,
            )
        else:
            raise ValueError(
                f"未知过采样方法：{method!r}。"
                "可选：none, smote, borderline_smote, adasyn, random"
            )

        X_res_np, y_res_np = sampler.fit_resample(X_np, y_np)
    except Exception as exc:  # noqa: BLE001
        print(f"  [警告] 过采样失败（{exc}），跳过过采样，使用原始训练集。")
        return X_train, y_train

    n_pos_new = int((y_res_np == 1).sum())
    n_new     = len(y_res_np)
    print(
        f"[过采样] 采样后：总数={n_new}，正类={n_pos_new}，"
        f"负类={n_new - n_pos_new}，比例={n_pos_new / n_new:.3f}"
    )

    X_res = pd.DataFrame(X_res_np, columns=cols)
    y_res = pd.Series(y_res_np.astype(y_train.dtype), name=y_train.name)
    return X_res, y_res

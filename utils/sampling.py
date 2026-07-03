"""Implementation details are documented by the public API and repository guide."""



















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
    """Implementation details are documented by the public API and repository guide."""



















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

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
        print("[Oversampling] Positive-class count is zero; skipping oversampling.")
        return X_train, y_train

    print(
        f"[Oversampling] method={method}, before sampling: positive={n_minority}, "
        f"negative={n_majority}, ratio={n_minority / len(y_np):.3f}"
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
            "Oversampling requires imbalanced-learn; run: pip install imbalanced-learn"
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
                f"Unknown oversampling method: {method!r}. "
                "Options: none, smote, borderline_smote, adasyn, random"
            )

        X_res_np, y_res_np = sampler.fit_resample(X_np, y_np)
    except Exception as exc:  # noqa: BLE001
        print(f"  [Warning] Oversampling failed ({exc}); using the original training set.")
        return X_train, y_train

    n_pos_new = int((y_res_np == 1).sum())
    n_new     = len(y_res_np)
    print(
        f"[Oversampling] after sampling: total={n_new}, positive={n_pos_new}, "
        f"negative={n_new - n_pos_new}, ratio={n_pos_new / n_new:.3f}"
    )

    X_res = pd.DataFrame(X_res_np, columns=cols)
    y_res = pd.Series(y_res_np.astype(y_train.dtype), name=y_train.name)
    return X_res, y_res

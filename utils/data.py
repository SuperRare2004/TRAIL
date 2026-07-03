"""Implementation details are documented by the public API and repository guide."""
























from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================

# ============================================================

@dataclass
class DataSplit:
    """Implementation details are documented by the public API and repository guide."""





    X_train_raw:    pd.DataFrame
    X_val_raw:      pd.DataFrame
    X_test_raw:     pd.DataFrame
    y_train:        pd.Series
    y_val:          pd.Series
    y_test:         pd.Series
    available_cols: list[str]
    n_total:        int
    target_col:     str


# ============================================================

# ============================================================

def load_meta(data_dir: str) -> tuple[list[str], str]:
    """Implementation details are documented by the public API and repository guide."""



    path = os.path.join(data_dir, "columns.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"未找到 columns.json，期望路径：{os.path.abspath(path)}")
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if "feature_cols" not in meta or "target_col" not in meta:
        raise KeyError("columns.json 必须包含 'feature_cols' 和 'target_col' 字段")
    return meta["feature_cols"], meta["target_col"]


def load_description(
    data_dir: str,
) -> tuple[dict[str, str], list[str], dict[str, str], dict]:
    """Implementation details are documented by the public API and repository guide."""






















    description_path = os.path.join(data_dir, "description.json")
    rag_path = os.path.join(data_dir, "rag.json")

    if not os.path.isfile(description_path):
        raise FileNotFoundError(f"未找到 description.json，期望路径：{os.path.abspath(description_path)}")
    if not os.path.isfile(rag_path):
        raise FileNotFoundError(f"未找到 rag.json，期望路径：{os.path.abspath(rag_path)}")

    with open(description_path, "r", encoding="utf-8") as f:
        description = json.load(f)
    with open(rag_path, "r", encoding="utf-8") as f:
        rag = json.load(f)

    for key in ("field_descriptions", "labels"):
        if key not in description:
            raise KeyError(f"description.json 必须包含 '{key}' 字段")
    for key in ("domain_knowledge", "rag_config"):
        if key not in rag:
            raise KeyError(f"rag.json 必须包含 '{key}' 字段")

    return (
        description["field_descriptions"],
        rag["domain_knowledge"],
        description["labels"],
        rag["rag_config"],
    )


# ============================================================

# ============================================================

def _find_csv_files(data_dir: str) -> list[str]:
    """Implementation details are documented by the public API and repository guide."""
    files: list[str] = []
    for root, dirs, filenames in os.walk(data_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fn in filenames:
            if fn.lower().endswith(".csv"):
                files.append(os.path.join(root, fn))
    if not files:
        raise FileNotFoundError(f"未找到 CSV 文件，检索路径：{os.path.abspath(data_dir)}")
    return sorted(files)


def _load_raw_csv(
    files: list[str],
    candidate_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Implementation details are documented by the public API and repository guide."""



    schema_cols = set(pd.read_csv(files[0], nrows=0).columns)
    if target_col not in schema_cols:
        raise ValueError(f"目标变量 '{target_col}' 不在 CSV 列中")

    missing = [c for c in candidate_cols if c not in schema_cols]
    if missing:
        raise ValueError(
            f"columns.json 中声明的特征列在 CSV 中不存在：{missing}\n"
            f"  请确认 CSV 数据已完成全部预处理（编码、衍生列等）后再运行。\n"
            f"  CSV 实际列：{sorted(schema_cols)}"
        )
    read_cols = candidate_cols

    print(f"找到 {len(files)} 个 CSV 文件，正在加载...")
    dfs = [pd.read_csv(f, usecols=read_cols + [target_col]) for f in files]
    df  = pd.concat(dfs, ignore_index=True)

    print(f"加载完成：{len(df):,} 行，{len(read_cols)} 个特征列")
    return df, read_cols


# ============================================================

# ============================================================

def load_and_split(
    data_dir: str,
    total_n: int = 6000,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_state: int = 42,
    cache_path: str | None = None,
) -> DataSplit:
    """Implementation details are documented by the public API and repository guide."""




















    val_n   = round(total_n * val_ratio)
    test_n  = round(total_n * test_ratio)
    train_n = total_n - val_n - test_n
    print(f"数据划分：total_n={total_n}，val={val_ratio:.0%}({val_n})，"
          f"test={test_ratio:.0%}({test_n})，train={1-val_ratio-test_ratio:.0%}({train_n})")
    if cache_path and os.path.isfile(cache_path):
        try:
            print(f"[cache] 从缓存加载 DataSplit：{cache_path}")
            with open(cache_path, "rb") as _f:
                return pickle.load(_f)
        except Exception as e:
            print(f"[cache] 加载失败（{e}），回退到直接读取 CSV")

    candidate_cols, target_col = load_meta(data_dir)
    files = _find_csv_files(data_dir)
    df_raw, available_cols = _load_raw_csv(files, candidate_cols, target_col)

    X_all   = df_raw[available_cols].astype(np.float32)
    y_all   = df_raw[target_col].astype(int)
    n_total = len(df_raw)
    del df_raw

    if val_n + test_n >= n_total:
        raise ValueError(
            f"val_n={val_n:,} + test_n={test_n:,} >= 全量数据 {n_total:,}，请减小 val_n 或 test_n"
        )


    X_pool_A, X_val_raw, y_pool_A, y_val = train_test_split(
        X_all, y_all, test_size=val_n, random_state=random_state, stratify=y_all,
    )
    del X_all, y_all
    X_pool_A  = X_pool_A.reset_index(drop=True)
    y_pool_A  = y_pool_A.reset_index(drop=True)
    X_val_raw = X_val_raw.reset_index(drop=True)
    y_val     = y_val.reset_index(drop=True)
    print(f"验证集（固定）：{val_n:,} 条（random_state={random_state}，分层抽样）")


    X_pool_B, X_test_raw, y_pool_B, y_test = train_test_split(
        X_pool_A, y_pool_A, test_size=test_n, random_state=random_state + 1, stratify=y_pool_A,
    )
    del X_pool_A, y_pool_A
    X_pool_B   = X_pool_B.reset_index(drop=True)
    y_pool_B   = y_pool_B.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)
    y_test     = y_test.reset_index(drop=True)
    print(f"测试集（固定）：{test_n:,} 条（random_state={random_state + 1}，分层抽样）")


    pool_size = len(X_pool_B)
    perm      = np.random.default_rng(random_state + 2).permutation(pool_size)

    if train_n <= 0 or train_n >= pool_size:
        sel = perm
        print(f"训练集（全量剩余）：{pool_size:,} 条")
    else:
        sel = perm[:train_n]
        print(f"训练集：{train_n:,} 条（从 {pool_size:,} 条池中取前 {train_n:,}，嵌套保证）")

    X_train_raw = X_pool_B.iloc[sel].reset_index(drop=True)
    y_train     = y_pool_B.iloc[sel].reset_index(drop=True)
    del X_pool_B, y_pool_B

    result = DataSplit(
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        available_cols=available_cols,
        n_total=n_total,
        target_col=target_col,
    )

    if cache_path:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            with open(cache_path, "wb") as _f:
                pickle.dump(result, _f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[cache] DataSplit 已保存至：{cache_path}")
        except Exception as e:
            print(f"[cache] 保存失败（{e}），继续使用内存中的数据")

    return result


# ============================================================

# ============================================================

def print_split_info(split: DataSplit, labels: dict[str, str] | None = None) -> None:
    """Implementation details are documented by the public API and repository guide."""
    pos_lbl = (labels or {}).get("positive", "正类")
    neg_lbl = (labels or {}).get("negative", "负类")

    def _dist(y: pd.Series) -> str:
        pos = int(y.sum())
        neg = len(y) - pos
        return (
            f"{len(y):,} 条  "
            f"{pos_lbl}={pos:,}({pos/len(y):.1%})  "
            f"{neg_lbl}={neg:,}({neg/len(y):.1%})"
        )

    print(f"\n数据划分摘要（总计 {split.n_total:,} 条，特征 {len(split.available_cols)} 个）：")
    print(f"  训练集  {_dist(split.y_train)}")
    print(f"  验证集  {_dist(split.y_val)}")
    print(f"  测试集  {_dist(split.y_test)}")

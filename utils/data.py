"""
utils/data.py —— 统一数据加载与三划分
========================================

所有四步实验共用同一份数据准备逻辑。
数据在进入此模块之前已完成全部预处理（编码、衍生列等），
本模块只负责：加载 → 缺失值填充 → 三划分。

目录结构约定（data_dir 示例：data/example）
-----------------------------------------
  data_dir/
    columns.json    — {"feature_cols": [...], "target_col": "..."}
    description.json — {"labels": {...}, "field_descriptions": {...}}
    rag.json        — {"domain_knowledge": [...], "rag_config": {...}}
    *.csv           — 数据文件（可多级子目录，递归扫描）

对外接口
--------
DataSplit          : 三划分结果容器（dataclass）
load_meta()        : 从 columns.json 读取 feature_cols / target_col
load_description() : 从 description.json + rag.json 读取 Prompt/RAG 元数据
load_and_split()   : 加载 + 缺失值填充 + 三划分
print_split_info() : 打印划分摘要
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# DataSplit：三划分结果容器
# ============================================================

@dataclass
class DataSplit:
    """
    存放 train / val / test 三划分结果。

    X_*_raw 为原始数值列（尚未标准化）；
    标准化由各实验主文件自行处理，以便灵活控制新特征的缩放方式。
    """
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
# 元数据读取接口
# ============================================================

def load_meta(data_dir: str) -> tuple[list[str], str]:
    """
    从 data_dir/columns.json 读取特征列和目标列。
    返回 (feature_cols, target_col)。
    """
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
    """
    从 data_dir/description.json 读取字段说明和标签描述，
    从 data_dir/rag.json 读取领域知识和 RAG 配置。
    返回 (field_descriptions, domain_knowledge, labels, rag_config)。

    必须包含的顶级键
    ----------------
    field_descriptions : {列名: 字段说明} 字典，用于 LLM Prompt 中的特征描述。
    labels             : 目标变量的业务语义描述字典。
        positive       : 目标变量=1 的含义（如 "accept"）
        negative       : 目标变量=0 的含义（如 "reject"）
        record_unit    : 数据记录单位（如 "dispatch record"）
        task_context   : step4 LLM 角色/任务描述文本
        domain_context : 业务领域描述，用于 feature_skill 提示
        feature_hints  : 特征工程优先方向提示，用于 feature_skill 提示

    rag.json 必须包含的顶级键
    ------------------------
    domain_knowledge : 领域知识文本列表，加入 RAG 检索池。
    rag_config : RAG 配置字典，包含 key_features / buckets / categoricals /
                 interactions 四个子节点，驱动 KnowledgeBase.build() 的
                 数据集专有逻辑。
    """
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
# 内部辅助：CSV 文件扫描 + 加载
# ============================================================

def _find_csv_files(data_dir: str) -> list[str]:
    """递归扫描 data_dir 下所有 CSV 文件（忽略隐藏目录）。"""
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
    """
    读取 CSV 文件列表，与 candidate_cols 求交（以数据实际存在的列为准）。
    返回 (合并 DataFrame，实际可用特征列列表)。
    """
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
# 核心接口：load_and_split()
# ============================================================

def load_and_split(
    data_dir: str,
    total_n: int = 6000,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_state: int = 42,
    cache_path: str | None = None,
) -> DataSplit:
    """
    一体化完成：加载 → 缺失值填充 → 三划分。

    特征列和目标列从 data_dir/columns.json 自动读取；
    数据文件递归扫描 data_dir 下所有 *.csv。
    传入的 CSV 数据应已完成全部预处理（编码、衍生列等）。

    无泄露保证
    ----------
    · 缺失值填充值（均值/中位数）：仅从训练集计算，再应用到 val / test；
    · StandardScaler 由各实验主文件在切分后自行 fit，不在此处做；
    · 超参搜索和阈值搜索均在验证集上进行，测试集全程不可见。

    三划分策略
    ----------
    · 按 val_ratio / test_ratio 比例从 total_n 条样本中计算三划分大小；
      train_n = total_n - val_n - test_n（嵌套保证）。
    · 验证集：最先从全量数据用 random_state 做分层抽样，取 val_n 条；
    · 测试集：从剩余数据以 random_state+1 为种子分层抽样，取 test_n 条；
    · 训练集：从再剩余数据以 random_state+2 打乱后取前 train_n 条。
    """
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

    # ── 1. 固定验证集 ────────────────────────────────────────────
    X_pool_A, X_val_raw, y_pool_A, y_val = train_test_split(
        X_all, y_all, test_size=val_n, random_state=random_state, stratify=y_all,
    )
    del X_all, y_all
    X_pool_A  = X_pool_A.reset_index(drop=True)
    y_pool_A  = y_pool_A.reset_index(drop=True)
    X_val_raw = X_val_raw.reset_index(drop=True)
    y_val     = y_val.reset_index(drop=True)
    print(f"验证集（固定）：{val_n:,} 条（random_state={random_state}，分层抽样）")

    # ── 2. 固定测试集 ────────────────────────────────────────────
    X_pool_B, X_test_raw, y_pool_B, y_test = train_test_split(
        X_pool_A, y_pool_A, test_size=test_n, random_state=random_state + 1, stratify=y_pool_A,
    )
    del X_pool_A, y_pool_A
    X_pool_B   = X_pool_B.reset_index(drop=True)
    y_pool_B   = y_pool_B.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)
    y_test     = y_test.reset_index(drop=True)
    print(f"测试集（固定）：{test_n:,} 条（random_state={random_state + 1}，分层抽样）")

    # ── 3. 训练集（嵌套保证）────────────────────────────────────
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
# 辅助：打印划分摘要
# ============================================================

def print_split_info(split: DataSplit, labels: dict[str, str] | None = None) -> None:
    """打印三划分的样本量与正负比例。"""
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

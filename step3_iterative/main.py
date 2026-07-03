"""
step3_iterative/main.py —— 实验三：LLM 迭代特征构建 + 逻辑回归（双层循环）
============================================================================

实验设计
--------
在实验一的基线特征集 F_base 基础上，通过 **双层嵌套循环** 迭代构建和剪枝特征：

  外层循环（max_outer_rounds 轮）—— "提案 → 回归 → LLM剪枝" 大循环：
    每个外层轮次包含完整的内层循环 + 一次 LLM 特征剪枝决策，
    最后一个外层轮次跳过剪枝，直接进入最终评估。

  内层循环（max_rounds 轮）—— LLM 多轮特征提案循环（原有逻辑）：
    每轮：提案 → 执行表达式 → 联合大筛 → 直接更新 cumulative → 反馈给 LLM → 下一轮
    支持三种停止条件：
      (a) 达到 max_rounds 上限；
      (b) 某轮 LLM 未返回任何提案；
      (c) 某轮所有提案表达式均执行失败（无可用候选）。

外层 LLM 剪枝（feature pruning）
---------------------------------
内层循环结束后，训练中间逻辑回归模型，计算以下统计量，传给 LLM 进行特征剪枝决策：
  · LR 系数（|coef|，反映线性重要性）
  · 与目标的 Pearson |r| 和 Spearman |ρ|
  · 互信息 MI（非线性关联强度）
  · 特征间最大 Pearson |r|（冗余信号）
  · 成对高相关特征对（|r| ≥ 0.5，协助 LLM 识别冗余）
  · 历史外层剪枝记录
设计参考：CAAFE (Hollmann et al., NeurIPS 2023)、FeatLLM (Han et al., 2024)、
          OpenFE (Zhang et al., KDD 2023)、MLLM-FEA (2024)。

特征筛选策略（联合大筛）
------------------------
每轮均对"F_base + 当前累积特征 + 本轮新候选"整体执行 select_features()（五步流程：
零方差剔除 → 相关性过滤 → MI 显著性过滤 → VIF 过滤 → L1 精筛），参数与
feature_selection 配置一致。筛选对全部特征对称生效：
  · 非 F_base 的存活特征 → 更新为新的 cumulative_cols（前轮已接纳的特征若与
    新特征冗余亦可被同步淘汰）；
  · F_base 的存活子集 → 记为 base_cols（基础特征若与 LLM 特征冗余，同样可被剔除，
    不再强制保留）；空集时回退完整 F_base 作为保护。
无 CV 增益门控，筛选即接纳。最终阶段无需二次精筛，直接使用 base_cols + cumulative_cols 建模。

设计决策：F_base 与 LLM 特征冗余时如何取舍（方案A vs 方案B）
----------------------------------------------------------
当某个 LLM 构造特征与某个基础特征 F_base 高度相关（如标准化/归一化变体、
近似线性变换）时，二者只应保留其一，否则会一起入模，带来多重共线性、
系数解释不稳定。对此有两种处理方式：

  · 方案A —— F_base 不可删，只删 LLM 侧冗余
    （config: feature_selection.base_redundancy_policy = "protect_base"）：
    F_base 永远入模（实验三严格在实验一基线上做加法）。由于无条件塞回完整 F_base
    会破坏联合大筛的 VIF 保证（往集合里加列只会抬高其余列的 VIF），本方案在
    [完整 F_base ∪ 存活 LLM 特征] 上再跑一次“保护式 VIF”闸门：F_base 受保护、
    永不删，只剔除与“受保护基线 ∪ 其它存活 LLM”多元共线（VIF > vif_threshold）的
    LLM 衍生特征。VIF 是多元共线性度量，能识别“某 LLM 特征 ≈ 多个 F_base 的线性
    组合（和/差/比/加权）”这类成对相关 (|r|) 看不出的共线性（旧成对实现的漏洞）。
    改动小、基线恒定，删除方向恒为“强制留 F_base”，不由与目标相关性决定。

  · 方案B —— 联合大筛对 F_base 同样生效（默认）
    （config: feature_selection.base_redundancy_policy = "joint_filter"）：
    select_features 的删除决策对“F_base + cumulative + 新候选”对称作用，
    谁与目标相关性更低/更冗余就删谁，基础特征也可被剔除（仅在被清空时
    回退完整 F_base 作为保护）。真正实现“联合筛选”，代价是 F_base 不再恒定，
    论文中需说明基线特征可能被联合筛选部分替换/删除。

两种方案由 config 的 feature_selection.base_redundancy_policy 切换（默认
"joint_filter" 即方案B）。无论选哪种，均以 base_cols 记录最终保留的 F_base
子集，所有建模拼接点统一使用 base_cols + cumulative_cols；拆分逻辑见
_resolve_base_redundancy()。

无泄露保证
----------
· 新特征表达式仅用原始字段值（无标签）计算；
· select_features（含 MI、VIF、L1）：仅在训练集执行；
· 新特征的标准化 scaler：仅在训练集上 fit；
· 超参搜索（pos_weight × C）：在训练集上 k 折 CV 进行，迭代期间保持固定；
· 中间模型训练（用于外层 LLM 剪枝）：仅使用训练集，不接触测试集；
· 测试集：全程不可见，仅在最终评估时使用一次。

流程（单进程完整模式）
----------------------
 1. 加载数据 + 二划分
 2. StandardScaler（基础特征，训练集 fit）→ F_base 特征选择
 3. 超参搜索（pos_weight × C）在 F_base + 训练集 CV 上进行
 4. 基线 LR 训练 → cv_base（保存为参考基准）
 5. 外层循环（最多 max_outer_rounds 轮）：
    5a. 内层循环（最多 max_rounds 轮）：
        i.   LLM 提案新特征（含上一轮反馈作为 context_hint）
        ii.  表达式执行（train / test，无标签，无泄露）
        iii. 新特征标准化（训练集 fit），加入全局特征池
        iv.  联合大筛：select_features(F_base + cumulative + 本轮新候选)
             → 更新 cumulative_cols（非基础存活特征）与 base_cols（基础存活特征）
        v.   cumulative_cols / base_cols 直接全量更新（无 CV 门控）
        vi.  判断内层停止条件
    5b. 训练中间 LR 模型（base_cols + cumulative_cols），计算 CV ROC-AUC
    5c. 计算每个特征的统计量（LR系数、Pearson|r|、Spearman|ρ|、MI、特征间最大相关）
    5d. [非最后一轮] 调用 LLM 进行特征剪枝 → 更新 cumulative_cols
    5e. 判断外层停止条件（达到 max_outer_rounds）
 6. 最终 LR 训练（base_cols + cumulative_cols，无二次精筛）
 7. 阈值搜索（在最终模型的训练集 OOF 概率上）
 8. 测试集最终评估 + 保存结果（含完整 iteration_logs + outer_loop_logs）
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score as _accuracy_score
from sklearn.metrics import f1_score as _f1_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils import (
    DataSplit,
    apply_oversampling,
    evaluate_lr,
    find_best_threshold,
    init_lr_model,
    load_and_split,
    load_description,
    parse_class_weight,
    print_lr_report,
    print_split_info,
    save_results_json,
    save_sample_cases,
    select_features,
)
from llm import LocalLLMClient, FeatureSkill, FeatureProposal, recompute_prior_features
# protect_base 模式下对 [F_base ∪ 存活 LLM] 做保护式 VIF 闸门，复用大筛的 VIF 实现
from utils.feature_selection import _step3_vif_filter


# ============================================================
# 迭代日志数据类
# ============================================================

@dataclass
class IterationLog:
    """
    记录内层循环每一轮的关键信息，供后续论文写作和消融分析。

    Attributes
    ----------
    round_num           : 内层第几轮（从 1 开始；每个外层轮次独立计数）
    proposed_count      : LLM 提案数量
    executable_count    : 表达式执行成功数量
    accepted_cols       : 本轮经联合大筛新增的特征名列表
    cumulative_new_cols : 截至本轮，累积接受的全部新特征名列表
    stopped_reason      : 若在本轮触发停止条件，记录原因；否则为 ""
    """
    outer_round:          int
    round_num:            int
    proposed_count:       int
    executable_count:     int
    accepted_cols:        list[str]
    cumulative_new_cols:  list[str]
    stopped_reason:       str = ""


@dataclass
class OuterLoopLog:
    """
    记录外层循环每一轮的关键信息（内层完成后的 LLM 剪枝决策）。

    Attributes
    ----------
    outer_round               : 外层第几轮（从 1 开始）
    inner_rounds_done         : 本次外层循环执行了多少内层轮
    val_auc_before_pruning    : 剪枝前中间模型的验证集 ROC-AUC
    features_before_pruning   : 剪枝前的累积特征列表
    features_after_pruning    : 剪枝后保留的特征列表
    pruned_features           : 被 LLM 剪枝删除的特征列表
    prune_reasons             : LLM 给出的各特征删除理由（dict: name → reason）
    """
    outer_round:              int
    inner_rounds_done:        int
    val_auc_before_pruning:   float
    features_before_pruning:  list[str]
    features_after_pruning:   list[str]
    pruned_features:          list[str]
    prune_reasons:            dict


# ============================================================
# 辅助：class_weight 序列化 / 反序列化
# ============================================================

def _cw_to_pos_w(cw) -> int | str:
    """sklearn class_weight → JSON-safe pos_weight 值。"""
    if cw is None:
        return 1
    if cw == "balanced":
        return "balanced"
    return int(cw.get(1, 1))


def _pos_w_to_cw(pos_w):
    """pos_weight 值 → sklearn class_weight。"""
    if pos_w == "balanced":
        return "balanced"
    if pos_w == 1:
        return None
    return {0: 1, 1: int(pos_w)}


# ============================================================
# 辅助：data loading（各 phase 共用，保证 deterministic）
# ============================================================

def _load_split_and_scale(cfg: dict, data_dir: str, device: str, cache_path: str | None = None):
    """
    重新加载数据并拟合基础 StandardScaler。
    因 random_state 固定，结果与 Phase init 完全一致（deterministic）。
    返回 (split, X_train_s, X_val_s, X_test_s, base_scaler)。
    """
    split_cfg = cfg.get("split", {})
    split = load_and_split(
        data_dir=data_dir,
        total_n=split_cfg.get("total_n", 6000),
        val_ratio=split_cfg.get("val_ratio", 0.1),
        test_ratio=split_cfg.get("test_ratio", 0.1),
        random_state=split_cfg.get("random_state", 42),
        cache_path=cache_path,
    )
    base_scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        base_scaler.fit_transform(split.X_train_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_val_s = pd.DataFrame(
        base_scaler.transform(split.X_val_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_test_s = pd.DataFrame(
        base_scaler.transform(split.X_test_raw).astype(np.float32),
        columns=split.available_cols,
    )
    return split, X_train_s, X_val_s, X_test_s, base_scaler


# ============================================================
# 辅助：iter_state 持久化
# ============================================================

def _save_iter_state(
    path: str,
    cumulative_cols: list[str],
    iteration_logs: list[dict],
    outer_loop_logs: list[dict] | None = None,
    proposal_registry: dict[str, dict] | None = None,
    base_cols: list[str] | None = None,
) -> None:
    cumulative_cols = _unique_preserve_order(cumulative_cols)
    iter_state = {
        "cumulative_cols":   cumulative_cols,
        # base_cols：联合大筛后存活的 F_base 子集（方案B：F_base 可被筛除）。
        # 为 None 表示尚未经过大筛，下游读取时回退为完整 F_base。
        "base_cols":         _unique_preserve_order(base_cols) if base_cols is not None else None,
        "iteration_logs":    iteration_logs,
        "outer_loop_logs":   outer_loop_logs or [],
        "proposal_registry": proposal_registry or {},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(iter_state, f, ensure_ascii=False, indent=2)


def _write_stop(state_dir: str, reason: str) -> None:
    with open(os.path.join(state_dir, "STOP"), "w", encoding="utf-8") as f:
        f.write(reason)


def _unique_preserve_order(values) -> list:
    """Return items once, preserving their first-seen order."""
    seen = set()
    unique = []
    for value in values or []:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _drop_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first occurrence of each column name."""
    if df.columns.has_duplicates:
        return df.loc[:, ~df.columns.duplicated()].copy()
    return df


def _take_existing_unique_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Select existing columns after removing duplicate requested and df columns."""
    df = _drop_duplicate_columns(df)
    keep = [c for c in _unique_preserve_order(columns) if c in df.columns]
    return df[keep], keep


def _concat_unique_columns(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate column-wise and make the result parquet-safe."""
    clean_parts = [_drop_duplicate_columns(p).reset_index(drop=True) for p in parts if p is not None and not p.empty]
    if not clean_parts:
        return pd.DataFrame()
    return _drop_duplicate_columns(pd.concat(clean_parts, axis=1))


# ── F_base 与 LLM 衍生特征冗余时的取舍策略 ──────────────────────────────
# 由 config 的 feature_selection.base_redundancy_policy 选择（详见模块顶部
# “设计决策：方案A vs 方案B”）：
#   "joint_filter" —— 方案B：联合大筛对 F_base 同样生效，基础特征可被剔除。
#   "protect_base" —— 方案A：F_base 永远保留，用保护式 VIF 删除与基线多元共线的 LLM 衍生特征。
_BASE_REDUNDANCY_POLICIES = ("joint_filter", "protect_base")


def _normalize_base_redundancy_policy(policy) -> str:
    """规整冗余取舍策略名；未知值回退 joint_filter 并告警。"""
    p = str(policy or "joint_filter").strip().lower()
    if p not in _BASE_REDUNDANCY_POLICIES:
        print(f"  [警告] 未知的 base_redundancy_policy='{policy}'，回退使用 'joint_filter'。"
              f"（可选：{', '.join(_BASE_REDUNDANCY_POLICIES)}）")
        return "joint_filter"
    return p


def _resolve_base_redundancy(
    *,
    policy: str,
    F_base: list[str],
    filtered_cols: list[str],
    candidate_train_df: pd.DataFrame,
    corr_threshold: float,
    vif_threshold: float,
    log_prefix: str = "  ",
) -> tuple[list[str], list[str]]:
    """
    从联合大筛结果 filtered_cols 中拆分出最终的 (base_kept, new_cumulative)。

    policy="joint_filter"（方案B，默认）：
        联合大筛对 F_base 同样生效。base_kept = 大筛存活的 F_base 子集（空集时回退
        完整 F_base 作为保护）；new_cumulative = 大筛存活的全部非基础特征。
        最终建模集 = base_kept ∪ new_cumulative = filtered_cols，已过联合 VIF，
        无严重多重共线性。

    policy="protect_base"（方案A）：
        F_base 永远全保留（base_kept = 完整 F_base，删除方向恒为“强制留 F_base”，
        不由与目标相关性决定）。由于无条件塞回完整 F_base（含被联合大筛剔除的基础
        特征），filtered_cols 的联合 VIF 保证会被破坏——往集合里加列只会抬高其余列
        的 VIF，永不降低。因此本分支在 [完整 F_base ∪ 存活 LLM 特征] 上再跑一次
        “保护式 VIF”闸门（F_base 受保护、永不删，只删 VIF > vif_threshold 的 LLM
        特征）。VIF 是多元共线性度量，能识别“某 LLM 特征 ≈ 多个 F_base 的线性组合
        （和/差/比/加权）”这类成对相关 (|r|) 看不出的共线性——这正是旧成对实现的漏洞。
        new_cumulative = 通过保护式 VIF 闸门的非基础特征。

    控制台日志在本函数内按策略打印；调用方只需拿到两个列表即可。
    """
    f_base_set = set(F_base)
    filtered_set = set(filtered_cols)
    surviving_llm = _unique_preserve_order([c for c in filtered_cols if c not in f_base_set])

    if policy == "protect_base":
        base_kept = list(F_base)
        base_present = [c for c in F_base if c in candidate_train_df.columns]
        # std≈0 的 LLM 列 VIF 无意义（常量列），按原行为直接保留，不进 VIF 校验
        llm_present = [c for c in surviving_llm
                       if c in candidate_train_df.columns
                       and float(candidate_train_df[c].std()) >= 1e-12]
        llm_skipped = [c for c in surviving_llm if c not in set(llm_present)]

        kept_llm = list(llm_present)
        if base_present and llm_present:
            # 保护式 VIF：F_base 受保护（永不删），只剔除与“受保护基线 ∪ 其它存活 LLM”
            # 多元共线（VIF > vif_threshold）的 LLM 衍生特征。
            X_chk = candidate_train_df[base_present + llm_present]
            kept_after_vif = set(
                _step3_vif_filter(X_chk, vif_threshold, protected=set(base_present))
            )
            kept_llm = [c for c in llm_present if c in kept_after_vif]
            dropped_redundant = [c for c in llm_present if c not in kept_after_vif]
            if dropped_redundant:
                print(f"{log_prefix}[保护基线] F_base 全保留；保护式 VIF（阈值 {vif_threshold}）"
                      f"剔除 {len(dropped_redundant)} 个与基础特征多元共线的 LLM 衍生特征："
                      f"{dropped_redundant}")

        # 保持 surviving_llm 的原始顺序输出（VIF 存活 + 跳过校验的常量列）
        _kept_set = set(kept_llm) | set(llm_skipped)
        new_cumulative = [c for c in surviving_llm if c in _kept_set]
        return base_kept, _unique_preserve_order(new_cumulative)

    # joint_filter（默认）：联合大筛对 F_base 同样生效。
    base_kept = [c for c in F_base if c in filtered_set]
    if not base_kept:
        print(f"{log_prefix}[保护] 联合大筛剔除了全部 F_base 特征，回退保留完整 F_base。")
        base_kept = list(F_base)
    base_dropped = [c for c in F_base if c not in set(base_kept)]
    if base_dropped:
        print(f"{log_prefix}[联合筛选] 大筛剔除 {len(base_dropped)} 个 F_base 基础特征：{base_dropped}")
    return base_kept, surviving_llm


# ============================================================
# 外层循环辅助函数（特征剪枝）
# ============================================================

def _compute_feature_stats(
    model,
    X_train: pd.DataFrame,
    y_train,
    all_cols: list[str],
    F_base: list[str],
    proposal_registry: dict[str, dict],
) -> list[dict]:
    """
    计算每个特征的多维统计量，供 LLM 剪枝决策使用。

    传递信息设计参考：
    · CAAFE (Hollmann et al., NeurIPS 2023)：模型系数 + 业务描述 + 数据上下文
    · FeatLLM (Han et al., 2024)：特征重要性排序 + 语义理由 + 相关性矩阵
    · OpenFE (Zhang et al., KDD 2023)：特征间相关性矩阵 + 统计摘要
    · MLLM-FEA (2024)：LR系数 + MI + 特征对相关性 + 领域上下文

    统计量说明
    ----------
    coef            : 训练好的 LR 原始系数（正负方向反映与目标的线性关系）
    abs_coef        : |coef|（特征对模型的线性贡献强度）
    pearson_r       : 与目标 y 的 Pearson 相关系数（线性可分离性）
    spearman_rho    : 与目标 y 的 Spearman ρ（单调关系，对异常值更鲁棒）
    mi_score        : 与目标 y 的互信息（非线性关联强度）
    max_feat_corr   : 与其他特征的最大 Pearson |r|（冗余信号）
    max_corr_feat   : 上述最大相关对应的特征名
    """
    from sklearn.feature_selection import mutual_info_classif
    from scipy.stats import spearmanr

    coefs = dict(zip(all_cols, model.coef_[0]))
    y_arr = np.asarray(y_train, dtype=np.float64)

    mi_scores = mutual_info_classif(
        X_train[all_cols].values, y_arr, random_state=42, n_neighbors=5
    )
    mi_dict = dict(zip(all_cols, mi_scores))

    # 预计算特征间相关矩阵（用于冗余信号）
    corr_matrix = X_train[all_cols].corr().abs()
    np.fill_diagonal(corr_matrix.values, 0.0)

    f_base_set = set(F_base)
    stats = []
    for col in all_cols:
        feat = X_train[col].values.astype(np.float64)
        if feat.std() > 1e-8:
            pearson_r = float(np.corrcoef(feat, y_arr)[0, 1])
            spearman_rho = float(spearmanr(feat, y_arr).statistic)
        else:
            pearson_r, spearman_rho = 0.0, 0.0

        # 找与该特征最相关的其他特征（冗余信号）
        corr_row = corr_matrix[col]
        max_corr_feat = str(corr_row.idxmax()) if len(corr_row) > 0 else ""
        max_feat_corr = float(corr_row.max()) if len(corr_row) > 0 else 0.0

        info = proposal_registry.get(col, {})
        stats.append({
            "name":            col,
            "source":          "F_base" if col in f_base_set else "LLM_proposed",
            "coef":            float(coefs.get(col, 0.0)),
            "abs_coef":        abs(float(coefs.get(col, 0.0))),
            "pearson_r":       pearson_r,
            "abs_pearson_r":   abs(pearson_r),
            "spearman_rho":    spearman_rho,
            "abs_spearman_rho": abs(spearman_rho),
            "mi_score":        float(mi_dict.get(col, 0.0)),
            "max_feat_corr":   max_feat_corr,
            "max_corr_feat":   max_corr_feat,
            "mean":            float(feat.mean()),
            "std":             float(feat.std()),
            "reason":          info.get("reason", ""),
            "expression":      info.get("expression", ""),
        })

    stats.sort(key=lambda x: x["abs_coef"], reverse=True)
    return stats


def _pairwise_corr_summary(
    X_train: pd.DataFrame,
    cols: list[str],
    threshold: float = 0.5,
    top_k: int = 10,
) -> list[str]:
    """返回高度相关的特征对（供 LLM 识别冗余）。"""
    if len(cols) < 2:
        return []
    corr_matrix = X_train[cols].corr().abs()
    pairs = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            r = float(corr_matrix.loc[c1, c2])
            if r >= threshold:
                pairs.append((r, c1, c2))
    pairs.sort(reverse=True)
    return [f"  - {c1} ↔ {c2}: |r| = {r:.3f}" for r, c1, c2 in pairs[:top_k]]


def _build_pruning_prompt(
    feature_stats: list[dict],
    cumulative_cols: list[str],
    F_base: list[str],
    val_auc: float,
    val_auc_base: float,
    outer_round: int,
    max_outer_rounds: int,
    pairwise_summary: list[str],
    outer_loop_logs: list[dict],
    labels: dict | None = None,
) -> str:
    """
    构造传给 LLM 的特征剪枝提示词。

    信息布局（参照 CAAFE/FeatLLM/OpenFE/MLLM-FEA 的最佳实践）：
    任务描述 → 基线参考 → LLM候选特征统计表 → 高冗余对列表
    → 历史剪枝决策 → 剪枝指引 → 输出格式
    """
    f_base_set = set(F_base)
    new_feat_stats = [s for s in feature_stats if s["source"] != "F_base"]
    f_base_stats   = [s for s in feature_stats if s["source"] == "F_base"]

    lines = []
    lines.append("=" * 68)
    lines.append(f"Outer loop round {outer_round}/{max_outer_rounds} — LLM Feature Pruning")
    lines.append("=" * 68)
    lines.append("You are a machine learning feature engineering expert.")
    lines.append("Task: From the current LLM-constructed features, decide which to keep and which")
    lines.append("      to remove in order to improve model quality and reduce redundancy.")
    _pos = (labels or {}).get("positive", "positive class (1)")
    _neg = (labels or {}).get("negative", "negative class (0)")
    lines.append(f"Prediction target: binary classification (positive={_pos}, negative={_neg})")
    lines.append("")

    lines.append("## 1. Current Model Performance")
    lines.append(f"  Baseline F_base val ROC-AUC  = {val_auc_base:.4f}")
    lines.append(f"  Current full-feature val ROC-AUC = {val_auc:.4f}  "
                 f"(gain {val_auc - val_auc_base:+.4f})")
    lines.append(f"  LLM candidate features       = {len(cumulative_cols)}")
    lines.append("")

    lines.append("## 2. Baseline Features (F_base — not subject to pruning, for reference only)")
    lines.append("| Feature | LR coef | Pearson\\|r\\| | MI |")
    lines.append("|---------|---------|-------------|-----|")
    for s in f_base_stats:
        lines.append(
            f"| {s['name']} | {s['coef']:+.4f} | {s['abs_pearson_r']:.4f} | {s['mi_score']:.4f} |"
        )
    lines.append("")

    lines.append("## 3. LLM Candidate Feature Statistics (sorted by |LR coef| desc, **pruning candidates**)")
    lines.append(
        "| Rank | Feature | LR coef | Pearson\\|r\\| | Spearman\\|ρ\\| "
        "| MI | Max feat\\|r\\| | Reason |"
    )
    lines.append(
        "|------|---------|---------|-------------|--------------|"
        "----|--------------|--------|"
    )
    for i, s in enumerate(new_feat_stats, 1):
        reason_short = (s["reason"][:40] + "…") if len(s["reason"]) > 40 else s["reason"]
        corr_info = f"{s['max_feat_corr']:.3f}({s['max_corr_feat']})" \
            if s["max_corr_feat"] else "—"
        lines.append(
            f"| {i} | {s['name']} | {s['coef']:+.4f} | {s['abs_pearson_r']:.4f} "
            f"| {s['abs_spearman_rho']:.4f} | {s['mi_score']:.4f} "
            f"| {corr_info} | {reason_short} |"
        )
    lines.append("")

    if pairwise_summary:
        lines.append("## 4. Highly Correlated Candidate Feature Pairs (|r| ≥ 0.5, redundancy signals)")
        lines.extend(pairwise_summary)
        lines.append("")

    if outer_loop_logs:
        lines.append("## 5. Historical Pruning Records (for reference — avoid re-removing validated features)")
        for rec in outer_loop_logs:
            pruned = rec.get("pruned_features", [])
            kept   = rec.get("features_after_pruning", [])
            auc_b  = rec.get("val_auc_before_pruning", 0.0)
            lines.append(
                f"  Round {rec['outer_round']}: removed {pruned}, "
                f"kept {kept}, val_AUC before pruning={auc_b:.4f}"
            )
        lines.append("")

    lines.append("## 6. Pruning Decision Guidelines")
    lines.append("Use the following criteria to decide which LLM candidate features to keep:")
    lines.append("1. **Large |LR coef|** → feature has significant linear contribution, keep it")
    lines.append("2. **High Pearson|r| and MI** → strong correlation with target (linear + nonlinear)")
    lines.append("3. **High Spearman|ρ|** → monotonic relationship, more robust to outliers")
    lines.append("4. **Max feat |r| too high (> 0.7)** → redundant; keep the one with clearer")
    lines.append("   semantics and larger coefficient")
    lines.append("5. **Semantic validity** → feature has clear business logic linked to the target")
    lines.append("6. **When in doubt, keep** → later outer rounds can still prune")
    lines.append("")

    lines.append("## 7. Output Format (strictly follow — JSON only, no other text)")
    lines.append(
        '{"keep_features": ["feature_A", "feature_B", ...], '
        '"prune_reasons": {"feature_X": "removal reason (one sentence)"}}'
    )
    lines.append("· keep_features: LLM candidate feature names to keep (excluding F_base features)")
    lines.append("· prune_reasons: features to remove with one-sentence reasons (list only removed features)")

    return "\n".join(lines)


def _ask_llm_prune(
    client,
    prompt: str,
    cumulative_cols: list[str],
    prune_max_remove: int = -1,
) -> tuple[list[str], dict[str, str]]:
    """
    调用 LLM 进行特征剪枝，返回 (保留特征名列表, 删除理由字典)。

    验证规则
    --------
    · 返回的特征名必须在 cumulative_cols 中（过滤幻觉名称）
    · 若 LLM 欲删除数量超过 prune_max_remove（-1 表示不限制），
      则只保留删除数量最多的 prune_max_remove 个（以 LLM 输出顺序靠前的优先删除）
    · LLM 格式异常时降级为保留全部特征
    """
    sys_msg = (
        "You are a professional machine learning feature engineering expert. "
        "Return JSON only, no other text."
    )
    try:
        result = client.chat_json(prompt, system_message=sys_msg)
    except ValueError:
        print("  [警告] LLM 剪枝 JSON 解析失败，降级为保留全部特征。")
        return list(cumulative_cols), {}

    if not isinstance(result, dict):
        print("  [警告] LLM 剪枝返回格式异常（非 dict），降级为保留全部特征。")
        return list(cumulative_cols), {}

    keep = result.get("keep_features", [])
    prune_reasons = result.get("prune_reasons", {})

    if not isinstance(keep, list):
        print("  [警告] keep_features 非列表，降级为保留全部特征。")
        return list(cumulative_cols), {}

    cumulative_cols = _unique_preserve_order(cumulative_cols)
    valid_set = set(cumulative_cols)
    keep_valid = _unique_preserve_order(
        [k for k in keep if isinstance(k, str) and k in valid_set]
    )

    # 应用最大删除数限制：若 LLM 删除的特征超过 prune_max_remove，则补回部分特征
    if prune_max_remove >= 0:
        n_removed = len(cumulative_cols) - len(keep_valid)
        if n_removed > prune_max_remove:
            # 从被删除的特征中补回（按 cumulative_cols 中的原顺序，靠后的先补回）
            removed = [c for c in cumulative_cols if c not in set(keep_valid)]
            restore = removed[prune_max_remove:]  # 超出限制的部分补回
            keep_valid = _unique_preserve_order(keep_valid + restore)
            print(
                f"  [限制] LLM 欲删除 {n_removed} 个，超过 prune_max_remove={prune_max_remove}，"
                f"已补回 {len(restore)} 个，实际删除 {prune_max_remove} 个。"
            )

    # prune_reasons 仅保留“最终实际被删除”的特征：prune_max_remove 补回的特征
    # 虽仍带 LLM 删除理由，但实际保留，不应出现在剪枝理由中（以 pruned_features 为准）。
    final_removed = set(cumulative_cols) - set(keep_valid)
    prune_reasons_valid = {
        k: str(v) for k, v in prune_reasons.items()
        if isinstance(k, str) and k in final_removed
    }
    return keep_valid, prune_reasons_valid


def _format_outer_round_start_hint(
    cumulative_cols: list[str],
    proposal_registry: dict[str, dict],
    outer_round: int,
) -> str:
    """
    新外层轮次开始时，将上一轮保留的特征作为初始 context_hint 传给 LLM，
    避免 LLM 在内层循环中重复提案已有特征，引导其探索互补方向。
    """
    lines = [
        f"[Outer loop round {outer_round} — Features retained after last LLM pruning]",
        "The following features have passed LLM quality pruning and are already in the model.",
        "They are available in new expressions via df['name'] or bare variable name.",
        "Propose **complementary** new features that are semantically and statistically different (do not repeat them):",
    ]
    for col in cumulative_cols:
        info = proposal_registry.get(col, {})
        reason = info.get("reason", "")
        corr   = info.get("train_corr", 0.0)
        lines.append(f"  - {col}: {reason} (train |r|={corr:.4f})")
    lines.append(
        "\nReminder: only use column names from [Available raw fields] or the accepted feature names listed above. "
        "Do NOT invent column names or use one-hot encoded variants that are not explicitly listed."
    )
    return "\n".join(lines)


# ============================================================
# 命令行参数
# ============================================================

def _save_model_pkl(model, path: str) -> None:
    """序列化逻辑回归模型到 joblib pkl。cuML 模型先转换为 sklearn CPU 对象。"""
    import joblib
    cpu_model = model.to_cpu() if hasattr(model, "to_cpu") else model
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(cpu_model, path)


def _build_equation_info(
    model,
    feature_cols: list[str],
    base_scaler_dict: dict,
    proposal_registry: dict,
) -> dict:
    """
    构造可用于还原完整回归方程的元数据字典。

    返回值包含：
      intercept            : 截距 b₀
      coefficients         : {feature_name: coef}，与 feature_cols 顺序对应
      base_feature_scalers : {feature_name: {mean, std}}，原始字段的标准化参数
      llm_feature_scalers  : {feature_name: {mean, std, expression, reason}}，LLM 构造字段
      equation_hint        : 方程还原说明字符串

    完整方程：
      logit = intercept + Σ coef_i * (x_i_raw - mean_i) / std_i
      P(take=1) = sigmoid(logit)
      预测 = 1 if P(take=1) >= threshold else 0
    """
    cpu_model = model.to_cpu() if hasattr(model, "to_cpu") else model
    coefs = dict(zip(feature_cols, [float(c) for c in cpu_model.coef_[0]]))
    intercept = float(cpu_model.intercept_[0])

    base_feature_scalers: dict = {}
    llm_feature_scalers:  dict = {}
    for col in feature_cols:
        if col in base_scaler_dict:
            base_feature_scalers[col] = base_scaler_dict[col]
        elif col in proposal_registry:
            reg = proposal_registry[col]
            llm_feature_scalers[col] = {
                "mean":       reg.get("scaler_mean", 0.0),
                "std":        reg.get("scaler_std", 1.0),
                "expression": reg.get("expression", ""),
                "reason":     reg.get("reason", ""),
            }

    return {
        "intercept":            intercept,
        "coefficients":         coefs,
        "base_feature_scalers": base_feature_scalers,
        "llm_feature_scalers":  llm_feature_scalers,
        "equation_hint": (
            "logit = intercept + Σ_i coef_i * (x_i_raw - mean_i) / std_i\n"
            "  · base features: x_i_raw 为原始字段值\n"
            "  · llm features:  x_i_raw = eval(expression)，"
            "expression 中引用 df['field'] 表示原始字段\n"
            "P(y=1) = sigmoid(logit)\n"
            "prediction = 1 if P(y=1) >= threshold else 0"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="实验三：LLM 迭代特征构建 + LR")
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
    )
    parser.add_argument("--data-dir",   default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device",     default=None, choices=["cpu", "gpu"])
    parser.add_argument(
        "--phase",
        choices=["init", "ml_round", "outer_eval", "llm_prune", "final", "analyst"],
        default=None,
        help=(
            "两进程模式：init → [外层循环: [llm_propose_round → ml_round]×N"
            " → outer_eval → llm_prune_round] × M → final → analyst。"
            "不指定则单进程运行完整双层循环流程（含 analyst）。"
        ),
    )
    parser.add_argument(
        "--round", type=int, default=1,
        help="内层迭代轮次（ml_round 阶段使用，从 1 开始）",
    )
    parser.add_argument(
        "--outer-round", type=int, default=1,
        help="外层循环轮次（outer_eval / llm_prune 阶段使用，从 1 开始）",
    )
    parser.add_argument(
        "--state-dir", default=None,
        help="阶段交接文件目录（默认 <output-dir>/_state）",
    )
    parser.add_argument(
        "--total-n",
        type=int,
        default=None,
        metavar="N",
        help="总样本数（设置后按 val_ratio/test_ratio 自动计算三划分，覆盖 val_n/test_n/train_n）",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=None,
        metavar="FLOAT",
        help="验证集比例（与 --total-n 配合使用，默认 0.1）",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=None,
        metavar="FLOAT",
        help="测试集比例（与 --total-n 配合使用，默认 0.1）",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        metavar="SEED",
        help="数据划分随机种子（覆盖 config split.random_state）",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        metavar="N",
        help="最大内层迭代轮数（覆盖 config inner_loop.max_rounds）",
    )
    parser.add_argument(
        "--early-stop",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="是否开启 no_proposals / all_exec_failed 早停（覆盖 config inner_loop.early_stop）",
    )
    parser.add_argument(
        "--max-outer-rounds",
        type=int,
        default=None,
        metavar="N",
        help="最大外层轮数（覆盖 config outer_loop.max_rounds；0=纯基线，1≈step2）",
    )
    parser.add_argument(
        "--prune-max-remove",
        type=int,
        default=None,
        metavar="N",
        help="每次 LLM 剪枝最多删除的特征数（覆盖 config outer_loop.prune_max_remove；-1=不限制）",
    )
    parser.add_argument(
        "--allow-recursive-features",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="是否允许递归特征（表达式引用其它 LLM 衍生特征）；"
             "覆盖 config feature_skill.allow_recursive_features；默认 true（与现状一致）",
    )
    parser.add_argument(
        "--oversampling-method",
        default=None,
        choices=["none", "smote", "borderline_smote", "adasyn", "random"],
        help="训练集过采样方法（覆盖 config oversampling.method）",
    )
    parser.add_argument(
        "--oversampling-k-neighbors",
        type=int,
        default=None,
        metavar="N",
        help="SMOTE / BorderlineSMOTE / ADASYN 的邻居数（覆盖 config oversampling.k_neighbors）",
    )
    parser.add_argument(
        "--oversampling-strategy",
        default=None,
        metavar="auto|FLOAT",
        help="过采样目标比例（覆盖 config oversampling.sampling_strategy；auto 或少数类/多数类比例）",
    )
    parser.add_argument(
        "--threshold-search",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="是否搜索最优阈值（覆盖 config threshold_search.enabled）",
    )
    parser.add_argument(
        "--threshold-fixed",
        type=float,
        default=None,
        metavar="FLOAT",
        help="threshold-search=false 时使用的固定阈值（覆盖 config threshold_search.fixed_threshold）",
    )
    parser.add_argument(
        "--best-metric",
        default=None,
        metavar="METRIC",
        help=(
            "选择 best_model 的验证集指标（覆盖 config model_save.best_metric）。"
            "可用：Accuracy/val_accuracy、F1/val_f1_positive、"
            "val_roc_auc、val_pr_auc"
        ),
    )
    parser.add_argument(
        "--feature-correlation-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="特征筛选相关性阈值（覆盖 config feature_selection.correlation_threshold）",
    )
    parser.add_argument(
        "--feature-mi-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="特征筛选互信息阈值（覆盖 config feature_selection.mi_threshold）",
    )
    parser.add_argument(
        "--feature-vif-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="特征筛选 VIF 阈值（覆盖 config feature_selection.vif_threshold）",
    )
    parser.add_argument(
        "--feature-l1-c",
        type=float,
        default=None,
        metavar="FLOAT",
        help="特征筛选 L1 LogisticRegression 的 C（覆盖 config feature_selection.l1_C）",
    )
    parser.add_argument(
        "--feature-base-redundancy-policy",
        default=None,
        choices=list(_BASE_REDUNDANCY_POLICIES),
        metavar="POLICY",
        help="F_base 与 LLM 衍生特征冗余的取舍策略（覆盖 config feature_selection.base_redundancy_policy）："
             "joint_filter=联合大筛对 F_base 同样生效；protect_base=F_base 全保留并删除冗余 LLM 特征",
    )
    parser.add_argument(
        "--data-cache",
        default=None,
        metavar="PATH",
        help="DataSplit 缓存文件路径（存在则跳过 parquet 读取，不存在则计算后保存）",
    )
    parser.add_argument(
        "--sample-indices",
        default="",
        metavar="I,J,...",
        help="逗号分隔的测试集样本下标，例如 '0,5,100'；与 probabilities/y_true 下标对齐；留空则不保存",
    )
    parser.add_argument(
        "--analyst-enable-thinking",
        type=lambda x: x.lower() != "false",
        default=True,
        metavar="true|false",
        help="分析者 Agent 是否启用 LLM 思考模式（Qwen3 thinking；默认 true）",
    )
    return parser.parse_args()


def _apply_oversampling_cli_overrides(cfg: dict, args: argparse.Namespace) -> None:
    """Apply oversampling-related CLI overrides to the loaded YAML config."""
    if args.oversampling_method is not None:
        cfg.setdefault("oversampling", {})["method"] = args.oversampling_method
    if args.oversampling_k_neighbors is not None:
        cfg.setdefault("oversampling", {})["k_neighbors"] = args.oversampling_k_neighbors
    if args.oversampling_strategy is not None:
        strategy = args.oversampling_strategy
        if strategy != "auto":
            try:
                strategy = float(strategy)
            except ValueError as exc:
                raise ValueError(
                    "--oversampling-strategy must be 'auto' or a float, "
                    f"got {args.oversampling_strategy!r}"
                ) from exc
        cfg.setdefault("oversampling", {})["sampling_strategy"] = strategy


def _normalize_best_metric(metric: str | None) -> str:
    """Normalize user-facing best-model metric names to internal validation keys."""
    raw = (metric or "val_roc_auc").strip()
    key = raw.lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "accuracy": "val_accuracy",
        "acc": "val_accuracy",
        "val_acc": "val_accuracy",
        "val_accuracy": "val_accuracy",
        "f1": "val_f1_positive",
        "f1_positive": "val_f1_positive",
        "val_f1": "val_f1_positive",
        "val_f1_positive": "val_f1_positive",
        "auc": "val_roc_auc",
        "roc_auc": "val_roc_auc",
        "val_auc": "val_roc_auc",
        "val_roc_auc": "val_roc_auc",
        "pr_auc": "val_pr_auc",
        "val_pr_auc": "val_pr_auc",
    }
    if key not in aliases:
        raise ValueError(
            "Unsupported best metric: "
            f"{raw!r}. Use Accuracy, F1, val_roc_auc, or val_pr_auc."
        )
    return aliases[key]


def _apply_model_save_cli_overrides(cfg: dict, args: argparse.Namespace) -> None:
    if getattr(args, "best_metric", None) is not None:
        cfg.setdefault("model_save", {})["best_metric"] = _normalize_best_metric(args.best_metric)


def _apply_feature_selection_cli_overrides(cfg: dict, args: argparse.Namespace) -> None:
    fs_cfg = cfg.setdefault("feature_selection", {})
    if getattr(args, "feature_correlation_threshold", None) is not None:
        fs_cfg["correlation_threshold"] = args.feature_correlation_threshold
    if getattr(args, "feature_mi_threshold", None) is not None:
        fs_cfg["mi_threshold"] = args.feature_mi_threshold
    if getattr(args, "feature_vif_threshold", None) is not None:
        fs_cfg["vif_threshold"] = args.feature_vif_threshold
    if getattr(args, "feature_l1_c", None) is not None:
        fs_cfg["l1_C"] = args.feature_l1_c
    if getattr(args, "feature_base_redundancy_policy", None) is not None:
        fs_cfg["base_redundancy_policy"] = args.feature_base_redundancy_policy


def _best_metric_value(
    best_metric_key: str,
    *,
    val_auc: float,
    val_pr_auc: float,
    val_f1: float,
    val_accuracy: float,
) -> float:
    if best_metric_key == "val_pr_auc":
        return val_pr_auc
    if best_metric_key == "val_f1_positive":
        return val_f1
    if best_metric_key == "val_accuracy":
        return val_accuracy
    return val_auc


def _best_metric_log_key(best_metric_key: str) -> str:
    if best_metric_key == "val_pr_auc":
        return "val_pr_auc_before_pruning"
    if best_metric_key == "val_f1_positive":
        return "val_f1_before_pruning"
    if best_metric_key == "val_accuracy":
        return "val_accuracy_before_pruning"
    return "val_auc_before_pruning"


# ============================================================
# Phase init：ML 初始化（srui310，GPU cuML）
# ============================================================

def run_init(args: argparse.Namespace) -> None:
    """
    Phase init（srui310）：数据加载 → 标准化 → 特征选择 → 超参搜索 → 保存交接状态。
    下游：llm_propose_round.py（srui310_qwen）读取 state.json 生成第 1 轮 proposals。
    """
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    if args.max_rounds is not None:
        cfg.setdefault("inner_loop", {})["max_rounds"] = args.max_rounds
    if args.early_stop is not None:
        cfg.setdefault("inner_loop", {})["early_stop"] = args.early_stop
    if args.max_outer_rounds is not None:
        cfg.setdefault("outer_loop", {})["max_rounds"] = args.max_outer_rounds
    if args.prune_max_remove is not None:
        cfg.setdefault("outer_loop", {})["prune_max_remove"] = args.prune_max_remove
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed

    data_dir_raw = args.data_dir or cfg["data_dir"]
    data_dir = (data_dir_raw if os.path.isabs(data_dir_raw)
                else os.path.normpath(os.path.join(os.path.dirname(args.config), data_dir_raw)))
    output_dir = args.output_dir or os.path.join(ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "step3_iterative")
    state_dir  = args.state_dir  or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(state_dir,  exist_ok=True)

    split_cfg  = cfg.get("split", {})
    fs_cfg     = cfg.get("feature_selection", {})
    ci_cfg     = cfg.get("class_imbalance", {})
    os_cfg     = cfg.get("oversampling", {})
    inner_cfg  = cfg.get("inner_loop", {})
    model_cfg  = cfg["model"]
    device        = args.device or model_cfg.get("device", "cpu")
    random_state  = split_cfg.get("random_state", 42)

    print("=" * 60)
    print("  Step3 Phase init：ML 初始化（srui310，GPU cuML）")
    print("=" * 60)

    split, X_train_s, X_val_s, X_test_s, base_scaler = _load_split_and_scale(cfg, data_dir, device, cache_path=getattr(args, "data_cache", None))
    print_split_info(split)

    l1_cw_raw = ci_cfg.get("l1_class_weight", "balanced")
    l1_class_weight = None if l1_cw_raw in (None, "null", "none") else l1_cw_raw
    F_base: list[str] = select_features(
        X=X_train_s, y=split.y_train,
        corr_threshold=fs_cfg.get("correlation_threshold", 0.85),
        mi_threshold=fs_cfg.get("mi_threshold", 0.005),
        vif_threshold=fs_cfg.get("vif_threshold", 10.0),
        l1_C=fs_cfg.get("l1_C", 0.1),
        random_state=random_state,
        l1_class_weight=l1_class_weight,
    )
    if not F_base:
        raise RuntimeError("特征选择后特征集为空，请检查 feature_selection 配置。")
    print(f"\n基线特征集 F_base：{len(F_base)} 个特征")

    X_train_os_base, y_train_os = apply_oversampling(
        X_train_s[F_base], split.y_train,
        method=os_cfg.get("method", "none"),
        random_state=os_cfg.get("random_state", random_state),
        k_neighbors=os_cfg.get("k_neighbors", 5),
        sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
    )

    best_cw = parse_class_weight(ci_cfg.get("pos_weight", 8))
    best_C  = float(ci_cfg.get("C", model_cfg.get("C", 1.0)))
    print(f"\n[超参配置] class_weight={best_cw}，C={best_C}（来自配置文件）")

    base_model, actual_device = init_lr_model(
        device=device, class_weight=best_cw,
        max_iter=model_cfg.get("max_iter", 1000),
        solver=model_cfg.get("solver", "lbfgs"),
        random_state=random_state, C=best_C,
    )
    val_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="roc_auc",
    )
    val_pr_auc_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="pr_auc",
    )
    print(f"  基线验证集 ROC-AUC（val_base）：{val_base:.4f}")
    print(f"  基线验证集 PR-AUC（val_pr_auc_base）：{val_pr_auc_base:.4f}")

    # validate_on_val 内部使用 clone，base_model 尚未拟合，需显式 fit
    base_model.fit(X_train_os_base, y_train_os)
    _val_probs_base = np.asarray(base_model.predict_proba(X_val_s[F_base]))[:, 1]

    # 在基线模型上搜索最优阈值，后续所有阶段固定使用此阈值
    ts_cfg = cfg.get("threshold_search", {})
    if ts_cfg.get("enabled", False):
        best_threshold = find_best_threshold(
            np.asarray(split.y_val).ravel(), _val_probs_base,
            metric=ts_cfg.get("metric", "f1_positive"),
            candidates=ts_cfg.get("candidates", None),
        )
        print(f"  [阈值搜索] 基线模型 threshold = {best_threshold:.4f}"
              f"（目标：{ts_cfg.get('metric', 'f1_positive')}，验证集）")
    else:
        best_threshold = float(ts_cfg.get("fixed_threshold", 0.5))
        print(f"  [阈值搜索] 禁用，使用固定阈值 {best_threshold}")

    val_f1_base = float(_f1_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
        pos_label=1,
    ))
    val_accuracy_base = float(_accuracy_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
    ))
    print(f"  基线验证集 正类F1（val_f1_base）：{val_f1_base:.4f}")
    print(f"  基线验证集 Accuracy（val_accuracy_base）：{val_accuracy_base:.4f}")

    ol_cfg = cfg.get("outer_loop", {})
    state = {
        "F_base":            F_base,
        "best_pos_w":        _cw_to_pos_w(best_cw),
        "best_C":            best_C,
        "val_base":          val_base,
        "val_pr_auc_base":   val_pr_auc_base,
        "val_f1_base":       val_f1_base,
        "val_accuracy_base": val_accuracy_base,
        "best_threshold":    best_threshold,
        "threshold_metric":  ts_cfg.get("metric", "f1_positive"),
        "actual_device":     actual_device,
        "available_cols":    split.available_cols,
        "data_dir":          data_dir,
        "output_dir":        output_dir,
        "max_rounds":        inner_cfg.get("max_rounds", 5),
        "max_outer_rounds":  ol_cfg.get("max_rounds", 3),
        "prune_max_remove":  ol_cfg.get("prune_max_remove", 5),
        "early_stop":        inner_cfg.get("early_stop", True),
    }
    with open(os.path.join(state_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    # 保存基础特征标准化参数（StandardScaler：均值 + 标准差），供还原回归方程使用
    base_scaler_params = {
        col: {"mean": float(m), "std": float(s)}
        for col, m, s in zip(split.available_cols, base_scaler.mean_, base_scaler.scale_)
    }
    with open(os.path.join(state_dir, "base_scaler.json"), "w", encoding="utf-8") as f:
        json.dump(base_scaler_params, f, ensure_ascii=False, indent=2)

    _save_iter_state(
        os.path.join(state_dir, "iter_state.json"),
        cumulative_cols=[],
        iteration_logs=[],
        base_cols=F_base,
    )

    # 保存基线模型，使早期无累积特征的外层轮次也能参与 best_model 比较
    ms_cfg = cfg.get("model_save", {})
    if ms_cfg.get("enabled", True):
        baseline_pkl = os.path.join(state_dir, "baseline_model.pkl")
        _save_model_pkl(base_model, baseline_pkl)
        print(f"  基线模型已保存: {baseline_pkl}")

    print(f"\n[Phase init] 完成 ✓")
    print(f"  F_base：{len(F_base)} 个特征，val_base={val_base:.4f}")
    print(f"  状态已保存到：{state_dir}/")
    print(f"  下一步：使用 srui310_qwen 运行 llm_propose_round.py --round 1 --state-dir {state_dir}")


# ============================================================
# Phase ml_round：每轮 ML 评估（srui310，GPU cuML）
# ============================================================

def run_ml_round(args: argparse.Namespace) -> None:
    """
    Phase ml_round（srui310）：加载 proposals_round_N.json → 执行 → 筛选 → CV 验证
                                → 更新 iter_state.json + cum_*_feats.parquet。
    若触发停止条件，写入 STOP 文件；否则写入 context_hint.txt 供下轮 LLM 使用。
    """
    round_num = args.round

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if getattr(args, "allow_recursive_features", None) is not None:
        cfg.setdefault("feature_skill", {})["allow_recursive_features"] = args.allow_recursive_features

    output_dir = args.output_dir or os.path.join(ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "step3_iterative")
    state_dir  = args.state_dir  or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)

    state_path     = os.path.join(state_dir, "state.json")
    iter_state_path = os.path.join(state_dir, "iter_state.json")
    proposals_path  = os.path.join(state_dir, f"proposals_round_{round_num}.json")

    for p in [state_path, iter_state_path, proposals_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺少文件: {p}")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    with open(iter_state_path, encoding="utf-8") as f:
        iter_state = json.load(f)
    with open(proposals_path, encoding="utf-8") as f:
        proposals_raw = json.load(f)

    data_dir     = args.data_dir or state["data_dir"]
    split_cfg    = cfg.get("split", {})
    fe_cfg       = cfg.get("feature_skill", {})
    ci_cfg       = cfg.get("class_imbalance", {})
    model_cfg    = cfg["model"]
    device       = args.device or model_cfg.get("device", "cpu")
    random_state = split_cfg.get("random_state", 42)

    F_base          = state["F_base"]
    best_cw        = _pos_w_to_cw(state["best_pos_w"])
    best_C         = state["best_C"]
    max_rounds     = state["max_rounds"]
    early_stop     = state.get("early_stop", True)
    outer_round_num = getattr(args, "outer_round", 1)

    cumulative_cols  = _unique_preserve_order(iter_state["cumulative_cols"])
    iteration_logs   = iter_state["iteration_logs"]
    proposal_registry = iter_state.get("proposal_registry", {})
    outer_loop_logs = iter_state.get("outer_loop_logs", [])
    # 方案B：上一轮大筛后存活的 F_base 子集（缺失则回退完整 F_base）。
    # 早停分支沿用此值，正常分支会基于本轮大筛重算。
    base_cols_prev = _unique_preserve_order(iter_state.get("base_cols") or F_base)

    print("=" * 60)
    print(f"  Step3 Phase ml_round：第 {round_num}/{max_rounds} 轮 ML（srui310，GPU cuML）")
    print(f"  累积新特征：{len(cumulative_cols)} 个")
    print(f"  收到 {len(proposals_raw)} 个 LLM 提案")
    print("=" * 60)

    split, X_train_s, X_val_s, X_test_s, _ = _load_split_and_scale(cfg, data_dir, device, cache_path=getattr(args, "data_cache", None))

    # 加载已有的累积新特征
    cum_train_path = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path   = os.path.join(state_dir, "cum_val_feats.parquet")
    cum_test_path  = os.path.join(state_dir, "cum_test_feats.parquet")
    cum_train_df: pd.DataFrame | None = None
    cum_val_df:   pd.DataFrame | None = None
    cum_test_df:  pd.DataFrame | None = None
    if cumulative_cols and os.path.exists(cum_train_path):
        cum_train_df = _drop_duplicate_columns(pd.read_parquet(cum_train_path))
        cum_val_df   = _drop_duplicate_columns(pd.read_parquet(cum_val_path))
        cum_test_df  = _drop_duplicate_columns(pd.read_parquet(cum_test_path))

    # 重建 FeatureProposal 对象
    proposals = [
        FeatureProposal(name=p["name"], expression=p["expression"], reason=p["reason"])
        for p in proposals_raw
    ]

    if not proposals:
        print("  [警告] LLM 未返回任何提案。")
        log = {
            "outer_round": outer_round_num, "round_num": round_num,
            "proposed_count": 0, "executable_count": 0,
            "accepted_cols": [], "cumulative_new_cols": list(cumulative_cols),
            "stopped_reason": "no_proposals", "proposals": [],
        }
        iteration_logs.append(log)
        _save_iter_state(iter_state_path, cumulative_cols, iteration_logs,
                         outer_loop_logs=outer_loop_logs,
                         proposal_registry=proposal_registry,
                         base_cols=base_cols_prev)
        if early_stop:
            _write_stop(state_dir, "no_proposals")
        return

    # FeatureSkill（不需要 LLM，仅用 execute + format_feedback）
    skill = FeatureSkill(
        client=None,
        max_proposals=fe_cfg.get("max_proposals", 12),
        min_train_corr=fe_cfg.get("min_train_corr", 0.02),
        corr_redundancy_threshold=fe_cfg.get("corr_redundancy_threshold", 0.85),
    )

    # 是否允许递归特征（表达式引用其它 LLM 衍生特征）；默认 True（与现状一致）。
    allow_recursive = fe_cfg.get("allow_recursive_features", True)
    if not allow_recursive:
        print("  [递归特征] 已禁用：仅保留仅由原始字段构成的一阶特征，"
              "引用衍生特征的提案将被排除。")

    # 将已接受特征的原始值重算后注入执行环境，使 LLM 可以在新表达式中引用它们
    prior_train = recompute_prior_features(split.X_train_raw, cumulative_cols, proposal_registry)
    prior_val   = recompute_prior_features(split.X_val_raw,   cumulative_cols, proposal_registry)
    prior_test  = recompute_prior_features(split.X_test_raw,  cumulative_cols, proposal_registry)

    # 执行表达式
    print(f"[执行] 在训练集、验证集、测试集上执行第 {round_num} 轮特征表达式...")
    new_train_raw = skill.execute(split.X_train_raw, proposals, prior_features=prior_train,
                                  allow_recursive_features=allow_recursive)
    new_val_raw   = skill.execute(split.X_val_raw,   proposals, prior_features=prior_val,
                                  allow_recursive_features=allow_recursive)
    new_test_raw  = skill.execute(split.X_test_raw,  proposals, prior_features=prior_test,
                                  allow_recursive_features=allow_recursive)

    # dict.fromkeys preserves first-occurrence order and removes duplicates
    # (LLM may propose the same name twice; duplicates cause a shape mismatch below)
    executable_names = list(dict.fromkeys(p.name for p in proposals if p.executable))
    if not executable_names:
        print("  [警告] 所有提案表达式执行失败。")
        log = {
            "outer_round": outer_round_num, "round_num": round_num,
            "proposed_count": len(proposals), "executable_count": 0,
            "accepted_cols": [], "cumulative_new_cols": list(cumulative_cols),
            "stopped_reason": "all_exec_failed",
            "proposals": [
                {"name": p.name, "expression": p.expression, "reason": p.reason,
                 "executable": p.executable, "exec_error": p.exec_error,
                 "accepted": False, "reject_reason": p.reject_reason}
                for p in proposals
            ],
        }
        iteration_logs.append(log)
        _save_iter_state(iter_state_path, cumulative_cols, iteration_logs,
                         outer_loop_logs=outer_loop_logs,
                         proposal_registry=proposal_registry,
                         base_cols=base_cols_prev)
        if early_stop:
            _write_stop(state_dir, "all_exec_failed")
        return

    # 新特征标准化（仅在训练集 fit）
    new_train_df = pd.DataFrame({name: new_train_raw[name] for name in executable_names})
    new_val_df   = pd.DataFrame(
        {name: new_val_raw.get(name,  pd.Series(0.0, index=split.X_val_raw.index))
         for name in executable_names}
    )
    new_test_df  = pd.DataFrame(
        {name: new_test_raw.get(name, pd.Series(0.0, index=split.X_test_raw.index))
         for name in executable_names}
    )
    new_scaler = StandardScaler()
    new_train_s = pd.DataFrame(new_scaler.fit_transform(new_train_df), columns=executable_names)
    new_val_s   = pd.DataFrame(new_scaler.transform(new_val_df),       columns=executable_names)
    new_test_s  = pd.DataFrame(new_scaler.transform(new_test_df),      columns=executable_names)

    # 更新 proposal_registry（记录每个成功执行特征的元数据，供外层剪枝提示词使用）
    for p in proposals:
        if p.executable and p.name not in proposal_registry:
            proposal_registry[p.name] = {
                "reason":      p.reason,
                "expression":  p.expression,
                "outer_round": outer_round_num,
                "inner_round": round_num,
                "train_corr":  0.0,
            }
    # 补充标准化参数（均值 + 标准差），供还原回归方程使用
    for i, name in enumerate(executable_names):
        if name in proposal_registry:
            proposal_registry[name]["scaler_mean"] = float(new_scaler.mean_[i])
            proposal_registry[name]["scaler_std"]  = float(new_scaler.scale_[i])

    # ── 联合大筛（全局特征集 select_features，方案B）─────────────────
    # 排除 F_base 和已累积特征中的同名列，避免 pd.concat 产生重复列名
    _all_existing = set(F_base) | set(cumulative_cols)
    _new_only_names = [n for n in executable_names if n not in _all_existing]
    _cand_parts = [X_train_s[F_base].reset_index(drop=True)]
    if cum_train_df is not None and cumulative_cols:
        _cand_parts.append(_take_existing_unique_columns(cum_train_df, cumulative_cols)[0].reset_index(drop=True))
    if _new_only_names:
        _cand_parts.append(new_train_s[_new_only_names].reset_index(drop=True))
    candidate_train_df = _concat_unique_columns(_cand_parts)

    print(f"\n[大筛] 第 {round_num} 轮：对全局特征集（{len(cumulative_cols)} 累积 + {len(_new_only_names)} 新候选）执行 select_features...")
    _fe_cfg = cfg.get("feature_selection", {})
    _l1_cw  = ci_cfg.get("l1_class_weight", "balanced")
    _l1_cw  = None if _l1_cw in (None, "null", "none") else _l1_cw
    # 预计算新候选特征与目标的 Pearson 相关性（供 LLM 反馈 + 外层剪枝提示词使用）
    _y_arr = np.asarray(split.y_train, dtype=np.float64)
    for p in proposals:
        if p.executable and p.name in new_train_s.columns:
            _feat = new_train_s[p.name].reset_index(drop=True).values
            if _feat.std() > 1e-8:
                p.train_corr = abs(float(np.corrcoef(_feat, _y_arr)[0, 1]))
                if p.name in proposal_registry:
                    proposal_registry[p.name]["train_corr"] = p.train_corr
    filtered_cols = select_features(
        X=candidate_train_df, y=split.y_train,
        corr_threshold=_fe_cfg.get("correlation_threshold", 0.95),
        mi_threshold=_fe_cfg.get("mi_threshold", 0.001),
        vif_threshold=_fe_cfg.get("vif_threshold", 30.0),
        l1_C=_fe_cfg.get("l1_C", 1.0),
        random_state=random_state,
        l1_class_weight=_l1_cw,
    )
    # F_base 与 LLM 衍生特征冗余时的取舍由 config 决定
    # （方案A=protect_base：F_base 不可删，删冗余 LLM；方案B=joint_filter：联合大筛对 F_base 同样生效）。
    _base_policy = _normalize_base_redundancy_policy(_fe_cfg.get("base_redundancy_policy", "joint_filter"))
    base_kept, new_cumulative_proposal = _resolve_base_redundancy(
        policy=_base_policy,
        F_base=F_base,
        filtered_cols=filtered_cols,
        candidate_train_df=candidate_train_df,
        corr_threshold=_fe_cfg.get("correlation_threshold", 0.95),
        vif_threshold=_fe_cfg.get("vif_threshold", 30.0),
    )
    # 更新提案的 accepted / reject_reason 状态
    _accepted_set = set(new_cumulative_proposal)
    for p in proposals:
        if p.executable:
            if p.name in _accepted_set:
                p.accepted = True
            elif not p.reject_reason:
                p.accepted = False
                p.reject_reason = "select_features_rejected"

    round_new = [c for c in new_cumulative_proposal if c not in set(cumulative_cols)]

    # 累积 parquet 改为"只增不减"的物理特征档案：保留磁盘上已物化的全部列
    # （含被大筛剔除 / 被后续 llm_prune 淘汰的列），仅追加本轮新物化的列。
    # 这样任何历史外层轮的 best_model 都能在物理列齐全的前提下被精确评估，不再
    # 依赖事后表达式重建。"当前活跃候选集"仍由 iter_state.cumulative_cols 单独管控，
    # 下游一律按 cumulative_cols / 模型 feature_cols 显式选列，物理档案中的多余列无害。
    #
    # 注意：必须直接从磁盘兜底读取已有档案——若上一轮剪枝把活跃集清空，则本轮
    # cumulative_cols 为空、上方加载块（受 `if cumulative_cols` 门控）不会读入
    # cum_*_df，此时若只凭内存帧保留会把磁盘档案覆盖丢失。
    def _load_phys(_path: str, _cached: "pd.DataFrame | None") -> "pd.DataFrame | None":
        if _cached is not None:
            return _cached
        if os.path.exists(_path):
            return _drop_duplicate_columns(pd.read_parquet(_path))
        return None
    _phys_train = _load_phys(cum_train_path, cum_train_df)
    _phys_val   = _load_phys(cum_val_path,   cum_val_df)
    _phys_test  = _load_phys(cum_test_path,  cum_test_df)
    _existing_set = set(_phys_train.columns) if _phys_train is not None else set()
    # 仅追加：本轮活跃集中、尚未物化、且本轮确实算出的新列
    _added_phys = [c for c in new_cumulative_proposal
                   if c not in _existing_set and c in new_train_s.columns]
    _pt, _pv, _pte = [], [], []
    if _phys_train is not None:
        _pt.append(_phys_train.reset_index(drop=True))
        _pv.append(_phys_val.reset_index(drop=True))
        _pte.append(_phys_test.reset_index(drop=True))
    if _added_phys:
        _pt.append(new_train_s[_added_phys].reset_index(drop=True))
        _pv.append(new_val_s[_added_phys].reset_index(drop=True))
        _pte.append(new_test_s[_added_phys].reset_index(drop=True))
    if _pt:
        _concat_unique_columns(_pt).to_parquet(cum_train_path, index=False)
        _concat_unique_columns(_pv).to_parquet(cum_val_path,   index=False)
        _concat_unique_columns(_pte).to_parquet(cum_test_path,  index=False)
    cumulative_cols = new_cumulative_proposal
    print(f"  → 大筛完成，新增 {len(round_new)} 个特征，累积共 {len(cumulative_cols)} 个"
          f"（物理档案保留 {len(_existing_set | set(_added_phys))} 列）。")

    stopped_reason = "max_rounds" if round_num >= max_rounds else ""

    log = {
        "outer_round":         outer_round_num,
        "round_num":           round_num,
        "proposed_count":      len(proposals),
        "executable_count":    len(executable_names),
        "accepted_cols":       list(round_new),
        "cumulative_new_cols": list(cumulative_cols),
        "stopped_reason":      stopped_reason,
        "proposals": [
            {
                "name": p.name, "expression": p.expression, "reason": p.reason,
                "executable": p.executable, "exec_error": p.exec_error,
                "train_corr": p.train_corr,
                "accepted": p.accepted, "reject_reason": p.reject_reason,
            }
            for p in proposals
        ],
    }
    iteration_logs.append(log)

    # 写 context_hint.txt 供下轮 LLM 使用
    context_hint = skill.format_feedback(
        proposals=proposals,
        round_num=round_num,
        best_val_auc=0.0,
        val_auc_gain=0.0,
    )
    with open(os.path.join(state_dir, "context_hint.txt"), "w", encoding="utf-8") as f:
        f.write(context_hint)

    _save_iter_state(
        iter_state_path,
        cumulative_cols,
        iteration_logs,
        outer_loop_logs=outer_loop_logs,
        proposal_registry=proposal_registry,
        base_cols=base_kept,
    )

    if stopped_reason:
        print(f"\n  [停止] 触发停止条件：{stopped_reason}")
        _write_stop(state_dir, stopped_reason)
    else:
        print(f"\n[Phase ml_round {round_num}] 完成 ✓")
        print(f"  下一步：使用 srui310_qwen 运行 llm_propose_round.py --round {round_num + 1}")


# ============================================================
# Phase final：最终训练 + 评估（srui310，GPU cuML）
# ============================================================

def run_final(args: argparse.Namespace) -> None:
    """
    Phase final（srui310）：加载累积特征 → 最终 LR 训练 → 阈值搜索 → 测试集评估 → 保存结果。
    """
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed

    output_dir = args.output_dir or os.path.join(ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "step3_iterative")
    state_dir  = args.state_dir  or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)

    state_path      = os.path.join(state_dir, "state.json")
    iter_state_path = os.path.join(state_dir, "iter_state.json")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    with open(iter_state_path, encoding="utf-8") as f:
        iter_state = json.load(f)

    data_dir      = args.data_dir or state["data_dir"]
    split_cfg     = cfg.get("split", {})
    ts_cfg        = cfg.get("threshold_search", {})
    ci_cfg        = cfg.get("class_imbalance", {})
    os_cfg        = cfg.get("oversampling", {})
    model_cfg     = cfg["model"]
    device        = args.device or model_cfg.get("device", "cpu")
    random_state  = split_cfg.get("random_state", 42)

    field_descriptions, _, labels, _ = load_description(data_dir)

    F_base    = state["F_base"]
    best_cw   = _pos_w_to_cw(state["best_pos_w"])
    best_C    = state["best_C"]
    val_base  = state["val_base"]
    best_threshold  = float(state.get("best_threshold", ts_cfg.get("fixed_threshold", 0.5)))
    threshold_metric = state.get("threshold_metric", ts_cfg.get("metric", "f1_positive"))

    cumulative_cols = _unique_preserve_order(iter_state["cumulative_cols"])
    iteration_logs  = iter_state["iteration_logs"]
    # 方案B：使用联合大筛后存活的 F_base 子集（缺失则回退完整 F_base）。
    base_cols = _unique_preserve_order(iter_state.get("base_cols") or F_base)

    print("=" * 60)
    print("  Step3 Phase final：最终评估（srui310，GPU cuML）")
    print(f"  累积新特征：{len(cumulative_cols)} 个")
    print("=" * 60)

    split, X_train_s, X_val_s, X_test_s, _ = _load_split_and_scale(cfg, data_dir, device, cache_path=getattr(args, "data_cache", None))
    print_split_info(split)

    cum_train_path = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path   = os.path.join(state_dir, "cum_val_feats.parquet")
    cum_test_path  = os.path.join(state_dir, "cum_test_feats.parquet")
    cum_test_df: pd.DataFrame | None = None

    if cumulative_cols and os.path.exists(cum_train_path):
        cum_train_df = _drop_duplicate_columns(pd.read_parquet(cum_train_path))
        cum_val_df   = _drop_duplicate_columns(pd.read_parquet(cum_val_path))
        cum_test_df  = _drop_duplicate_columns(pd.read_parquet(cum_test_path))
        # 每轮大筛已保证全局一致性，最终直接使用累积特征集，无需二次精筛
        X_train_aug  = _concat_unique_columns(
            [X_train_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_train_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        X_val_aug    = _concat_unique_columns(
            [X_val_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_val_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        X_test_final = _concat_unique_columns(
            [X_test_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_test_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        final_cols = _unique_preserve_order(base_cols + cumulative_cols)
        final_model, actual_device = init_lr_model(
            device=device, class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state, C=best_C,
        )
        X_train_os_aug, y_train_os_aug = apply_oversampling(
            X_train_aug, split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        final_model.fit(X_train_os_aug, y_train_os_aug)
        X_val_final  = X_val_aug
    else:
        print("  [注意] 无新特征被接纳，回退至基线模型。")
        final_cols = F_base
        final_model, actual_device = init_lr_model(
            device=device, class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state, C=best_C,
        )
        X_train_os_base, y_train_os_base = apply_oversampling(
            X_train_s[F_base], split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        final_model.fit(X_train_os_base, y_train_os_base)
        X_test_final = X_test_s
        X_val_final  = X_val_s

    print(f"  [阈值] 使用基线模型确定的固定阈值 {best_threshold:.4f}")

    test_results = evaluate_lr(
        final_model, X_test_final, split.y_test, final_cols,
        "测试集", threshold=best_threshold,
    )
    print_lr_report(test_results, experiment_name="step3_iterative")

    total_rounds = len(iteration_logs)
    stop_reason  = iteration_logs[-1]["stopped_reason"] if iteration_logs else "no_loop"

    metadata = {
        "experiment":         "step3_iterative",
        "n_candidates":       len(split.available_cols),
        "n_base_features":    len(F_base),
        "n_new_features":     len(cumulative_cols),
        "new_feature_cols":   cumulative_cols,
        "n_llm_in_final":     len([c for c in final_cols if c not in set(F_base)]),
        "final_feature_cols": final_cols,
        "val_base":           val_base,
        "class_weight":       str(best_cw),
        "C":                  best_C,
        "chosen_threshold":   best_threshold,
        "threshold_metric":   threshold_metric,
        "oversampling_method": os_cfg.get("method", "none"),
        "total_inner_rounds": total_rounds,
        "max_inner_rounds":   state["max_rounds"],
        "max_outer_rounds":   state.get("max_outer_rounds", "unknown"),
        "stopped_reason":     stop_reason,
        "device":             actual_device,
    }
    save_results_json(test_results, os.path.join(output_dir, "test_results_final.json"), metadata)

    # 日志分开保存，不塞入 test_results_final.json
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    # inner_loop_log 按外层轮次分组（iteration_logs 中每条已含 outer_round 字段）
    _inner_grouped_f: dict[int, list] = {}
    for _log in iteration_logs:
        _inner_grouped_f.setdefault(_log.get("outer_round", 0), []).append(_log)
    inner_loop_log_f = [
        {"outer_round": _or, "inner_logs": _inner_grouped_f[_or]}
        for _or in sorted(_inner_grouped_f)
    ]
    with open(os.path.join(logs_dir, "inner_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(inner_loop_log_f, f, ensure_ascii=False, indent=2)
    outer_loop_logs_for_save = [{
        "outer_round":               0,
        "val_auc_before_pruning":    state.get("val_base", 0.0),
        "val_pr_auc_before_pruning": state.get("val_pr_auc_base", 0.0),
        "val_f1_before_pruning":     state.get("val_f1_base", 0.0),
        "val_accuracy_before_pruning": state.get("val_accuracy_base", 0.0),
        "features_before_pruning":   [],
        "features_after_pruning":    [],
        "pruned_features":           [],
        "prune_reasons":             {},
    }]
    outer_loop_logs_for_save.extend(iter_state.get("outer_loop_logs", []))
    outer_eval_path = os.path.join(state_dir, "outer_eval.json")
    if os.path.exists(outer_eval_path):
        with open(outer_eval_path, encoding="utf-8") as f:
            _oe = json.load(f)
        _logged_rounds = {rec["outer_round"] for rec in outer_loop_logs_for_save}
        _last_or = _oe.get("outer_round", 0)
        if _last_or and _last_or not in _logged_rounds:
            outer_loop_logs_for_save.append({
                "outer_round":               _last_or,
                "val_auc_before_pruning":    _oe.get("val_auc", 0.0),
                "val_pr_auc_before_pruning": _oe.get("val_pr_auc", 0.0),
                "val_f1_before_pruning":     _oe.get("val_f1", 0.0),
                "val_accuracy_before_pruning": _oe.get("val_accuracy", 0.0),
                "features_before_pruning":   _oe.get("cumulative_cols", []),
            })
    with open(os.path.join(logs_dir, "outer_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(outer_loop_logs_for_save, f, ensure_ascii=False, indent=2)

    _sample_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()] \
        if getattr(args, "sample_indices", "") else []
    save_sample_cases(output_dir, split.X_test_raw, split.y_test,
                      test_results["probabilities"], best_threshold, _sample_indices)

    # ── 模型序列化：final_model + best_model ────────────────────
    ms_cfg = cfg.get("model_save", {})
    if ms_cfg.get("enabled", True):
        models_dir = os.path.join(output_dir, "models")
        os.makedirs(models_dir, exist_ok=True)
        best_metric_key = _normalize_best_metric(ms_cfg.get("best_metric", "val_roc_auc"))

        # 加载共用的基础特征标准化参数和 proposal_registry
        base_scaler_path = os.path.join(state_dir, "base_scaler.json")
        base_scaler_dict = {}
        if os.path.exists(base_scaler_path):
            with open(base_scaler_path, encoding="utf-8") as f:
                base_scaler_dict = json.load(f)
        proposal_registry = iter_state.get("proposal_registry", {})

        # 保存最终模型 + 方程元数据
        final_pkl = os.path.join(models_dir, "final_model.pkl")
        _save_model_pkl(final_model, final_pkl)
        eq_info_final = _build_equation_info(
            final_model, final_cols, base_scaler_dict, proposal_registry
        )
        final_info = {
            "type":             "final_model",
            "outer_round":      state.get("max_outer_rounds", "unknown"),
            "feature_cols":     final_cols,
            "chosen_threshold": best_threshold,
            "threshold_metric": threshold_metric,
            "test_auc":         test_results["auc"],
            "test_pr_auc":      test_results["pr_auc"],
            "test_pos_f1":      test_results["pos_f1"],
            "test_metrics":     _compact_eval_results(test_results),
            **eq_info_final,
        }
        with open(os.path.join(models_dir, "final_model_info.json"), "w", encoding="utf-8") as f:
            json.dump(final_info, f, ensure_ascii=False, indent=2)

        # 确定最优外层轮次（显式把 outer_loop=0 基线纳入候选）。
        # sweep 快照语义：outer_loop=k 的 best_model = max(baseline, outer1..outerk)。
        outer_loop_logs_all = [{
            "outer_round":               0,
            "val_auc_before_pruning":    state.get("val_base", 0.0),
            "val_pr_auc_before_pruning": state.get("val_pr_auc_base", 0.0),
            "val_f1_before_pruning":     state.get("val_f1_base", 0.0),
            "val_accuracy_before_pruning": state.get("val_accuracy_base", 0.0),
            "features_before_pruning":   [],
            "features_after_pruning":    [],
            "pruned_features":           [],
            "prune_reasons":             {},
        }]
        outer_loop_logs_all.extend(iter_state.get("outer_loop_logs", []))
        outer_eval_path = os.path.join(state_dir, "outer_eval.json")
        latest_or = 0
        if os.path.exists(outer_eval_path):
            with open(outer_eval_path, encoding="utf-8") as f:
                oe = json.load(f)
            logged_rounds = {rec["outer_round"] for rec in outer_loop_logs_all}
            last_or = oe.get("outer_round", 0)
            latest_or = last_or or 0
            if last_or and last_or not in logged_rounds:
                outer_loop_logs_all.append({
                    "outer_round":               last_or,
                    "val_auc_before_pruning":    oe.get("val_auc", 0.0),
                    "val_pr_auc_before_pruning": oe.get("val_pr_auc", 0.0),
                    "val_f1_before_pruning":     oe.get("val_f1", 0.0),
                    "val_accuracy_before_pruning": oe.get("val_accuracy", 0.0),
                    "features_before_pruning":   oe.get("cumulative_cols", []),
                })

        # 补全候选轮次：outer_loop_logs 仅由 llm_prune 填充；当某些外层轮次关闭了
        # Pruning Agent（消融实验）而未经过 llm_prune 时，这些轮次不会自动进入候选。
        # 这里直接从各轮的 interim_model_outer{N}_info.json 读取验证指标补入候选，
        # 确保 best_model = max(baseline, outer1..outer_latest) 不漏掉任何已运行的外层轮次。
        # 仅纳入 outer_round ≤ 当前最新轮次（latest_or），避免历史残留文件干扰；
        # 对正常（开启剪枝）的运行而言，相关轮次已在候选中，此处为无操作。
        logged_rounds = {rec["outer_round"] for rec in outer_loop_logs_all}
        for _fn in sorted(os.listdir(state_dir)):
            if not (_fn.startswith("interim_model_outer") and _fn.endswith("_info.json")):
                continue
            try:
                with open(os.path.join(state_dir, _fn), encoding="utf-8") as f:
                    _ii = json.load(f)
            except Exception:
                continue
            _ir = _ii.get("outer_round")
            if not isinstance(_ir, int) or _ir in logged_rounds:
                continue
            if latest_or and _ir > latest_or:
                continue
            outer_loop_logs_all.append({
                "outer_round":                 _ir,
                "val_auc_before_pruning":      _ii.get("val_roc_auc", 0.0),
                "val_pr_auc_before_pruning":   _ii.get("val_pr_auc", 0.0),
                "val_f1_before_pruning":       _ii.get("val_f1_positive", 0.0),
                "val_accuracy_before_pruning": _ii.get("val_accuracy", 0.0),
                "features_before_pruning":     _ii.get("feature_cols", []),
            })
            logged_rounds.add(_ir)

        log_key = _best_metric_log_key(best_metric_key)
        best_log = max(outer_loop_logs_all, key=lambda r: r.get(log_key, 0.0))
        best_or       = best_log["outer_round"]
        best_val_value = best_log.get(log_key, 0.0)

        if best_or == 0:
            best_src_pkl = os.path.join(state_dir, "baseline_model.pkl")
            best_info_base = {
                "outer_round":     0,
                "feature_cols":    F_base,
                "cumulative_cols": [],
                "val_roc_auc":     state.get("val_base", 0.0),
                "val_pr_auc":      state.get("val_pr_auc_base", 0.0),
                "val_f1_positive": state.get("val_f1_base", 0.0),
                "val_accuracy":    state.get("val_accuracy_base", 0.0),
            }
            if os.path.exists(best_src_pkl):
                try:
                    import joblib
                    _baseline_model = joblib.load(best_src_pkl)
                    best_info_base.update(
                        _build_equation_info(_baseline_model, F_base, base_scaler_dict, proposal_registry)
                    )
                except Exception as e:
                    print(f"  [警告] 基线模型方程信息生成失败：{e}")
        else:
            best_src_pkl  = os.path.join(state_dir, f"interim_model_outer{best_or}.pkl")
            best_src_info = os.path.join(state_dir, f"interim_model_outer{best_or}_info.json")
            best_info_base = {}
            if os.path.exists(best_src_info):
                with open(best_src_info, encoding="utf-8") as f:
                    best_info_base = json.load(f)

        # Analyst vars — populated inside the best model block below
        _analyst_best_model       = None
        _analyst_best_cols: list[str] | None = None
        _analyst_best_test_results: dict | None = None

        if os.path.exists(best_src_pkl):
            shutil.copy2(best_src_pkl, os.path.join(models_dir, "best_model.pkl"))
            import joblib
            best_model_for_eval = joblib.load(best_src_pkl)
            best_feature_cols = best_info_base.get("feature_cols")
            if not best_feature_cols:
                best_cumulative_cols = best_info_base.get(
                    "cumulative_cols", best_log.get("features_before_pruning", [])
                )
                # 优先用该轮存活的 F_base 子集；缺失则回退完整 F_base。
                _best_base_cols = _unique_preserve_order(best_info_base.get("base_cols") or base_cols)
                best_feature_cols = _best_base_cols + [c for c in best_cumulative_cols if c not in set(_best_base_cols)]
                best_info_base["feature_cols"] = best_feature_cols
            _analyst_best_model = best_model_for_eval
            _analyst_best_cols  = best_feature_cols
            best_eval_fields = {}
            try:
                # best_model 可能来自早期外层轮次，其特征列可能已被后续 llm_prune
                # 从 cum_test_feats.parquet 中删除。先尝试从 proposal_registry 重建缺失列。
                _best_new_cols = [c for c in best_feature_cols if c not in X_test_s.columns]
                _missing_in_cum = (
                    [c for c in _best_new_cols if c not in cum_test_df.columns]
                    if cum_test_df is not None else _best_new_cols
                )
                if _missing_in_cum:
                    _rebuilt = _rebuild_pruned_test_cols(
                        _missing_in_cum, proposal_registry, split.X_test_raw
                    )
                    if _rebuilt:
                        _extra_df = pd.DataFrame(_rebuilt)
                        cum_test_df = (
                            _concat_unique_columns([cum_test_df.reset_index(drop=True), _extra_df])
                            if cum_test_df is not None else _extra_df
                        )
                    _still_missing = [c for c in _missing_in_cum if c not in _rebuilt]
                    if _still_missing:
                        print(f"  [警告] best_model 有 {len(_still_missing)} 个特征无法重建"
                              f"（无 expression）：{_still_missing}")
                X_test_best = _build_eval_frame_for_cols(best_feature_cols, X_test_s, cum_test_df)
                best_test_results = evaluate_lr(
                    best_model_for_eval, X_test_best, split.y_test, best_feature_cols,
                    "测试集", threshold=best_threshold,
                )
                _analyst_best_test_results = best_test_results
                best_eval_fields = {
                    "test_auc":     best_test_results["auc"],
                    "test_pr_auc":  best_test_results["pr_auc"],
                    "test_pos_f1":  best_test_results["pos_f1"],
                    "test_metrics": _compact_eval_results(best_test_results),
                }
                _best_meta = {
                    **metadata,
                    "model_type":            "best_model",
                    "best_outer_round":      best_or,
                    "selection_metric":      best_metric_key,
                    "best_val_metric_value": best_val_value,
                    "feature_cols":          best_feature_cols,
                    "n_new_features":        len([c for c in best_feature_cols if c not in set(F_base)]),
                }
                save_results_json(
                    best_test_results,
                    os.path.join(output_dir, "test_results_best.json"),
                    _best_meta,
                )
            except Exception as e:
                best_eval_fields = {"test_evaluation_error": str(e)}
            best_info = {
                "type":             "best_model",
                "selection_metric": best_metric_key,
                "best_outer_round": best_or,
                "best_val_metric_value": best_val_value,
                "chosen_threshold": best_threshold,
                "threshold_metric": threshold_metric,
                **best_eval_fields,
                **{k: v for k, v in best_info_base.items() if k != "type"},
            }
            with open(os.path.join(models_dir, "best_model_info.json"), "w", encoding="utf-8") as f:
                json.dump(best_info, f, ensure_ascii=False, indent=2)
            is_same = (best_info.get("feature_cols") == final_cols)
            print(f"\n[模型保存] 最优外层轮次：第 {best_or} 轮"
                  f"（{best_metric_key} = {best_val_value:.4f}）"
                  + ("  ← 与 final_model 相同" if is_same else ""))
            print(f"  final_model → {final_pkl}")
            print(f"  best_model  → {os.path.join(models_dir, 'best_model.pkl')}")
        else:
            print(f"  [警告] 未找到外层第 {best_or} 轮的模型文件（跳过 best_model 保存）。"
                  "  请确认 init/outer_eval 阶段已开启 model_save.enabled。")

        # Save analyst input for phase analyst (PYTHON_LLM) to consume
        _save_analyst_input(
            state_dir=state_dir,
            output_dir=output_dir,
            labels=labels,
            field_descriptions=field_descriptions,
            split=split,
            state=state,
            iter_state=iter_state,
            final_model=final_model,
            final_cols=final_cols,
            final_test_results=test_results,
            F_base=F_base,
            proposal_registry=proposal_registry,
            best_model=_analyst_best_model,
            best_feature_cols=_analyst_best_cols,
            best_outer_round=best_or,
            best_test_results=_analyst_best_test_results,
        )

    print(f"\n{'=' * 60}")
    print(f"  实验三完成！测试集 ROC-AUC = {test_results['auc']:.4f}  "
          f"PR-AUC = {test_results['pr_auc']:.4f}  "
          f"正类 F1 = {test_results['pos_f1']:.4f}")
    print(f"  累积接受新特征：{cumulative_cols}")
    print(f"  结果已保存至：{output_dir}")
    print(f"{'=' * 60}")


# ============================================================
# Phase outer_eval：外层循环 ML 评估（srui310，GPU cuML）
# ============================================================

def run_outer_eval(args: argparse.Namespace) -> None:
    """
    Phase outer_eval（srui310）：
    加载当前累积特征 → 训练中间 LR → 计算多维特征统计 → 构造 LLM 剪枝提示词
    → 保存 pruning_prompt_{outer_round}.txt 和 outer_eval.json。
    下游：--phase llm_prune（srui310_qwen）读取提示词并调用 LLM 进行特征剪枝。
    """
    outer_round = args.outer_round

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)

    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "step3_iterative"
    )
    state_dir = args.state_dir or os.path.join(output_dir, "_state")
    os.makedirs(output_dir, exist_ok=True)

    for p in [os.path.join(state_dir, "state.json"),
              os.path.join(state_dir, "iter_state.json")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺少文件: {p}")

    with open(os.path.join(state_dir, "state.json"), encoding="utf-8") as f:
        state = json.load(f)
    with open(os.path.join(state_dir, "iter_state.json"), encoding="utf-8") as f:
        iter_state = json.load(f)

    data_dir         = args.data_dir or state["data_dir"]
    split_cfg        = cfg.get("split", {})
    ci_cfg           = cfg.get("class_imbalance", {})
    os_cfg           = cfg.get("oversampling", {})
    model_cfg        = cfg["model"]
    ol_cfg           = cfg.get("outer_loop", {})
    device           = args.device or model_cfg.get("device", "cpu")
    random_state     = split_cfg.get("random_state", 42)

    _, _, labels, _  = load_description(data_dir)

    F_base           = state["F_base"]
    best_cw          = _pos_w_to_cw(state["best_pos_w"])
    best_C           = state["best_C"]
    val_base         = state["val_base"]
    best_threshold   = float(state.get("best_threshold", 0.5))
    max_outer_rounds = state.get("max_outer_rounds", ol_cfg.get("max_rounds", 3))
    prune_max_remove = state.get("prune_max_remove", ol_cfg.get("prune_max_remove", 5))
    cumulative_cols  = _unique_preserve_order(iter_state["cumulative_cols"])
    proposal_registry = iter_state.get("proposal_registry", {})
    outer_loop_logs  = iter_state.get("outer_loop_logs", [])
    # 使用联合大筛后存活的 F_base 子集（缺失则回退完整 F_base）。
    base_cols = _unique_preserve_order(iter_state.get("base_cols") or F_base)

    print("=" * 60)
    print(f"  Step3 Phase outer_eval：外层第 {outer_round}/{max_outer_rounds} 轮（srui310）")
    print(f"  累积新特征：{len(cumulative_cols)} 个")
    print("=" * 60)

    split, X_train_s, X_val_s, _, _ = _load_split_and_scale(
        cfg, data_dir, device, cache_path=getattr(args, "data_cache", None)
    )

    cum_train_path = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path   = os.path.join(state_dir, "cum_val_feats.parquet")

    if cumulative_cols and os.path.exists(cum_train_path):
        cum_train_df = _drop_duplicate_columns(pd.read_parquet(cum_train_path))
        cum_val_df   = _drop_duplicate_columns(pd.read_parquet(cum_val_path))
        X_train_aug = _concat_unique_columns(
            [X_train_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_train_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        X_val_aug = _concat_unique_columns(
            [X_val_s[base_cols].reset_index(drop=True),
             _take_existing_unique_columns(cum_val_df, cumulative_cols)[0].reset_index(drop=True)],
        )
        interim_cols = _unique_preserve_order(base_cols + cumulative_cols)

        # 训练中间 LR，获取系数（不接触测试集）
        interim_model, _ = init_lr_model(
            device=device, class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state, C=best_C,
        )
        X_train_os_aug, y_train_os_aug = apply_oversampling(
            X_train_aug, split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        interim_model.fit(X_train_os_aug, y_train_os_aug)
        val_auc = FeatureSkill.validate_on_val(
            interim_model, X_train_os_aug, y_train_os_aug, X_val_aug, split.y_val, interim_cols,
            metric="roc_auc",
        )
        val_pr_auc = FeatureSkill.validate_on_val(
            interim_model, X_train_os_aug, y_train_os_aug, X_val_aug, split.y_val, interim_cols,
            metric="pr_auc",
        )
        _val_probs_int = np.asarray(interim_model.predict_proba(X_val_aug[interim_cols]))[:, 1]
        val_f1 = float(_f1_score(
            np.asarray(split.y_val).ravel(),
            (_val_probs_int >= best_threshold).astype(int),
            pos_label=1,
        ))
        val_accuracy = float(_accuracy_score(
            np.asarray(split.y_val).ravel(),
            (_val_probs_int >= best_threshold).astype(int),
        ))
        print(f"  中间模型 验证集 ROC-AUC = {val_auc:.4f}（基线 {val_base:.4f}，增益 {val_auc - val_base:+.4f}）")
        print(f"  中间模型 验证集 PR-AUC  = {val_pr_auc:.4f}")
        print(f"  中间模型 验证集 正类F1   = {val_f1:.4f}")
        print(f"  中间模型 验证集 Accuracy = {val_accuracy:.4f}")

        # 保存中间模型（供 run_final 选择最优外层轮次时加载）
        ms_cfg = cfg.get("model_save", {})
        if ms_cfg.get("enabled", True):
            interim_pkl = os.path.join(state_dir, f"interim_model_outer{outer_round}.pkl")
            _save_model_pkl(interim_model, interim_pkl)

            # 加载基础特征标准化参数 + 构造回归方程元数据
            base_scaler_path = os.path.join(state_dir, "base_scaler.json")
            base_scaler_dict = {}
            if os.path.exists(base_scaler_path):
                with open(base_scaler_path, encoding="utf-8") as f:
                    base_scaler_dict = json.load(f)
            eq_info = _build_equation_info(
                interim_model, interim_cols, base_scaler_dict, proposal_registry
            )
            interim_info = {
                "outer_round":      outer_round,
                "feature_cols":     interim_cols,
                "cumulative_cols":  cumulative_cols,
                "base_cols":        base_cols,
                "val_roc_auc":      val_auc,
                "val_pr_auc":       val_pr_auc,
                "val_f1_positive":  val_f1,
                "val_accuracy":     val_accuracy,
                **eq_info,
            }
            info_path = os.path.join(state_dir, f"interim_model_outer{outer_round}_info.json")
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(interim_info, f, ensure_ascii=False, indent=2)
            print(f"  中间模型已保存: {interim_pkl}")

        # 计算多维特征统计量（LR系数、Pearson|r|、Spearman|ρ|、MI、特征间最大|r|）
        feature_stats = _compute_feature_stats(
            model=interim_model,
            X_train=X_train_aug,
            y_train=split.y_train,
            all_cols=interim_cols,
            F_base=F_base,
            proposal_registry=proposal_registry,
        )
        pairwise_summary = _pairwise_corr_summary(
            X_train=X_train_aug, cols=cumulative_cols, threshold=0.5, top_k=10
        )

        # 构造 LLM 剪枝提示词并保存
        pruning_prompt = _build_pruning_prompt(
            feature_stats=feature_stats,
            cumulative_cols=cumulative_cols,
            F_base=F_base,
            val_auc=val_auc,
            val_auc_base=val_base,
            outer_round=outer_round,
            max_outer_rounds=max_outer_rounds,
            pairwise_summary=pairwise_summary,
            outer_loop_logs=outer_loop_logs,
            labels=labels,
        )
        prompt_path = os.path.join(state_dir, f"pruning_prompt_{outer_round}.txt")
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(pruning_prompt)

        # 保存评估元数据供 llm_prune phase 读取
        eval_meta = {
            "outer_round":       outer_round,
            "val_auc":           val_auc,
            "val_pr_auc":        val_pr_auc,
            "val_f1":            val_f1,
            "val_accuracy":      val_accuracy,
            "cumulative_cols":   cumulative_cols,
            "prune_max_remove":  prune_max_remove,
        }
        with open(os.path.join(state_dir, "outer_eval.json"), "w", encoding="utf-8") as f:
            json.dump(eval_meta, f, ensure_ascii=False, indent=2)

        print(f"\n[Phase outer_eval {outer_round}] 完成 ✓")
        print(f"  剪枝提示词已保存: {prompt_path}")
        print(f"  下一步：使用 srui310_qwen 运行 --phase llm_prune --outer-round {outer_round}")
    else:
        # 无累积特征：将 baseline_model.pkl 复制为本轮中间模型
        val_pr_auc_base = state.get("val_pr_auc_base", 0.0)
        val_f1_base     = state.get("val_f1_base", 0.0)
        val_accuracy_base = state.get("val_accuracy_base", 0.0)
        ms_cfg = cfg.get("model_save", {})
        if ms_cfg.get("enabled", True):
            baseline_pkl = os.path.join(state_dir, "baseline_model.pkl")
            interim_pkl  = os.path.join(state_dir, f"interim_model_outer{outer_round}.pkl")
            if os.path.exists(baseline_pkl):
                shutil.copy2(baseline_pkl, interim_pkl)
                # 写入本轮信息文件
                base_scaler_path = os.path.join(state_dir, "base_scaler.json")
                base_scaler_dict = {}
                if os.path.exists(base_scaler_path):
                    with open(base_scaler_path, encoding="utf-8") as f:
                        base_scaler_dict = json.load(f)
                info_path = os.path.join(state_dir, f"interim_model_outer{outer_round}_info.json")
                with open(info_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "outer_round":     outer_round,
                        "feature_cols":    F_base,
                        "cumulative_cols": [],
                        "val_roc_auc":     val_base,
                        "val_pr_auc":      val_pr_auc_base,
                        "val_f1_positive": val_f1_base,
                        "val_accuracy":    val_accuracy_base,
                    }, f, ensure_ascii=False, indent=2)
                print(f"  [Phase outer_eval] 无累积特征，基线模型已保存为: {interim_pkl}")
            else:
                print("  [Phase outer_eval] 无累积特征且未找到 baseline_model.pkl，跳过中间模型保存。")
        with open(os.path.join(state_dir, "outer_eval.json"), "w", encoding="utf-8") as f:
            json.dump({
                "outer_round":      outer_round,
                "val_auc":          val_base,
                "val_pr_auc":       val_pr_auc_base,
                "val_f1":           val_f1_base,
                "val_accuracy":     val_accuracy_base,
                "cumulative_cols":  [],
                "prune_max_remove": prune_max_remove,
            }, f, ensure_ascii=False, indent=2)
        print("[Phase outer_eval] 无累积特征，跳过中间模型训练。")


# ============================================================
# Phase llm_prune：外层循环 LLM 剪枝（srui310_qwen）
# ============================================================

def run_llm_prune(args: argparse.Namespace) -> None:
    """
    Phase llm_prune（srui310_qwen）：
    读取 outer_eval.json + pruning_prompt_{outer_round}.txt
    → 调用 LLM 进行特征剪枝 → 验证结果 → 更新 iter_state.json（cumulative_cols）
    → 更新 outer_loop_logs → 删除被剪枝特征对应的 parquet 列（节约存储）。
    """
    outer_round = args.outer_round

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "step3_iterative"
    )
    state_dir = args.state_dir or os.path.join(output_dir, "_state")

    iter_state_path   = os.path.join(state_dir, "iter_state.json")
    outer_eval_path   = os.path.join(state_dir, "outer_eval.json")
    prompt_path       = os.path.join(state_dir, f"pruning_prompt_{outer_round}.txt")
    cum_train_path    = os.path.join(state_dir, "cum_train_feats.parquet")
    cum_val_path      = os.path.join(state_dir, "cum_val_feats.parquet")
    cum_test_path     = os.path.join(state_dir, "cum_test_feats.parquet")

    for p in [iter_state_path, outer_eval_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺少文件: {p}（请先运行 --phase outer_eval）")

    with open(iter_state_path, encoding="utf-8") as f:
        iter_state = json.load(f)
    with open(outer_eval_path, encoding="utf-8") as f:
        outer_eval = json.load(f)
    pruning_prompt = ""
    if os.path.exists(prompt_path):
        with open(prompt_path, encoding="utf-8") as f:
            pruning_prompt = f.read()

    cumulative_cols  = _unique_preserve_order(outer_eval["cumulative_cols"])
    prune_max_remove = outer_eval.get("prune_max_remove", 5)
    val_auc          = outer_eval.get("val_auc", 0.0)
    val_pr_auc       = outer_eval.get("val_pr_auc", 0.0)
    val_f1           = outer_eval.get("val_f1", 0.0)

    print("=" * 60)
    print(f"  Step3 Phase llm_prune：外层第 {outer_round} 轮剪枝（srui310_qwen）")
    print(f"  候选特征数：{len(cumulative_cols)}")
    print("=" * 60)

    if not cumulative_cols:
        print("  [跳过] 无累积特征，不进行 LLM 剪枝。")
        outer_loop_logs = iter_state.get("outer_loop_logs", [])
        logged_rounds = {rec["outer_round"] for rec in outer_loop_logs}
        if outer_round not in logged_rounds:
            outer_loop_logs.append({
                "outer_round":               outer_round,
                "inner_rounds_done":         len(iter_state.get("iteration_logs", [])),
                "val_auc_before_pruning":    val_auc,
                "val_pr_auc_before_pruning": val_pr_auc,
                "val_f1_before_pruning":     val_f1,
                "features_before_pruning":   [],
                "features_after_pruning":    [],
                "pruned_features":           [],
                "prune_reasons":             {},
            })
            _save_iter_state(
                iter_state_path,
                cumulative_cols=iter_state.get("cumulative_cols", []),
                iteration_logs=iter_state.get("iteration_logs", []),
                outer_loop_logs=outer_loop_logs,
                proposal_registry=iter_state.get("proposal_registry", {}),
                base_cols=iter_state.get("base_cols"),
            )
        with open(os.path.join(state_dir, "context_hint.txt"), "w", encoding="utf-8") as f:
            f.write("")
        return

    # 初始化 LLM，调用剪枝
    print("\n[LLM] 正在加载本地模型...")
    client = LocalLLMClient(cfg["llm"])
    kept_features, prune_reasons = _ask_llm_prune(
        client=client,
        prompt=pruning_prompt,
        cumulative_cols=cumulative_cols,
        prune_max_remove=prune_max_remove,
    )
    kept_features = _unique_preserve_order(kept_features)
    features_before = list(cumulative_cols)
    pruned_features = [c for c in cumulative_cols if c not in set(kept_features)]

    # 更新 iter_state.json
    outer_loop_logs = iter_state.get("outer_loop_logs", [])
    outer_loop_logs.append({
        "outer_round":               outer_round,
        "inner_rounds_done":         len(iter_state.get("iteration_logs", [])),
        "val_auc_before_pruning":    val_auc,
        "val_pr_auc_before_pruning": val_pr_auc,
        "val_f1_before_pruning":     val_f1,
        "features_before_pruning":   features_before,
        "features_after_pruning":    kept_features,
        "pruned_features":           pruned_features,
        "prune_reasons":             prune_reasons,
    })
    _save_iter_state(
        iter_state_path,
        cumulative_cols=kept_features,
        iteration_logs=iter_state.get("iteration_logs", []),
        outer_loop_logs=outer_loop_logs,
        proposal_registry=iter_state.get("proposal_registry", {}),
        base_cols=iter_state.get("base_cols"),
    )
    context_hint = _format_outer_round_start_hint(
        cumulative_cols=kept_features,
        proposal_registry=iter_state.get("proposal_registry", {}),
        outer_round=outer_round + 1,
    ) if kept_features else ""
    with open(os.path.join(state_dir, "context_hint.txt"), "w", encoding="utf-8") as f:
        f.write(context_hint)

    # 剪枝只更新"活跃候选集"（上方已写入 iter_state.cumulative_cols=kept_features），
    # 不再物理删除 cum_*_feats.parquet 的列。保留被剪枝特征的物化值，使任何历史外层轮
    # 的 best_model 仍可被精确评估（下游一律按 cumulative_cols / 模型 feature_cols
    # 显式选列，物理档案中的多余列无害）。物理档案的"只增不减"维护见 run_ml_round。

    print(f"\n[Phase llm_prune {outer_round}] 完成 ✓")
    print(f"  保留 {len(kept_features)} 个，删除 {len(pruned_features)} 个")
    if pruned_features:
        print(f"  被删除：{pruned_features}")
        for _pf, _pr in prune_reasons.items():
            print(f"    {_pf}：{_pr}")
    print(f"  下一步：重置 STOP 文件，进入外层第 {outer_round + 1} 轮内层循环")


# ============================================================
# Phase analyst：LLM 交通分析者（srui310_qwen）
# ============================================================

def run_analyst(args: argparse.Namespace) -> None:
    """
    Phase analyst（srui310_qwen）：读取 analyst_input.json → LLM 分析 → 保存报告。
    analyst_input.json 由 phase final（srui310）写入 state_dir。
    分析报告保存到 output_dir/analysis/。
    """
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "step3_iterative"
    )
    state_dir = args.state_dir or os.path.join(output_dir, "_state")

    input_path = os.path.join(state_dir, "analyst_input.json")
    if not os.path.exists(input_path):
        print(f"  [分析者] 未找到 analyst_input.json：{input_path}，跳过。")
        return

    with open(input_path, encoding="utf-8") as f:
        analyst_input = json.load(f)

    print("=" * 60)
    print("  Step3 Phase analyst：LLM 交通分析者（srui310_qwen）")
    print("=" * 60)
    print("\n[LLM] 正在加载模型...")
    client = LocalLLMClient(cfg["llm"])

    enable_thinking = getattr(args, "analyst_enable_thinking", True)
    _run_analyst_core(
        client=client,
        analyst_input=analyst_input,
        output_dir=output_dir,
        llm_model_name=cfg["llm"].get("model_name_or_path", "unknown"),
        enable_thinking=enable_thinking,
    )
    print("\n[Phase analyst] 完成 ✓")


# ============================================================
# 单进程完整模式（backward-compat：不指定 --phase 时）
# ============================================================

def run_full(args: argparse.Namespace) -> None:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # CLI 覆盖配置
    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    if args.max_rounds is not None:
        cfg.setdefault("inner_loop", {})["max_rounds"] = args.max_rounds
    if args.early_stop is not None:
        cfg.setdefault("inner_loop", {})["early_stop"] = args.early_stop
    if args.max_outer_rounds is not None:
        cfg.setdefault("outer_loop", {})["max_rounds"] = args.max_outer_rounds
    if args.prune_max_remove is not None:
        cfg.setdefault("outer_loop", {})["prune_max_remove"] = args.prune_max_remove
    _apply_oversampling_cli_overrides(cfg, args)
    _apply_model_save_cli_overrides(cfg, args)
    _apply_feature_selection_cli_overrides(cfg, args)
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed
    if getattr(args, "allow_recursive_features", None) is not None:
        cfg.setdefault("feature_skill", {})["allow_recursive_features"] = args.allow_recursive_features

    data_dir_raw: str = args.data_dir or cfg["data_dir"]
    data_dir = (
        data_dir_raw if os.path.isabs(data_dir_raw)
        else os.path.normpath(os.path.join(os.path.dirname(args.config), data_dir_raw))
    )
    output_dir = args.output_dir or os.path.join(
        ROOT, "results", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), "step3_iterative"
    )
    os.makedirs(output_dir, exist_ok=True)

    model_cfg    = cfg["model"]
    split_cfg    = cfg.get("split", {})
    fs_cfg       = cfg.get("feature_selection", {})
    fe_cfg       = cfg.get("feature_skill", {})
    inner_cfg    = cfg.get("inner_loop", {})
    ol_cfg       = cfg.get("outer_loop", {})
    ci_cfg       = cfg.get("class_imbalance", {})
    os_cfg       = cfg.get("oversampling", {})
    ts_cfg       = cfg.get("threshold_search", {})
    llm_cfg      = cfg["llm"]
    device       = args.device or model_cfg.get("device", "cpu")
    random_state = split_cfg.get("random_state", 42)

    max_rounds        = inner_cfg.get("max_rounds", 5)
    max_outer_rounds  = ol_cfg.get("max_rounds", 3)
    prune_max_remove  = ol_cfg.get("prune_max_remove", 5)
    early_stop        = inner_cfg.get("early_stop", True)
    threshold_enabled    = ts_cfg.get("enabled", False)
    threshold_metric     = ts_cfg.get("metric", "f1_positive")
    threshold_fixed      = ts_cfg.get("fixed_threshold", 0.5)
    threshold_candidates = ts_cfg.get("candidates", None)

    print("=" * 60)
    print("  实验三：LLM 迭代特征构建 + 逻辑回归（双层循环）")
    print(f"  外层循环：最多 {max_outer_rounds} 轮（提案 → 回归 → LLM剪枝）")
    print(f"  内层循环：每外层轮次最多 {max_rounds} 轮特征提案")
    print("=" * 60)

    # ── 1. 加载数据 + 三划分 ────────────────────────────────────
    field_descriptions, _, labels, _ = load_description(data_dir)
    split: DataSplit = load_and_split(
        data_dir=data_dir,
        total_n=split_cfg.get("total_n", 6000),
        val_ratio=split_cfg.get("val_ratio", 0.1),
        test_ratio=split_cfg.get("test_ratio", 0.1),
        random_state=random_state,
        cache_path=args.data_cache,
    )
    print_split_info(split)

    # ── 2. 基础特征标准化 + 特征选择 → F_base ───────────────────
    base_scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        base_scaler.fit_transform(split.X_train_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_val_s = pd.DataFrame(
        base_scaler.transform(split.X_val_raw).astype(np.float32),
        columns=split.available_cols,
    )
    X_test_s = pd.DataFrame(
        base_scaler.transform(split.X_test_raw).astype(np.float32),
        columns=split.available_cols,
    )
    # split.X_*_raw 在内层循环的 LLM 特征执行中仍需使用，不在此释放

    # 构建基础特征标准化参数字典（供方程还原使用）
    base_scaler_dict = {
        col: {"mean": float(m), "std": float(s)}
        for col, m, s in zip(split.available_cols, base_scaler.mean_, base_scaler.scale_)
    }

    l1_cw_raw = ci_cfg.get("l1_class_weight", "balanced")
    l1_class_weight = None if l1_cw_raw in (None, "null", "none") else l1_cw_raw

    F_base: list[str] = select_features(
        X=X_train_s,
        y=split.y_train,
        corr_threshold=fs_cfg.get("correlation_threshold", 0.85),
        mi_threshold=fs_cfg.get("mi_threshold", 0.005),
        vif_threshold=fs_cfg.get("vif_threshold", 10.0),
        l1_C=fs_cfg.get("l1_C", 0.1),
        random_state=random_state,
        l1_class_weight=l1_class_weight,
    )
    if not F_base:
        raise RuntimeError(
            "特征选择后特征集为空，请检查 feature_selection 阈值配置"
            "（mi_threshold / l1_C 是否过严）。"
        )
    print(f"\n基线特征集 F_base：{len(F_base)} 个特征")

    # ── 2.5 过采样（仅训练集，特征选择完成后施加）──────────────────
    X_train_os_base, y_train_os = apply_oversampling(
        X_train_s[F_base], split.y_train,
        method=os_cfg.get("method", "none"),
        random_state=os_cfg.get("random_state", random_state),
        k_neighbors=os_cfg.get("k_neighbors", 5),
        sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
    )

    # ── 3. 读取固定超参（pos_weight / C 直接在 config 中设置）──
    best_cw = parse_class_weight(ci_cfg.get("pos_weight", 8))
    best_C  = float(ci_cfg.get("C", model_cfg.get("C", 1.0)))
    print(f"\n[超参配置] class_weight={best_cw}，C={best_C}（来自配置文件）")

    # ── 4. 基线 LR → val_base（参考基准，双层循环中不更新）──────
    print("\n训练基线逻辑回归（F_base）...")
    base_model, actual_device = init_lr_model(
        device=device,
        class_weight=best_cw,
        max_iter=model_cfg.get("max_iter", 1000),
        solver=model_cfg.get("solver", "lbfgs"),
        random_state=random_state,
        C=best_C,
    )
    val_auc_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="roc_auc",
    )
    val_pr_auc_base = FeatureSkill.validate_on_val(
        base_model, X_train_os_base, y_train_os, X_val_s, split.y_val, F_base,
        metric="pr_auc",
    )
    base_model.fit(X_train_os_base, y_train_os)
    _val_probs_base = np.asarray(base_model.predict_proba(X_val_s[F_base]))[:, 1]
    print(f"  基线验证集 ROC-AUC（val_base）：{val_auc_base:.4f}")
    print(f"  基线验证集 PR-AUC（val_pr_auc_base）：{val_pr_auc_base:.4f}")

    # 在基线模型上搜索最优阈值，后续所有阶段固定使用此阈值
    if threshold_enabled:
        best_threshold = find_best_threshold(
            np.asarray(split.y_val).ravel(), _val_probs_base,
            metric=threshold_metric,
            candidates=threshold_candidates,
        )
        print(f"  [阈值搜索] 基线模型 threshold = {best_threshold:.4f}"
              f"（目标：{threshold_metric}，验证集）")
    else:
        best_threshold = threshold_fixed
        print(f"  [阈值搜索] 禁用，使用固定阈值 {threshold_fixed}")

    val_f1_base = float(_f1_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
        pos_label=1,
    ))
    val_accuracy_base = float(_accuracy_score(
        np.asarray(split.y_val).ravel(),
        (_val_probs_base >= best_threshold).astype(int),
    ))
    print(f"  基线验证集 正类F1（val_f1_base）：{val_f1_base:.4f}")
    print(f"  基线验证集 Accuracy（val_accuracy_base）：{val_accuracy_base:.4f}")

    # ── 5. 初始化 LLM + 特征构建技能 ─────────────────────────────
    print("\n[LLM] 正在加载本地模型（首次运行需下载权重）...")
    client = LocalLLMClient(llm_cfg)
    skill = FeatureSkill(
        client=client,
        max_proposals=fe_cfg.get("max_proposals", 12),
        min_train_corr=fe_cfg.get("min_train_corr", 0.02),
        corr_redundancy_threshold=fe_cfg.get("corr_redundancy_threshold", 0.85),
    )

    # ── 6. 双层循环主体 ──────────────────────────────────────────
    # 外层：max_outer_rounds 轮，每轮 = 内层特征提案循环 + LLM 剪枝
    # 内层：max_rounds 轮，每轮 = LLM 提案 + 执行 + 联合大筛

    cumulative_cols: list[str] = []
    # 联合大筛后存活的 F_base 子集（F_base 可被筛除）。未经大筛前等于完整 F_base。
    base_kept_cols: list[str] = list(F_base)
    # 全局特征池：所有轮次成功执行的新特征（跨外层轮次保留，方便重组）
    all_new_train_s: dict[str, pd.Series] = {}
    all_new_val_s:   dict[str, pd.Series] = {}
    all_new_test_s:  dict[str, pd.Series] = {}
    # proposal_registry：记录曾成功执行的 LLM 提案元数据，供外层剪枝提示词使用
    proposal_registry: dict[str, dict] = {}

    all_iteration_logs: list[IterationLog] = []  # 所有外层轮次的内层日志合并
    outer_loop_logs: list[dict] = []              # 每个外层轮次的剪枝记录

    # 跨外层轮次追踪最优中间模型（run_full 单进程模式下在内存中保留）
    ms_cfg = cfg.get("model_save", {})
    _best_metric_key = _normalize_best_metric(ms_cfg.get("best_metric", "val_roc_auc"))
    _best_interim_model   = None
    _best_interim_cols: list[str] = []
    _best_interim_val     = -1.0
    _best_interim_round   = -1

    for outer_round in range(1, max_outer_rounds + 1):
        outer_sep = "═" * 60
        print(f"\n{outer_sep}")
        print(f"  外层循环第 {outer_round}/{max_outer_rounds} 轮")
        print(f"  当前累积特征数：{len(cumulative_cols)}")
        print(f"{outer_sep}")

        # 每个外层轮次开始时重置内层状态，让 LLM 以新视角探索互补特征
        skill.reset()
        context_hint = ""
        # 若已有剪枝保留的累积特征，构造初始 context_hint 避免 LLM 重复提案
        if cumulative_cols and outer_round > 1:
            context_hint = _format_outer_round_start_hint(
                cumulative_cols=cumulative_cols,
                proposal_registry=proposal_registry,
                outer_round=outer_round,
            )

        inner_logs_this_outer: list[IterationLog] = []

        # ── 内层循环（特征提案 + 执行 + 大筛）──────────────────
        for round_num in range(1, max_rounds + 1):
            inner_sep = "-" * 50
            print(f"\n{inner_sep}")
            print(f"  外层 {outer_round} | 内层第 {round_num}/{max_rounds} 轮")
            print(inner_sep)

            # ── a. LLM 提案新特征 ────────────────────────────────
            proposals = skill.propose(
                available_cols=split.available_cols,
                field_descriptions=field_descriptions,
                labels=labels,
                context_hint=context_hint,
                round_num=round_num,
            )

            if not proposals:
                print("  [警告] LLM 未返回任何提案。")
                if early_stop:
                    log = IterationLog(
                        outer_round=outer_round,
                        round_num=round_num,
                        proposed_count=0,
                        executable_count=0,
                        accepted_cols=[],
                        cumulative_new_cols=list(cumulative_cols),
                        stopped_reason="no_proposals",
                    )
                    inner_logs_this_outer.append(log)
                    break
                print("  [早停已关闭] 跳过本轮，继续迭代。")
                continue

            # ── b. 表达式执行（train / val / test，无标签，无泄露）──
            # 将已接受特征的原始值重算后注入执行环境
            _allow_recursive = cfg.get("feature_skill", {}).get("allow_recursive_features", True)
            prior_train = recompute_prior_features(split.X_train_raw, cumulative_cols, proposal_registry)
            prior_val   = recompute_prior_features(split.X_val_raw,   cumulative_cols, proposal_registry)
            prior_test  = recompute_prior_features(split.X_test_raw,  cumulative_cols, proposal_registry)
            print(f"[执行] 在训练集、验证集、测试集上执行第 {round_num} 轮特征表达式...")
            new_train_raw = skill.execute(split.X_train_raw, proposals, prior_features=prior_train,
                                          allow_recursive_features=_allow_recursive)
            new_val_raw   = skill.execute(split.X_val_raw,   proposals, prior_features=prior_val,
                                          allow_recursive_features=_allow_recursive)
            new_test_raw  = skill.execute(split.X_test_raw,  proposals, prior_features=prior_test,
                                          allow_recursive_features=_allow_recursive)

            executable_names = list(dict.fromkeys(p.name for p in proposals if p.executable))
            if not executable_names:
                print("  [警告] 所有提案表达式执行失败。")
                if early_stop:
                    log = IterationLog(
                        outer_round=outer_round,
                        round_num=round_num,
                        proposed_count=len(proposals),
                        executable_count=0,
                        accepted_cols=[],
                        cumulative_new_cols=list(cumulative_cols),
                        stopped_reason="all_exec_failed",
                    )
                    inner_logs_this_outer.append(log)
                    break
                print("  [早停已关闭] 跳过本轮，继续迭代。")
                continue

            # ── c. 新特征标准化（仅训练集 fit，无泄露）─────────────
            new_train_df = pd.DataFrame(
                {name: new_train_raw[name] for name in executable_names}
            )
            new_val_df = pd.DataFrame(
                {name: new_val_raw.get(name, pd.Series(0.0, index=split.X_val_raw.index))
                 for name in executable_names}
            )
            new_test_df = pd.DataFrame(
                {name: new_test_raw.get(name, pd.Series(0.0, index=split.X_test_raw.index))
                 for name in executable_names}
            )
            new_scaler = StandardScaler()
            new_train_s = pd.DataFrame(
                new_scaler.fit_transform(new_train_df), columns=executable_names
            )
            new_val_s = pd.DataFrame(
                new_scaler.transform(new_val_df), columns=executable_names
            )
            new_test_s = pd.DataFrame(
                new_scaler.transform(new_test_df), columns=executable_names
            )

            # 加入全局特征池，并记录 proposal_registry 元数据（含标准化参数）
            for _i, _name in enumerate(executable_names):
                all_new_train_s[_name] = new_train_s[_name].reset_index(drop=True)
                all_new_val_s[_name]   = new_val_s[_name].reset_index(drop=True)
                all_new_test_s[_name]  = new_test_s[_name].reset_index(drop=True)
                if _name not in proposal_registry:
                    _p = next(p for p in proposals if p.name == _name)
                    proposal_registry[_name] = {
                        "reason":      _p.reason,
                        "expression":  _p.expression,
                        "outer_round": outer_round,
                        "inner_round": round_num,
                        "train_corr":  0.0,  # 下方大筛时更新
                    }
                # 无论是否已存在，始终更新标准化参数（回归方程还原所需）
                proposal_registry[_name]["scaler_mean"] = float(new_scaler.mean_[_i])
                proposal_registry[_name]["scaler_std"]  = float(new_scaler.scale_[_i])

            # ── d. 联合大筛（全局特征集 select_features，方案B）──────
            cumulative_cols = _unique_preserve_order(cumulative_cols)
            _new_only_names = [n for n in executable_names if n not in set(cumulative_cols)]
            _cand_parts = [X_train_s[F_base].reset_index(drop=True)]
            if cumulative_cols:
                _cand_parts.append(
                    pd.DataFrame({c: all_new_train_s[c] for c in cumulative_cols})
                )
            if _new_only_names:
                _cand_parts.append(
                    pd.DataFrame({c: all_new_train_s[c] for c in _new_only_names})
                )
            candidate_train_df = _concat_unique_columns(_cand_parts)

            print(
                f"\n[大筛] 外层{outer_round}/内层{round_num}："
                f"全局特征集（{len(cumulative_cols)} 累积 + {len(_new_only_names)} 新候选）..."
            )
            _fs    = cfg.get("feature_selection", {})
            _l1_cw = ci_cfg.get("l1_class_weight", "balanced")
            _l1_cw = None if _l1_cw in (None, "null", "none") else _l1_cw
            # 计算新候选特征与目标的 Pearson |r|（供内层 LLM 反馈 + 外层剪枝参考）
            _y_arr = np.asarray(split.y_train, dtype=np.float64)
            for p in proposals:
                if p.executable and p.name in all_new_train_s:
                    _feat = all_new_train_s[p.name].values
                    if _feat.std() > 1e-8:
                        p.train_corr = abs(float(np.corrcoef(_feat, _y_arr)[0, 1]))
                        if p.name in proposal_registry:
                            proposal_registry[p.name]["train_corr"] = p.train_corr
            filtered_cols = select_features(
                X=candidate_train_df, y=split.y_train,
                corr_threshold=_fs.get("correlation_threshold", 0.95),
                mi_threshold=_fs.get("mi_threshold", 0.001),
                vif_threshold=_fs.get("vif_threshold", 30.0),
                l1_C=_fs.get("l1_C", 1.0),
                random_state=random_state,
                l1_class_weight=_l1_cw,
            )
            # F_base 与 LLM 衍生特征冗余时的取舍由 config 决定
            # （方案A=protect_base / 方案B=joint_filter，详见模块顶部说明）。
            _base_policy = _normalize_base_redundancy_policy(_fs.get("base_redundancy_policy", "joint_filter"))
            base_kept_cols, new_cumulative_proposal = _resolve_base_redundancy(
                policy=_base_policy,
                F_base=F_base,
                filtered_cols=filtered_cols,
                candidate_train_df=candidate_train_df,
                corr_threshold=_fs.get("correlation_threshold", 0.95),
                vif_threshold=_fs.get("vif_threshold", 30.0),
            )
            # 更新提案的 accepted / reject_reason 状态
            _accepted_set = set(new_cumulative_proposal)
            for p in proposals:
                if p.executable:
                    if p.name in _accepted_set:
                        p.accepted = True
                    elif not p.reject_reason:
                        p.accepted = False
                        p.reject_reason = "select_features_rejected"

            # ── e. 大筛结果直接接纳，更新 cumulative_cols ───────────
            round_new = [c for c in new_cumulative_proposal if c not in set(cumulative_cols)]
            cumulative_cols = new_cumulative_proposal
            print(f"  → 大筛完成，新增 {len(round_new)} 个，累积共 {len(cumulative_cols)} 个。")

            stopped_reason = "max_rounds" if round_num == max_rounds else ""
            log = IterationLog(
                outer_round=outer_round,
                round_num=round_num,
                proposed_count=len(proposals),
                executable_count=len(executable_names),
                accepted_cols=list(round_new),
                cumulative_new_cols=list(cumulative_cols),
                stopped_reason=stopped_reason,
            )
            inner_logs_this_outer.append(log)

            context_hint = skill.format_feedback(
                proposals=proposals,
                round_num=round_num,
                best_val_auc=0.0,
                val_auc_gain=0.0,
            )

            if stopped_reason:
                print(f"\n  [内层停止] {stopped_reason}")
                break
        # ── 内层循环结束 ─────────────────────────────────────────

        all_iteration_logs.extend(inner_logs_this_outer)

        # ── 5b. 训练中间 LR 模型，获取回归系数（用于外层 LLM 剪枝）──
        if cumulative_cols:
            _X_train_aug = _concat_unique_columns(
                [X_train_s[base_kept_cols].reset_index(drop=True),
                 pd.DataFrame({c: all_new_train_s[c] for c in cumulative_cols})],
            )
            _X_val_aug = _concat_unique_columns(
                [X_val_s[base_kept_cols].reset_index(drop=True),
                 pd.DataFrame({c: all_new_val_s[c] for c in cumulative_cols})],
            )
            _interim_cols = _unique_preserve_order(base_kept_cols + cumulative_cols)
            print(f"\n[外层 {outer_round}] 训练中间 LR 模型（{len(_interim_cols)} 个特征）...")
            interim_model, _ = init_lr_model(
                device=device, class_weight=best_cw,
                max_iter=model_cfg.get("max_iter", 1000),
                solver=model_cfg.get("solver", "lbfgs"),
                random_state=random_state, C=best_C,
            )
            _X_train_os_aug, _y_train_os_aug = apply_oversampling(
                _X_train_aug, split.y_train,
                method=os_cfg.get("method", "none"),
                random_state=os_cfg.get("random_state", random_state),
                k_neighbors=os_cfg.get("k_neighbors", 5),
                sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
            )
            interim_model.fit(_X_train_os_aug, _y_train_os_aug)
            val_auc_interim = FeatureSkill.validate_on_val(
                interim_model, _X_train_os_aug, _y_train_os_aug, _X_val_aug, split.y_val, _interim_cols,
                metric="roc_auc",
            )
            val_pr_auc_interim = FeatureSkill.validate_on_val(
                interim_model, _X_train_os_aug, _y_train_os_aug, _X_val_aug, split.y_val, _interim_cols,
                metric="pr_auc",
            )
            _val_probs_int_f = np.asarray(interim_model.predict_proba(_X_val_aug[_interim_cols]))[:, 1]
            val_f1_interim = float(_f1_score(
                np.asarray(split.y_val).ravel(),
                (_val_probs_int_f >= best_threshold).astype(int),
                pos_label=1,
            ))
            val_accuracy_interim = float(_accuracy_score(
                np.asarray(split.y_val).ravel(),
                (_val_probs_int_f >= best_threshold).astype(int),
            ))
            print(
                f"  中间模型 验证集 ROC-AUC = {val_auc_interim:.4f}"
                f"（基线 {val_auc_base:.4f}，增益 {val_auc_interim - val_auc_base:+.4f}）"
            )
            print(f"  中间模型 验证集 PR-AUC  = {val_pr_auc_interim:.4f}")
            print(f"  中间模型 验证集 正类F1   = {val_f1_interim:.4f}")
            print(f"  中间模型 验证集 Accuracy = {val_accuracy_interim:.4f}")

            # 追踪最优中间模型（用于 best_model 保存）
            _cmp_val = _best_metric_value(
                _best_metric_key,
                val_auc=val_auc_interim,
                val_pr_auc=val_pr_auc_interim,
                val_f1=val_f1_interim,
                val_accuracy=val_accuracy_interim,
            )
            if _cmp_val > _best_interim_val:
                _best_interim_val   = _cmp_val
                _best_interim_model = interim_model
                _best_interim_cols  = list(_interim_cols)
                _best_interim_round = outer_round

            # ── 5c. 计算每个特征的多维统计量 ─────────────────────────
            feature_stats = _compute_feature_stats(
                model=interim_model,
                X_train=_X_train_aug,
                y_train=split.y_train,
                all_cols=_interim_cols,
                F_base=F_base,
                proposal_registry=proposal_registry,
            )
            # 候选特征间的成对高相关列表（供 LLM 识别冗余对）
            pairwise_summary = _pairwise_corr_summary(
                X_train=_X_train_aug,
                cols=cumulative_cols,
                threshold=0.5,
                top_k=10,
            )

            # ── 5d. LLM 特征剪枝（最后一个外层轮次跳过，直接进最终评估）
            if outer_round < max_outer_rounds:
                print(
                    f"\n[外层 {outer_round}] LLM 特征剪枝"
                    f"（{len(cumulative_cols)} 个候选特征）..."
                )
                pruning_prompt = _build_pruning_prompt(
                    feature_stats=feature_stats,
                    cumulative_cols=cumulative_cols,
                    F_base=F_base,
                    val_auc=val_auc_interim,
                    val_auc_base=val_auc_base,
                    outer_round=outer_round,
                    max_outer_rounds=max_outer_rounds,
                    pairwise_summary=pairwise_summary,
                    outer_loop_logs=outer_loop_logs,
                    labels=labels,
                )
                kept_features, prune_reasons = _ask_llm_prune(
                    client=client,
                    prompt=pruning_prompt,
                    cumulative_cols=cumulative_cols,
                    prune_max_remove=prune_max_remove,
                )
                features_before_prune = list(cumulative_cols)
                pruned_features = [c for c in cumulative_cols if c not in set(kept_features)]
                cumulative_cols = kept_features

                # 从全局特征池中移除被剪枝的特征（节约内存，保持状态一致）
                for _pruned in pruned_features:
                    all_new_train_s.pop(_pruned, None)
                    all_new_val_s.pop(_pruned, None)
                    all_new_test_s.pop(_pruned, None)

                print(f"  → 保留 {len(kept_features)} 个，删除 {len(pruned_features)} 个")
                if pruned_features:
                    print(f"    被删除：{pruned_features}")
                    for _pf, _pr in prune_reasons.items():
                        print(f"      {_pf}：{_pr}")
            else:
                # 最后一个外层轮次：不再剪枝，保留所有累积特征进入最终评估
                features_before_prune = list(cumulative_cols)
                kept_features = list(cumulative_cols)
                pruned_features = []
                prune_reasons = {}
                print(f"\n[外层 {outer_round}] 最后一轮，跳过 LLM 剪枝，进入最终评估。")

            outer_loop_logs.append({
                "outer_round":               outer_round,
                "inner_rounds_done":         len(inner_logs_this_outer),
                "val_auc_before_pruning":    val_auc_interim,
                "val_pr_auc_before_pruning": val_pr_auc_interim,
                "val_f1_before_pruning":     val_f1_interim,
                "val_accuracy_before_pruning": val_accuracy_interim,
                "features_before_pruning":   features_before_prune,
                "features_after_pruning":    list(cumulative_cols),
                "pruned_features":           pruned_features,
                "prune_reasons":             prune_reasons,
            })
        else:
            # 无累积特征：基线模型参与 best_model 比较
            _cmp_val_base = _best_metric_value(
                _best_metric_key,
                val_auc=val_auc_base,
                val_pr_auc=val_pr_auc_base,
                val_f1=val_f1_base,
                val_accuracy=val_accuracy_base,
            )
            if _cmp_val_base > _best_interim_val:
                _best_interim_val   = _cmp_val_base
                _best_interim_model = base_model
                _best_interim_cols  = list(F_base)
                _best_interim_round = outer_round

            outer_loop_logs.append({
                "outer_round":               outer_round,
                "inner_rounds_done":         len(inner_logs_this_outer),
                "val_auc_before_pruning":    val_auc_base,
                "val_pr_auc_before_pruning": val_pr_auc_base,
                "val_f1_before_pruning":     val_f1_base,
                "val_accuracy_before_pruning": val_accuracy_base,
                "features_before_pruning":   [],
                "features_after_pruning":    [],
                "pruned_features":           [],
                "prune_reasons":             {},
            })

        # ── 5e. 外层停止条件 ──────────────────────────────────────
        if outer_round >= max_outer_rounds:
            print(f"\n[外层循环] 达到最大外层轮数 {max_outer_rounds}，进入最终评估。")
            break

    # ── 7. 确定最终特征集与模型 ──────────────────────────────────
    print(f"\n{'=' * 60}")
    print(
        f"  双层循环结束：外层 {len(outer_loop_logs)} 轮，"
        f"内层合计 {len(all_iteration_logs)} 轮"
    )
    print(f"  最终累积新特征：{len(cumulative_cols)} 个")

    if cumulative_cols:
        # 每轮大筛已保证全局一致性，最终直接使用累积特征集，无需二次精筛
        X_train_aug = _concat_unique_columns(
            [X_train_s[base_kept_cols].reset_index(drop=True),
             pd.DataFrame({c: all_new_train_s[c] for c in cumulative_cols})],
        )
        X_val_aug = _concat_unique_columns(
            [X_val_s[base_kept_cols].reset_index(drop=True),
             pd.DataFrame({c: all_new_val_s[c] for c in cumulative_cols})],
        )
        X_test_final = _concat_unique_columns(
            [X_test_s[base_kept_cols].reset_index(drop=True),
             pd.DataFrame({c: all_new_test_s[c] for c in cumulative_cols})],
        )
        final_cols = _unique_preserve_order(base_kept_cols + cumulative_cols)
        final_model, _ = init_lr_model(
            device=device,
            class_weight=best_cw,
            max_iter=model_cfg.get("max_iter", 1000),
            solver=model_cfg.get("solver", "lbfgs"),
            random_state=random_state,
            C=best_C,
        )
        X_train_os_aug_final, y_train_os_aug_final = apply_oversampling(
            X_train_aug, split.y_train,
            method=os_cfg.get("method", "none"),
            random_state=os_cfg.get("random_state", random_state),
            k_neighbors=os_cfg.get("k_neighbors", 5),
            sampling_strategy=os_cfg.get("sampling_strategy", "auto"),
        )
        final_model.fit(X_train_os_aug_final, y_train_os_aug_final)
        X_val_final = X_val_aug
    else:
        print("  [注意] 无新特征被接纳，回退至基线模型。")
        final_cols   = F_base
        final_model  = base_model
        X_test_final = X_test_s
        X_val_final  = X_val_s

    # ── 8. 使用基线模型确定的固定阈值 ────────────────────────────
    print(f"  [阈值] 使用基线模型确定的固定阈值 {best_threshold:.4f}")

    # ── 9. 测试集最终评估 ─────────────────────────────────────────
    test_results = evaluate_lr(
        final_model, X_test_final, split.y_test, final_cols,
        "测试集", threshold=best_threshold,
    )
    print_lr_report(test_results, experiment_name="step3_iterative")

    # ── 10. 保存结果 ──────────────────────────────────────────────
    stop_reason = all_iteration_logs[-1].stopped_reason if all_iteration_logs else "no_loop"

    metadata = {
        "experiment":          "step3_iterative",
        "n_candidates":        len(split.available_cols),
        "n_base_features":     len(F_base),
        "n_new_features":      len(cumulative_cols),
        "new_feature_cols":    cumulative_cols,
        "n_llm_in_final":      len([c for c in final_cols if c not in set(F_base)]),
        "final_feature_cols":  final_cols,
        "val_base":            val_auc_base,
        "class_weight":        str(best_cw),
        "C":                   best_C,
        "chosen_threshold":    best_threshold,
        "threshold_metric":    threshold_metric,
        "oversampling_method": os_cfg.get("method", "none"),
        "total_inner_rounds":  len(all_iteration_logs),
        "total_outer_rounds":  len(outer_loop_logs),
        "max_inner_rounds":    max_rounds,
        "max_outer_rounds":    max_outer_rounds,
        "prune_max_remove":    prune_max_remove,
        "stopped_reason":      stop_reason,
        "device":              actual_device,
    }
    save_results_json(test_results, os.path.join(output_dir, "test_results_final.json"), metadata)

    # 日志分开保存，不塞入 test_results_final.json
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    # inner_loop_log 按外层轮次分组
    _inner_grouped: dict[int, list] = {}
    for _log in all_iteration_logs:
        _d = asdict(_log)
        _inner_grouped.setdefault(_d["outer_round"], []).append(_d)
    inner_loop_log = [
        {"outer_round": _or, "inner_logs": _inner_grouped[_or]}
        for _or in sorted(_inner_grouped)
    ]
    with open(os.path.join(logs_dir, "inner_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(inner_loop_log, f, ensure_ascii=False, indent=2)
    with open(os.path.join(logs_dir, "outer_loop_log.json"), "w", encoding="utf-8") as f:
        json.dump(outer_loop_logs, f, ensure_ascii=False, indent=2)

    _sample_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()] \
        if getattr(args, "sample_indices", "") else []
    save_sample_cases(
        output_dir, split.X_test_raw, split.y_test,
        test_results["probabilities"], best_threshold, _sample_indices,
    )

    # ── 模型序列化：final_model + best_model ────────────────────
    if ms_cfg.get("enabled", True):
        models_dir = os.path.join(output_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        # 保存最终模型 + 方程元数据
        final_pkl = os.path.join(models_dir, "final_model.pkl")
        _save_model_pkl(final_model, final_pkl)
        eq_info_final = _build_equation_info(
            final_model, final_cols, base_scaler_dict, proposal_registry
        )
        final_info = {
            "type":             "final_model",
            "outer_round":      max_outer_rounds,
            "feature_cols":     final_cols,
            "chosen_threshold": best_threshold,
            "threshold_metric": threshold_metric,
            "test_auc":         test_results["auc"],
            "test_pr_auc":      test_results["pr_auc"],
            "test_pos_f1":      test_results["pos_f1"],
            "test_metrics":     _compact_eval_results(test_results),
            **eq_info_final,
        }
        with open(os.path.join(models_dir, "final_model_info.json"), "w", encoding="utf-8") as f:
            json.dump(final_info, f, ensure_ascii=False, indent=2)

        # 保存最优中间模型 + 方程元数据
        _run_full_best_test_results: dict | None = None
        if _best_interim_model is not None:
            best_pkl = os.path.join(models_dir, "best_model.pkl")
            _save_model_pkl(_best_interim_model, best_pkl)
            eq_info_best = _build_equation_info(
                _best_interim_model, _best_interim_cols, base_scaler_dict, proposal_registry
            )
            best_eval_fields = {}
            try:
                _best_new_cols = [c for c in _best_interim_cols if c not in X_test_s.columns]
                # best_model 可能来自早期外层轮次；后续剪枝会把它依赖的测试特征
                # 从 all_new_test_s 中移除。这里先使用仍在内存中的列，再按表达式重建缺失列。
                _best_existing_test = {
                    c: all_new_test_s[c].reset_index(drop=True)
                    for c in _best_new_cols
                    if c in all_new_test_s
                }
                _best_missing_test = [c for c in _best_new_cols if c not in _best_existing_test]
                if _best_missing_test:
                    _rebuilt = _rebuild_pruned_test_cols(
                        _best_missing_test, proposal_registry, split.X_test_raw
                    )
                    _best_existing_test.update(_rebuilt)
                    _still_missing = [c for c in _best_missing_test if c not in _rebuilt]
                    if _still_missing:
                        print(
                            f"  [警告] best_model 有 {len(_still_missing)} 个测试特征无法重建"
                            f"（无 expression）：{_still_missing}"
                        )
                _best_cum_test_df = (
                    pd.DataFrame({c: _best_existing_test[c] for c in _best_new_cols if c in _best_existing_test})
                    if _best_new_cols else None
                )
                X_test_best = _build_eval_frame_for_cols(_best_interim_cols, X_test_s, _best_cum_test_df)
                best_test_results = evaluate_lr(
                    _best_interim_model, X_test_best, split.y_test, _best_interim_cols,
                    "测试集", threshold=best_threshold,
                )
                _run_full_best_test_results = best_test_results
                best_eval_fields = {
                    "test_auc":     best_test_results["auc"],
                    "test_pr_auc":  best_test_results["pr_auc"],
                    "test_pos_f1":  best_test_results["pos_f1"],
                    "test_metrics": _compact_eval_results(best_test_results),
                }
                _best_meta = {
                    **metadata,
                    "model_type":            "best_model",
                    "best_outer_round":      _best_interim_round,
                    "selection_metric":      _best_metric_key,
                    "best_val_metric_value": _best_interim_val,
                    "feature_cols":          _best_interim_cols,
                    "n_new_features":        len([c for c in _best_interim_cols if c not in set(F_base)]),
                }
                save_results_json(
                    best_test_results,
                    os.path.join(output_dir, "test_results_best.json"),
                    _best_meta,
                )
            except Exception as e:
                best_eval_fields = {"test_evaluation_error": str(e)}
            is_same = (_best_interim_round == max_outer_rounds)
            best_info = {
                "type":             "best_model",
                "selection_metric": _best_metric_key,
                "best_outer_round": _best_interim_round,
                "best_val_metric_value": _best_interim_val,
                "feature_cols":     _best_interim_cols,
                "chosen_threshold": best_threshold,
                "threshold_metric": threshold_metric,
                **best_eval_fields,
                **eq_info_best,
            }
            with open(os.path.join(models_dir, "best_model_info.json"), "w", encoding="utf-8") as f:
                json.dump(best_info, f, ensure_ascii=False, indent=2)
            print(f"\n[模型保存] 最优外层轮次：第 {_best_interim_round} 轮"
                  f"（{_best_metric_key} = {_best_interim_val:.4f}）"
                  + ("  ← 与 final_model 相同" if is_same else ""))
            print(f"  final_model → {final_pkl}")
            print(f"  best_model  → {best_pkl}")
        else:
            print(f"\n[模型保存] 无中间模型（无累积特征），仅保存 final_model。")
            print(f"  final_model → {final_pkl}")

        # 保存分析者输入文件，并在单进程模式下直接运行分析
        _rf_state = {
            "val_base":        val_auc_base,
            "val_pr_auc_base": val_pr_auc_base,
            "val_f1_base":     val_f1_base,
            "val_accuracy_base": val_accuracy_base,
            "max_outer_rounds": max_outer_rounds,
        }
        _rf_iter_state = {
            "outer_loop_logs": outer_loop_logs,
        }
        _save_analyst_input(
            state_dir=output_dir,
            output_dir=output_dir,
            labels=labels,
            field_descriptions=field_descriptions,
            split=split,
            state=_rf_state,
            iter_state=_rf_iter_state,
            final_model=final_model,
            final_cols=final_cols,
            final_test_results=test_results,
            F_base=F_base,
            proposal_registry=proposal_registry,
            best_model=_best_interim_model,
            best_feature_cols=_best_interim_cols if _best_interim_model is not None else None,
            best_outer_round=_best_interim_round if _best_interim_model is not None else 0,
            best_test_results=_run_full_best_test_results,
        )
        _analyst_input_path = os.path.join(output_dir, "_state", "analyst_input.json")
        if not os.path.exists(_analyst_input_path):
            _analyst_input_path = os.path.join(output_dir, "analysis", "analyst_input.json")
        if os.path.exists(_analyst_input_path):
            with open(_analyst_input_path, encoding="utf-8") as _f:
                _analyst_input = json.load(_f)
            _run_analyst_core(
                client=client,
                analyst_input=_analyst_input,
                output_dir=output_dir,
                llm_model_name=llm_cfg.get("model_name_or_path", "unknown"),
            )

    print(f"\n{'=' * 60}")
    print(
        f"  实验三完成！测试集 ROC-AUC = {test_results['auc']:.4f}  "
        f"PR-AUC = {test_results['pr_auc']:.4f}  "
        f"正类 F1 = {test_results['pos_f1']:.4f}"
    )
    print(f"  外层 {len(outer_loop_logs)} 轮；内层合计 {len(all_iteration_logs)} 轮")
    print(f"  最终累积新特征：{cumulative_cols}")
    print(f"  结果已保存至：{output_dir}")
    print(f"{'=' * 60}")


# ============================================================
# 辅助函数
# ============================================================

def _build_aug(
    X_base: pd.DataFrame,
    new_parts: list[pd.DataFrame],
    cumulative_cols: list[str],
) -> pd.DataFrame:
    """
    将基础特征 X_base 与历轮累积的新特征 parts 水平拼接。

    new_parts 中每个 DataFrame 的 index 已在添加时 reset_index(drop=True)，
    X_base 也做相应处理，以保证 pd.concat 不因 index 不对齐而引入 NaN。
    """
    if not new_parts:
        return X_base.reset_index(drop=True)
    cum_df = _concat_unique_columns(new_parts)
    return _concat_unique_columns(
        [X_base.reset_index(drop=True), cum_df.reset_index(drop=True)],
    )


# ============================================================
# 主入口（单进程完整模式 / 两进程模式分发）
# ============================================================

def _compact_eval_results(results: dict) -> dict:
    """Keep model-info evaluation fields compact while preserving comparison details."""
    keys = [
        "split",
        "auc",
        "pr_auc",
        "pos_precision",
        "pos_recall",
        "pos_f1",
        "accuracy",
        "f1_macro",
        "chosen_threshold",
        "classification_report",
        "confusion_matrix",
        "n_pos",
        "n_neg",
        "n_samples",
    ]
    info = {k: results[k] for k in keys if k in results}
    if "confusion_matrix" in info:
        info["confusion_matrix_labels"] = {
            "rows": ["actual_negative (0)", "actual_positive (1)"],
            "columns": ["pred_negative (0)", "pred_positive (1)"],
        }
    return info


# ============================================================
# Analyst Agent 辅助函数
# ============================================================

def _save_analyst_input(
    state_dir: str,
    output_dir: str,
    labels: dict,
    field_descriptions: dict,
    split,
    state: dict,
    iter_state: dict,
    final_model,
    final_cols: list[str],
    final_test_results: dict,
    F_base: list[str],
    proposal_registry: dict,
    best_model=None,
    best_feature_cols: list[str] | None = None,
    best_outer_round: int = 0,
    best_test_results: dict | None = None,
) -> None:
    """整理并保存 analyst_input.json，供 phase analyst（PYTHON_LLM）读取。"""
    try:
        pos_class   = (labels or {}).get("positive", "positive class (1)")
        neg_class   = (labels or {}).get("negative", "negative class (0)")
        domain      = (labels or {}).get("domain_context", "")
        record_unit = (labels or {}).get("record_unit", "record")

        y_train_arr = np.asarray(split.y_train)
        y_val_arr   = np.asarray(split.y_val)
        y_test_arr  = np.asarray(split.y_test)

        dataset_info = {
            "domain":         domain,
            "record_unit":    record_unit,
            "positive_class": pos_class,
            "negative_class": neg_class,
            "n_train":        int(len(y_train_arr)),
            "n_val":          int(len(y_val_arr)),
            "n_test":         int(len(y_test_arr)),
            "pos_rate_train": round(float(y_train_arr.mean()), 4),
            "pos_rate_test":  round(float(y_test_arr.mean()),  4),
        }

        baseline_info = {
            "val_roc_auc":     round(state.get("val_base",        0.0), 4),
            "val_pr_auc":      round(state.get("val_pr_auc_base", 0.0), 4),
            "val_f1_pos":      round(state.get("val_f1_base",     0.0), 4),
            "val_accuracy":    round(state.get("val_accuracy_base", 0.0), 4),
            "n_base_features": len(F_base),
        }

        f_base_set = set(F_base)

        def _extract_features(model, cols):
            try:
                cpu_m = model.to_cpu() if hasattr(model, "to_cpu") else model
                coefs = dict(zip(cols, [float(c) for c in cpu_m.coef_[0]]))
            except Exception:
                coefs = {c: 0.0 for c in cols}
            result = []
            for col in sorted(cols, key=lambda c: abs(coefs.get(c, 0.0)), reverse=True):
                entry = {
                    "name":        col,
                    "coef":        round(coefs.get(col, 0.0), 4),
                    "source":      "Base" if col in f_base_set else "LLM",
                    "description": (field_descriptions or {}).get(col, "")[:100],
                }
                if col not in f_base_set:
                    reg = proposal_registry.get(col, {})
                    entry["reason"]     = reg.get("reason", "")[:80]
                    entry["expression"] = reg.get("expression", "")[:120]
                result.append(entry)
            return result

        outer_loop_logs = iter_state.get("outer_loop_logs", [])

        def _val_auc_for_round(outer_round: int) -> float:
            if outer_round == 0:
                return state.get("val_base", 0.0)
            for log in outer_loop_logs:
                if log.get("outer_round") == outer_round:
                    return log.get("val_auc_before_pruning", 0.0)
            return state.get("val_base", 0.0)

        max_outer      = state.get("max_outer_rounds", len(outer_loop_logs))
        final_val_auc  = _val_auc_for_round(max_outer) if outer_loop_logs else state.get("val_base", 0.0)

        final_model_data = {
            "outer_round":        max_outer,
            "val_roc_auc":        round(final_val_auc, 4),
            "test_roc_auc":       round(final_test_results.get("auc",           0.0), 4),
            "test_pr_auc":        round(final_test_results.get("pr_auc",        0.0), 4),
            "test_pos_f1":        round(final_test_results.get("pos_f1",        0.0), 4),
            "test_pos_precision": round(final_test_results.get("pos_precision", 0.0), 4),
            "test_pos_recall":    round(final_test_results.get("pos_recall",    0.0), 4),
            "n_base_features":    len([c for c in final_cols if c in f_base_set]),
            "n_llm_features":     len([c for c in final_cols if c not in f_base_set]),
            "features":           _extract_features(final_model, final_cols),
        }

        is_same_as_final = (
            best_feature_cols is None
            or set(best_feature_cols) == set(final_cols)
        )
        if is_same_as_final:
            best_model_data = {"is_same_as_final": True}
        else:
            _btr = best_test_results or {}
            best_model_data = {
                "is_same_as_final":   False,
                "outer_round":        best_outer_round,
                "val_roc_auc":        round(_val_auc_for_round(best_outer_round), 4),
                "test_roc_auc":       round(_btr.get("auc",           0.0), 4),
                "test_pr_auc":        round(_btr.get("pr_auc",        0.0), 4),
                "test_pos_f1":        round(_btr.get("pos_f1",        0.0), 4),
                "test_pos_precision": round(_btr.get("pos_precision", 0.0), 4),
                "test_pos_recall":    round(_btr.get("pos_recall",    0.0), 4),
                "n_base_features":    len([c for c in best_feature_cols if c in f_base_set]),
                "n_llm_features":     len([c for c in best_feature_cols if c not in f_base_set]),
                "features":           _extract_features(best_model, best_feature_cols) if best_model else [],
            }

        iteration_summary = [
            {
                "outer_round": log.get("outer_round", 0),
                "val_auc":     round(log.get("val_auc_before_pruning", 0.0), 4),
                "n_accepted":  len(log.get("features_before_pruning", [])),
                "n_pruned":    len(log.get("pruned_features", [])),
            }
            for log in outer_loop_logs
        ]

        analyst_input = {
            "dataset":           dataset_info,
            "baseline":          baseline_info,
            "models":            {"final": final_model_data, "best": best_model_data},
            "iteration_summary": iteration_summary,
        }

        # 保存到 state_dir（phase analyst 从此处读取）
        os.makedirs(state_dir, exist_ok=True)
        input_path = os.path.join(state_dir, "analyst_input.json")
        with open(input_path, "w", encoding="utf-8") as f:
            json.dump(analyst_input, f, ensure_ascii=False, indent=2)

        # 同步镜像到 analysis/ 目录，方便直接查看
        analysis_dir = os.path.join(output_dir, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)
        shutil.copy2(input_path, os.path.join(analysis_dir, "analyst_input.json"))
        print(f"  [分析者] 输入数据已保存：{input_path}")

    except Exception as exc:
        print(f"  [分析者] 警告：analyst_input.json 保存失败 — {exc}")


def _build_analyst_prompt(analyst_input: dict, model_type: str = "final") -> str:
    """构造传给 LLM 分析者的英文 Prompt。"""
    dataset      = analyst_input.get("dataset", {})
    baseline     = analyst_input.get("baseline", {})
    model_data   = analyst_input.get("models", {}).get(model_type, {})
    iter_summary = analyst_input.get("iteration_summary", [])

    pos_class   = dataset.get("positive_class", "positive class (1)")
    neg_class   = dataset.get("negative_class", "negative class (0)")
    record_unit = dataset.get("record_unit", "record")
    domain      = dataset.get("domain", "")
    n_base      = model_data.get("n_base_features", 0)
    n_llm       = model_data.get("n_llm_features",  0)

    lines = []

    lines.append("## Experiment Overview")
    if domain:
        lines.append(f"- **Domain**: {domain}")
    lines.append(f"- **Record unit**: {record_unit}")
    lines.append(f"- **Target**: label=1 → {pos_class};  label=0 → {neg_class}")
    lines.append(
        f"- **Data split**: train={dataset.get('n_train', '?')}, "
        f"val={dataset.get('n_val', '?')}, test={dataset.get('n_test', '?')}"
    )
    lines.append(
        f"- **Class balance**: {dataset.get('pos_rate_train', 0)*100:.1f}% positive (train), "
        f"{dataset.get('pos_rate_test', 0)*100:.1f}% positive (test)"
    )
    lines.append("")

    lines.append("## Model Performance")
    lines.append(
        f"| Metric | Baseline (F_base, {baseline.get('n_base_features', '?')} feats) "
        f"| {model_type.capitalize()} Model ({n_base + n_llm} feats) |"
    )
    lines.append("|--------|------|------|")
    lines.append(f"| Val ROC-AUC   | {baseline.get('val_roc_auc', 0):.4f} | {model_data.get('val_roc_auc', 0):.4f} |")
    lines.append(f"| Test ROC-AUC  | —      | {model_data.get('test_roc_auc', 0):.4f} |")
    lines.append(f"| Test PR-AUC   | —      | {model_data.get('test_pr_auc',  0):.4f} |")
    lines.append(f"| Test Pos-F1   | —      | {model_data.get('test_pos_f1',  0):.4f} |")
    lines.append(f"| Test Precision| —      | {model_data.get('test_pos_precision', 0):.4f} |")
    lines.append(f"| Test Recall   | —      | {model_data.get('test_pos_recall',    0):.4f} |")
    lines.append(f"| # Base feats  | {baseline.get('n_base_features', '?')} | {n_base} |")
    lines.append(f"| # LLM feats   | 0 | {n_llm} |")
    lines.append("")

    features = model_data.get("features", [])
    if features:
        lines.append(f"## Feature Coefficients — {model_type.capitalize()} Model (sorted by |coef|↓)")
        lines.append("| # | Feature | Coef | Src | Description | LLM Reason |")
        lines.append("|---|---------|------|-----|-------------|------------|")
        for i, feat in enumerate(features, 1):
            desc   = (feat.get("description") or "")[:80]
            reason = (feat.get("reason") or "—")[:60]
            lines.append(
                f"| {i} | `{feat['name']}` | {feat['coef']:+.4f} | "
                f"{feat['source']} | {desc} | {reason} |"
            )
        lines.append("")

    if iter_summary:
        lines.append("## Feature Engineering Iteration Summary")
        lines.append("| Outer Round | Val ROC-AUC | # Cumul. Accepted | # Pruned |")
        lines.append("|-------------|-------------|-------------------|----------|")
        for log in iter_summary:
            lines.append(
                f"| {log['outer_round']} | {log['val_auc']:.4f} | "
                f"{log['n_accepted']} | {log['n_pruned']} |"
            )
        lines.append("")

    lines.append("## Analysis Tasks")
    lines.append(
        "Provide a structured Markdown report with the following 5 sections. "
        "Be concise, evidence-based, and grounded in transportation behavior theory."
    )
    lines.append("")
    lines.append(
        f"**1. Feature Interpretation** — Are the coefficient directions and magnitudes "
        f"reasonable for predicting *{pos_class}* vs. *{neg_class}*"
        + (f" in {domain}" if domain else "") + "? "
        "Highlight any surprising or counter-intuitive findings."
    )
    lines.append(
        f"**2. Key Drivers** — Identify the 3–5 most important features and explain "
        f"their real-world meaning in the context of *{pos_class}* decisions."
    )
    lines.append(
        f"**3. LLM Feature Assessment** — Evaluate whether the {n_llm} "
        "LLM-constructed feature(s) are semantically meaningful and statistically "
        "justified. Do they improve upon the baseline?"
    )
    lines.append(
        "**4. Policy Recommendations** — Suggest at least 3 actionable strategies "
        "for platform management or transportation policy, grounded in the findings."
    )
    lines.append(
        "**5. Limitations** — Note key limitations of this model and dataset that "
        "should be acknowledged in a research paper."
    )

    return "\n".join(lines)


def _run_analyst_core(
    client,
    analyst_input: dict,
    output_dir: str,
    llm_model_name: str = "unknown",
    enable_thinking: bool = True,
) -> None:
    """核心分析逻辑：构造 Prompt → 调用 LLM → 保存报告到 analysis/ 目录。"""
    analysis_dir = os.path.join(output_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)
    models_dir = os.path.join(output_dir, "models")

    sys_msg = (
        "You are a senior transportation behavior researcher and data science expert "
        "specializing in ride-hailing driver decision modeling. "
        "Analyze the logistic regression experiment results provided and write a "
        "structured Markdown report in English. Be evidence-based and concise."
    )

    # ── final model 报告 ──────────────────────────────────────
    print("  [分析者] 正在生成 final model 分析报告...")
    final_prompt = _build_analyst_prompt(analyst_input, model_type="final")
    try:
        final_report = client.chat(final_prompt, system_message=sys_msg, enable_thinking=enable_thinking)
    except Exception as exc:
        final_report = f"[分析者错误 — final model] {exc}"

    with open(os.path.join(analysis_dir, "analyst_report_final.md"), "w", encoding="utf-8") as f:
        f.write(final_report)

    # ── best model 报告 ───────────────────────────────────────
    is_same = analyst_input.get("models", {}).get("best", {}).get("is_same_as_final", True)
    if is_same:
        # best_model 与 final_model 特征集相同，直接复用完整报告
        best_report = final_report
        print("  [分析者] best_model 与 final_model 相同，复用 final 完整报告。")
    else:
        print("  [分析者] 正在生成 best model 分析报告...")
        best_prompt = _build_analyst_prompt(analyst_input, model_type="best")
        try:
            best_report = client.chat(best_prompt, system_message=sys_msg, enable_thinking=enable_thinking)
        except Exception as exc:
            best_report = f"[分析者错误 — best model] {exc}"

    with open(os.path.join(analysis_dir, "analyst_report_best.md"), "w", encoding="utf-8") as f:
        f.write(best_report)

    # ── 保存元数据 ────────────────────────────────────────────
    meta = {
        "llm_model":             llm_model_name,
        "timestamp":             datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "final_report_chars":    len(final_report),
        "best_is_same_as_final": is_same,
        "best_report_chars":     len(best_report),
    }
    with open(os.path.join(analysis_dir, "analyst_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"  [分析者] 报告已保存至：{analysis_dir}")


def _rebuild_pruned_test_cols(
    missing_cols: list[str],
    proposal_registry: dict,
    X_test_raw: pd.DataFrame,
) -> dict[str, pd.Series]:
    """
    Re-compute LLM-proposed test features that are absent from cum_test_feats.parquet
    but are still needed to evaluate an earlier saved best_model. This is the secondary
    fallback: 正常情况下 run_ml_round 已把物理档案维护为"只增不减"，物理列齐全，
    根本不会走到这里；本函数覆盖旧 run / 断点续跑 / 状态文件不全等物理列确实缺失的场景。

    与旧实现的区别（关键修复）：旧实现把每个缺失特征的表达式只在原始字段 X_test_raw
    上 eval，无法重建"二阶特征"——即表达式里引用了其它衍生特征（如
    df['car_ownership_potential']）的特征。这里改为复用 recompute_prior_features：
    按 (outer_round, inner_round) 依赖序递归重算 *整个* registry 的原始值，namespace
    随计算推进累积前序结果，从而正确解析特征间依赖；最后只对目标特征套其自身 scaler。
    """
    if not missing_cols:
        return {}

    # 传入全部 registry 特征（含已被剪枝的），让 recompute_prior_features 按接受顺序
    # 逐个 eval、namespace 累积前序原始值，递归解析依赖链。返回 dict[name → 原始值Series]。
    all_feats = list(proposal_registry.keys())
    try:
        raw_vals = recompute_prior_features(X_test_raw, all_feats, proposal_registry)
    except Exception as e:
        print(f"  [警告] 递归重建前序特征失败：{e}")
        raw_vals = {}

    reconstructed: dict[str, pd.Series] = {}
    for col in missing_cols:
        info = proposal_registry.get(col)
        if not info:
            continue
        if col not in raw_vals:
            print(f"  [警告] 无法重建缺失特征 {col}（依赖项缺失或表达式不可解析）")
            continue
        val = raw_vals[col].astype(np.float64).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        mean = float(info.get("scaler_mean", 0.0))
        std  = float(info.get("scaler_std",  1.0))
        if std < 1e-8:
            std = 1.0
        reconstructed[col] = ((val - mean) / std).reset_index(drop=True)
    return reconstructed


def _build_eval_frame_for_cols(
    feature_cols: list[str],
    X_base_s: pd.DataFrame,
    cum_test_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build a test feature matrix for a saved model's exact feature list."""
    feature_cols = _unique_preserve_order(feature_cols)
    X_base_s = _drop_duplicate_columns(X_base_s)
    if cum_test_df is not None:
        cum_test_df = _drop_duplicate_columns(cum_test_df)
    base_cols = [c for c in feature_cols if c in X_base_s.columns]
    new_cols = [c for c in feature_cols if c not in X_base_s.columns]
    frames: list[pd.DataFrame] = []
    if base_cols:
        frames.append(X_base_s[base_cols].reset_index(drop=True))
    if new_cols:
        if cum_test_df is None:
            raise ValueError(f"缺少累积测试特征，无法评估特征列: {new_cols}")
        missing = [c for c in new_cols if c not in cum_test_df.columns]
        if missing:
            raise ValueError(f"累积测试特征中缺少列: {missing}")
        frames.append(_take_existing_unique_columns(cum_test_df, new_cols)[0].reset_index(drop=True))
    if not frames:
        raise ValueError("模型特征列为空，无法构造评估矩阵")
    X_eval = _concat_unique_columns(frames)
    return X_eval[feature_cols]


def main() -> None:
    args = parse_args()

    if args.phase == "init":
        run_init(args)
        return
    if args.phase == "ml_round":
        run_ml_round(args)
        return
    if args.phase == "outer_eval":
        run_outer_eval(args)
        return
    if args.phase == "llm_prune":
        run_llm_prune(args)
        return
    if args.phase == "final":
        run_final(args)
        return
    if args.phase == "analyst":
        run_analyst(args)
        return

    # 不指定 --phase：单进程完整模式（需要 srui310_qwen 环境）
    run_full(args)


if __name__ == "__main__":
    main()

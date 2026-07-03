"""
step4_direct/main.py —— Direct LLM baseline
=============================================

实验设计
--------
LLM 对每条样本构建自然语言 Prompt，直接输出司机接单概率，
不依赖任何传统分类器。

通过 config.yaml 中的两个布尔开关控制 Prompt 内容：
  use_few_shot : 是否在 Prompt 中加入来自训练集的正/负例示例
  use_rag      : 是否在 Prompt 中加入检索的领域知识
                 （检索后端由 rag.retrieval_method 决定：tfidf 或 embedding）

两个开关自由组合，等价效果如下：
  false + false → zero_shot    （纯零样本）
  true  + false → few_shot
  false + true  → rag
  true  + true  → few_shot_rag

无泄露保证
----------
· Few-shot 示例：仅从训练集采样，val/test 样本不参与；
· RAG 知识库（统计摘要）：仅使用训练集数据构建；
· 测试集：全程不可见，仅在最终评估时使用一次。

流程
----
 1. 加载数据 + 三划分
 2. 按开关决定是否构建 RAG 知识库（仅用训练集）
 3. 按开关决定是否构建 few-shot 示例池（仅从训练集采样）
 4. 对验证集和测试集分别：逐样本 LLM 推理 → 概率输出 → 评估
 5. 保存结果
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils import (
    DataSplit,
    find_best_threshold,
    load_and_split,
    load_description,
    print_split_info,
    save_results_json,
    save_sample_cases,
)
from llm import LocalLLMClient, KnowledgeBase


# ============================================================
# 命令行参数
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct LLM baseline")
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
    )
    parser.add_argument("--data-dir",   default=None)
    parser.add_argument("--output-dir", default=None)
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
        "--feature-selection",
        type=lambda x: x.lower() != "false",
        default=None,
        metavar="true|false",
        help="是否开启 Prompt 特征精简（覆盖 config feature_selection.enabled）",
    )
    parser.add_argument(
        "--feature-top-k",
        type=int,
        default=None,
        metavar="N",
        help="Prompt 特征精简保留的特征数（覆盖 config feature_selection.top_k）",
    )
    return parser.parse_args()


# ============================================================
# 样本自然语言格式化
# ============================================================

def _format_sample(
    row: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
) -> str:
    """Format one sample row into a natural-language description for LLM prompts."""
    lines = ["[Sample Features]"]
    for col in feature_cols:
        if col not in row.index:
            continue
        val = row[col]
        desc = field_descriptions.get(col, col)
        if isinstance(val, float):
            val_str = f"{val:.2f}"
        else:
            val_str = str(val)
        lines.append(f"  - {desc}: {val_str}")
    return "\n".join(lines)


# ============================================================
# Prompt 特征精简
# ============================================================

def select_prompt_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    available_cols: list[str],
    top_k: int,
    method: str = "mutual_info",
) -> list[str]:
    """
    在训练集上对特征评分，返回前 top_k 个特征名（保持原始列顺序）。

    参数
    ----
    method : "mutual_info"（互信息，捕捉非线性）| "pearson"（绝对相关系数，更快）
    top_k  : 保留数量；≥ 总特征数时直接返回全部特征
    """
    if top_k >= len(available_cols):
        print(f"  [特征精简] top_k={top_k} ≥ 总特征数 {len(available_cols)}，跳过精简")
        return available_cols

    X = X_train[available_cols].fillna(0)
    y = y_train.values

    if method == "mutual_info":
        from sklearn.feature_selection import mutual_info_classif
        scores = mutual_info_classif(X, y, random_state=42)
    else:  # pearson
        scores = np.array([
            abs(float(np.corrcoef(X[c].values, y)[0, 1]))
            for c in available_cols
        ])
        scores = np.nan_to_num(scores, nan=0.0)

    top_indices = set(np.argsort(scores)[::-1][:top_k].tolist())
    selected = [col for i, col in enumerate(available_cols) if i in top_indices]

    print(f"  [特征精简] {method}: {len(available_cols)} 个特征 → 保留 top {len(selected)} 个送入 Prompt")
    print(f"  保留特征（前5）：{selected[:5]}{'...' if len(selected) > 5 else ''}")
    return selected


# ============================================================
# Few-shot 示例构建
# ============================================================

def build_few_shot_examples(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
    frac: float,
) -> list[dict]:
    """
    取训练集前 frac 比例的样本作为 few-shot 示例（训练集已按 random_state+1 确定性打乱，
    直接取前缀保证 few-shot ⊆ 训练集，且与 step1-3 的训练集具有相同的嵌套关系）。
    返回 [{"desc": str, "label": int}, ...] 的列表。
    """
    n = max(1, round(frac * len(X_train_raw)))
    X_few = X_train_raw.iloc[:n]
    y_few = y_train.iloc[:n]

    examples = [
        {
            "desc": _format_sample(X_few.iloc[i], feature_cols, field_descriptions),
            "label": int(y_few.iloc[i]),
        }
        for i in range(len(X_few))
    ]
    n_pos = int(y_few.sum())
    print(f"  [Few-shot] 构建完成（frac={frac}）：{n_pos} 正例 + {len(examples) - n_pos} 负例，共 {len(examples)} 条")
    return examples


def _format_few_shot_context(
    examples: list[dict],
    labels: dict[str, str],
    target_col: str,
) -> str:
    """将 few-shot 示例格式化为 Prompt 段落。"""
    if not examples:
        return ""
    pos_lbl  = labels.get("positive",    "positive class")
    neg_lbl  = labels.get("negative",    "negative class")
    rec_unit = labels.get("record_unit", "sample")
    lines = [
        "[Reference Historical Cases (Few-shot)]",
        f"The following are historical {rec_unit}s with known outcomes to help you understand patterns:",
    ]
    for i, ex in enumerate(examples, 1):
        label_str = f"{pos_lbl} ✓" if ex["label"] == 1 else f"{neg_lbl} ✗"
        outcome   = (
            f"{pos_lbl} ({target_col}=1)"
            if ex["label"] == 1
            else f"{neg_lbl} ({target_col}=0)"
        )
        lines.append(f"\n--- Case {i} (actual outcome: {label_str}) ---")
        lines.append(ex["desc"])
        lines.append(f"→ Actual outcome: {outcome}")
    return "\n".join(lines)


# ============================================================
# 单样本 LLM 推理
# ============================================================

def _parse_prob_from_reply(reply: str) -> tuple[float | None, str]:
    """
    从 LLM 原始回复中提取概率值，依次尝试 4 种方法。
    返回 (prob, reason)；若全部失败返回 (None, "")。
    """
    # 辅助：从已解析的 dict 里提取概率
    def _from_dict(d: dict):
        for key in ["probability", "prob", "p", "score", "prediction"]:
            if key in d:
                return max(0.0, min(1.0, float(d[key]))), str(d.get("reason", d.get("分析", "")))
        return None, ""

    # 方法 1：直接 JSON
    try:
        result = json.loads(reply)
        if isinstance(result, dict):
            prob, reason = _from_dict(result)
            if prob is not None:
                return prob, reason
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # 方法 2：提取 ```json … ``` 代码块
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", reply)
    if m:
        try:
            result = json.loads(m.group(1).strip())
            if isinstance(result, dict):
                prob, reason = _from_dict(result)
                if prob is not None:
                    return prob, reason
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # 方法 3：找第一个 { … } 片段
    m = re.search(r"(\{[^{}]*\})", reply)
    if m:
        try:
            result = json.loads(m.group(1))
            if isinstance(result, dict):
                prob, reason = _from_dict(result)
                if prob is not None:
                    return prob, reason
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # 方法 4：从纯文本中正则提取概率数字
    #   模式 A：probability/概率/接单概率 后面跟数字
    m = re.search(
        r'(?:probability|prob|接单概率|概率)[^\d]*([01](?:\.\d+)?|\.\d+)',
        reply, re.IGNORECASE,
    )
    if m:
        try:
            return max(0.0, min(1.0, float(m.group(1)))), ""
        except ValueError:
            pass
    #   模式 B：回复里第一个独立的 0.xx 数字
    m = re.search(r'\b(0\.\d{1,4}|1\.0+|0\.0+)\b', reply)
    if m:
        try:
            return max(0.0, min(1.0, float(m.group(1)))), ""
        except ValueError:
            pass

    return None, ""


def predict_one(
    client: LocalLLMClient,
    sample: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
    labels: dict[str, str],
    target_col: str,
    few_shot_examples: list[dict],
    stats_context: str,
    rag_context: str,
    slice_context: str = "",
    percentile_context: str = "",
    system_message: str = "",
) -> dict:
    """
    对单条样本构建 Prompt 并调用 LLM，返回 {"probability": float, "reason": str}。

    Prompt 结构（注入顺序经过设计，信息由粗到细）：
      [角色设定]
      [① 统计摘要]         ← 始终包含（整体接单率 + 关键特征均值对比）
      [② 精准 Slice 命中]  ← use_rag=True 时：当前样本所在格的精确历史接单率
      [③ RAG 背景知识]     ← use_rag=True 时：检索的领域知识 + 分组统计（TF-IDF 或 Embedding）
      [Few-shot 示例]       ← use_few_shot=True 时
      [④ 样本分位数快照]   ← use_rag=True 时：各关键特征的分位位置 P 值
      [待预测样本]
      [任务指令]
    """
    sample_desc   = _format_sample(sample, feature_cols, field_descriptions)
    few_shot_text = _format_few_shot_context(few_shot_examples, labels, target_col)
    pos_lbl = labels.get("positive", "positive class")

    sections = [labels.get("task_context", "请根据以下信息进行预测。")]
    if stats_context:
        sections.append(stats_context)
    if slice_context:
        sections.append(slice_context)
    if rag_context:
        sections.append(rag_context)
    if few_shot_text:
        sections.append(few_shot_text)
    if percentile_context:
        sections.append(percentile_context)

    sections.append(sample_desc)
    sections.append(
        "[Task]\n"
        "Please provide:\n"
        f"1. Probability of {pos_lbl} (0.0 = definitely not, 1.0 = definitely yes)\n"
        "2. A one-sentence analysis citing the 1-2 most critical factors\n\n"
        "Return strictly in JSON format, no other text:\n"
        '{"probability": <0.00~1.00>, "reason": "<1-2 key factors>"}'
    )
    prompt = "\n\n".join(sections)

    try:
        reply = client.chat(prompt, system_message=system_message)
    except Exception as e:
        return {"probability": 0.5, "reason": f"API call failed: {e}"}

    prob, reason = _parse_prob_from_reply(reply)
    if prob is None:
        # 所有解析方法均失败，记录原始回复前 200 字以便诊断
        return {
            "probability": 0.5,
            "reason": f"Parse failed | raw reply: {reply[:200]}",
        }
    return {"probability": prob, "reason": reason}


# ============================================================
# 数据集评估
# ============================================================

def evaluate_split(
    client: LocalLLMClient,
    X_raw: pd.DataFrame,
    y_true: pd.Series,
    feature_cols: list[str],
    field_descriptions: dict[str, str],
    labels: dict[str, str],
    target_col: str,
    few_shot_examples: list[dict],
    stats_context: str,
    kb: Optional[KnowledgeBase],
    rag_top_k: int,
    n_samples: int,
    eval_random_state: int,
    split_name: str,
    threshold: float = 0.5,
    system_message: str = "",
    progress_interval: int = 20,
) -> dict:
    """
    在指定数据集上逐样本运行 LLM 推理，返回评估结果字典。

    n_samples : 0 表示使用全量；>0 则随机抽取该数量的样本。
    threshold : 决策阈值（默认 0.5）。传入由 find_best_threshold 搜索得到的最优阈值。
    """
    if n_samples > 0 and n_samples < len(X_raw):
        rng = np.random.default_rng(eval_random_state)
        sel_idx = rng.choice(X_raw.index, size=n_samples, replace=False)
        X_eval = X_raw.loc[sel_idx]
        y_eval = y_true.loc[sel_idx]
    else:
        X_eval = X_raw
        y_eval = y_true

    print(f"\n[推理] {split_name}：对 {len(X_eval)} 条样本进行推理...")

    probs:        list[float] = []
    reasons:      list[str]  = []
    parse_fails:  int        = 0
    _first_fail_reason: str  = ""

    for i, (_, row) in enumerate(X_eval.iterrows()):
        # ── 构建三类 RAG 上下文（kb 为 None 时全部置空）─────────────
        if kb is not None:
            # ③ 按需检索（TF-IDF 或 Embedding，取决于 retrieval_method）：
            #    使用语义化「检索查询串」而非完整样本描述。
            #    build_retrieval_query 将样本映射为"时段=晚高峰|价格=高价|..."
            #    比直接传 _format_sample 更精准，避免低频字段值污染检索权重。
            rag_ctx = kb.format_context(
                kb.build_retrieval_query(row), top_k=rag_top_k
            )
            # ② 精准 Slice 命中：在查找表中直接定位当前样本所在格子的接单率
            #    无需 TF-IDF，直接按 bucket 标签查表，O(1) 查找
            slice_ctx = kb.get_sample_slice_context(row)
            # ④ 样本分位数快照：计算关键特征相对训练集的百分位排名
            #    用 np.searchsorted 快速计算，推理开销可忽略
            pct_ctx = kb.get_sample_percentile_context(row)
        else:
            rag_ctx   = ""
            slice_ctx = ""
            pct_ctx   = ""

        res = predict_one(
            client, row, feature_cols, field_descriptions, labels, target_col,
            few_shot_examples, stats_context, rag_ctx,
            slice_context=slice_ctx,
            percentile_context=pct_ctx,
            system_message=system_message,
        )
        probs.append(res["probability"])
        reasons.append(res["reason"])
        if res["reason"].startswith("Parse failed") or res["reason"].startswith("API call failed"):
            parse_fails += 1
            if not _first_fail_reason:
                _first_fail_reason = res["reason"]

        # 推理完成后打印进度（每 progress_interval 条打印一次，最后一条必打）
        done = i + 1
        if done % progress_interval == 0 or done == len(X_eval):
            print(f"  进度：{done}/{len(X_eval)}", flush=True)

    if parse_fails > 0:
        pct = 100.0 * parse_fails / len(X_eval)
        print(f"  [警告] {parse_fails}/{len(X_eval)} 条样本解析失败（{pct:.1f}%），已回退到概率 0.5")
        print(f"  [诊断] 首条失败原因：{_first_fail_reason[:300]}")

    probs_arr = np.array(probs)
    preds_arr = (probs_arr >= threshold).astype(int)
    y_arr     = np.array(y_eval)

    auc      = float(roc_auc_score(y_arr, probs_arr))
    pr_auc   = float(average_precision_score(y_arr, probs_arr))
    acc      = float((preds_arr == y_arr).mean())
    f1_macro = float(f1_score(y_arr, preds_arr, average="macro", zero_division=0))
    pos_prec = float(precision_score(y_arr, preds_arr, pos_label=1, zero_division=0))
    pos_rec  = float(recall_score(y_arr, preds_arr, pos_label=1, zero_division=0))
    pos_f1   = float(f1_score(y_arr, preds_arr, pos_label=1, zero_division=0))
    neg_lbl_r = labels.get("negative", "neg")
    pos_lbl_r = labels.get("positive", "pos")
    report   = classification_report(y_arr, preds_arr, target_names=[f"{neg_lbl_r}(0)", f"{pos_lbl_r}(1)"], zero_division=0)
    cm       = confusion_matrix(y_arr, preds_arr).tolist()

    print(f"[结果] {split_name} AUC={auc:.4f}  PR-AUC={pr_auc:.4f}  正类F1={pos_f1:.4f}  阈值={threshold:.3f}")

    return {
        "split":       split_name,
        "n_samples":   int(len(X_eval)),
        "n_pos":       int(y_arr.sum()),
        "n_neg":       int((y_arr == 0).sum()),
        "auc":         auc,
        "pr_auc":      pr_auc,
        "pos_precision": pos_prec,
        "pos_recall":    pos_rec,
        "pos_f1":        pos_f1,
        "accuracy":      acc,
        "f1_macro":      f1_macro,
        "chosen_threshold": threshold,
        "classification_report": report,
        "confusion_matrix":      cm,
        "probabilities": probs_arr.tolist(),
        "y_true":        y_arr.tolist(),
        "reasons":       reasons,
    }


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if getattr(args, "total_n", None) is not None:
        cfg.setdefault("split", {})["total_n"] = args.total_n
    if getattr(args, "val_ratio", None) is not None:
        cfg.setdefault("split", {})["val_ratio"] = args.val_ratio
    if getattr(args, "test_ratio", None) is not None:
        cfg.setdefault("split", {})["test_ratio"] = args.test_ratio
    if getattr(args, "random_state", None) is not None:
        cfg.setdefault("split", {})["random_state"] = args.random_state
    if args.threshold_search is not None:
        cfg.setdefault("threshold_search", {})["enabled"] = args.threshold_search
    if args.threshold_fixed is not None:
        cfg.setdefault("threshold_search", {})["fixed_threshold"] = args.threshold_fixed

    data_dir_raw: str = args.data_dir or cfg["data_dir"]
    data_dir = (
        data_dir_raw if os.path.isabs(data_dir_raw)
        else os.path.normpath(os.path.join(os.path.dirname(args.config), data_dir_raw))
    )
    _run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(ROOT, "results", _run_ts, "step4_direct")
    os.makedirs(output_dir, exist_ok=True)

    split_cfg    = cfg.get("split", {})
    llm_cfg      = cfg["llm"]
    few_shot_cfg = cfg.get("few_shot", {})
    rag_cfg      = cfg.get("rag", {})
    random_state = split_cfg.get("random_state", 42)
    eval_rs           = cfg.get("eval_random_state", 123)
    n_test            = cfg.get("n_test_samples", 200)
    progress_interval = cfg.get("progress_interval", 20)

    fs_cfg       = cfg.get("feature_selection", {})
    use_few_shot: bool = bool(cfg.get("use_few_shot", False))
    use_rag:      bool = bool(cfg.get("use_rag", False))
    ts_cfg       = cfg.get("threshold_search", {})
    threshold_enabled = bool(ts_cfg.get("enabled", False))
    threshold_metric  = ts_cfg.get("metric", "f1_positive")
    threshold_fixed   = ts_cfg.get("fixed_threshold", 0.5)

    # 根据开关推导模式名（仅用于日志和输出文件命名）
    if use_few_shot and use_rag:
        mode_name = "few_shot_rag"
    elif use_few_shot:
        mode_name = "few_shot"
    elif use_rag:
        mode_name = "rag"
    else:
        mode_name = "zero_shot"

    print("=" * 60)
    print("  实验四：LLM 直接预测")
    print("=" * 60)
    print(f"  use_few_shot = {use_few_shot}")
    print(f"  use_rag      = {use_rag}")
    print(f"  模式         = {mode_name}")
    print(f"  测试集样本数：{n_test or '全量'}")

    # ── 1. 加载数据 + 三划分 ────────────────────────────────
    field_descriptions, domain_knowledge, labels, rag_config = load_description(data_dir)
    sys_msg: str = labels.get("system_message", "")
    split: DataSplit = load_and_split(
        data_dir=data_dir,
        total_n=split_cfg.get("total_n", 6000),
        val_ratio=split_cfg.get("val_ratio", 0.1),
        test_ratio=split_cfg.get("test_ratio", 0.1),
        random_state=random_state,
        cache_path=args.data_cache,
    )
    print_split_info(split)

    # ── 1b. Prompt 特征精简（防止 context window 超限）────────
    # CLI 参数优先级高于 config
    fs_enabled = fs_cfg.get("enabled", False)
    if args.feature_selection is not None:
        fs_enabled = args.feature_selection
    fs_top_k = fs_cfg.get("top_k", 30)
    if args.feature_top_k is not None:
        fs_top_k = args.feature_top_k
    fs_method = fs_cfg.get("method", "mutual_info")

    if fs_enabled:
        print(f"\n[特征精简] 计算训练集特征重要性（{fs_method}），选取 top-{fs_top_k} 特征送入 Prompt...")
        prompt_feature_cols = select_prompt_features(
            X_train=split.X_train_raw,
            y_train=split.y_train,
            available_cols=split.available_cols,
            top_k=fs_top_k,
            method=fs_method,
        )
    else:
        prompt_feature_cols = split.available_cols
        print(f"\n[特征精简] 已关闭，全部 {len(prompt_feature_cols)} 个特征送入 Prompt")

    # ── 2. 加载 LLM ──────────────────────────────────────────
    print("\n[LLM] 正在加载本地模型（首次运行需下载权重）...")
    client = LocalLLMClient(llm_cfg)

    # ── 3. 构建统计摘要 + RAG 知识库 ────────────────────────────
    #
    # 统计摘要（接单率先验 + 关键特征均值对比）始终注入 Prompt，
    # 无论 use_rag 是否开启，因为它是 LLM 判断"不接单为主"的关键依据。
    # 检索层（TF-IDF 或 Embedding）、Slice 命中、分位数快照仅在 use_rag=True 时启用。
    # 检索后端由 rag.retrieval_method 决定：
    #   tfidf     — TF-IDF + 余弦相似度（默认）
    #   embedding — 句向量 + 余弦相似度（需 sentence-transformers）
    train_df = split.X_train_raw.copy()
    train_df[split.target_col] = split.y_train.values

    retrieval_method = rag_cfg.get("retrieval_method", "tfidf")
    embedding_model  = rag_cfg.get("embedding_model", "BAAI/bge-small-zh-v1.5")

    kb_stats = KnowledgeBase(
        max_features=rag_cfg.get("max_features", 500),
        retrieval_method=retrieval_method,
        embedding_model=embedding_model,
    )
    if use_rag:
        print(f"\n[RAG] 构建知识库（检索后端：{retrieval_method}，基于训练集，严格无泄露）...")
        kb_stats.build(
            df=train_df,
            feature_cols=split.available_cols,
            target_col=split.target_col,
            domain_knowledge=domain_knowledge,
            field_descriptions=field_descriptions,
            labels=labels,
            rag_config=rag_config,
        )
    else:
        print("\n[统计] 构建训练集统计摘要（始终注入先验正类率，供 LLM 基准参考）...")
        kb_stats.build(
            df=train_df,
            feature_cols=split.available_cols,
            target_col=split.target_col,
            build_tfidf=False,
            domain_knowledge=domain_knowledge,
            field_descriptions=field_descriptions,
            labels=labels,
            rag_config=rag_config,
        )

    stats_context: str = kb_stats.format_always_include()
    kb: Optional[KnowledgeBase] = kb_stats if use_rag else None

    # ── 4. 构建 few-shot 示例池（仅从训练集采样，use_few_shot=true 时）──
    few_shot_examples: list[dict] = []
    if use_few_shot:
        print("\n[Few-shot] 从训练集采样示例...")
        few_shot_examples = build_few_shot_examples(
            X_train_raw=split.X_train_raw,
            y_train=split.y_train,
            feature_cols=prompt_feature_cols,
            field_descriptions=field_descriptions,
            frac=few_shot_cfg.get("frac", 0.01),
        )

    # ── 5. 阈值标定（在验证集上推理，严格无泄露）──────────────
    rag_top_k = rag_cfg.get("top_k", 3)

    if threshold_enabled:
        n_val_thresh = ts_cfg.get("n_val_samples", 0)  # 0=全量验证集
        thresh_rs    = ts_cfg.get("random_state", 77)
        print(f"\n[阈值搜索] 在验证集上进行 LLM 推理以标定阈值（n={n_val_thresh or '全量'}）...")
        thresh_result = evaluate_split(
            client=client,
            X_raw=split.X_val_raw,
            y_true=split.y_val,
            feature_cols=prompt_feature_cols,
            field_descriptions=field_descriptions,
            labels=labels,
            target_col=split.target_col,
            few_shot_examples=few_shot_examples,
            stats_context=stats_context,
            kb=kb,
            rag_top_k=rag_top_k,
            n_samples=n_val_thresh,
            eval_random_state=thresh_rs,
            split_name="验证集(阈值标定)",
            threshold=0.5,
            system_message=sys_msg,
            progress_interval=progress_interval,
        )
        best_threshold = find_best_threshold(
            np.array(thresh_result["y_true"]),
            np.array(thresh_result["probabilities"]),
            metric=threshold_metric,
        )
        print(f"  [阈值搜索] 最优阈值 = {best_threshold:.4f}（目标：{threshold_metric}，验证集）")
    else:
        best_threshold = threshold_fixed
        print(f"\n[阈值搜索] 禁用，使用固定阈值 {threshold_fixed}")

    # ── 6. 测试集最终评估（唯一正式结果）────────────────────
    test_result = evaluate_split(
        client=client,
        X_raw=split.X_test_raw,
        y_true=split.y_test,
        feature_cols=prompt_feature_cols,
        field_descriptions=field_descriptions,
        labels=labels,
        target_col=split.target_col,
        few_shot_examples=few_shot_examples,
        stats_context=stats_context,
        kb=kb,
        rag_top_k=rag_top_k,
        n_samples=n_test,
        eval_random_state=eval_rs + 1,
        split_name="测试集",
        threshold=best_threshold,
        system_message=sys_msg,
        progress_interval=progress_interval,
    )

    print(f"\n测试集分类报告（阈值 = {best_threshold:.3f}）：")
    print(test_result["classification_report"])

    # ── 7. 保存结果 ──────────────────────────────────────────
    metadata = {
        "experiment":              "step4_direct",
        "mode":                    mode_name,
        "use_few_shot":            use_few_shot,
        "use_rag":                 use_rag,
        "n_test_samples":          test_result["n_samples"],
        "chosen_threshold":        best_threshold,
        "threshold_metric":        threshold_metric if threshold_enabled else "none",
        "prompt_feature_selection": fs_enabled,
        "prompt_feature_method":   fs_method if fs_enabled else "none",
        "prompt_feature_n_total":  len(split.available_cols),
        "prompt_feature_n_used":   len(prompt_feature_cols),
        "prompt_feature_cols":     prompt_feature_cols,
    }
    save_results_json(test_result, os.path.join(output_dir, "test_results.json"), metadata)

    # 复现 evaluate_llm 内部的采样顺序，确保与 probabilities/y_true 下标对齐
    _sample_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()] \
        if getattr(args, "sample_indices", "") else []
    if _sample_indices:
        if n_test > 0 and n_test < len(split.X_test_raw):
            _rng = np.random.default_rng(eval_rs + 1)
            _sel = _rng.choice(split.X_test_raw.index, size=n_test, replace=False)
            _X_eval = split.X_test_raw.loc[_sel].reset_index(drop=True)
        else:
            _X_eval = split.X_test_raw.reset_index(drop=True)
        save_sample_cases(output_dir, _X_eval, np.array(test_result["y_true"]),
                          test_result["probabilities"], best_threshold, _sample_indices)

    print(f"\n{'=' * 60}")
    print(f"  实验四完成！模式={mode_name}")
    print(f"  AUC={test_result['auc']:.4f}  PR-AUC={test_result['pr_auc']:.4f}"
          f"  正类F1={test_result['pos_f1']:.4f}  阈值={best_threshold:.4f}")
    print(f"  结果已保存至：{output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

"""
llm/feature_skill.py —— LLM 特征构建技能
==========================================

提供"LLM 提案 + 训练集无泄露筛选"的完整特征工程流水线，
供实验二（单步）和实验三（迭代）复用。

核心设计原则
------------
· LLM 负责"特征构建 / 特征提案（feature proposal）"：
    基于字段语义，提出新的衍生特征表达式。
· 统计学习负责"特征筛选 / 特征接纳（feature acceptance）"：
    一切带标签的筛选（相关性、VIF）仅在训练集上进行，
    验证集仅用于验证增益，测试集全程不可见。
· execute() 的表达式求值不涉及标签，可在全量样本上执行，无泄露。

对外接口
--------
FeatureProposal : 单条特征提案（dataclass）
FeatureSkill    : 特征构建技能主类
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .client import LocalLLMClient


# ============================================================
# 模块级工具：前序接受特征重算（供 execute() 注入 namespace）
# ============================================================

def recompute_prior_features(
    df_raw: pd.DataFrame,
    cumulative_cols: list[str],
    proposal_registry: dict,
) -> dict[str, pd.Series]:
    """
    按接受顺序重新计算已接受特征的原始值（未标准化），供下一轮 LLM 提案的执行环境使用。

    设计要点
    --------
    · 按 (outer_round, inner_round) 升序依次计算，后一个特征可以引用前一个已算出的结果。
    · 计算失败时静默跳过，不中断后续特征的计算。
    · 返回 dict[name → pd.Series]，index 与 df_raw 对齐。
    """
    import math as _math
    _safe_builtins = {
        "abs": abs, "round": round, "min": min, "max": max,
        "int": int, "float": float, "bool": bool, "str": str,
        "len": len, "sum": sum, "range": range, "enumerate": enumerate,
        "zip": zip, "list": list, "tuple": tuple, "dict": dict,
        "isinstance": isinstance, "hasattr": hasattr,
    }
    _extra: dict = {"math": _math}
    try:
        import scipy.stats as _sc_stats, scipy.special as _sc_special
        _extra["scipy_stats"] = _sc_stats
        _extra["scipy_special"] = _sc_special
    except ImportError:
        pass

    # 按接受顺序排序，保证依赖关系正确
    ordered = sorted(
        [(col, proposal_registry[col]) for col in cumulative_cols if col in proposal_registry],
        key=lambda x: (x[1].get("outer_round", 0), x[1].get("inner_round", 0)),
    )

    result: dict[str, pd.Series] = {}
    # namespace 随计算推进逐步扩充，后续特征可引用前序结果
    ns_df = df_raw.copy()
    namespace: dict = {"df": ns_df, "np": np, "pd": pd,
                       "__builtins__": _safe_builtins, **_extra}

    for col, info in ordered:
        expr = info.get("expression", "")
        if not expr:
            continue
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                val = eval(expr, namespace)  # noqa: S307
                if not isinstance(val, pd.Series):
                    val = pd.Series(val, index=df_raw.index)
                val = val.astype(np.float64).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            val = val.reset_index(drop=True)
            result[col] = val
            # 加入 namespace，使后续特征可以引用（支持 df['col'] 和裸变量名两种写法）
            namespace["df"][col] = val
            namespace[col] = val
        except Exception as e:
            print(f"  [prior_features] 重算特征 {col} 失败，跳过：{e}")

    return result


# ============================================================
# 数据类
# ============================================================

@dataclass
class FeatureProposal:
    """
    单条 LLM 特征提案，记录从提案到接纳的全过程状态。

    Attributes
    ----------
    name        : 特征名（如 income_per_trip）
    expression  : Python 表达式，使用 df["col"], np.*, pd.* 语法
    reason      : LLM 给出的构造理由（中文）
    round_num   : 在迭代模式下，哪一轮提出的（单步模式固定为 1）
    executable  : execute() 执行成功则置 True
    exec_error  : 执行失败时的错误信息
    train_corr  : 与目标变量的 Pearson |r|（仅在训练集上计算，filter_train 设置）
    accepted    : 通过 filter_train() 筛选则置 True
    reject_reason: 被拒绝的原因（"low_corr" / "redundant" / "topk_exceeded"）
    """
    name: str
    expression: str
    reason: str
    round_num: int = 1
    executable: bool = False
    exec_error: str = ""
    train_corr: float = 0.0
    accepted: bool = False
    reject_reason: str = ""


# ============================================================
# 主类
# ============================================================

class FeatureSkill:
    """
    LLM 特征构建技能。

    使用方式（单步）
    ---------------
    skill = FeatureSkill(client, max_proposals=12, min_train_corr=0.02, top_k=8)
    proposals = skill.propose(available_cols)
    new_train = skill.execute(X_train_raw, proposals)   # dict[name → Series]
    new_val   = skill.execute(X_val_raw,   proposals)
    new_test  = skill.execute(X_test_raw,  proposals)
    accepted  = skill.filter_train(new_train, X_train_s, y_train, proposals)
    summary   = skill.get_accepted_summary()

    使用方式（迭代）
    ---------------
    # 每轮调用 propose() 时传入上一轮的 format_feedback() 结果作为 context_hint
    """

    def __init__(
        self,
        client: LocalLLMClient,
        max_proposals: int = 12,
        min_train_corr: float = 0.02,
        corr_redundancy_threshold: float = 0.85,
        top_k: int = 8,
        enable_thinking: bool = False,
    ) -> None:
        self.client = client
        self.max_proposals = max_proposals
        self.min_train_corr = min_train_corr
        self.corr_redundancy_threshold = corr_redundancy_threshold
        self.top_k = top_k
        self.enable_thinking = enable_thinking
        # 累积所有轮次的提案（用于 get_accepted_summary 和 format_feedback）
        self._all_proposals: list[FeatureProposal] = []

    # ----------------------------------------------------------
    # 步骤 1：LLM 特征提案
    # ----------------------------------------------------------

    def propose(
        self,
        available_cols: list[str],
        field_descriptions: dict[str, str],
        labels: dict[str, str] | None = None,
        context_hint: str = "",
        round_num: int = 1,
    ) -> list[FeatureProposal]:
        """
        向 LLM 请求新特征提案。

        参数
        ----
        available_cols     : 可引用的全部原始候选字段名列表
        field_descriptions : 字段中文说明字典（来自 shared.FIELD_DESCRIPTIONS）
        context_hint       : 可选的附加上下文（迭代模式下传入前轮反馈）
        round_num          : 当前轮次（迭代模式使用）

        返回
        ----
        list[FeatureProposal]，executable 字段尚未填充。
        """
        _lbl          = labels or {}
        domain_ctx    = _lbl.get("domain_context", "数据科学")
        pos_lbl       = _lbl.get("positive",       "正类")

        # 构建字段说明文本
        field_text = "\n".join(
            f"  - {col}：{field_descriptions.get(col, col)}"
            for col in available_cols
        )

        context_section = f"\n\n[Current iteration context]\n{context_hint}" if context_hint else ""
        feature_hints   = _lbl.get("feature_hints", "")
        hint_line       = (
            f"\n3. Prioritize features that reflect: {feature_hints}"
            if feature_hints
            else "\n3. Prioritize features with clear semantic connections to the target variable"
        )

        prompt = (
            f"You are a data scientist specializing in {domain_ctx}.\n"
            f"Task: Based on the raw fields below, engineer up to {self.max_proposals} derived features "
            f"for predicting the target variable (value 1 = {pos_lbl}).\n\n"
            f"[Available raw fields]\n{field_text}{context_section}\n\n"
            f"Requirements:\n"
            f"1. Expressions are evaluated with eval() in a restricted namespace that provides:\n"
            f"   · df            — pandas DataFrame containing ONLY the raw fields listed above\n"
            f"   · np            — numpy (np.abs, np.log, np.sqrt, np.clip, np.where, np.exp, ...)\n"
            f"   · pd            — pandas (pd.Series, pd.cut, pd.qcut, ...)\n"
            f"   · math          — Python math module (math.log, math.exp, math.pi, ...)\n"
            f"   · scipy_stats   — scipy.stats (scipy_stats.zscore, ...)\n"
            f"   · scipy_special — scipy.special (scipy_special.expit for sigmoid, ...)\n"
            f"   · safe builtins: abs, round, min, max, int, float, bool, len, sum\n"
            f"   · NO other names — do NOT use any import statement inside the expression\n"
            f"2. CRITICAL: column names in expressions must be EXACTLY one of:\n"
            f"   (a) a raw field name listed in [Available raw fields] above, OR\n"
            f"   (b) a previously derived feature name listed in [Current iteration context] (if any).\n"
            f"   Do NOT invent column names or use one-hot encoded variants that are not explicitly listed.\n"
            f"   Both df['name'] and bare variable name are accepted syntax.\n"
            f"3. Feature names must be valid Python identifiers (snake_case, lowercase)"
            f"{hint_line}\n"
            f"4. AVOID redundant features that add no value to a logistic regression model:\n"
            f"   · The downstream pipeline already applies StandardScaler to every feature, so do NOT\n"
            f"     propose standardization / normalization / z-score / min-max scaling of any field.\n"
            f"   · Do NOT propose pure linear transforms of a single existing field (a*x+b, unit\n"
            f"     conversions, sign flips): they are perfectly collinear with the original and add\n"
            f"     no expressive power, only multicollinearity.\n"
            f"   · DO propose features that capture NEW signal: cross-field interactions, ratios,\n"
            f"     nonlinear transforms (log/sqrt/square), thresholds / binning, or differences\n"
            f"     between distinct fields.\n"
            f"5. Return a strict JSON array, no other text:\n"
            f'[{{"name":"feature_name","expression":"df[\\"col\\"]/df[\\"col2\\"]","reason":"reason"}}, ...]'
        )

        raw = self.client.chat_json(prompt, enable_thinking=self.enable_thinking)
        proposals: list[FeatureProposal] = []

        # 解析 JSON 数组
        items = raw if isinstance(raw, list) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            expr = str(item.get("expression", "")).strip()
            reason = str(item.get("reason", "")).strip()
            if not name or not expr:
                continue
            # 名称合法性检查
            if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name):
                continue
            proposals.append(FeatureProposal(
                name=name,
                expression=expr,
                reason=reason,
                round_num=round_num,
            ))

        print(f"  [LLM 提案] 第 {round_num} 轮，收到 {len(proposals)} 个特征提案")
        # 0 提案时打印原始解析结果，便于排查 LLM 输出异常
        if not proposals:
            raw_preview = str(raw)[:400]
            print(f"  [LLM 提案] 警告：解析结果为空，原始 JSON（前 400 字）：{raw_preview}")
        self._all_proposals.extend(proposals)
        return proposals

    # ----------------------------------------------------------
    # 步骤 2：表达式执行（无标签，无泄露）
    # ----------------------------------------------------------

    def execute(
        self,
        df_raw: pd.DataFrame,
        proposals: list[FeatureProposal],
        prior_features: dict[str, pd.Series] | None = None,
        allow_recursive_features: bool = True,
    ) -> dict[str, pd.Series]:
        """
        在 df_raw（仅含原始特征，无标签列）上执行提案表达式。

        · 仅执行 executable 尚未设置为 False 的提案（首次调用时所有提案都会尝试）。
        · 执行成功：设 proposal.executable = True，结果加入返回字典。
        · 执行失败：设 proposal.executable = False，记录 exec_error，跳过。
        · 不修改 df_raw 本身。
        · prior_features：前序已接受特征的原始值（由 recompute_prior_features 计算），
          注入 namespace 后，LLM 可通过 df['name'] 或裸变量名 name 引用它们。

        allow_recursive_features：是否允许“递归特征”——即表达式引用了其它 LLM 衍生特征
        （前序轮的 prior_features，或同批次更早成功计算的提案）。
        · True（默认）：注入这些衍生列，表达式可引用，允许构造二阶/高阶特征（现状行为）。
        · False：不注入任何衍生列，且对引用了衍生特征的提案直接判定为不可执行并记录
          原因（recursive_feature_excluded），最终只保留“仅由原始字段构成”的一阶特征。

        返回
        ----
        dict[feature_name → pd.Series(float64)]，长度等于 len(df_raw)。
        """
        # 沙盒命名空间：开放数据对象、数学库和安全内置，屏蔽文件/网络等危险操作
        _safe_builtins = {
            "abs": abs, "round": round, "min": min, "max": max,
            "int": int, "float": float, "bool": bool, "str": str,
            "len": len, "sum": sum, "range": range, "enumerate": enumerate,
            "zip": zip, "list": list, "tuple": tuple, "dict": dict,
            "isinstance": isinstance, "hasattr": hasattr,
        }
        namespace: dict = {"df": df_raw.copy(), "np": np, "pd": pd, "__builtins__": _safe_builtins}

        # 按需导入数学/统计库（未安装时静默跳过，不影响主流程）
        import math as _math
        namespace["math"] = _math
        try:
            import scipy.stats as _scipy_stats
            import scipy.special as _scipy_special
            namespace["scipy_stats"] = _scipy_stats
            namespace["scipy_special"] = _scipy_special
        except ImportError:
            pass

        # 将前序已接受特征注入 namespace（仅在允许递归特征时）：
        #   · 加入 df 列 → 支持 df['feature_name'] 语法
        #   · 加入顶层变量 → 支持裸变量名 feature_name 语法
        if prior_features and allow_recursive_features:
            for name, series in prior_features.items():
                s = series.reset_index(drop=True)
                namespace["df"][name] = s
                namespace[name] = s

        # 关闭递归时：构造“禁止引用”的衍生特征名集合（前序轮 + 同批次所有提案名），
        # 用于在执行前显式拦截引用了衍生特征的提案。
        _forbidden_names: set[str] = set()
        if not allow_recursive_features:
            _forbidden_names = set(prior_features or {}) | {p.name for p in proposals}
        _base_cols_set = set(df_raw.columns)

        result: dict[str, pd.Series] = {}

        for p in proposals:
            # 对于已被标记为不可执行的提案，跳过（val/test 集执行时遵循 train 的结果）
            if not p.executable and p.exec_error:
                continue
            # 关闭递归：若表达式引用了任何衍生特征（前序轮或同批次提案），直接排除。
            if not allow_recursive_features:
                _refs = set(re.findall(r"df\[['\"]([^'\"]+)['\"]\]", p.expression))
                _refs |= set(re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", p.expression))
                _recursive_refs = (_refs & _forbidden_names) - _base_cols_set
                _recursive_refs.discard(p.name)
                if _recursive_refs:
                    p.executable = False
                    p.exec_error = (
                        f"recursive_feature_excluded（已禁用递归特征；"
                        f"表达式引用了衍生特征 {sorted(_recursive_refs)}）"
                    )
                    continue
            try:
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    val = eval(p.expression, namespace)  # noqa: S307
                    if not isinstance(val, pd.Series):
                        val = pd.Series(val, index=df_raw.index)
                    val = val.astype(np.float64)
                    val = val.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                result[p.name] = val
                p.executable = True
                # 立即注入 namespace，使同批次后续提案可以引用本轮已成功计算的特征
                # （仅在允许递归特征时；关闭时不注入，杜绝同批次链式引用）。
                if allow_recursive_features:
                    namespace["df"][p.name] = val.reset_index(drop=True)
                    namespace[p.name] = val.reset_index(drop=True)
            except Exception as e:
                p.executable = False
                p.exec_error = str(e)
                # print(f"    [执行失败] {p.name}: {e}")

        executable_cnt = sum(1 for p in proposals if p.executable)
        print(f"  [执行] {executable_cnt}/{len(proposals)} 个表达式执行成功")
        return result

    # ----------------------------------------------------------
    # 步骤 3：训练集筛选（严格无泄露）
    # ----------------------------------------------------------

    def filter_train(
        self,
        new_feats_train_scaled: dict[str, pd.Series],
        X_train_s: pd.DataFrame,
        y_train: pd.Series,
        proposals: list[FeatureProposal],
    ) -> list[str]:
        """
        仅使用训练集数据筛选候选新特征，严格避免信息泄露。

        筛选流程
        --------
        1. 相关性阈值：|Pearson r| 与 y_train < min_train_corr → 拒绝（low_corr）
        2. 冗余检查：与任意已有训练集特征的 |r| > corr_redundancy_threshold → 拒绝（redundant）
        3. top_k 截断：按 train_corr 降序排列，超出 top_k 的拒绝（topk_exceeded）
        4. 设置 proposal.accepted = True / reject_reason

        参数
        ----
        new_feats_train_scaled : 已在训练集上执行并标准化的新特征 dict（name → Series）
        X_train_s              : 基础训练集（已标准化，含 F_base 特征）
        y_train                : 训练集标签
        proposals              : 提案列表（filter_train 更新其 accepted/train_corr 字段）

        返回
        ----
        通过筛选的特征名列表（按 train_corr 降序排列）
        """
        y_arr = y_train.astype(np.float64).values
        candidates: list[tuple[str, float]] = []  # (name, corr)

        for p in proposals:
            if not p.executable or p.name not in new_feats_train_scaled:
                p.accepted = False
                p.reject_reason = "not_executable"
                continue

            feat = new_feats_train_scaled[p.name].values

            # 1. 相关性计算（Pearson）
            if feat.std() < 1e-8:
                p.train_corr = 0.0
                p.accepted = False
                p.reject_reason = "zero_variance"
                continue

            corr = float(np.corrcoef(feat, y_arr)[0, 1])
            p.train_corr = abs(corr)

            if p.train_corr < self.min_train_corr:
                p.accepted = False
                p.reject_reason = "low_corr"
                continue

            # 2. 冗余检查（与 X_train_s 中所有列的相关性）
            redundant = False
            for base_col in X_train_s.columns:
                base_feat = X_train_s[base_col].values
                r = float(np.corrcoef(feat, base_feat)[0, 1])
                if abs(r) > self.corr_redundancy_threshold:
                    p.reject_reason = f"redundant_with_{base_col}(r={r:.2f})"
                    redundant = True
                    break
            if redundant:
                p.accepted = False
                continue

            candidates.append((p.name, p.train_corr))

        # 3. top_k 截断（按 train_corr 降序）
        candidates.sort(key=lambda x: x[1], reverse=True)
        accepted_set = {name for name, _ in candidates[: self.top_k]}

        accepted_names: list[str] = []
        for p in proposals:
            if p.name in accepted_set:
                p.accepted = True
                accepted_names.append(p.name)
            elif p.executable and not p.reject_reason:
                p.accepted = False
                p.reject_reason = "topk_exceeded"

        # 统计打印
        total_exec = sum(1 for p in proposals if p.executable)
        print(f"  [筛选] {total_exec} 个可执行 → {len(accepted_names)} 个通过训练集筛选")
        for name, corr in candidates[: self.top_k]:
            print(f"    ✓ {name}（train |r|={corr:.4f}）")
        rejected = [(p.name, p.reject_reason) for p in proposals if not p.accepted and p.executable]
        for name, reason in rejected:
            print(f"    ✗ {name}（{reason}）")

        return accepted_names

    # ----------------------------------------------------------
    # 验证集增益评估
    # ----------------------------------------------------------

    @staticmethod
    def validate_on_val(
        model,
        X_train_s: pd.DataFrame,
        y_train: pd.Series,
        X_val_s: pd.DataFrame,
        y_val: pd.Series,
        feature_cols: list[str],
        metric: str = "roc_auc",
    ) -> float:
        """
        在独立验证集上评估主指标。

        在训练集上 fit 模型副本，在验证集上评分，严格无泄露。

        参数
        ----
        model        : 已初始化的模型（无需提前 fit）
        X_train_s    : 已标准化的训练集 DataFrame（含 feature_cols 列）
        y_train      : 训练集标签
        X_val_s      : 已标准化的验证集 DataFrame（含 feature_cols 列）
        y_val        : 验证集标签
        feature_cols : 模型使用的特征列名
        metric       : "roc_auc"（默认）或 "pr_auc"

        返回
        ----
        float: 验证集评分
        """
        import numpy as _np  # noqa: PLC0415
        from sklearn.base import clone  # noqa: PLC0415
        from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415

        m = clone(model)
        m.fit(X_train_s[feature_cols], y_train)
        y_prob = _np.asarray(m.predict_proba(X_val_s[feature_cols]))[:, 1]
        y_vl   = _np.asarray(y_val).ravel()

        if metric == "pr_auc":
            score = float(average_precision_score(y_vl, y_prob))
        else:
            score = float(roc_auc_score(y_vl, y_prob))

        print(f"  [验证集] {metric} = {score:.4f}", flush=True)
        return score

    # ----------------------------------------------------------
    # 迭代模式：反馈摘要
    # ----------------------------------------------------------

    def format_feedback(
        self,
        proposals: list[FeatureProposal],
        round_num: int,
        best_val_auc: float,
        val_auc_gain: float,
    ) -> str:
        """
        格式化本轮特征提案的结果，作为下一轮 propose() 的 context_hint。

        包含：已接受特征 + 拒绝原因，以及当前最优验证集 AUC 和本轮增益。
        """
        lines = [
            f"[Round {round_num} Feature Engineering Feedback]",
            f"Best CV score so far: {best_val_auc:.4f} (this round gain: {val_auc_gain:+.4f})",
            "",
            "Accepted features this round:",
        ]
        accepted = [p for p in proposals if p.accepted]
        if accepted:
            for p in accepted:
                lines.append(f"  ✓ {p.name}: {p.reason} (train |r|={p.train_corr:.4f})")
        else:
            lines.append("  (none)")

        lines.append("\nRejected features this round (avoid re-proposing similar features):")
        rejected = [p for p in proposals if p.executable and not p.accepted]
        if rejected:
            for p in rejected:
                lines.append(f"  ✗ {p.name}: {p.reject_reason}")
        else:
            lines.append("  (no executable features were rejected)")

        lines.append(
            "\nAll accepted features so far (available in expressions via df['name'] or bare name):"
        )
        all_accepted = [p for p in self._all_proposals if p.accepted]
        if all_accepted:
            for p in all_accepted:
                lines.append(f"  - {p.name}: {p.reason} (train |r|={p.train_corr:.4f})")
        else:
            lines.append("  (none yet)")

        return "\n".join(lines)

    # ----------------------------------------------------------
    # 汇总摘要（供 RAG 知识库注入）
    # ----------------------------------------------------------

    def get_accepted_summary(self) -> str:
        """
        返回所有已接受特征的文字摘要，可注入 RAG 知识库。
        格式：特征名、表达式、构造理由、训练集相关性。
        """
        accepted = [p for p in self._all_proposals if p.accepted]
        if not accepted:
            return ""
        lines = [f"LLM-constructed accepted features ({len(accepted)} total):"]
        for p in accepted:
            lines.append(
                f"  - {p.name}: {p.expression}\n"
                f"    Reason: {p.reason} (train |r|={p.train_corr:.4f})"
            )
        return "\n".join(lines)

    def reset(self) -> None:
        """清空累积状态（用于在同一进程中运行多个独立实验时重置）。"""
        self._all_proposals = []

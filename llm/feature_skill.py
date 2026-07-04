"""Implementation details are documented by the public API and repository guide."""


from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .client import LocalLLMClient


# ============================================================

# ============================================================

def recompute_prior_features(
    df_raw: pd.DataFrame,
    cumulative_cols: list[str],
    proposal_registry: dict,
) -> dict[str, pd.Series]:
    """Implementation details are documented by the public API and repository guide."""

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

    ordered = sorted(
        [(col, proposal_registry[col]) for col in cumulative_cols if col in proposal_registry],
        key=lambda x: (x[1].get("outer_round", 0), x[1].get("inner_round", 0)),
    )

    result: dict[str, pd.Series] = {}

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

            namespace["df"][col] = val
            namespace[col] = val
        except Exception as e:
            print(f"  [prior_features] Failed to recompute feature {col}; skipping: {e}")

    return result


# ============================================================

# ============================================================

@dataclass
class FeatureProposal:
    """Implementation details are documented by the public API and repository guide."""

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

# ============================================================

class FeatureSkill:
    """Implementation details are documented by the public API and repository guide."""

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

        self._all_proposals: list[FeatureProposal] = []

    # ----------------------------------------------------------

    # ----------------------------------------------------------

    def propose(
        self,
        available_cols: list[str],
        field_descriptions: dict[str, str],
        labels: dict[str, str] | None = None,
        context_hint: str = "",
        round_num: int = 1,
    ) -> list[FeatureProposal]:
        """Implementation details are documented by the public API and repository guide."""

        _lbl          = labels or {}
        domain_ctx    = _lbl.get("domain_context", "数据科学")
        pos_lbl       = _lbl.get("positive",       "正类")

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

        items = raw if isinstance(raw, list) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            expr = str(item.get("expression", "")).strip()
            reason = str(item.get("reason", "")).strip()
            if not name or not expr:
                continue

            if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name):
                continue
            proposals.append(FeatureProposal(
                name=name,
                expression=expr,
                reason=reason,
                round_num=round_num,
            ))

        print(f"  [LLM proposals] Round {round_num}: received {len(proposals)} feature proposals")

        if not proposals:
            raw_preview = str(raw)[:400]
            print(f"  [LLM proposals] Warning: parsed result is empty; raw JSON (first 400 characters): {raw_preview}")
        self._all_proposals.extend(proposals)
        return proposals

    # ----------------------------------------------------------

    # ----------------------------------------------------------

    def execute(
        self,
        df_raw: pd.DataFrame,
        proposals: list[FeatureProposal],
        prior_features: dict[str, pd.Series] | None = None,
        allow_recursive_features: bool = True,
    ) -> dict[str, pd.Series]:
        """Implementation details are documented by the public API and repository guide."""

        _safe_builtins = {
            "abs": abs, "round": round, "min": min, "max": max,
            "int": int, "float": float, "bool": bool, "str": str,
            "len": len, "sum": sum, "range": range, "enumerate": enumerate,
            "zip": zip, "list": list, "tuple": tuple, "dict": dict,
            "isinstance": isinstance, "hasattr": hasattr,
        }
        namespace: dict = {"df": df_raw.copy(), "np": np, "pd": pd, "__builtins__": _safe_builtins}

        import math as _math
        namespace["math"] = _math
        try:
            import scipy.stats as _scipy_stats
            import scipy.special as _scipy_special
            namespace["scipy_stats"] = _scipy_stats
            namespace["scipy_special"] = _scipy_special
        except ImportError:
            pass

        if prior_features and allow_recursive_features:
            for name, series in prior_features.items():
                s = series.reset_index(drop=True)
                namespace["df"][name] = s
                namespace[name] = s

        _forbidden_names: set[str] = set()
        if not allow_recursive_features:
            _forbidden_names = set(prior_features or {}) | {p.name for p in proposals}
        _base_cols_set = set(df_raw.columns)

        result: dict[str, pd.Series] = {}

        for p in proposals:

            if not p.executable and p.exec_error:
                continue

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

                if allow_recursive_features:
                    namespace["df"][p.name] = val.reset_index(drop=True)
                    namespace[p.name] = val.reset_index(drop=True)
            except Exception as e:
                p.executable = False
                p.exec_error = str(e)

        executable_cnt = sum(1 for p in proposals if p.executable)
        print(f"  [Execution] {executable_cnt}/{len(proposals)} expressions executed successfully")
        return result

    # ----------------------------------------------------------

    # ----------------------------------------------------------

    def filter_train(
        self,
        new_feats_train_scaled: dict[str, pd.Series],
        X_train_s: pd.DataFrame,
        y_train: pd.Series,
        proposals: list[FeatureProposal],
    ) -> list[str]:
        """Implementation details are documented by the public API and repository guide."""

        y_arr = y_train.astype(np.float64).values
        candidates: list[tuple[str, float]] = []  # (name, corr)

        for p in proposals:
            if not p.executable or p.name not in new_feats_train_scaled:
                p.accepted = False
                p.reject_reason = "not_executable"
                continue

            feat = new_feats_train_scaled[p.name].values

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

        total_exec = sum(1 for p in proposals if p.executable)
        print(f"  [Screening] {total_exec} executable -> {len(accepted_names)} passed training-set screening")
        for name, corr in candidates[: self.top_k]:
            print(f"    ✓ {name}（train |r|={corr:.4f}）")
        rejected = [(p.name, p.reject_reason) for p in proposals if not p.accepted and p.executable]
        for name, reason in rejected:
            print(f"    ✗ {name}（{reason}）")

        return accepted_names

    # ----------------------------------------------------------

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
        """Implementation details are documented by the public API and repository guide."""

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

        print(f"  [Validation] {metric} = {score:.4f}", flush=True)
        return score

    # ----------------------------------------------------------

    # ----------------------------------------------------------

    def format_feedback(
        self,
        proposals: list[FeatureProposal],
        round_num: int,
        best_val_auc: float,
        val_auc_gain: float,
    ) -> str:
        """Implementation details are documented by the public API and repository guide."""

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

    # ----------------------------------------------------------

    def get_accepted_summary(self) -> str:
        """Implementation details are documented by the public API and repository guide."""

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
        """Implementation details are documented by the public API and repository guide."""
        self._all_proposals = []

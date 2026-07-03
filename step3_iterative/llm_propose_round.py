"""
step3_iterative/llm_propose_round.py —— LLM 迭代特征提案（单独进程，srui310_qwen 环境）
==========================================================================================

功能：从 state.json 读取上下文（含上一轮 context_hint），调用本地 LLM 生成特征提案，
      将结果（name / expression / reason）序列化为 proposals_round_{N}.json。

运行时机：由主实验、灵敏度分析或消融实验 launcher 在每轮 Phase ml_round 完成后调用。
运行环境：srui310_qwen（需要 PyTorch / Transformers / Qwen）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.data import load_description
from llm import LocalLLMClient, FeatureSkill


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step3 LLM 迭代特征提案")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--state-dir", required=True, help="阶段交接目录")
    parser.add_argument("--round", type=int, required=True, help="当前迭代轮次（从 1 开始）")
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=None,
        metavar="N",
        help="每轮 LLM 最多提案的新特征数（覆盖 config feature_skill.max_proposals）",
    )
    parser.add_argument(
        "--proposal-enable-thinking",
        type=lambda x: x.lower() != "false",
        default=False,
        metavar="true|false",
        help="提案 LLM 是否启用思考模式（Qwen3 thinking；默认 false）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── 加载交接状态 ──────────────────────────────────────────
    state_path = os.path.join(args.state_dir, "state.json")
    if not os.path.exists(state_path):
        raise FileNotFoundError(f"state.json 不存在: {state_path}，请先运行 Phase init（srui310）")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    fe_cfg  = cfg.get("feature_skill", {})
    llm_cfg = cfg["llm"]
    available_cols: list[str] = state["available_cols"]
    round_num = args.round

    data_dir = state["data_dir"]
    field_descriptions, _, labels, _ = load_description(data_dir)

    # ── 读取上一轮的 context_hint（如有） ────────────────────
    context_hint = ""
    context_hint_path = os.path.join(args.state_dir, "context_hint.txt")
    if os.path.exists(context_hint_path):
        with open(context_hint_path, encoding="utf-8") as f:
            context_hint = f.read().strip()

    print("=" * 60)
    print(f"  Step3 Phase llm：第 {round_num} 轮 LLM 特征提案（srui310_qwen）")
    print(f"  可用候选列：{len(available_cols)} 个")
    if context_hint:
        print(f"  上轮反馈：已加载（{len(context_hint)} 字符）")
    print("=" * 60)

    # ── 初始化 LLM ───────────────────────────────────────────
    print("\n[LLM] 正在加载本地模型（首次运行需下载权重）...")
    client = LocalLLMClient(llm_cfg)
    _max_proposals = (
        args.max_proposals if args.max_proposals is not None
        else fe_cfg.get("max_proposals", 12)
    )
    skill = FeatureSkill(
        client=client,
        max_proposals=_max_proposals,
        min_train_corr=fe_cfg.get("min_train_corr", 0.02),
        corr_redundancy_threshold=fe_cfg.get("corr_redundancy_threshold", 0.85),
        enable_thinking=args.proposal_enable_thinking,
    )

    # ── LLM 提案 ──────────────────────────────────────────────
    print(f"\n[LLM] 发起第 {round_num} 轮特征提案...")
    proposals = skill.propose(
        available_cols=available_cols,
        field_descriptions=field_descriptions,
        labels=labels,
        context_hint=context_hint,
        round_num=round_num,
    )

    # ── 保存提案 ──────────────────────────────────────────────
    proposals_data = [
        {"name": p.name, "expression": p.expression, "reason": p.reason}
        for p in proposals
    ]
    proposals_path = os.path.join(args.state_dir, f"proposals_round_{round_num}.json")
    with open(proposals_path, "w", encoding="utf-8") as f:
        json.dump(proposals_data, f, ensure_ascii=False, indent=2)

    print(f"\n[Phase llm round {round_num}] 完成 ✓")
    print(f"  共提案 {len(proposals)} 个特征，已保存到: {proposals_path}")


if __name__ == "__main__":
    main()

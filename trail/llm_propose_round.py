"""Implementation details are documented by the public API and repository guide."""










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
    parser = argparse.ArgumentParser(description="TRAIL LLM 迭代特征提案")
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


    context_hint = ""
    context_hint_path = os.path.join(args.state_dir, "context_hint.txt")
    if os.path.exists(context_hint_path):
        with open(context_hint_path, encoding="utf-8") as f:
            context_hint = f.read().strip()

    print("=" * 60)
    print(f"  TRAIL Phase llm：第 {round_num} 轮 LLM 特征提案（srui310_qwen）")
    print(f"  可用候选列：{len(available_cols)} 个")
    if context_hint:
        print(f"  上轮反馈：已加载（{len(context_hint)} 字符）")
    print("=" * 60)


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


    print(f"\n[LLM] 发起第 {round_num} 轮特征提案...")
    proposals = skill.propose(
        available_cols=available_cols,
        field_descriptions=field_descriptions,
        labels=labels,
        context_hint=context_hint,
        round_num=round_num,
    )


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

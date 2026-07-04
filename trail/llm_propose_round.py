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
    parser = argparse.ArgumentParser(description="TRAIL iterative LLM feature proposals")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--state-dir", required=True, help="Phase-state directory")
    parser.add_argument("--round", type=int, required=True, help="Current iteration round, starting at 1")
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=None,
        metavar="N",
        help="Maximum new features proposed per round; overrides config feature_skill.max_proposals.",
    )
    parser.add_argument(
        "--proposal-enable-thinking",
        type=lambda x: x.lower() != "false",
        default=False,
        metavar="true|false",
        help="Whether the proposal LLM enables Qwen3 thinking (default: false).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    state_path = os.path.join(args.state_dir, "state.json")
    if not os.path.exists(state_path):
        raise FileNotFoundError(f"state.json not found: {state_path}; run Phase init first")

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
    print(f"  TRAIL Phase llm: LLM feature-proposal round {round_num} (srui310_qwen)")
    print(f"  Available candidate columns: {len(available_cols)}")
    if context_hint:
        print(f"  Previous-round feedback loaded ({len(context_hint)} characters)")
    print("=" * 60)

    print("\n[LLM] Loading the local model (the first run may download weights)...")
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

    print(f"\n[LLM] Requesting feature proposals for round {round_num}...")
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

    print(f"\n[Phase llm round {round_num}] Completed")
    print(f"  Saved {len(proposals)} proposed features to: {proposals_path}")


if __name__ == "__main__":
    main()

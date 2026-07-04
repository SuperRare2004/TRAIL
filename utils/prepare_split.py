#!/usr/bin/env python3
"""Implementation details are documented by the public API and repository guide."""


import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data import load_and_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     required=True)
    parser.add_argument("--data-dir",   required=True)
    parser.add_argument("--cache-path", required=True)
    parser.add_argument("--total-n",    type=int,   default=None)
    parser.add_argument("--val-ratio",  type=float, default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    split_cfg = cfg.get("split", {})
    total_n   = args.total_n   if args.total_n   is not None else split_cfg.get("total_n",   6000)
    val_ratio = args.val_ratio if args.val_ratio is not None else split_cfg.get("val_ratio", 0.1)
    test_ratio= args.test_ratio if args.test_ratio is not None else split_cfg.get("test_ratio", 0.1)

    print(f"Precomputing DataSplit: total_n={total_n}, val_ratio={val_ratio}, test_ratio={test_ratio} -> {args.cache_path}")
    load_and_split(
        data_dir=args.data_dir,
        total_n=total_n,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=split_cfg.get("random_state", 42),
        cache_path=args.cache_path,
    )
    print("Completed.")


if __name__ == "__main__":
    main()

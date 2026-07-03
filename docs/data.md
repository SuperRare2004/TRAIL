# Data contract

TRAIL discovers CSV files recursively below a dataset directory. The same
directory must contain three UTF-8 JSON metadata files.

~~~text
<dataset>/
├── columns.json
├── description.json
├── rag.json
└── one-or-more.csv
~~~

## columns.json

This file declares the modelling columns.

~~~json
{
  "feature_cols": ["feature_a", "feature_b"],
  "target_col": "choice"
}
~~~

Every listed column must exist after the CSV files are loaded. The target must
represent a binary outcome for the current implementation.

## description.json

This file supplies label semantics, task/domain context, feature hints, and
human-readable field descriptions. These descriptions are part of the prompt
given to the LLM agents and should describe units and coding conventions
precisely.

## rag.json

This file supplies domain-knowledge passages and the optional RAG structure:
key features, numerical buckets, categorical decoders, and interactions.
Every field referenced by rag_config must exist in the loaded feature table;
KnowledgeBase.build raises an error when this contract is violated.

## Leakage boundary

Any target-independent transformation needed to form the common task-aligned
representation must be completed before these files are passed to TRAIL.
Model-dependent imputation, normalization, screening, oversampling, threshold
selection, and model selection are fitted using the training or validation
partition according to their documented role. The held-out test partition is
reserved for final evaluation.

## Research data

The repository does not redistribute LPMC or Swissmetro. Place locally prepared
copies at the paths configured by TRAIL_DATA_DIR. The tracked data/example
directory demonstrates the required file shapes without serving as a paper
benchmark.

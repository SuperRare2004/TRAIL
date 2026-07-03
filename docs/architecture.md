# Architecture

TRAIL alternates between ML and LLM processes because the RAPIDS/cuML and
PyTorch/Transformers environments may use different CUDA stacks.

| Paper component | Code |
|---|---|
| Data and semantic input | utils/data.py and dataset metadata |
| Baseline initialization | trail/main.py --phase init |
| Feature Exploration Agent | trail/llm_propose_round.py |
| Feature execution and screening | llm/feature_skill.py, utils/feature_selection.py |
| Validation evaluation | trail/main.py --phase outer_eval |
| Semantic Pruning Agent | trail/main.py --phase llm_prune |
| Final model selection | trail/main.py --phase final |
| Transportation Analyst Agent | trail/main.py --phase analyst |
| Direct LLM baseline | direct_llm/main.py |

The processes exchange JSON, parquet, and model artifacts through each run's
_state directory. Inner rounds generate and screen feature proposals. Outer
rounds evaluate the accumulated representation and apply semantic pruning.
outer_loop=0 denotes the LR baseline.

# TRAIL architecture

The repository retains its historical internal module names so that existing
Luban runs and state artifacts remain compatible.

| Paper component | Implementation |
|---|---|
| Data and semantic input | utils/data.py and dataset metadata |
| Baseline initialization | step3_iterative/main.py, phase init |
| Feature Exploration Agent | llm/feature_skill.py and step3_iterative/llm_propose_round.py |
| Execution and statistical screening | llm/feature_skill.py and utils/feature_selection.py |
| Validation evaluation | step3_iterative/main.py, phase outer_eval |
| Semantic Pruning Agent | step3_iterative/main.py, phase llm_prune |
| Final model selection | step3_iterative/main.py, phase final |
| Transportation Analyst Agent | step3_iterative/main.py, phase analyst |
| Direct LLM baseline | step4_direct/main.py |

## Process boundary

The Luban workflow deliberately alternates between two Python executables.
ML phases use the environment containing RAPIDS/cuML, while proposal, pruning,
and analyst phases use the environment containing PyTorch and Transformers.
State is exchanged through JSON, parquet, and model files below each run's
_state directory.

## Inner and outer loops

Each inner round asks the Feature Exploration Agent for candidate expressions,
executes them, and applies joint statistical screening. An outer round fits an
interim logistic-regression model, records validation evidence, and optionally
asks the Semantic Pruning Agent to refine the accumulated feature set.

The baseline snapshot is outer_loop=0. The selected paper configuration runs
two inner rounds in each of two outer rounds and saves outer_loop=2 as the TRAIL
candidate. Final selection still compares eligible models using validation
performance.

## Compatibility policy

The names step3_iterative, step4_direct, state.json, iter_state.json, and the
existing result subtree are part of the current artifact contract. Renaming
them would break resumability or downstream result aggregation, so public
documentation uses TRAIL and Direct LLM while the runtime names remain stable.

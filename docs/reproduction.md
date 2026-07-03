# Reproducing the paper experiments

## 1. Prepare environments

Use Bash 4 or newer. The launchers also use standard Unix tools including awk,
bc, tee, and seq.

Prepare an ML environment with the base dependencies and a CUDA-compatible
RAPIDS/cuML installation, and an LLM environment with PyTorch, Transformers,
and access to the configured Qwen model.

~~~bash
export TRAIL_PYTHON_ML=/path/to/ml-env/bin/python
export TRAIL_PYTHON_LLM=/path/to/llm-env/bin/python
~~~

## 2. Prepare datasets

Create separate LPMC and Swissmetro directories following docs/data.md. Before
starting a long run, confirm that columns.json, description.json, rag.json, and
at least one CSV file are present.

~~~bash
export TRAIL_DATA_DIR=/path/to/LPMC
export TRAIL_OUTPUT_DIR=/path/to/results/LPMC
~~~

Because these variables apply to one launched process, set them for the
dataset being run.

## 3. Main comparison

The main scripts run total_n=8000, inner_loop=2, and outer_loop=2. They save the
outer_loop=0 LR baseline, run full TRAIL, and run Direct LLM. With no arguments,
the scripts serially execute seeds 0, 1, 7, and 42.

~~~bash
bash luban_start_main_LPMC.sh
bash luban_start_main_swissmetro.sh
~~~

Use one explicit seed for a lower-cost integration check:

~~~bash
bash luban_start_main_LPMC.sh 42
~~~

## 4. One-factor sensitivity analysis

The sensitivity runners preserve the historical grid:

- total_n in 4000, 6000, 8000, 10000
- inner_loop in 1, 2, 3, 4, 5
- saved outer_loop snapshots 0 through 5

~~~bash
bash luban_start_sensitivity_LPMC.sh 0 1 7 42
bash luban_start_sensitivity_swissmetro.sh 0 1 7 42
~~~

Step 4 is disabled in the sensitivity runners because the paper sensitivity
analysis concerns TRAIL's training size and iteration counts.

## 5. Agent ablation

The ablation scripts fix the selected total_n and inner-loop setting, then run
the four combinations of Proposal Agent on/off and Pruning Agent on/off.

~~~bash
bash luban_start_ablation_LPMC.sh 0 1 7 42
bash luban_start_ablation_swissmetro.sh 0 1 7 42
~~~

## 6. Validate outputs

For each seed, verify:

1. The data split metadata records the requested random state.
2. The LR baseline exists at outer_loop=0.
3. The selected TRAIL snapshot exists at outer_loop=2.
4. test_results and best-model metadata are non-empty.
5. Direct LLM results exist for main runs.
6. Proposal expressions, pruning decisions, and state files are retained.

When comparing a refactor against an earlier run, ignore timestamps and
absolute output paths, then compare split indices, feature expressions,
selected features, thresholds, coefficients, predictions, and metrics.

## Determinism note

The statistical pipeline is seeded, but temperature zero alone does not make
fresh LLM inference invariant to model revisions, kernels, CUDA libraries, or
hardware. A bit-for-bit audit requires the original environment plus preserved
proposal and pruning responses. Without replayed LLM responses, equivalence
means an unchanged execution contract rather than guaranteed identical text.

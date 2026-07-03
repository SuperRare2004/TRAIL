# Reproducing the paper experiments

## Requirements

Use Bash 4 or newer with awk, bc, seq, and tee. Prepare separate ML and LLM
Python environments from the exported requirement files:

~~~bash
python -m pip install -r requirements/requirements-ml.txt
python -m pip install -r requirements/requirements-llm.txt
~~~

Set the two Python executables and dataset-specific paths:

~~~bash
export TRAIL_PYTHON_ML=/path/to/ml-env/bin/python
export TRAIL_PYTHON_LLM=/path/to/llm-env/bin/python
export TRAIL_DATA_DIR=/path/to/LPMC
export TRAIL_OUTPUT_DIR=/path/to/results/LPMC
~~~

## Paper comparison

~~~bash
bash luban_start_main_LPMC.sh
bash luban_start_main_swissmetro.sh
~~~

The launchers run seeds 0, 1, 7, and 42. Passing explicit seeds limits the run:

~~~bash
bash luban_start_main_LPMC.sh 42
~~~

## Sensitivity analysis

~~~bash
bash luban_start_sensitivity_LPMC.sh 0 1 7 42
bash luban_start_sensitivity_swissmetro.sh 0 1 7 42
~~~

## Agent ablation

~~~bash
bash luban_start_ablation_LPMC.sh 0 1 7 42
bash luban_start_ablation_swissmetro.sh 0 1 7 42
~~~

## Output checks

For every seed, verify that:

1. split metadata records the requested random state;
2. the LR baseline exists at outer_loop=0;
3. the selected TRAIL snapshot exists at outer_loop=2;
4. result and best-model JSON files are non-empty;
5. Direct LLM results exist for paper-comparison runs;
6. proposal expressions, pruning decisions, and state files are retained.

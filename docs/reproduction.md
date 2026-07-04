# Reproducing the paper experiments

## Requirements

Use Bash 4 or newer with awk, bc, seq, and tee. The requirement files were
exported from Python 3.10 environments; they pin packages but do not select the
Python interpreter. Create separate Python 3.10 environments before installing
the dependencies:

~~~bash
python3.10 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/requirements-ml.txt
deactivate

python3.10 -m venv .venv-llm
source .venv-llm/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/requirements-llm.txt
deactivate
~~~

Set the two Python executables, dataset label, and dataset-specific paths:

~~~bash
export TRAIL_PYTHON_ML=/path/to/.venv-ml/bin/python
export TRAIL_PYTHON_LLM=/path/to/.venv-llm/bin/python
export TRAIL_DATASET_NAME=LPMC
export TRAIL_DATA_DIR=/path/to/LPMC
export TRAIL_OUTPUT_DIR=/path/to/results/LPMC
~~~

## Paper comparison

~~~bash
bash luban_start_main.sh
~~~

The launchers run seeds 0, 1, 7, and 42. Passing explicit seeds limits the run:

~~~bash
bash luban_start_main.sh 42
~~~

## Sensitivity analysis

~~~bash
bash luban_start_sensitivity.sh 0 1 7 42
~~~

## Agent ablation

~~~bash
bash luban_start_ablation.sh 0 1 7 42
~~~

## Output checks

For every seed, verify that:

1. split metadata records the requested random state;
2. the LR baseline exists at outer_loop=0;
3. the selected TRAIL snapshot exists at outer_loop=2;
4. result and best-model JSON files are non-empty;
5. Direct LLM results exist for paper-comparison runs;
6. proposal expressions, pruning decisions, and state files are retained.

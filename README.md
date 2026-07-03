# TRAIL

**Transportation Regression Agent with Iterative Learning**

TRAIL is an auditable LLM-statistical framework for automated feature
engineering in transportation behaviour analysis. It couples behaviourally
motivated feature proposals from large language model agents with executable
validation, deterministic statistical screening, validation-based semantic
pruning, and interpretable logistic regression.

This repository accompanies the manuscript **“Automating Transportation
Behaviour Analysis with Iterative Large Language Model Agents.”**

[中文说明](README.zh-CN.md) · [Reproduction guide](docs/reproduction.md) ·
[Data contract](docs/data.md) · [Architecture](docs/architecture.md)

## Method

TRAIL follows six stages:

1. Build a task-aligned representation and split the data into training,
   validation, and held-out test partitions.
2. Statistically screen the base features and fit a logistic-regression
   baseline.
3. Ask the Feature Exploration Agent for executable, behaviourally motivated
   transformations.
4. Execute, normalize, and screen candidates using training data only.
5. Evaluate interim models on the validation set and let the Semantic Pruning
   Agent remove weak or redundant features.
6. Select the final model using validation performance, evaluate it once on
   the test set, and optionally generate an analyst report.

The implementation stores feature expressions, rationales, screening evidence,
pruning decisions, scaler parameters, coefficients, and evaluation artifacts
to make the modelling trajectory inspectable.

## Paper experiments

The paper evaluates two datasets:

- **LPMC**: London Passenger Mode Choice.
- **Swissmetro**: stated-preference mode choice.

The public launchers separate the three experimental purposes explicitly:

| Purpose | LPMC | Swissmetro |
|---|---|---|
| Main comparison | luban_start_main_LPMC.sh | luban_start_main_swissmetro.sh |
| Sensitivity analysis | luban_start_sensitivity_LPMC.sh | luban_start_sensitivity_swissmetro.sh |
| Agent ablation | luban_start_ablation_LPMC.sh | luban_start_ablation_swissmetro.sh |

The main launchers use the selected paper setting:

- total sample size: 8000
- feature-exploration rounds per outer loop: 2
- evaluation/pruning rounds: 2
- fixed split seeds: 0, 1, 7, and 42

They produce the LR baseline (outer_loop=0), full TRAIL (outer_loop=2), and
Direct LLM baseline through the same execution path used by the sensitivity
runner.

~~~bash
# Full four-seed main comparison
bash luban_start_main_LPMC.sh
bash luban_start_main_swissmetro.sh

# A single seed for a smoke run
bash luban_start_main_LPMC.sh 42

# Full one-factor sensitivity grid
bash luban_start_sensitivity_LPMC.sh 0 1 7 42
bash luban_start_sensitivity_swissmetro.sh 0 1 7 42

# Four-condition proposal/pruning ablation
bash luban_start_ablation_LPMC.sh 0 1 7 42
bash luban_start_ablation_swissmetro.sh 0 1 7 42
~~~

These jobs are computationally expensive and expect the two-environment GPU
setup described below. See [docs/reproduction.md](docs/reproduction.md) before
launching a complete grid.

## Repository layout

~~~text
.
├── data/example/              # small synthetic data contract example
├── docs/                      # method, data, configuration, reproduction
├── llm/                       # LLM client, feature agent, and RAG
├── step3_iterative/           # TRAIL iterative feature-engineering pipeline
├── step4_direct/              # Direct LLM baseline
├── tests/                     # repository and launcher contract tests
├── utils/                     # data, screening, metrics, and sampling
├── luban_start_main_*.sh
├── luban_start_sensitivity_*.sh
└── luban_start_ablation_*.sh
~~~

The internal names step3_iterative and step4_direct are intentionally kept for
compatibility with existing states, result metadata, and Luban runs.

## Installation

Python 3.10 or newer is required.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements/llm.txt
~~~

TRAIL uses separate Python environments on Luban because RAPIDS/cuML and the
local Qwen inference stack may require incompatible CUDA runtimes:

- TRAIL_PYTHON_ML: pandas, scikit-learn, imbalanced-learn, and optionally
  RAPIDS/cuML.
- TRAIL_PYTHON_LLM: PyTorch, Transformers, and the selected local model.

requirements/gpu.txt documents the non-portable GPU components. Install RAPIDS
and vLLM using versions compatible with the host CUDA driver.

## Data

Raw LPMC and Swissmetro data are not committed. Prepare one directory per
dataset containing:

~~~text
data/<dataset>/
├── columns.json
├── description.json
├── rag.json
└── *.csv
~~~

CSV files may be nested. Metadata schemas and validation rules are documented
in [docs/data.md](docs/data.md); data/example provides a runnable-format example
without publishing research data.

## Machine-specific configuration

The checked launchers retain the Luban defaults used for the reported
experiments. Override paths without editing the scripts:

~~~bash
export TRAIL_DATA_DIR=/path/to/LPMC
export TRAIL_OUTPUT_DIR=/path/to/results/LPMC
export TRAIL_PYTHON_ML=/path/to/ml-env/bin/python
export TRAIL_PYTHON_LLM=/path/to/llm-env/bin/python

bash luban_start_main_LPMC.sh 42
~~~

Command-line values supplied by a launcher override YAML defaults. The exact
precedence and all supported environment variables are listed in
[docs/configuration.md](docs/configuration.md).

## Outputs

Results are written below the configured dataset output directory:

~~~text
<run>/
├── step3_iterative/
│   └── total_n=8000/inner_loop=2/
│       ├── _state/
│       ├── outer_loop=0/
│       └── outer_loop=2/
└── step4_direct/
    └── total_n=8000/
~~~

The output tree includes JSON metrics, selected features, model files, state
snapshots, audit logs, and optional analyst reports. Generated data, states,
logs, and results are excluded from Git.

## Reproducibility boundary

The data split, statistical screening, oversampling, and logistic-regression
settings use explicit random seeds. Fresh LLM generation is not guaranteed to
be bit-for-bit identical across model revisions, Transformers versions, CUDA
libraries, or GPU hardware even at temperature zero. Strict replay therefore
requires pinning the complete software/model environment and preserving the
proposal and pruning responses stored in the state artifacts.

## Citation

Please cite the accompanying manuscript and this software. Machine-readable
metadata are provided in [CITATION.cff](CITATION.cff).

## License

This project is released under the [MIT License](LICENSE).

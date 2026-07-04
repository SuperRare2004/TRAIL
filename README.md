# TRAIL

**Transportation Regression Agent with Iterative Learning**

TRAIL is an auditable LLM-statistical framework for automated feature
engineering in transportation behaviour analysis. A Feature Exploration Agent
proposes behaviourally meaningful transformations, deterministic statistical
filters remove unsupported candidates, and a Semantic Pruning Agent refines
the feature set using validation evidence. The final representation is fitted
with logistic regression and evaluated on a held-out test set.

This repository accompanies the manuscript *Automating Transportation
Behaviour Analysis with Iterative Large Language Model Agents*.

## Method

The pipeline contains six stages:

1. Load task-aligned tabular data and create stratified train, validation, and
   test partitions.
2. Screen the base representation and fit the logistic-regression baseline.
3. Generate executable feature proposals with the Feature Exploration Agent.
4. Execute, normalize, and statistically screen candidate features using the
   training partition.
5. Evaluate interim models on validation data and apply semantic pruning.
6. Select the final model by validation performance and evaluate it on the
   held-out test partition.

TRAIL records feature expressions, behavioural rationales, screening evidence,
pruning decisions, model coefficients, and evaluation artifacts.

## Repository structure

~~~text
.
|-- trail/
|   |-- main.py                  # TRAIL pipeline and phase entry points
|   |-- llm_propose_round.py     # Feature Exploration Agent process
|   `-- config.yaml              # paper main-configuration defaults
|-- direct_llm/
|   |-- main.py                  # Direct LLM baseline
|   `-- config.yaml
|-- llm/
|   |-- client.py                # Transformers and vLLM clients
|   |-- feature_skill.py         # proposal execution and feedback
|   `-- rag.py                   # retrieval and contextual statistics
|-- utils/
|   |-- data.py                  # loading and leakage-safe splitting
|   |-- feature_selection.py     # correlation, MI, VIF, and L1 filters
|   |-- metrics.py               # evaluation and result serialization
|   `-- sampling.py              # training-only oversampling
|-- data/example/                # synthetic schema example
|-- requirements/
|   |-- requirements-ml.txt      # exported ML environment
|   |-- requirements-llm.txt     # exported LLM environment
|   `-- environment.txt          # GPU, driver, and CUDA information
|-- docs/
|   |-- architecture.md
|   |-- data.md
|   `-- reproduction.md
|-- luban_start_main.sh          # paper comparison
|-- luban_start_sensitivity.sh   # one-factor sensitivity analysis
`-- luban_start_ablation.sh      # agent ablation
~~~

## Environments

The Luban workflow uses separate Python 3.10 environments for the ML and LLM
processes. Requirement files pin package versions but do not select a Python
interpreter, so create the environments with Python 3.10 first.

~~~bash
# ML environment
python3.10 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r requirements/requirements-ml.txt
deactivate

# LLM environment
python3.10 -m venv .venv-llm
source .venv-llm/bin/activate
python -m pip install -r requirements/requirements-llm.txt
deactivate
~~~

The recorded server uses an NVIDIA A100-SXM4-80GB GPU, driver 575.57.08, and
CUDA 12.9. See [requirements/environment.txt](requirements/environment.txt) for
the captured hardware output.

GPU packages must match the CUDA stack available on the target machine.
TRAIL supports separate executables through TRAIL_PYTHON_ML and
TRAIL_PYTHON_LLM.

## Data

The paper evaluates two datasets:

- **LPMC**: London Passenger Mode Choice.
- **Swissmetro**: stated-preference mode choice.

Research data are not distributed in this repository. Each prepared dataset
directory must contain:

~~~text
<dataset>/
|-- columns.json
|-- description.json
|-- rag.json
`-- one-or-more.csv
~~~

See [docs/data.md](docs/data.md) and data/example/ for the expected schema.

## Experiments

The three launchers accept either paper dataset through the same environment
variables, so the experiment logic is identical across datasets.

| Experiment | Launcher |
|---|---|
| Paper comparison | luban_start_main.sh |
| Sensitivity analysis | luban_start_sensitivity.sh |
| Agent ablation | luban_start_ablation.sh |

### Paper comparison

The main launcher uses total_n=8000, two feature-exploration rounds, two
evaluation/pruning rounds, and seeds 0, 1, 7, and 42. It evaluates the LR
baseline, TRAIL, and Direct LLM under the same split protocol.

~~~bash
bash luban_start_main.sh

# Single-seed smoke run
bash luban_start_main.sh 42
~~~

### Sensitivity analysis

The sensitivity launcher evaluates:

- total sample size in {4000, 6000, 8000, 10000};
- feature-exploration rounds in {1, 2, 3, 4, 5};
- evaluation/pruning snapshots from 0 through 5.

~~~bash
bash luban_start_sensitivity.sh 0 1 7 42
~~~

### Agent ablation

The ablation launcher evaluates the four combinations of Feature Exploration
Agent and Semantic Pruning Agent enabled or disabled.

~~~bash
bash luban_start_ablation.sh 0 1 7 42
~~~

Replace the placeholder paths at the top of each launcher or provide all
machine-specific values as environment variables. Set `TRAIL_DATASET_NAME` to
`LPMC` or `swissmetro` for readable log labels:

~~~bash
export TRAIL_DATASET_NAME=LPMC
export TRAIL_DATA_DIR=/path/to/LPMC
export TRAIL_OUTPUT_DIR=/path/to/results/LPMC
export TRAIL_PYTHON_ML=/path/to/ml-env/bin/python
export TRAIL_PYTHON_LLM=/path/to/llm-env/bin/python
bash luban_start_main.sh 42
~~~

## Outputs

A paper-comparison run writes:

~~~text
<output>/<run>/
|-- trail/
|   `-- total_n=8000/inner_loop=2/
|       |-- _state/
|       |-- outer_loop=0/
|       `-- outer_loop=2/
`-- direct_llm/
    `-- total_n=8000/
~~~

The output includes JSON metrics, selected features, trained models, proposal
and pruning records, state snapshots, and optional analyst reports.

## Reproducibility

Data splitting, oversampling, statistical screening, and logistic regression
use explicit random seeds. Exact LLM replay also depends on the model revision,
Transformers and CUDA versions, GPU kernels, and stored proposal/pruning
responses. The launchers preserve the parameter values used for the paper.

See [docs/reproduction.md](docs/reproduction.md) for the full procedure.

## Citation and license

Citation metadata are provided in [CITATION.cff](CITATION.cff). The software is
released under the [MIT License](LICENSE).

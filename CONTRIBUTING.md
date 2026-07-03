# Contributing

Contributions are welcome through focused issues and pull requests.

## Before changing the pipeline

TRAIL is research software with persisted states and published experiment
results. Changes to data splitting, feature execution, screening, model
selection, random seeds, CLI defaults, output names, or LLM prompts may alter
the scientific result and must be described explicitly.

## Development checks

~~~bash
python -m unittest discover -s tests
bash -n luban_start_main_LPMC.sh
bash -n luban_start_main_swissmetro.sh
bash -n luban_start_sensitivity_LPMC.sh
bash -n luban_start_sensitivity_swissmetro.sh
bash -n luban_start_ablation_LPMC.sh
bash -n luban_start_ablation_swissmetro.sh
python -m compileall -q llm utils step3_iterative step4_direct
~~~

Keep generated data, model files, logs, and result trees out of commits.
When numerical behaviour changes intentionally, include the effective
configuration, seed, before/after metrics, and an explanation of the expected
scientific impact.

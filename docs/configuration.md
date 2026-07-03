# Configuration

## Precedence

For paper runs, effective settings follow this order:

1. Arguments passed by a Luban launcher to Python.
2. Values defined by the launcher.
3. Defaults in step3_iterative/config.yaml or step4_direct/config.yaml.

The launchers are therefore the source of truth for reported experiment
settings. YAML files provide standalone defaults and settings that a launcher
does not override.

## Portable path overrides

All six public launchers support:

| Variable | Meaning |
|---|---|
| TRAIL_DATA_DIR | dataset directory containing metadata and CSV files |
| TRAIL_OUTPUT_DIR | output root for the selected dataset |
| TRAIL_PYTHON_ML | Python executable for ML phases |
| TRAIL_PYTHON_LLM | Python executable for LLM phases |

The sensitivity runners additionally accept internal overrides used by the
main wrappers:

| Variable | Default in sensitivity runs |
|---|---|
| TRAIL_TOTAL_N_LIST | 4000 6000 8000 10000 |
| TRAIL_INNER_LOOP_LIST | 1 2 3 4 5 |
| TRAIL_OUTER_LOOP_LIST | 0 1 2 3 4 5 |
| TRAIL_RUN_STEP3 | true |
| TRAIL_RUN_STEP4 | false |
| TRAIL_RUN_NAME | timestamp when empty |

Users normally should not set the second group directly. Use the dedicated
main, sensitivity, or ablation entrypoint instead.

## Seeds

Each launcher accepts zero or more non-negative integer seed arguments.
The main launchers default to 0, 1, 7, and 42. Sensitivity and ablation
launchers default to 42 for backward compatibility. Supplying multiple seeds
runs them serially.

## LLM backends

Both YAML files support transformers and an OpenAI-compatible local vLLM
server. The checked paper launchers use the model and backend settings from the
YAML configuration. Pin the model revision and software environment when
strict replay is required.

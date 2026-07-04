# Contributing

Changes to splitting, feature execution, statistical screening, model
selection, prompts, random seeds, or output schemas can alter the scientific
result and should include an explanation of their expected effect.

Run the following checks before submitting a change:

~~~bash
bash -n luban_start_main.sh
bash -n luban_start_sensitivity.sh
bash -n luban_start_ablation.sh
python -m py_compile trail/main.py trail/llm_propose_round.py direct_llm/main.py
~~~

Do not commit research data, model files, state directories, logs, or result
trees.

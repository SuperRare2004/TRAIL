#!/bin/bash
# Paper main experiment: Swissmetro.
# Runs the selected setting (N=8000, inner=2, outer=2), saves the LR
# baseline (outer=0), runs full TRAIL, and evaluates the Direct LLM baseline.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TRAIL_EXPERIMENT_LABEL="Main experiment"
export TRAIL_TOTAL_N_LIST="8000"
export TRAIL_INNER_LOOP_LIST="2"
export TRAIL_OUTER_LOOP_LIST="0 2"
export TRAIL_RUN_STEP3="true"
export TRAIL_RUN_STEP4="true"

# The paper reports four fixed split seeds. Explicit arguments override them.
if [ "$#" -eq 0 ]; then
    set -- 0 1 7 42
fi

exec bash "$SCRIPT_DIR/luban_start_sensitivity_swissmetro.sh" "$@"

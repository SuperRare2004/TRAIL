#!/bin/bash
# Paper main experiment: total_n=8000, inner_loop=2, outer_loop=2.
# Runs the LR baseline, TRAIL, and Direct LLM for seeds 0, 1, 7, and 42.

# Replace the placeholder paths below or set the corresponding environment variables.
DATASET_NAME="${TRAIL_DATASET_NAME:-your_dataset}"
DATA_DIR="${TRAIL_DATA_DIR:-/path/to/your/dataset}"
BASE_OUTPUT_DIR="${TRAIL_OUTPUT_DIR:-/path/to/your/output}"

RUN_NAME="${TRAIL_RUN_NAME:-}"
EXPERIMENT_LABEL="${TRAIL_EXPERIMENT_LABEL:-Main experiment}"

RUN_TRAIL="${TRAIL_RUN_TRAIL:-true}"
RUN_DIRECT_LLM="${TRAIL_RUN_DIRECT_LLM:-true}"

VAL_RATIO=0.20
TEST_RATIO=0.10

if [ "$#" -eq 0 ]; then
    set -- 0 1 7 42
fi
SPLIT_RANDOM_STATE="$1"

read -r -a TOTAL_N_LIST <<< "${TRAIL_TOTAL_N_LIST:-8000}"

OVERSAMPLING_ENABLED=true
OVERSAMPLING_METHOD="smote"
OVERSAMPLING_K_NEIGHBORS=5
OVERSAMPLING_STRATEGY="auto"

read -r -a INNER_LOOP_LIST <<< "${TRAIL_INNER_LOOP_LIST:-2}"

read -r -a OUTER_LOOP_LIST <<< "${TRAIL_OUTER_LOOP_LIST:-0 2}"

BEST_MODEL_METRIC="F1"

FEATURE_CORRELATION_THRESHOLD=0.85
FEATURE_MI_THRESHOLD=0.005
FEATURE_VIF_THRESHOLD=5.0
FEATURE_L1_C=0.1

FEATURE_BASE_REDUNDANCY_POLICY="protect_base"

MAX_PROPOSALS=9
PRUNE_MAX_REMOVE=3

PROPOSAL_AGENT_ENABLED=true
PRUNING_AGENT_ENABLED=true

ANALYST_AGENT_ENABLED=false

ALLOW_RECURSIVE_FEATURES=false

MAX_PARALLEL=1

# Replace these placeholders with the Python executables from your ML and LLM environments.
PYTHON_ML="${TRAIL_PYTHON_ML:-/path/to/your/ml/python}"
PYTHON_LLM="${TRAIL_PYTHON_LLM:-/path/to/your/llm/python}"

THRESHOLD_SEARCH=false
THRESHOLD_FIXED=0.5

DIRECT_LLM_FEATURE_SELECTION=false
DIRECT_LLM_FEATURE_TOP_K=30

PROPOSAL_ENABLE_THINKING=false
ANALYST_ENABLE_THINKING=false

declare -A SAMPLE_INDICES_MAP
SAMPLE_INDICES_MAP[4000]=""
SAMPLE_INDICES_MAP[6000]=""
SAMPLE_INDICES_MAP[8000]=""
SAMPLE_INDICES_MAP[10000]=""

CONFIG_TRAIL="trail/config.yaml"
CONFIG_DIRECT_LLM="direct_llm/config.yaml"

MAX_OUTER=0
for _o in "${OUTER_LOOP_LIST[@]}"; do
    [ "$_o" -gt "$MAX_OUTER" ] && MAX_OUTER="$_o"
done

RUN_NAME="${RUN_NAME:-$(date '+%Y%m%d_%H%M%S')}"
RUN_TS="$RUN_NAME"

if [ "$OVERSAMPLING_ENABLED" = "true" ]; then
    OVERSAMPLING_METHOD_ARG="$OVERSAMPLING_METHOD"
else
    OVERSAMPLING_METHOD_ARG="none"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

for required_path in "$DATA_DIR" "$BASE_OUTPUT_DIR" "$PYTHON_ML" "$PYTHON_LLM"; do
    case "$required_path" in
        /path/to/your/*)
            echo "[ERROR] Replace the placeholder paths at the top of $(basename "$0") or set the TRAIL_* environment variables." >&2
            exit 1
            ;;
    esac
done

if [ "$#" -gt 1 ]; then
    for seed in "$@"; do
        if ! [[ "$seed" =~ ^[0-9]+$ ]]; then
            echo "[ERROR] Random seed must be a non-negative integer. Received: $seed" >&2
            exit 1
        fi
    done
    for seed in "$@"; do
        echo "=============================="
        echo "[INFO] $DATASET_NAME $EXPERIMENT_LABEL: SPLIT_RANDOM_STATE=$seed"
        echo "=============================="
        bash "$SCRIPT_DIR/$(basename "$0")" "$seed" || echo "[WARN] seed=$seed main experiment failed (exit=$?); continuing with the next seed."
    done
    exit 0
fi

if ! [[ "$SPLIT_RANDOM_STATE" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] Random seed must be a non-negative integer. Received: $SPLIT_RANDOM_STATE" >&2
    exit 1
fi

LOG_DIR="$SCRIPT_DIR/_logs"
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/main_${RUN_TS}.log"

log_info() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [INFO]    $1"
    echo "$msg" | tee -a "$MAIN_LOG"
}
log_error() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR]   $1"
    echo "$msg" | tee -a "$MAIN_LOG" >&2
}
log_success() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [SUCCESS] $1"
    echo "$msg" | tee -a "$MAIN_LOG"
}

_JOB_PIDS=()
_JOB_TAGS=()
_JOB_FAILED=0

_reap_finished() {
    local i pid tag rc
    for i in "${!_JOB_PIDS[@]}"; do
        pid="${_JOB_PIDS[$i]}"
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid"; rc=$?
            tag="${_JOB_TAGS[$i]}"
            unset '_JOB_PIDS[$i]' '_JOB_TAGS[$i]'
            _JOB_PIDS=("${_JOB_PIDS[@]}")
            _JOB_TAGS=("${_JOB_TAGS[@]}")
            if [ "$rc" -ne 0 ]; then
                log_error "Job failed (exit=$rc): $tag"
                _JOB_FAILED=1
            else
                log_success "Job completed: $tag"
            fi
            return 0
        fi
    done
    return 1
}

submit_job() {
    local tag="$1"; shift
    while [ "${#_JOB_PIDS[@]}" -ge "$MAX_PARALLEL" ]; do
        _reap_finished || sleep 1
    done
    log_info "Starting job (running ${#_JOB_PIDS[@]}/$MAX_PARALLEL): $tag"
    "$@" &
    _JOB_PIDS+=($!)
    _JOB_TAGS+=("$tag")
}

wait_all_jobs() {
    log_info "Waiting for all jobs to finish..."
    while [ "${#_JOB_PIDS[@]}" -gt 0 ]; do
        _reap_finished || sleep 1
    done
    if [ "$_JOB_FAILED" -ne 0 ]; then
        log_error "Some jobs failed; the remaining main-experiment jobs were allowed to finish."
    fi
}

_in_list() {
    local needle="$1"; shift
    local x
    for x in "$@"; do
        [ "$x" = "$needle" ] && return 0
    done
    return 1
}

_save_checkpoint() {
    local out_dir="$1" state_dir="$2" total_n="$3" sample_indices="$4"
    mkdir -p "$out_dir"
    "$PYTHON_ML" -u trail/main.py \
        --config           "$CONFIG_TRAIL" \
        --data-dir         "$DATA_DIR" \
        --output-dir       "$out_dir" \
        --device           gpu \
        --phase            final \
        --state-dir        "$state_dir" \
        --total-n          "$total_n" \
        --val-ratio        "$VAL_RATIO" \
        --test-ratio       "$TEST_RATIO" \
        --random-state     "$SPLIT_RANDOM_STATE" \
        --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
        --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
        --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
        --threshold-search "$THRESHOLD_SEARCH" \
        --threshold-fixed  "$THRESHOLD_FIXED" \
        --best-metric      "$BEST_MODEL_METRIC" \
        --feature-correlation-threshold "$FEATURE_CORRELATION_THRESHOLD" \
        --feature-mi-threshold "$FEATURE_MI_THRESHOLD" \
        --feature-vif-threshold "$FEATURE_VIF_THRESHOLD" \
        --feature-l1-c "$FEATURE_L1_C" \
        --sample-indices   "$sample_indices"

    if [ "$ANALYST_AGENT_ENABLED" = "true" ]; then
        "$PYTHON_LLM" -u trail/main.py \
            --config                    "$CONFIG_TRAIL" \
            --data-dir                  "$DATA_DIR" \
            --output-dir                "$out_dir" \
            --phase                     analyst \
            --state-dir                 "$state_dir" \
            --total-n                   "$total_n" \
            --val-ratio                 "$VAL_RATIO" \
            --test-ratio                "$TEST_RATIO" \
            --random-state              "$SPLIT_RANDOM_STATE" \
            --analyst-enable-thinking   "$ANALYST_ENABLE_THINKING" || \
            echo "[WARN] Analyst phase failed (exit=$?); the main experiment will continue."
    else
        echo "[INFO] Analyst Agent is disabled (ANALYST_AGENT_ENABLED=false); skipping the analyst phase."
    fi
}

run_trail_path() {
    local total_n="$1"
    local inner_n="$2"
    local tag="trail/total_n=${total_n}/inner_loop=${inner_n}"
    local base_dir="$BASE_OUTPUT_DIR/$RUN_TS/trail/total_n=${total_n}/inner_loop=${inner_n}"
    local state_dir="$base_dir/_state"
    local task_log="$LOG_DIR/trail_total${total_n}_inner${inner_n}_${RUN_TS}.log"
    local sample_indices="${SAMPLE_INDICES_MAP[$total_n]:-}"
    mkdir -p "$base_dir" "$state_dir"

    (
        set -e

        echo "=============================="
        echo "=== Phase init (total_n=$total_n, inner_n=$inner_n) ==="
        echo "=============================="
        "$PYTHON_ML" -u trail/main.py \
            --config           "$CONFIG_TRAIL" \
            --data-dir         "$DATA_DIR" \
            --output-dir       "$base_dir" \
            --device           gpu \
            --phase            init \
            --state-dir        "$state_dir" \
            --total-n          "$total_n" \
            --val-ratio        "$VAL_RATIO" \
            --test-ratio       "$TEST_RATIO" \
            --random-state     "$SPLIT_RANDOM_STATE" \
            --max-outer-rounds "$MAX_OUTER" \
            --max-rounds       "$inner_n" \
            --early-stop       false \
            --prune-max-remove "$PRUNE_MAX_REMOVE" \
            --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
            --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
            --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
            --threshold-search "$THRESHOLD_SEARCH" \
            --threshold-fixed  "$THRESHOLD_FIXED" \
            --best-metric      "$BEST_MODEL_METRIC" \
            --feature-correlation-threshold "$FEATURE_CORRELATION_THRESHOLD" \
            --feature-mi-threshold "$FEATURE_MI_THRESHOLD" \
            --feature-vif-threshold "$FEATURE_VIF_THRESHOLD" \
            --feature-l1-c "$FEATURE_L1_C"

        if _in_list 0 "${OUTER_LOOP_LIST[@]}"; then
            echo "=============================="
            echo "=== Snapshot: outer_loop=0 (baseline only) ==="
            echo "=============================="
            _save_checkpoint \
                "$base_dir/outer_loop=0" \
                "$state_dir" "$total_n" "$sample_indices"
        else
            echo "=== outer_loop=0 is not in OUTER_LOOP_LIST; skipping the baseline snapshot and Analyst Agent ==="
        fi

        for outer in $(seq 1 "$MAX_OUTER"); do
            echo "=============================="
            echo "=== Outer round $outer/$MAX_OUTER (inner_n=$inner_n) ==="
            echo "=============================="

            rm -f "$state_dir/STOP"

            for inner in $(seq 1 "$inner_n"); do
                echo "--- [outer=$outer, inner=$inner/$inner_n] ---"

                if [ "$PROPOSAL_AGENT_ENABLED" = "true" ]; then
                    "$PYTHON_LLM" -u trail/llm_propose_round.py \
                        --config                    "$CONFIG_TRAIL" \
                        --state-dir                 "$state_dir" \
                        --round                     "$inner" \
                        --max-proposals             "$MAX_PROPOSALS" \
                        --proposal-enable-thinking  "$PROPOSAL_ENABLE_THINKING"
                else

                    echo "--- [outer=$outer, inner=$inner] Proposal Agent is disabled; writing an empty proposal list ---"
                    echo "[]" > "$state_dir/proposals_round_${inner}.json"
                fi

                "$PYTHON_ML" -u trail/main.py \
                    --config           "$CONFIG_TRAIL" \
                    --data-dir         "$DATA_DIR" \
                    --output-dir       "$base_dir" \
                    --device           gpu \
                    --phase            ml_round \
                    --allow-recursive-features "$ALLOW_RECURSIVE_FEATURES" \
                    --round            "$inner" \
                    --outer-round      "$outer" \
                    --state-dir        "$state_dir" \
                    --total-n          "$total_n" \
                    --val-ratio        "$VAL_RATIO" \
                    --test-ratio       "$TEST_RATIO" \
                    --random-state     "$SPLIT_RANDOM_STATE" \
                    --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
                    --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
                    --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
                    --threshold-search "$THRESHOLD_SEARCH" \
                    --threshold-fixed  "$THRESHOLD_FIXED" \
                    --best-metric      "$BEST_MODEL_METRIC" \
                    --feature-correlation-threshold "$FEATURE_CORRELATION_THRESHOLD" \
                    --feature-mi-threshold "$FEATURE_MI_THRESHOLD" \
                    --feature-vif-threshold "$FEATURE_VIF_THRESHOLD" \
                    --feature-l1-c "$FEATURE_L1_C" \
                    --feature-base-redundancy-policy "$FEATURE_BASE_REDUNDANCY_POLICY"

                if [ -f "$state_dir/STOP" ]; then
                    echo "=== [outer=$outer] Inner loop stopped early: $(cat "$state_dir/STOP") ==="
                    break
                fi
            done

            echo "=== [outer=$outer] Phase outer_eval ==="
            "$PYTHON_ML" -u trail/main.py \
                --config           "$CONFIG_TRAIL" \
                --data-dir         "$DATA_DIR" \
                --output-dir       "$base_dir" \
                --device           gpu \
                --phase            outer_eval \
                --outer-round      "$outer" \
                --state-dir        "$state_dir" \
                --total-n          "$total_n" \
                --val-ratio        "$VAL_RATIO" \
                --test-ratio       "$TEST_RATIO" \
                --random-state     "$SPLIT_RANDOM_STATE" \
                --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
                --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
                --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
                --best-metric      "$BEST_MODEL_METRIC" \
                --feature-correlation-threshold "$FEATURE_CORRELATION_THRESHOLD" \
                --feature-mi-threshold "$FEATURE_MI_THRESHOLD" \
                --feature-vif-threshold "$FEATURE_VIF_THRESHOLD" \
                --feature-l1-c "$FEATURE_L1_C"

            if _in_list "$outer" "${OUTER_LOOP_LIST[@]}"; then
                echo "=== Snapshot: outer_loop=$outer (inner_n=$inner_n) ==="
                echo "=== Snapshot: outer_loop=$outer (inner_n=$inner_n) ==="
                _save_checkpoint \
                    "$base_dir/outer_loop=${outer}" \
                    "$state_dir" "$total_n" "$sample_indices"
            else
                echo "=== outer_loop=$outer is not in OUTER_LOOP_LIST; skipping its snapshot and Analyst Agent while retaining its computation ==="
            fi

            if [ "$outer" -lt "$MAX_OUTER" ]; then
                if [ "$PRUNING_AGENT_ENABLED" = "true" ]; then
                    echo "=== [outer=$outer] Phase llm_prune ==="
                    "$PYTHON_LLM" -u trail/main.py \
                        --config      "$CONFIG_TRAIL" \
                        --output-dir  "$base_dir" \
                        --phase       llm_prune \
                        --outer-round "$outer" \
                        --state-dir   "$state_dir"
                else
                    echo "=== [outer=$outer] Pruning Agent is disabled; skipping LLM pruning ==="
                fi
            else
                echo "=== Outer round $outer is the final round; skipping LLM pruning ==="
            fi
        done

    ) 2>&1 | tee "$task_log" | awk -v prefix="[$tag] " '{ print prefix $0; fflush() }'
    return "${PIPESTATUS[0]}"
}

run_direct_llm() {
    local total_n="$1"
    local tag="direct_llm/total_n=${total_n}"
    local out_dir="$BASE_OUTPUT_DIR/$RUN_TS/direct_llm/total_n=${total_n}"
    local task_log="$LOG_DIR/direct_llm_total${total_n}_${RUN_TS}.log"
    local sample_indices="${SAMPLE_INDICES_MAP[$total_n]:-}"
    mkdir -p "$out_dir"

    (
        set -e
        "$PYTHON_LLM" -u direct_llm/main.py \
            --config              "$CONFIG_DIRECT_LLM" \
            --data-dir            "$DATA_DIR" \
            --output-dir          "$out_dir" \
            --total-n             "$total_n" \
            --val-ratio           "$VAL_RATIO" \
            --test-ratio          "$TEST_RATIO" \
            --random-state        "$SPLIT_RANDOM_STATE" \
            --threshold-search    "$THRESHOLD_SEARCH" \
            --threshold-fixed     "$THRESHOLD_FIXED" \
            --feature-selection   "$DIRECT_LLM_FEATURE_SELECTION" \
            --feature-top-k       "$DIRECT_LLM_FEATURE_TOP_K" \
            --sample-indices      "$sample_indices"
    ) 2>&1 | tee "$task_log" | awk -v prefix="[$tag] " '{ print prefix $0; fflush() }'
    return "${PIPESTATUS[0]}"
}

for cfg in "$CONFIG_TRAIL" "$CONFIG_DIRECT_LLM"; do
    if [ ! -f "$cfg" ]; then
        echo "[ERROR] Configuration file not found: $cfg" >&2; exit 1
    fi
done

for meta_file in columns.json description.json rag.json; do
    if [ ! -f "$DATA_DIR/$meta_file" ]; then
        log_error "Dataset metadata file not found: $DATA_DIR/$meta_file"
        exit 1
    fi
done

log_info "=============================="
log_info "Main experiment"
log_info "  Run ID:     $RUN_TS"
log_info "  Output root:   $BASE_OUTPUT_DIR/$RUN_TS"
log_info "  Data loading: read directly from DATA_DIR (no generated or cached copy)"
log_info "  Maximum parallel jobs:   $MAX_PARALLEL"
log_info "  Split ratios:     val=${VAL_RATIO}  test=${TEST_RATIO}  train=$(echo "1 - $VAL_RATIO - $TEST_RATIO" | bc)"
log_info "  Split random seed: $SPLIT_RANDOM_STATE"
log_info "  Sample sizes: ${TOTAL_N_LIST[*]}"
log_info "  TRAIL oversampling: enabled=$OVERSAMPLING_ENABLED  method=$OVERSAMPLING_METHOD_ARG  k=$OVERSAMPLING_K_NEIGHBORS  strategy=$OVERSAMPLING_STRATEGY"
log_info "  TRAIL best-model metric=$BEST_MODEL_METRIC"
log_info "  TRAIL feature selection: corr=$FEATURE_CORRELATION_THRESHOLD  mi=$FEATURE_MI_THRESHOLD  vif=$FEATURE_VIF_THRESHOLD  l1_C=$FEATURE_L1_C"
log_info "  TRAIL redundancy policy: base_redundancy_policy=$FEATURE_BASE_REDUNDANCY_POLICY"
log_info "  TRAIL inner loops:   inner_loop in (${INNER_LOOP_LIST[*]}) (each path runs independently)"
log_info "  TRAIL outer loops:   snapshot rounds outer_loop in (${OUTER_LOOP_LIST[*]}); advance through ${MAX_OUTER} (unlisted rounds are computed but not saved)"
log_info "  Threshold mode:     search=$THRESHOLD_SEARCH  fixed=$THRESHOLD_FIXED"
log_info "  Components:    trail=$RUN_TRAIL  direct_llm=$RUN_DIRECT_LLM"
log_info "  Direct-LLM feature selection: enabled=$DIRECT_LLM_FEATURE_SELECTION  top_k=$DIRECT_LLM_FEATURE_TOP_K"
log_info "  Proposal thinking mode:   $PROPOSAL_ENABLE_THINKING"
log_info "  Analyst thinking mode: $ANALYST_ENABLE_THINKING"
log_info "  TRAIL agent switches: Proposal_Agent=$PROPOSAL_AGENT_ENABLED  Pruning_Agent=$PRUNING_AGENT_ENABLED  Analyst_Agent=$ANALYST_AGENT_ENABLED"
log_info "=============================="

log_info "Stage 0: skipping cache generation and submitting experiment jobs..."
log_info "=============================="

for total_n in "${TOTAL_N_LIST[@]}"; do
    if [ "$RUN_TRAIL" = "true" ]; then
        for inner_n in "${INNER_LOOP_LIST[@]}"; do
            submit_job "trail/total_n=$total_n/inner_loop=$inner_n" \
                run_trail_path "$total_n" "$inner_n"
        done
    fi

    [ "$RUN_DIRECT_LLM" = "true" ] && \
        submit_job "direct_llm/total_n=$total_n" \
            run_direct_llm "$total_n"
done

wait_all_jobs

log_info "=============================="
if [ "$_JOB_FAILED" -ne 0 ]; then
    log_error "Main experiment completed with failed jobs; see the [ERROR] lines above."
else
    log_success "All jobs completed."
fi
log_info "  Result root: $BASE_OUTPUT_DIR/$RUN_TS"
log_info "  Main log:     $MAIN_LOG"
log_info "  Job logs: $LOG_DIR/*_${RUN_TS}.log"
log_info "=============================="

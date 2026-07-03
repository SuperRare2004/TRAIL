#!/bin/bash
# Feature Exploration Agent and Semantic Pruning Agent ablation for Swissmetro.

DATA_DIR="${TRAIL_DATA_DIR:-/home/ctj/srui/driver_behavior/data/swissmetro}"

BASE_OUTPUT_DIR="${TRAIL_OUTPUT_DIR:-/home/ctj/srui/driver_behavior/results/swissmetro}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR%/}/ablation"

VAL_RATIO=0.20
TEST_RATIO=0.10

SPLIT_RANDOM_STATE="${1:-42}"

TOTAL_N_LIST=(8000)

OVERSAMPLING_ENABLED=true
OVERSAMPLING_METHOD="smote"
OVERSAMPLING_K_NEIGHBORS=5
OVERSAMPLING_STRATEGY="auto"

INNER_LOOP_LIST=(2)

OUTER_LOOP_LIST=(2)

BEST_MODEL_METRIC="F1"

FEATURE_CORRELATION_THRESHOLD=0.85
FEATURE_MI_THRESHOLD=0.005
FEATURE_VIF_THRESHOLD=5.0
FEATURE_L1_C=0.1

MAX_PROPOSALS=9
PRUNE_MAX_REMOVE=3

ALLOW_RECURSIVE_FEATURES=false

MAX_PARALLEL=1

PYTHON_ML="${TRAIL_PYTHON_ML:-/home/ctj/miniconda3/envs/srui310/bin/python}"
PYTHON_LLM="${TRAIL_PYTHON_LLM:-/home/ctj/miniconda3/envs/srui310_qwen/bin/python}"

THRESHOLD_SEARCH=false
THRESHOLD_FIXED=0.5

PROPOSAL_ENABLE_THINKING=false
ANALYST_ENABLE_THINKING=false

declare -A SAMPLE_INDICES_MAP
SAMPLE_INDICES_MAP[8000]=""

CONFIG_TRAIL="trail/config.yaml"

FEATURE_BASE_REDUNDANCY_POLICY="protect_base"
ABLATION_EXPERIMENTS=(
    "true|true"
    "true|false"
    "false|true"
    "false|false"
)

MAX_OUTER=0
for _o in "${OUTER_LOOP_LIST[@]}"; do
    [ "$_o" -gt "$MAX_OUTER" ] && MAX_OUTER="$_o"
done

if [ "$OVERSAMPLING_ENABLED" = "true" ]; then
    OVERSAMPLING_METHOD_ARG="$OVERSAMPLING_METHOD"
else
    OVERSAMPLING_METHOD_ARG="none"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [ -z "${ABLATION_TS:-}" ]; then
    ABLATION_TS="$(date '+%Y%m%d_%H%M%S')_ablation"
fi
export ABLATION_TS

if [ "$#" -gt 1 ]; then
    for seed in "$@"; do
        if ! [[ "$seed" =~ ^[0-9]+$ ]]; then
            echo "[ERROR] 随机种子必须是非负整数，收到: $seed" >&2
            exit 1
        fi
    done
    for seed in "$@"; do
        echo "=============================="
        echo "[INFO] 串行启动 swissmetro ablation：SPLIT_RANDOM_STATE=$seed"
        echo "=============================="
        bash "$SCRIPT_DIR/$(basename "$0")" "$seed" || echo "[WARN] seed=$seed 的 ablation 失败（exit=$?），继续下一个 seed。"
    done
    exit 0
fi

if ! [[ "$SPLIT_RANDOM_STATE" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] 随机种子必须是非负整数，收到: $SPLIT_RANDOM_STATE" >&2
    exit 1
fi

LOG_DIR="$SCRIPT_DIR/_logs"
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/ablation_seed${SPLIT_RANDOM_STATE}.log"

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
                log_error "子任务失败（exit=$rc）：$tag"
                _JOB_FAILED=1
            else
                log_success "子任务完成：$tag"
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
    log_info "启动子任务（运行中 ${#_JOB_PIDS[@]}/$MAX_PARALLEL）：$tag"
    "$@" &
    _JOB_PIDS+=($!)
    _JOB_TAGS+=("$tag")
}

wait_all_jobs() {
    log_info "等待所有子任务结束..."
    while [ "${#_JOB_PIDS[@]}" -gt 0 ]; do
        _reap_finished || sleep 1
    done
    if [ "$_JOB_FAILED" -ne 0 ]; then
        log_error "部分子任务失败，ablation 已继续完成其余任务。"
    fi
}

_onoff() { [ "$1" = "true" ] && echo "on" || echo "off"; }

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
        echo "[警告] phase analyst 失败（exit=$?），不影响后续 ablation。"
}

run_trail_path() {
    local total_n="$1"
    local inner_n="$2"
    local tag="trail/total_n=${total_n}/inner_loop=${inner_n}"
    local base_dir="$BASE_OUTPUT_DIR/$ABLATION_TS/seed${SPLIT_RANDOM_STATE}/$EXP_NAME/trail/total_n=${total_n}/inner_loop=${inner_n}"
    local state_dir="$base_dir/_state"
    local task_log="$LOG_DIR/trail_total${total_n}_inner${inner_n}_seed${SPLIT_RANDOM_STATE}_${EXP_NAME}.log"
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
            echo "=== 快照：outer_loop=0（纯基线）==="
            echo "=============================="
            _save_checkpoint \
                "$base_dir/outer_loop=0" \
                "$state_dir" "$total_n" "$sample_indices"
        else
            echo "=== outer_loop=0 不在 OUTER_LOOP_LIST 中，跳过基线快照与分析者 ==="
        fi

        for outer in $(seq 1 "$MAX_OUTER"); do
            echo "=============================="
            echo "=== 外层第 $outer/$MAX_OUTER 轮（inner_n=$inner_n）==="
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

                    echo "--- [outer=$outer, inner=$inner] Proposal Agent 已关闭，写入空提案 ---"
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
                    echo "=== [outer=$outer] 内层提前停止：$(cat "$state_dir/STOP") ==="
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
                echo "=== 快照：outer_loop=$outer（inner_n=$inner_n）==="
                echo "=== Snapshot: outer_loop=$outer (inner_n=$inner_n) ==="
                _save_checkpoint \
                    "$base_dir/outer_loop=${outer}" \
                    "$state_dir" "$total_n" "$sample_indices"
            else
                echo "=== outer_loop=$outer 不在 OUTER_LOOP_LIST 中，跳过快照与分析者（仍参与计算）==="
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
                    echo "=== [outer=$outer] Pruning Agent 已关闭，跳过 LLM 剪枝 ==="
                fi
            else
                echo "=== 外层第 $outer 轮（最后一轮），跳过 LLM 剪枝 ==="
            fi
        done

    ) 2>&1 | tee "$task_log" | awk -v prefix="[$tag] " '{ print prefix $0; fflush() }'
    return "${PIPESTATUS[0]}"
}

if [ ! -f "$CONFIG_TRAIL" ]; then
    echo "[ERROR] 配置文件不存在: $CONFIG_TRAIL" >&2; exit 1
fi

for meta_file in columns.json description.json rag.json; do
    if [ ! -f "$DATA_DIR/$meta_file" ]; then
        echo "[ERROR] 数据元数据文件不存在: $DATA_DIR/$meta_file" >&2
        exit 1
    fi
done

log_info "=============================="
log_info "Ablation Study 启动（全因子 2×2 = 4 组）"
log_info "  数据集:       swissmetro"
log_info "  输出根目录:   $BASE_OUTPUT_DIR/$ABLATION_TS"
log_info "  划分随机种子: $SPLIT_RANDOM_STATE"
log_info "  固定设置:     total_n=${TOTAL_N_LIST[*]}  inner_loop=${INNER_LOOP_LIST[*]}  outer_loop=${OUTER_LOOP_LIST[*]}（max_outer=$MAX_OUTER）"
log_info "  best模型:     metric=$BEST_MODEL_METRIC"
log_info "  特征筛选:     corr=$FEATURE_CORRELATION_THRESHOLD  mi=$FEATURE_MI_THRESHOLD  vif=$FEATURE_VIF_THRESHOLD  l1_C=$FEATURE_L1_C"
log_info "  消融轴:       proposal ∈ {on, off} × pruning ∈ {on, off}（policy 固定 protect_base）"
log_info "  仅运行 trail（direct_llm 与消融开关无关，不在本脚本范围内）"
log_info "=============================="

_EXP_IDX=0
for exp in "${ABLATION_EXPERIMENTS[@]}"; do
    IFS='|' read -r PROPOSAL_AGENT_ENABLED PRUNING_AGENT_ENABLED <<< "$exp"
    _EXP_IDX=$((_EXP_IDX + 1))

    _prop_tag="$(_onoff "$PROPOSAL_AGENT_ENABLED")"
    _prune_tag="$(_onoff "$PRUNING_AGENT_ENABLED")"

    EXP_NAME="prop=${_prop_tag}__prune=${_prune_tag}"

    log_info "=============================="
    log_info "▶ 实验 ${_EXP_IDX}/4：proposal=$PROPOSAL_AGENT_ENABLED  pruning=$PRUNING_AGENT_ENABLED  (policy=protect_base)"
    log_info "  输出目录：$BASE_OUTPUT_DIR/$ABLATION_TS/seed${SPLIT_RANDOM_STATE}/$EXP_NAME"
    log_info "=============================="

    for total_n in "${TOTAL_N_LIST[@]}"; do
        for inner_n in "${INNER_LOOP_LIST[@]}"; do
            submit_job "seed${SPLIT_RANDOM_STATE}/$EXP_NAME :: trail/total_n=$total_n/inner_loop=$inner_n" \
                run_trail_path "$total_n" "$inner_n"
        done
    done
done

wait_all_jobs

log_info "=============================="
if [ "$_JOB_FAILED" -ne 0 ]; then
    log_error "Ablation 完成（部分子任务失败，详见上方 [ERROR] 行）。"
else
    log_success "全部 4 组消融实验完成！"
fi
log_info "  结果根目录：$BASE_OUTPUT_DIR/$ABLATION_TS"
log_info "  主日志：    $MAIN_LOG"
log_info "  各任务日志：$LOG_DIR/step*_*_seed${SPLIT_RANDOM_STATE}*.log"
log_info "=============================="

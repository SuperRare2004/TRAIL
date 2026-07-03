#!/bin/bash
# luban_start_ablation_swissmetro.sh
# 消融实验（Ablation Study）——全因子 2×2 = 4 组
#
# 两个被消融的开关（两两取值，完整笛卡尔积）：
#   · PROPOSAL_AGENT_ENABLED ∈ {true, false}   （Proposal Agent，每轮内层 LLM 提案）
#   · PRUNING_AGENT_ENABLED  ∈ {true, false}   （Pruning Agent，外层轮间 LLM 剪枝）
# 特征冗余取舍策略固定为 protect_base（base_redundancy_policy，不再作为消融轴）。
#
# 其余实验设置全部固定，便于与主实验严格对照（函数主体与 sweep 脚本逐字一致）：
#   · TOTAL_N_LIST=(8000)   INNER_LOOP_LIST=(4)   OUTER_LOOP_LIST=(3)
#   · 仅运行 step3_iterative；step4_direct 与这两个开关无关，不在本脚本范围内。
#
# 输出目录结构：顶层带运行时间戳，其下按 seed 分组，组内按"哪个开哪个关"散开：
#   <BASE_OUTPUT_DIR>/<YYYYmmdd_HHMMSS>_ablation/seed<SEED>/prop=<on|off>__prune=<on|off>/
#     step3_iterative/total_n=8000/inner_loop=4/outer_loop=3/
#   多个 seed 串行运行时共享同一个 <timestamp>_ablation 顶层目录。
#
# 随机种子沿用 sweep 脚本的命令行参数机制：
#   bash luban_start_ablation_swissmetro.sh            # 默认 seed=42
#   bash luban_start_ablation_swissmetro.sh 2024       # 指定单个 seed
#   bash luban_start_ablation_swissmetro.sh 2024 2025  # 多个 seed 串行（各自独立目录，互不覆盖）

# ========== 配置区域 ==========

# ── 数据路径 ─────────────────────────────────────────────
DATA_DIR="${TRAIL_DATA_DIR:-/home/ctj/srui/driver_behavior/data/swissmetro}"
# 消融结果统一放到 .../results/swissmetro/ablation 下，与主 sweep 结果分开
BASE_OUTPUT_DIR="${TRAIL_OUTPUT_DIR:-/home/ctj/srui/driver_behavior/results/swissmetro}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR%/}/ablation"

# ── 数据划分配置 ──────────────────────────────────────────────
# 三划分比例（val:test:train，三者之和应为 1.0）
VAL_RATIO=0.20
TEST_RATIO=0.10
# 数据划分随机种子：可填任意非负整数，例如 42、2024、2025、2026。
# 同一个 seed 会生成同一套 train/val/test 划分；换 seed 可检验结果对数据划分的稳健性。
# 可在启动时用第一个命令行参数覆盖，无需改文件：
#   bash luban_start_ablation_swissmetro.sh 2024
# 也可传多个 seed 串行运行，前一个 seed 完成后再启动下一个：
#   bash luban_start_ablation_swissmetro.sh 2024 2025 2026
# 不传参数时默认使用 42。
SPLIT_RANDOM_STATE="${1:-42}"
# TRAIN_RATIO=0.80  # 隐式，= 1 - VAL_RATIO - TEST_RATIO，由 Python 代码计算

# ── 总数据量（消融固定为 8000）──────────────────────────────────
TOTAL_N_LIST=(8000)

# ── Step3 过采样配置（仅逻辑回归训练使用；验证/测试集永不过采样）────
# OVERSAMPLING_ENABLED=false 时等价于 method=none
# 可选方法：none | smote | borderline_smote | adasyn | random
OVERSAMPLING_ENABLED=true
OVERSAMPLING_METHOD="smote"
OVERSAMPLING_K_NEIGHBORS=5
OVERSAMPLING_STRATEGY="auto"  # "auto"=少数类上采样至多数类数量；也可填 0.5 等比例

# ── step3 扫描范围（消融固定）─────────────────────────────
# INNER_LOOP_LIST：内层超参取值（每条路径内每轮 outer 恰好跑这么多内层）
INNER_LOOP_LIST=(2)
# OUTER_LOOP_LIST：外层需要保留快照的轮次（与 INNER_LOOP_LIST 同理）。
OUTER_LOOP_LIST=(2)

# ── Step3 best model 选择指标 ──────────────────────────────
# 可选：Accuracy | F1 | val_roc_auc | val_pr_auc
# Accuracy/F1 使用验证集上的固定阈值；val_roc_auc/val_pr_auc 为阈值无关指标。
BEST_MODEL_METRIC="F1"

# ── Step3 逻辑回归特征筛选配置 ──────────────────────────────
#   correlation_threshold 越低，越严格删除高相关特征；
#   mi_threshold 越高，越严格删除与目标弱相关特征；
#   vif_threshold 越低，越严格控制多重共线性；
#   l1_C 越低，L1 正则越强，保留特征越少。
FEATURE_CORRELATION_THRESHOLD=0.85
FEATURE_MI_THRESHOLD=0.005
FEATURE_VIF_THRESHOLD=5.0
FEATURE_L1_C=0.1

# ── Step3 每轮特征数量控制 ──────────────────────────────────
# MAX_PROPOSALS    ：每轮 LLM 最多提案多少个新特征（覆盖 config feature_skill.max_proposals）
# PRUNE_MAX_REMOVE ：每次 LLM 剪枝最多删除多少个特征（覆盖 config outer_loop.prune_max_remove；-1=不限制）
MAX_PROPOSALS=9
PRUNE_MAX_REMOVE=3

# ── Step3 递归特征开关 ────────────────────────────────────
# true  = 允许递归特征（提案表达式可引用其它 LLM 衍生特征，构造二阶/高阶特征）
# false = 刻意排除递归特征，只保留仅由原始字段构成的一阶特征
ALLOW_RECURSIVE_FEATURES=false

# ── 并行控制 ─────────────────────────────────────────────
# 4 组实验串行执行（同一块 GPU），保持 1
MAX_PARALLEL=1

# ── Python 可执行路径 ────────────────────────────────────
PYTHON_ML="${TRAIL_PYTHON_ML:-/home/ctj/miniconda3/envs/srui310/bin/python}"
PYTHON_LLM="${TRAIL_PYTHON_LLM:-/home/ctj/miniconda3/envs/srui310_qwen/bin/python}"

# ── 决策阈值模式 ──────────────────────────────────────────
# true  → 在基线模型验证集概率上搜索最优阈值（后续全程固定）
# false → 使用 THRESHOLD_FIXED 指定的固定阈值
THRESHOLD_SEARCH=false
THRESHOLD_FIXED=0.5

# ── LLM 思考模式开关 ─────────────────────────────────────
PROPOSAL_ENABLE_THINKING=false
ANALYST_ENABLE_THINKING=false

# ── 样本案例保存（按 total_n 分别配置，留空则不保存）──────
declare -A SAMPLE_INDICES_MAP
SAMPLE_INDICES_MAP[8000]=""

# ── 配置文件 ─────────────────────────────────────────────
CONFIG_STEP3="step3_iterative/config.yaml"

# ========== 消融实验定义（全因子 2×2 = 4 组）==========
# 每行格式： PROPOSAL_AGENT_ENABLED|PRUNING_AGENT_ENABLED
#   PROPOSAL_AGENT_ENABLED：true=正常提案；false=每轮写空提案，不新增特征
#   PRUNING_AGENT_ENABLED ：true=正常剪枝；false=外层轮间不删除特征
# 特征冗余取舍策略固定为 protect_base（不再作为消融轴）。
FEATURE_BASE_REDUNDANCY_POLICY="protect_base"
ABLATION_EXPERIMENTS=(
    "true|true"
    "true|false"
    "false|true"
    "false|false"
)

# ========== 初始化 ==========

# MAX_OUTER：由 OUTER_LOOP_LIST 的最大值推导，决定外层推进到第几轮（OUTER_LOOP_LIST=(3) → 3）。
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

# 运行时间戳：顶层目录 <timestamp>_ablation。仅在最外层调用时生成一次并导出；
# 多 seed 串行会重新调用自身，子进程从环境变量继承同一时间戳，保证所有 seed
# 落在同一个 <timestamp>_ablation 顶层目录下。
if [ -z "${ABLATION_TS:-}" ]; then
    ABLATION_TS="$(date '+%Y%m%d_%H%M%S')_ablation"
fi
export ABLATION_TS

# 多 seed 串行：逐个 seed 重新调用自身（各 seed 输出到 seed<n>/ 子目录，互不覆盖）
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

# ========== 日志函数 ==========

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

# ========== 并行作业管理 ==========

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

# ========== 辅助函数 ==========

# _onoff true|false → on|off（用于输出目录命名）
_onoff() { [ "$1" = "true" ] && echo "on" || echo "off"; }

# _in_list ELEMENT LIST...：判断 ELEMENT 是否在后续列表参数中（用于筛选需保留的 outer 轮次）
_in_list() {
    local needle="$1"; shift
    local x
    for x in "$@"; do
        [ "$x" = "$needle" ] && return 0
    done
    return 1
}

# _save_checkpoint：调用 phase final 将当前 state 快照保存到指定目录，再调用 phase analyst 生成分析报告
_save_checkpoint() {
    local out_dir="$1" state_dir="$2" total_n="$3" sample_indices="$4"
    mkdir -p "$out_dir"
    "$PYTHON_ML" -u step3_iterative/main.py \
        --config           "$CONFIG_STEP3" \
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

    # phase analyst：LLM 交通分析者（srui310_qwen），失败不中断 ablation
    "$PYTHON_LLM" -u step3_iterative/main.py \
        --config                    "$CONFIG_STEP3" \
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

# ========== step3 主函数 ==========
# 对给定 (total_n, inner_n) 组合，运行一条独立路径：
#   init → outer=1..MAX_OUTER（每轮恰好 inner_n 次内层），仅 OUTER_LOOP_LIST 中的轮次落盘。
# 读取的三个消融开关（FEATURE_BASE_REDUNDANCY_POLICY / PROPOSAL_AGENT_ENABLED /
# PRUNING_AGENT_ENABLED）由主流程在每组实验前设置为全局变量。

run_step3_path() {
    local total_n="$1"
    local inner_n="$2"
    local tag="step3/total_n=${total_n}/inner_loop=${inner_n}"
    local base_dir="$BASE_OUTPUT_DIR/$ABLATION_TS/seed${SPLIT_RANDOM_STATE}/$EXP_NAME/step3_iterative/total_n=${total_n}/inner_loop=${inner_n}"
    local state_dir="$base_dir/_state"
    local task_log="$LOG_DIR/step3_total${total_n}_inner${inner_n}_seed${SPLIT_RANDOM_STATE}_${EXP_NAME}.log"
    local sample_indices="${SAMPLE_INDICES_MAP[$total_n]:-}"
    mkdir -p "$base_dir" "$state_dir"

    (
        set -e

        # ── Phase init（仅一次，基线模型 + 阈值确定）──────────────────
        echo "=============================="
        echo "=== Phase init (total_n=$total_n, inner_n=$inner_n) ==="
        echo "=============================="
        "$PYTHON_ML" -u step3_iterative/main.py \
            --config           "$CONFIG_STEP3" \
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

        # ── outer_loop=0：纯基线（无任何 LLM 循环）──────────────────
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

        # ── 外层循环 outer=1..MAX_OUTER ─────────────────────────────
        for outer in $(seq 1 "$MAX_OUTER"); do
            echo "=============================="
            echo "=== 外层第 $outer/$MAX_OUTER 轮（inner_n=$inner_n）==="
            echo "=============================="

            rm -f "$state_dir/STOP"

            # ── 内层循环：恰好跑 inner_n 次 ─────────────────────────
            for inner in $(seq 1 "$inner_n"); do
                echo "--- [outer=$outer, inner=$inner/$inner_n] ---"

                # Phase llm：Proposal Agent（LLM 特征提案）
                if [ "$PROPOSAL_AGENT_ENABLED" = "true" ]; then
                    "$PYTHON_LLM" -u step3_iterative/llm_propose_round.py \
                        --config                    "$CONFIG_STEP3" \
                        --state-dir                 "$state_dir" \
                        --round                     "$inner" \
                        --max-proposals             "$MAX_PROPOSALS" \
                        --proposal-enable-thinking  "$PROPOSAL_ENABLE_THINKING"
                else
                    # 消融：关闭 Proposal Agent —— 写入空提案，ml_round 将走 no_proposals 分支，
                    # 不新增任何特征，但保持状态机一致（early_stop=false 时不会触发停止）。
                    echo "--- [outer=$outer, inner=$inner] Proposal Agent 已关闭，写入空提案 ---"
                    echo "[]" > "$state_dir/proposals_round_${inner}.json"
                fi

                # Phase ml_round：执行表达式 + 联合大筛
                "$PYTHON_ML" -u step3_iterative/main.py \
                    --config           "$CONFIG_STEP3" \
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

                # 内层停止（early_stop 触发）
                if [ -f "$state_dir/STOP" ]; then
                    echo "=== [outer=$outer] 内层提前停止：$(cat "$state_dir/STOP") ==="
                    break
                fi
            done
            # ── 内层循环结束 ─────────────────────────────────────────

            # Phase outer_eval：训练中间 LR + 计算特征统计 + 构造剪枝提示词
            echo "=== [outer=$outer] Phase outer_eval ==="
            "$PYTHON_ML" -u step3_iterative/main.py \
                --config           "$CONFIG_STEP3" \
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

            # 每完成一个 outer 轮次，先完成当前轮回归评估，再保存当前快照。
            # 仅当本轮在 OUTER_LOOP_LIST 中才落盘并过分析者；否则只参与计算不保存。
            if _in_list "$outer" "${OUTER_LOOP_LIST[@]}"; then
                echo "=== 快照：outer_loop=$outer（inner_n=$inner_n）==="
                echo "=== Snapshot: outer_loop=$outer (inner_n=$inner_n) ==="
                _save_checkpoint \
                    "$base_dir/outer_loop=${outer}" \
                    "$state_dir" "$total_n" "$sample_indices"
            else
                echo "=== outer_loop=$outer 不在 OUTER_LOOP_LIST 中，跳过快照与分析者（仍参与计算）==="
            fi

            # Phase llm_prune：Pruning Agent（LLM 剪枝，最后一轮跳过）
            if [ "$outer" -lt "$MAX_OUTER" ]; then
                if [ "$PRUNING_AGENT_ENABLED" = "true" ]; then
                    echo "=== [outer=$outer] Phase llm_prune ==="
                    "$PYTHON_LLM" -u step3_iterative/main.py \
                        --config      "$CONFIG_STEP3" \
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
        # ── 外层循环结束 ─────────────────────────────────────────────

    ) 2>&1 | tee "$task_log" | awk -v prefix="[$tag] " '{ print prefix $0; fflush() }'
    return "${PIPESTATUS[0]}"
}

# ========== 前置检查 ==========

if [ ! -f "$CONFIG_STEP3" ]; then
    echo "[ERROR] 配置文件不存在: $CONFIG_STEP3" >&2; exit 1
fi

for meta_file in columns.json description.json rag.json; do
    if [ ! -f "$DATA_DIR/$meta_file" ]; then
        echo "[ERROR] 数据元数据文件不存在: $DATA_DIR/$meta_file" >&2
        exit 1
    fi
done

# ========== 主流程 ==========

log_info "=============================="
log_info "Ablation Study 启动（全因子 2×2 = 4 组）"
log_info "  数据集:       swissmetro"
log_info "  输出根目录:   $BASE_OUTPUT_DIR/$ABLATION_TS"
log_info "  划分随机种子: $SPLIT_RANDOM_STATE"
log_info "  固定设置:     total_n=${TOTAL_N_LIST[*]}  inner_loop=${INNER_LOOP_LIST[*]}  outer_loop=${OUTER_LOOP_LIST[*]}（max_outer=$MAX_OUTER）"
log_info "  best模型:     metric=$BEST_MODEL_METRIC"
log_info "  特征筛选:     corr=$FEATURE_CORRELATION_THRESHOLD  mi=$FEATURE_MI_THRESHOLD  vif=$FEATURE_VIF_THRESHOLD  l1_C=$FEATURE_L1_C"
log_info "  消融轴:       proposal ∈ {on, off} × pruning ∈ {on, off}（policy 固定 protect_base）"
log_info "  仅运行 step3_iterative（step4 与消融开关无关，不在本脚本范围内）"
log_info "=============================="

# ── 依次提交 4 组消融实验（MAX_PARALLEL=1 时严格串行）─────────
_EXP_IDX=0
for exp in "${ABLATION_EXPERIMENTS[@]}"; do
    IFS='|' read -r PROPOSAL_AGENT_ENABLED PRUNING_AGENT_ENABLED <<< "$exp"
    _EXP_IDX=$((_EXP_IDX + 1))

    _prop_tag="$(_onoff "$PROPOSAL_AGENT_ENABLED")"
    _prune_tag="$(_onoff "$PRUNING_AGENT_ENABLED")"
    # 实验子目录命名：哪个开哪个关一目了然（seed 已作为上层目录；policy 固定 protect_base 不入名）
    EXP_NAME="prop=${_prop_tag}__prune=${_prune_tag}"

    log_info "=============================="
    log_info "▶ 实验 ${_EXP_IDX}/4：proposal=$PROPOSAL_AGENT_ENABLED  pruning=$PRUNING_AGENT_ENABLED  (policy=protect_base)"
    log_info "  输出目录：$BASE_OUTPUT_DIR/$ABLATION_TS/seed${SPLIT_RANDOM_STATE}/$EXP_NAME"
    log_info "=============================="

    for total_n in "${TOTAL_N_LIST[@]}"; do
        for inner_n in "${INNER_LOOP_LIST[@]}"; do
            submit_job "seed${SPLIT_RANDOM_STATE}/$EXP_NAME :: step3/total_n=$total_n/inner_loop=$inner_n" \
                run_step3_path "$total_n" "$inner_n"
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

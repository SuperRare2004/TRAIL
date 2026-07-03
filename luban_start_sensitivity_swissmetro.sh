#!/bin/bash
# luban_start_sensitivity_swissmetro.sh
# 敏感性分析 Grid Run：
#   step3 × total_n(4) × inner_loop(1-5) × outer_loop(0-5)
#   step4 × total_n(4)
#
# 核心设计：
#   · inner_loop 是独立超参：inner=3 意味着每轮 outer 恰好跑 3 次内层
#   · 每个 (total_n, inner) 组合是一条独立路径，有独立的 state 目录
#   · 同一条路径内，outer 从 1 顺序推进到 MAX_OUTER，每完成一轮保存快照
#   · outer=0 = 纯基线（无任何 LLM 循环），每个 inner 共享同一基线结果
#   · 不预生成数据缓存；各任务直接从 DATA_DIR 读取数据
#   · 按 VAL_RATIO/TEST_RATIO 比例划分，不同 total_n 对应不同大小的测试集
#   · step1 / step2 不再运行
#
# 目录结构：
#   <BASE_OUTPUT_DIR>/<RUN_TS>/
#     step3_iterative/total_n=<n>/inner_loop=<i>/outer_loop=0/   ← 纯基线
#     step3_iterative/total_n=<n>/inner_loop=<i>/outer_loop=1/
#     ...
#     step3_iterative/total_n=<n>/inner_loop=<i>/outer_loop=5/
#     step4_direct/total_n=<n>/

# ========== 配置区域 ==========

# ── 数据路径 ─────────────────────────────────────────────
DATASET_NAME="Swissmetro"
DATA_DIR="${TRAIL_DATA_DIR:-/home/ctj/srui/driver_behavior/data/swissmetro}"
BASE_OUTPUT_DIR="${TRAIL_OUTPUT_DIR:-/home/ctj/srui/driver_behavior/results/swissmetro}"

# ── 实验运行名称（留空则自动使用时间戳）─────────────────
RUN_NAME="${TRAIL_RUN_NAME:-}"
EXPERIMENT_LABEL="${TRAIL_EXPERIMENT_LABEL:-Sensitivity analysis}"

# ── Step 开关 ─────────────────────────────────────────────
RUN_STEP3="${TRAIL_RUN_STEP3:-true}"
RUN_STEP4="${TRAIL_RUN_STEP4:-false}"

# ── 数据划分配置 ──────────────────────────────────────────────
# 三划分比例（val:test:train，三者之和应为 1.0）
VAL_RATIO=0.20
TEST_RATIO=0.10
# 数据划分随机种子：可填任意非负整数，例如 42、2024、2025、2026。
# 同一个 seed 会生成同一套 train/val/test 划分；换 seed 可检验结果对数据划分的稳健性。
# 可在启动时用第一个命令行参数覆盖，无需改文件：
#   bash luban_start_sensitivity_swissmetro.sh 2024
# 也可传多个 seed 串行运行，前一个 seed 完成后再启动下一个：
#   bash luban_start_sensitivity_swissmetro.sh 2024 2025 2026
# 不传参数时默认使用 42。
SPLIT_RANDOM_STATE="${1:-42}"
# TRAIN_RATIO=0.80  # 隐式，= 1 - VAL_RATIO - TEST_RATIO，由 Python 代码计算

# ── 总数据量扫描范围 ──────────────────────────────────────────
# 按 VAL_RATIO/TEST_RATIO/TRAIN_RATIO 比例划分；8000 为主实验
read -r -a TOTAL_N_LIST <<< "${TRAIL_TOTAL_N_LIST:-4000 6000 8000 10000}"

# ── Step3 过采样配置（仅逻辑回归训练使用；验证/测试集永不过采样）────
# OVERSAMPLING_ENABLED=false 时等价于 method=none
# 可选方法：none | smote | borderline_smote | adasyn | random
OVERSAMPLING_ENABLED=true
OVERSAMPLING_METHOD="smote"
OVERSAMPLING_K_NEIGHBORS=5
OVERSAMPLING_STRATEGY="auto"  # "auto"=少数类上采样至多数类数量；也可填 0.5 等比例

# ── step3 扫描范围 ────────────────────────────────────────
# INNER_LOOP_LIST：内层超参取值（每条路径内每轮 outer 恰好跑这么多内层）
read -r -a INNER_LOOP_LIST <<< "${TRAIL_INNER_LOOP_LIST:-1 2 3 4 5}"
# OUTER_LOOP_LIST：外层需要保留快照的轮次（与 INNER_LOOP_LIST 同理）。
read -r -a OUTER_LOOP_LIST <<< "${TRAIL_OUTER_LOOP_LIST:-0 1 2 3 4 5}"

# ── Step3 best model 选择指标 ──────────────────────────────
# 可选：Accuracy | F1 | val_roc_auc | val_pr_auc
# Accuracy/F1 使用验证集上的固定阈值；val_roc_auc/val_pr_auc 为阈值无关指标。
BEST_MODEL_METRIC="F1"

# ── Step3 逻辑回归特征筛选配置 ──────────────────────────────
# swissmetro 保持 step3_iterative/config.yaml 当前默认值不变：
#   correlation_threshold 越低，越严格删除高相关特征；
#   mi_threshold 越高，越严格删除与目标弱相关特征；
#   vif_threshold 越低，越严格控制多重共线性；
#   l1_C 越低，L1 正则越强，保留特征越少。
FEATURE_CORRELATION_THRESHOLD=0.85
FEATURE_MI_THRESHOLD=0.005
FEATURE_VIF_THRESHOLD=5.0
FEATURE_L1_C=0.1

# ── Step3 F_base 与 LLM 衍生特征冗余取舍策略（可随时切换）──────
# joint_filter ：联合大筛对 F_base 同样生效，基础特征可被剔除（真正联合筛选；默认）
# protect_base ：F_base 永远全保留，强制删除与基础特征高相关的 LLM 衍生特征（严格在基线上做加法）
FEATURE_BASE_REDUNDANCY_POLICY="protect_base"

# ── Step3 每轮特征数量控制（可随时调整）──────────────────────
# MAX_PROPOSALS    ：每轮 LLM 最多提案多少个新特征（覆盖 config feature_skill.max_proposals）
# PRUNE_MAX_REMOVE ：每次 LLM 剪枝最多删除多少个特征（覆盖 config outer_loop.prune_max_remove；-1=不限制）
# 注：每轮“最多保留多少新特征”没有单独的数量上限旋钮，由下方特征大筛
#     （FEATURE_CORRELATION/MI/VIF/L1 四道阈值）共同决定。
MAX_PROPOSALS=9
PRUNE_MAX_REMOVE=3

# ── Step3 消融实验：两个 LLM Agent 的总开关（默认全开 = 与现状完全一致）──────
# PROPOSAL_AGENT_ENABLED ：Proposal Agent（llm_propose_round.py，每轮内层提案新特征）
#   true  = 正常调用 LLM 提案；
#   false = 关闭提案，每轮写入空提案（ml_round 走 no_proposals 分支，不新增任何特征）。
# PRUNING_AGENT_ENABLED  ：Pruning Agent（phase llm_prune，外层轮间 LLM 剪枝）
#   true  = 正常调用 LLM 剪枝；
#   false = 关闭剪枝，外层轮间不删除任何特征。
# 组合示例：
#   两者皆 true  → 完整流程（与现状一致，结果不变）
#   仅 Proposal  → 只提案不剪枝（特征逐轮累加，永不删除）
#   仅 Pruning   → 不提案只剪枝（不新增特征）
PROPOSAL_AGENT_ENABLED=true
PRUNING_AGENT_ENABLED=true

# ── Step3 交通分析 Agent 总开关 ──────────────────────────────
# ANALYST_AGENT_ENABLED ：Analyst Agent（phase analyst，每次保存快照后由 LLM 生成交通分析报告）
#   true  = 正常调用 LLM 交通分析者（与现状一致）；
#   false = 关闭交通分析，保存快照后不再运行分析者。
ANALYST_AGENT_ENABLED=false

# ── Step3 递归特征开关 ────────────────────────────────────
# true  = 允许递归特征（提案表达式可引用其它 LLM 衍生特征，构造二阶/高阶特征；默认，与现状一致）
# false = 刻意排除递归特征，只保留仅由原始字段构成的一阶特征（引用衍生特征的提案会被剔除）
ALLOW_RECURSIVE_FEATURES=false

# ── 并行控制 ─────────────────────────────────────────────
MAX_PARALLEL=1

# ── Python 可执行路径 ────────────────────────────────────
PYTHON_ML="${TRAIL_PYTHON_ML:-/home/ctj/miniconda3/envs/srui310/bin/python}"
PYTHON_LLM="${TRAIL_PYTHON_LLM:-/home/ctj/miniconda3/envs/srui310_qwen/bin/python}"

# ── 决策阈值模式 ──────────────────────────────────────────
# true  → 在基线模型验证集概率上搜索最优阈值（后续全程固定）
# false → 使用 THRESHOLD_FIXED 指定的固定阈值
THRESHOLD_SEARCH=false
THRESHOLD_FIXED=0.5

# ── step4 Prompt 特征精简 ─────────────────────────────────
# true  → 用互信息在训练集评分，只取 top_k 个特征送入 Prompt（防止 context 超限）
# false → 全部特征送入 Prompt（swissmetro 特征数较少，默认关闭）
STEP4_FEATURE_SELECTION=false
STEP4_FEATURE_TOP_K=30

# ── LLM 思考模式开关 ─────────────────────────────────────
# 提案 LLM（llm_propose_round）：默认关闭，避免影响 JSON 结构化输出的速度
# 分析者 LLM（phase analyst）：默认开启，报告质量更高
PROPOSAL_ENABLE_THINKING=false
ANALYST_ENABLE_THINKING=false

# ── 样本案例保存（按 total_n 分别配置，留空则不保存）──────
# 下标指向测试集行，按 total_n 分组对应各路径的输出目录。
declare -A SAMPLE_INDICES_MAP
SAMPLE_INDICES_MAP[4000]=""
SAMPLE_INDICES_MAP[6000]=""
SAMPLE_INDICES_MAP[8000]=""
SAMPLE_INDICES_MAP[10000]=""

# ── 配置文件 ─────────────────────────────────────────────
CONFIG_STEP3="step3_iterative/config.yaml"
CONFIG_STEP4="step4_direct/config.yaml"

# ========== 初始化 ==========

# MAX_OUTER：由 OUTER_LOOP_LIST 的最大值推导（无需手动维护），决定外层推进到第几轮，
#   保证循环深度与 --max-outer-rounds 同历史实验完全一致；未列出的轮次照常计算但不落盘。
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

if [ "$#" -gt 1 ]; then
    for seed in "$@"; do
        if ! [[ "$seed" =~ ^[0-9]+$ ]]; then
            echo "[ERROR] 随机种子必须是非负整数，收到: $seed" >&2
            exit 1
        fi
    done
    for seed in "$@"; do
        echo "=============================="
        echo "[INFO] 串行启动 swissmetro sweep：SPLIT_RANDOM_STATE=$seed"
        echo "=============================="
        bash "$SCRIPT_DIR/$(basename "$0")" "$seed" || echo "[WARN] seed=$seed 的 sweep 失败（exit=$?），继续下一个 seed。"
    done
    exit 0
fi

if ! [[ "$SPLIT_RANDOM_STATE" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] 随机种子必须是非负整数，收到: $SPLIT_RANDOM_STATE" >&2
    exit 1
fi

LOG_DIR="$SCRIPT_DIR/_logs"
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/sweep_${RUN_TS}.log"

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
        log_error "部分子任务失败，sweep 已继续完成其余任务。"
    fi
}

# ========== 辅助函数 ==========

# _in_list ELEMENT LIST...：判断 ELEMENT 是否在后续列表参数中（用于筛选需保留的 outer 轮次）
_in_list() {
    local needle="$1"; shift
    local x
    for x in "$@"; do
        [ "$x" = "$needle" ] && return 0
    done
    return 1
}

# _save_checkpoint：调用 phase final 将当前 state 快照保存到指定目录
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

    # phase analyst：LLM 交通分析者（srui310_qwen），失败不中断 sweep
    if [ "$ANALYST_AGENT_ENABLED" = "true" ]; then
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
            echo "[警告] phase analyst 失败（exit=$?），不影响后续 sweep。"
    else
        echo "[INFO] 交通分析 Agent 已关闭（ANALYST_AGENT_ENABLED=false），跳过 phase analyst。"
    fi
}

# ========== step3 主函数 ==========
# 对给定 (total_n, inner_n) 组合，运行一条独立路径：
#   init → outer=0 基线快照 → outer=1..MAX_OUTER（每轮恰好 inner_n 次内层）
#
# inner_n 是本路径的固定超参，每轮 outer 内层轮数严格等于 inner_n，
# 与其他 inner 取值的路径完全独立，不共享 state。

run_step3_path() {
    local total_n="$1"
    local inner_n="$2"
    local tag="step3/total_n=${total_n}/inner_loop=${inner_n}"
    local base_dir="$BASE_OUTPUT_DIR/$RUN_TS/step3_iterative/total_n=${total_n}/inner_loop=${inner_n}"
    local state_dir="$base_dir/_state"
    local task_log="$LOG_DIR/step3_total${total_n}_inner${inner_n}_${RUN_TS}.log"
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
            # 这样 outer_loop=$outer 的 best_model 会纳入 baseline 与当前 outer 模型。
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

# ========== step4 函数 ==========

run_step4() {
    local total_n="$1"
    local tag="step4/total_n=${total_n}"
    local out_dir="$BASE_OUTPUT_DIR/$RUN_TS/step4_direct/total_n=${total_n}"
    local task_log="$LOG_DIR/step4_total${total_n}_${RUN_TS}.log"
    local sample_indices="${SAMPLE_INDICES_MAP[$total_n]:-}"
    mkdir -p "$out_dir"

    (
        set -e
        "$PYTHON_LLM" -u step4_direct/main.py \
            --config              "$CONFIG_STEP4" \
            --data-dir            "$DATA_DIR" \
            --output-dir          "$out_dir" \
            --total-n             "$total_n" \
            --val-ratio           "$VAL_RATIO" \
            --test-ratio          "$TEST_RATIO" \
            --random-state        "$SPLIT_RANDOM_STATE" \
            --threshold-search    "$THRESHOLD_SEARCH" \
            --threshold-fixed     "$THRESHOLD_FIXED" \
            --feature-selection   "$STEP4_FEATURE_SELECTION" \
            --feature-top-k       "$STEP4_FEATURE_TOP_K" \
            --sample-indices      "$sample_indices"
    ) 2>&1 | tee "$task_log" | awk -v prefix="[$tag] " '{ print prefix $0; fflush() }'
    return "${PIPESTATUS[0]}"
}

# ========== 前置检查 ==========

for cfg in "$CONFIG_STEP3" "$CONFIG_STEP4"; do
    if [ ! -f "$cfg" ]; then
        echo "[ERROR] 配置文件不存在: $cfg" >&2; exit 1
    fi
done

# ========== 主流程 ==========

for meta_file in columns.json description.json rag.json; do
    if [ ! -f "$DATA_DIR/$meta_file" ]; then
        log_error "数据元数据文件不存在: $DATA_DIR/$meta_file"
        exit 1
    fi
done

log_info "=============================="
log_info "Grid Run 启动（敏感性分析）"
log_info "  运行标识:     $RUN_TS"
log_info "  输出根目录:   $BASE_OUTPUT_DIR/$RUN_TS"
log_info "  数据加载方式: 直接读取 DATA_DIR（不预生成/保存缓存）"
log_info "  最大并行数:   $MAX_PARALLEL"
log_info "  划分比例:     val=${VAL_RATIO}  test=${TEST_RATIO}  train=$(echo "1 - $VAL_RATIO - $TEST_RATIO" | bc)"
log_info "  划分随机种子: $SPLIT_RANDOM_STATE"
log_info "  总数据量扫描: ${TOTAL_N_LIST[*]}"
log_info "  step3 过采样: enabled=$OVERSAMPLING_ENABLED  method=$OVERSAMPLING_METHOD_ARG  k=$OVERSAMPLING_K_NEIGHBORS  strategy=$OVERSAMPLING_STRATEGY"
log_info "  step3 best模型: metric=$BEST_MODEL_METRIC"
log_info "  step3 特征筛选: corr=$FEATURE_CORRELATION_THRESHOLD  mi=$FEATURE_MI_THRESHOLD  vif=$FEATURE_VIF_THRESHOLD  l1_C=$FEATURE_L1_C"
log_info "  step3 冗余取舍: base_redundancy_policy=$FEATURE_BASE_REDUNDANCY_POLICY"
log_info "  step3 内层:   inner_loop ∈ (${INNER_LOOP_LIST[*]})（每条路径独立）"
log_info "  step3 外层:   保留快照轮次 outer_loop ∈ (${OUTER_LOOP_LIST[*]})；外层最多推进到 ${MAX_OUTER}（未列出轮次照常计算但不落盘）"
log_info "  阈值模式:     search=$THRESHOLD_SEARCH  fixed=$THRESHOLD_FIXED"
log_info "  Step 开关:    step3=$RUN_STEP3  step4=$RUN_STEP4"
log_info "  step4 特征精简: enabled=$STEP4_FEATURE_SELECTION  top_k=$STEP4_FEATURE_TOP_K"
log_info "  提案思考模式:   $PROPOSAL_ENABLE_THINKING"
log_info "  分析者思考模式: $ANALYST_ENABLE_THINKING"
log_info "  step3 消融开关: Proposal_Agent=$PROPOSAL_AGENT_ENABLED  Pruning_Agent=$PRUNING_AGENT_ENABLED  Analyst_Agent=$ANALYST_AGENT_ENABLED"
log_info "=============================="

# ── 阶段 0：跳过数据缓存预生成 ───────────────────────────
log_info "阶段 0：跳过数据缓存预生成，开始提交实验任务..."
log_info "=============================="

# ── 阶段 1：提交所有子任务 ───────────────────────────────
# step3：每个 (total_n, inner) 组合是一条独立路径
# step4：每个 total_n 一个独立任务

for total_n in "${TOTAL_N_LIST[@]}"; do
    if [ "$RUN_STEP3" = "true" ]; then
        for inner_n in "${INNER_LOOP_LIST[@]}"; do
            submit_job "step3/total_n=$total_n/inner_loop=$inner_n" \
                run_step3_path "$total_n" "$inner_n"
        done
    fi

    [ "$RUN_STEP4" = "true" ] && \
        submit_job "step4/total_n=$total_n" \
            run_step4 "$total_n"
done

wait_all_jobs

log_info "=============================="
if [ "$_JOB_FAILED" -ne 0 ]; then
    log_error "Sweep 完成（部分子任务失败，详见上方 [ERROR] 行）。"
else
    log_success "全部子任务完成！"
fi
log_info "  结果根目录：$BASE_OUTPUT_DIR/$RUN_TS"
log_info "  主日志：    $MAIN_LOG"
log_info "  各任务日志：$LOG_DIR/step*_*_${RUN_TS}.log"
log_info "=============================="

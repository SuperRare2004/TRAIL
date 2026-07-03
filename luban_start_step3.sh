#!/bin/bash
# luban_start_step3.sh
# 实验三：LLM 迭代特征构建 + 逻辑回归（两进程版，双层循环）
#
# 流程（双层循环）：
#   Phase init (srui310):  数据加载 → 特征选择 → 超参搜索 → 保存 state.json
#
#   for outer in 1..MAX_OUTER_ROUNDS:                       ← 外层循环
#     [清除 STOP 文件，开始新的内层循环]
#     for round in 1..MAX_ROUNDS:                           ← 内层循环
#       Phase llm      (srui310_qwen): LLM 生成第 N 轮特征提案
#       Phase ml_round (srui310):      执行 → 筛选 → 更新累积状态
#       if STOP file exists: break     （触发内层停止条件）
#     [内层循环结束]
#     Phase outer_eval (srui310):      训练中间 LR → 计算特征统计 → 构造剪枝提示词
#     [非最后一轮] Phase llm_prune (srui310_qwen): LLM 决策保留/删除特征 → 更新累积特征集
#
#   Phase final (srui310): 最终 LR 训练 → 阈值搜索 → 测试集评估 → 保存结果
#
# 为什么两个环境：
#   srui310:      RAPIDS / cuDF / cuML（GPU 逻辑回归，比 sklearn CPU 快 10~50×）
#   srui310_qwen: PyTorch / Transformers / Qwen（GPU LLM 推理）
#   两者共用同一 GPU，但 CUDA runtime 不兼容，不能在同一进程中同时 import。
#   通过直接使用各环境的 python3 路径（而非 source activate）实现进程间切换。

set -e

# ========== 配置区域 ==========
CONFIG_FILE="step3_iterative/config.yaml"

# ── 决策阈值模式 ──────────────────────────────────────────────
# true  → 在最终模型的 OOF 概率上自动搜索最优阈值
# false → 使用 THRESHOLD_FIXED 指定的固定阈值
THRESHOLD_SEARCH=false

# THRESHOLD_SEARCH=false 时生效：手动指定固定阈值（0~1 之间的浮点数）
THRESHOLD_FIXED=0.2

# 输入数据路径
DATA_DIR="/nfs/dataset-ofs-data-001/zlm2/aigp/data/driver_behavior"

# ── 实验运行名称（改这里来区分不同批次的实验结果）──────────
# 填写自定义名称（如 "exp_ablation_v1"）；留空则自动使用时间戳
# ── 数据划分配置 ──────────────────────────────────────────────
# TOTAL_N: 从全量数据中抽取的总样本数（主实验使用 6000）
TOTAL_N=6000
# 三划分比例（val:test:train，三者之和应为 1.0）
VAL_RATIO=0.10
TEST_RATIO=0.10
# TRAIN_RATIO=0.80  # 隐式，= 1 - VAL_RATIO - TEST_RATIO，由 Python 代码计算

# ── 过采样配置（仅 Step3 逻辑回归训练使用；验证/测试集永不过采样）──────
# OVERSAMPLING_ENABLED=false 时等价于 method=none
# 可选方法：none | smote | borderline_smote | adasyn | random
OVERSAMPLING_ENABLED=false
OVERSAMPLING_METHOD="smote"
OVERSAMPLING_K_NEIGHBORS=5
OVERSAMPLING_STRATEGY="auto"  # "auto"=少数类上采样至多数类数量；也可填 0.5 等比例

# ── 样本案例保存（留空则不保存）─────────────────────────────
SAMPLE_INDICES=""

RUN_NAME=""
RUN_NAME="${RUN_NAME:-$(date '+%Y%m%d_%H%M%S')}"

# 输出路径（勿直接修改，通过 RUN_NAME 控制）
BASE_OUTPUT_DIR="/nfs/dataset-ofs-data-001/zlm2/aigp/data/driver_behavior_output"
OUTPUT_DIR="${BASE_OUTPUT_DIR}/${RUN_NAME}/step3_iterative"

# 阶段交接文件目录
STATE_DIR="${OUTPUT_DIR}/_state"

# 各环境的 Python 可执行文件路径（直接调用，避免 conda init 兼容问题）
PYTHON_ML="/nfs_cachefs/dataset-ofs-data-001/env/srui310/bin/python3"
PYTHON_LLM="/nfs_cachefs/dataset-ofs-data-001/env/srui310_qwen/bin/python3"

# ── 内层循环参数（覆盖 config iterative.*）─────────────────
# 内层：每个外层轮次内 LLM 最多提案多少轮
MAX_ROUNDS=5
# 内层：是否开启 no_proposals / all_exec_failed 早停（MAX_ROUNDS 上限不受此影响）
EARLY_STOP=true

# ── 外层循环参数（覆盖 config outer_loop.*）─────────────────
# 外层：完整"提案 → 回归 → LLM剪枝"大循环的最大轮数
# 最后一个外层轮次不进行 LLM 剪枝，直接进入最终评估
MAX_OUTER_ROUNDS=3
# 外层：每次 LLM 剪枝最多删除的特征数（-1 = 不限制，允许 LLM 删除所有候选特征）
PRUNE_MAX_REMOVE=5

if [ "$OVERSAMPLING_ENABLED" = "true" ]; then
    OVERSAMPLING_METHOD_ARG="$OVERSAMPLING_METHOD"
else
    OVERSAMPLING_METHOD_ARG="none"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# ========== 日志函数 ==========
LOG_FILE=""
log_info() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [INFO]    $1"
    echo "$msg"
    [ -n "$LOG_FILE" ] && echo "$msg" >> "$LOG_FILE"
}
log_error() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR]   $1"
    echo "$msg" >&2
    [ -n "$LOG_FILE" ] && echo "$msg" >> "$LOG_FILE"
}
log_success() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [SUCCESS] $1"
    echo "$msg"
    [ -n "$LOG_FILE" ] && echo "$msg" >> "$LOG_FILE"
}

# ========== 前置检查 ==========
if [ ! -f "$CONFIG_FILE" ]; then log_error "配置文件不存在: $CONFIG_FILE"; exit 1; fi
if [ ! -f "step3_iterative/main.py" ]; then log_error "主脚本不存在: step3_iterative/main.py"; exit 1; fi
if [ ! -f "step3_iterative/llm_propose_round.py" ]; then log_error "LLM 提案脚本不存在: step3_iterative/llm_propose_round.py"; exit 1; fi
for meta_file in columns.json description.json rag.json; do
    if [ ! -f "$DATA_DIR/$meta_file" ]; then
        log_error "数据元数据文件不存在: $DATA_DIR/$meta_file"
        exit 1
    fi
done

# ========== 创建目录和日志 ==========
LOG_DIR="$SCRIPT_DIR/_logs"
mkdir -p "$LOG_DIR" "$STATE_DIR"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="$LOG_DIR/step3_${TIMESTAMP}.log"

# 清理上一次实验残留的 STOP 文件（避免本次实验被上次状态影响）
rm -f "$STATE_DIR/STOP"

log_info "=============================="
log_info "实验三：LLM 迭代特征构建 + 逻辑回归（两进程版，双层循环）"
log_info "  ML 环境:  srui310（RAPIDS/cuML，GPU 逻辑回归）"
log_info "  LLM 环境: srui310_qwen（PyTorch/Transformers，GPU LLM）"
log_info "  配置文件: $CONFIG_FILE"
log_info "  数据目录: $DATA_DIR"
log_info "  输出目录: $OUTPUT_DIR"
log_info "  状态目录: $STATE_DIR"
log_info "  过采样: enabled=$OVERSAMPLING_ENABLED  method=$OVERSAMPLING_METHOD_ARG  k=$OVERSAMPLING_K_NEIGHBORS  strategy=$OVERSAMPLING_STRATEGY"
log_info "  [内层] 最大提案轮数: $MAX_ROUNDS  早停: $EARLY_STOP"
log_info "  [外层] 最大剪枝轮数: $MAX_OUTER_ROUNDS  单轮最多删除特征: $PRUNE_MAX_REMOVE"
log_info "  日志文件: $LOG_FILE"
log_info "=============================="

# ── Phase init：ML 初始化（srui310，GPU cuML）────────────────────
log_info "Phase init：数据加载 → 特征选择 → 超参搜索（GPU cuML）..."
"$PYTHON_ML" -u step3_iterative/main.py \
    --config         "$CONFIG_FILE" \
    --data-dir       "$DATA_DIR" \
    --output-dir     "$OUTPUT_DIR" \
    --device         gpu \
    --phase          init \
    --state-dir      "$STATE_DIR" \
    --total-n        "$TOTAL_N" \
    --val-ratio      "$VAL_RATIO" \
    --test-ratio     "$TEST_RATIO" \
    --max-rounds     "$MAX_ROUNDS" \
    --max-outer-rounds "$MAX_OUTER_ROUNDS" \
    --prune-max-remove "$PRUNE_MAX_REMOVE" \
    --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
    --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
    --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
    --early-stop     "$EARLY_STOP" \
    --threshold-search "$THRESHOLD_SEARCH" \
    --threshold-fixed  "$THRESHOLD_FIXED" \
    --sample-indices "$SAMPLE_INDICES" \
    2>&1 | tee -a "$LOG_FILE"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    log_error "Phase init 失败，请查看日志: $LOG_FILE"
    exit 1
fi
log_success "Phase init 完成"

# ── 外层循环（提案 → 回归 → LLM剪枝）────────────────────────────
for OUTER_ROUND in $(seq 1 "$MAX_OUTER_ROUNDS"); do
    log_info "=============================="
    log_info "外层循环第 ${OUTER_ROUND}/${MAX_OUTER_ROUNDS} 轮"
    log_info "=============================="

    # 清除上一次可能残留的 STOP 文件，让内层循环重新开始
    rm -f "$STATE_DIR/STOP"

    # ── 内层循环（LLM 提案 + ML 执行 + 大筛）────────────────
    for ROUND in $(seq 1 "$MAX_ROUNDS"); do
        log_info "  [内层] 外层${OUTER_ROUND} / 内层第 ${ROUND}/${MAX_ROUNDS} 轮"

        # Phase llm：LLM 特征提案（srui310_qwen）
        log_info "  Phase llm [outer=${OUTER_ROUND}, inner=${ROUND}]：LLM 生成特征提案..."
        "$PYTHON_LLM" -u step3_iterative/llm_propose_round.py \
            --config    "$CONFIG_FILE" \
            --state-dir "$STATE_DIR" \
            --round     "$ROUND" \
            2>&1 | tee -a "$LOG_FILE"
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then
            log_error "Phase llm [outer=${OUTER_ROUND}, inner=${ROUND}] 失败"
            exit 1
        fi
        log_success "  Phase llm [outer=${OUTER_ROUND}, inner=${ROUND}] 完成"

        # Phase ml_round：ML 执行 + 大筛（srui310）
        log_info "  Phase ml_round [outer=${OUTER_ROUND}, inner=${ROUND}]：执行 → 筛选..."
        "$PYTHON_ML" -u step3_iterative/main.py \
            --config         "$CONFIG_FILE" \
            --data-dir       "$DATA_DIR" \
            --output-dir     "$OUTPUT_DIR" \
            --device         gpu \
            --phase          ml_round \
            --round          "$ROUND" \
            --outer-round    "$OUTER_ROUND" \
            --state-dir      "$STATE_DIR" \
            --total-n        "$TOTAL_N" \
            --val-ratio      "$VAL_RATIO" \
            --test-ratio     "$TEST_RATIO" \
            --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
            --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
            --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
            --threshold-search "$THRESHOLD_SEARCH" \
            --threshold-fixed  "$THRESHOLD_FIXED" \
            --sample-indices "$SAMPLE_INDICES" \
            2>&1 | tee -a "$LOG_FILE"
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then
            log_error "Phase ml_round [outer=${OUTER_ROUND}, inner=${ROUND}] 失败"
            exit 1
        fi
        log_success "  Phase ml_round [outer=${OUTER_ROUND}, inner=${ROUND}] 完成"

        # 检查内层停止条件（ml_round 写入 STOP 文件）
        if [ -f "$STATE_DIR/STOP" ]; then
            STOP_REASON=$(cat "$STATE_DIR/STOP")
            log_info "  [内层停止] ${STOP_REASON}，退出内层循环"
            break
        fi
    done
    # ── 内层循环结束 ──────────────────────────────────────────

    # Phase outer_eval：训练中间 LR → 计算特征统计 → 构造剪枝提示词（srui310）
    log_info "Phase outer_eval [outer=${OUTER_ROUND}]：训练中间模型 → 计算特征统计..."
    "$PYTHON_ML" -u step3_iterative/main.py \
        --config         "$CONFIG_FILE" \
        --data-dir       "$DATA_DIR" \
        --output-dir     "$OUTPUT_DIR" \
        --device         gpu \
        --phase          outer_eval \
        --outer-round    "$OUTER_ROUND" \
        --state-dir      "$STATE_DIR" \
        --total-n        "$TOTAL_N" \
        --val-ratio      "$VAL_RATIO" \
        --test-ratio     "$TEST_RATIO" \
        --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
        --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
        --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
        2>&1 | tee -a "$LOG_FILE"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then
        log_error "Phase outer_eval [outer=${OUTER_ROUND}] 失败"
        exit 1
    fi
    log_success "Phase outer_eval [outer=${OUTER_ROUND}] 完成"

    # Phase llm_prune：LLM 决策保留/删除特征（srui310_qwen）
    # 最后一个外层轮次不进行剪枝，直接进入最终评估
    if [ "$OUTER_ROUND" -lt "$MAX_OUTER_ROUNDS" ]; then
        log_info "Phase llm_prune [outer=${OUTER_ROUND}]：LLM 特征剪枝决策..."
        "$PYTHON_LLM" -u step3_iterative/main.py \
            --config         "$CONFIG_FILE" \
            --output-dir     "$OUTPUT_DIR" \
            --phase          llm_prune \
            --outer-round    "$OUTER_ROUND" \
            --state-dir      "$STATE_DIR" \
            2>&1 | tee -a "$LOG_FILE"
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then
            log_error "Phase llm_prune [outer=${OUTER_ROUND}] 失败"
            exit 1
        fi
        log_success "Phase llm_prune [outer=${OUTER_ROUND}] 完成"
    else
        log_info "外层第 ${OUTER_ROUND} 轮（最后一轮），跳过 LLM 剪枝，进入最终评估。"
    fi
done
# ── 外层循环结束 ──────────────────────────────────────────────────

# ── Phase final：最终评估（srui310，GPU cuML）────────────────────
log_info "Phase final：最终 LR 训练 → 阈值搜索 → 测试集评估（GPU cuML）..."
"$PYTHON_ML" -u step3_iterative/main.py \
    --config  "$CONFIG_FILE" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --device gpu \
    --phase final \
    --state-dir "$STATE_DIR" \
    --total-n "$TOTAL_N" \
    --val-ratio "$VAL_RATIO" \
    --test-ratio "$TEST_RATIO" \
    --oversampling-method "$OVERSAMPLING_METHOD_ARG" \
    --oversampling-k-neighbors "$OVERSAMPLING_K_NEIGHBORS" \
    --oversampling-strategy "$OVERSAMPLING_STRATEGY" \
    --threshold-search "$THRESHOLD_SEARCH" \
    --threshold-fixed "$THRESHOLD_FIXED" \
    --sample-indices "$SAMPLE_INDICES" \
    2>&1 | tee -a "$LOG_FILE"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    log_error "Phase final 失败，请查看日志: $LOG_FILE"
    exit 1
fi

log_success "=============================="
log_success "实验三完成！"
log_success "  日志: $LOG_FILE"
log_success "  输出: $OUTPUT_DIR"
log_success "=============================="
exit 0

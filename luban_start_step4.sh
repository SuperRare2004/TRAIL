#!/bin/bash
# luban_start_step4.sh
# 实验四：LLM 直接预测（零样本 / 少样本 / RAG）
# 功能：
#   1. 环境初始化
#   2. 加载本地 LLM
#   3. 按 config.yaml 中的 use_few_shot / use_rag 开关运行对应消融模式
#   4. 汇总结果并保存至 OUTPUT_DIR，日志存入 _logs/
#
# 说明：
#   · 本实验不依赖逻辑回归，无 --device 参数；
#     LLM 推理设备由 config.yaml 中 llm.device 控制（通常为 auto 自动选 GPU）。
#   · 可在 config.yaml 中将 use_few_shot / use_rag 改为 true/false 切换模式。
#
# 环境：srui310_qwen（PyTorch / Transformers / Qwen，GPU LLM 推理）
#       本实验全程只用 LLM，无 RAPIDS cuML 依赖。

set -e

# ========== 配置区域 ==========
CONFIG_FILE="step4_direct/config.yaml"
SCRIPT_FILE="step4_direct/main.py"

# ── 决策阈值模式 ──────────────────────────────────────────────
# true  → 从训练集子集推理概率后自动搜索最优阈值
# false → 使用 THRESHOLD_FIXED 指定的固定阈值
THRESHOLD_SEARCH=false

# THRESHOLD_SEARCH=false 时生效：手动指定固定阈值（0~1 之间的浮点数）
THRESHOLD_FIXED=0.5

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

# ── 过采样配置 ──────────────────────────────────────────────
# Step4 是 LLM 直接预测，不训练逻辑回归，因此不进行过采样。
OVERSAMPLING_ENABLED=false
OVERSAMPLING_METHOD="none"

# ── 样本案例保存（留空则不保存）─────────────────────────────
SAMPLE_INDICES=""

RUN_NAME=""
RUN_NAME="${RUN_NAME:-$(date '+%Y%m%d_%H%M%S')}"

# 输出路径（勿直接修改，通过 RUN_NAME 控制）
BASE_OUTPUT_DIR="/nfs/dataset-ofs-data-001/zlm2/aigp/data/driver_behavior_output"
OUTPUT_DIR="${BASE_OUTPUT_DIR}/${RUN_NAME}/step4_direct"

# ========== 环境设置 ==========
export PATH=/nfs_cachefs/dataset-ofs-data-001/env/srui310_qwen/bin:$PATH
source activate srui310_qwen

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
if [ ! -f "$SCRIPT_FILE" ]; then log_error "训练脚本不存在: $SCRIPT_FILE"; exit 1; fi
for meta_file in columns.json description.json rag.json; do
    if [ ! -f "$DATA_DIR/$meta_file" ]; then
        log_error "数据元数据文件不存在: $DATA_DIR/$meta_file"
        exit 1
    fi
done

# ========== 创建日志目录 ==========
# 日志写本地路径（避免 NFS 断线导致 tee 崩溃中断实验）
LOG_DIR="$SCRIPT_DIR/_logs"
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="$LOG_DIR/step4_${TIMESTAMP}.log"

log_info "=============================="
log_info "实验四：LLM 直接预测（消融实验）"
log_info "  环境:     srui310_qwen（PyTorch GPU LLM）"
log_info "  配置文件: $CONFIG_FILE"
log_info "  数据目录: $DATA_DIR"
log_info "  输出目录: $OUTPUT_DIR"
log_info "  过采样: enabled=$OVERSAMPLING_ENABLED  method=$OVERSAMPLING_METHOD（Step4 不使用）"
log_info "  日志文件: $LOG_FILE"
log_info "=============================="

# ========== 运行实验 ==========
log_info "开始运行实验四..."

python3 -u "$SCRIPT_FILE" \
    --config "$CONFIG_FILE" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --total-n "$TOTAL_N" \
    --val-ratio "$VAL_RATIO" \
    --test-ratio "$TEST_RATIO" \
    --threshold-search "$THRESHOLD_SEARCH" \
    --threshold-fixed "$THRESHOLD_FIXED" \
    --sample-indices "$SAMPLE_INDICES" \
    2>&1 | tee -a "$LOG_FILE"
PYTHON_EXIT=${PIPESTATUS[0]}

if [ "$PYTHON_EXIT" -eq 0 ]; then
    log_success "=============================="
    log_success "实验四完成！"
    log_success "  日志: $LOG_FILE"
    log_success "  输出: $OUTPUT_DIR"
    log_success "=============================="
    exit 0
else
    log_error "=============================="
    log_error "实验四失败（Python 退出码: $PYTHON_EXIT），请查看日志: $LOG_FILE"
    log_error "=============================="
    exit 1
fi

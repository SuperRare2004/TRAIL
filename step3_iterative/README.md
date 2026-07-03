# TRAIL：LLM 迭代特征构建与逻辑回归

## 目的

在基线特征集 F_base 基础上，通过 **双层嵌套循环** 迭代构建和剪枝新特征。

- **内层循环**：LLM 多轮提案新特征，逐步累积高质量候选特征集（含反馈机制）。
- **外层循环**：内层完成后，将回归结果（系数、MI、相关性等）传给 LLM，
  由 LLM 决定保留或删除哪些特征，再重新开始内层循环探索互补特征——直至达到最大外层轮数。

> **退化模式**：`outer_loop.max_rounds=0` → 跳过全部 LLM 循环，退化为纯基线 LR；
> `outer_loop.max_rounds=1` + `inner_loop.max_rounds=1` → 约等同一次 LLM 提案，无剪枝。

---

## 完整流程

```
数据加载 + 三划分（total_n / val_ratio / test_ratio）
  → StandardScaler（训练集 fit）
  → F_base 特征选择（零方差 / 相关性 / MI / VIF / L1）
  → 直接读取 config 中的 class_weight 和 C
  → 基线 LR 训练（在过采样训练集上）
  → 阈值搜索（在基线模型的验证集概率上，后续全程固定）
  → 保存 state.json（Phase init 完成）
        │
        ╔══════════════════════════════════════════════════════════════════╗
        ║  外层循环（最多 outer_loop.max_rounds 轮；0 = 跳过）              ║
        ║                                                                  ║
        ║  ┌─────────────────────────────────────────────────────────┐    ║
        ║  │  内层循环（最多 inner_loop.max_rounds 轮）                │    ║
        ║  │                                                          │    ║
        ║  │  [LLM] 特征提案（含上一轮反馈 / 上一外层轮剪枝后的        │    ║
        ║  │         保留特征作为初始 context_hint）                   │    ║
        ║  │          │                                               │    ║
        ║  │          ▼                                               │    ║
        ║  │  表达式执行（train / val / test，无标签，无泄露）          │    ║
        ║  │          │                                               │    ║
        ║  │          ▼                                               │    ║
        ║  │  新特征标准化（仅 fit 训练集），加入全局特征池             │    ║
        ║  │          │                                               │    ║
        ║  │          ▼                                               │    ║
        ║  │  联合大筛：select_features(                              │    ║
        ║  │    F_base + cumulative + 本轮新候选)                     │    ║
        ║  │  → 五步：零方差 / 相关性 / MI / VIF / L1                 │    ║
        ║  │          │                                               │    ║
        ║  │          ▼                                               │    ║
        ║  │  更新 cumulative_cols（存活 LLM 特征）+                  │    ║
        ║  │  base_cols（保留的 F_base 子集，取舍由 policy 决定）      │    ║
        ║  │  全量更新，无增益门控；冗余特征同步淘汰                   │    ║
        ║  │          │                                               │    ║
        ║  │          ▼                                               │    ║
        ║  │  记录 IterationLog + 判断内层停止条件                    │    ║
        ║  │  ├─ (a) 达到 inner_loop.max_rounds → 停止内层           │    ║
        ║  │  ├─ (b) LLM 未返回任何提案 → 停止内层（early_stop=true） │    ║
        ║  │  └─ (c) 本轮全部提案执行失败 → 停止内层（early_stop=true）│    ║
        ║  └─────────────────────────────────────────────────────────┘    ║
        ║          │                                                       ║
        ║          ▼  Phase outer_eval                                     ║
        ║          │  过采样（base_cols + cumulative_cols 的训练集）        ║
        ║          │  训练中间 LR（在过采样训练集上）                        ║
        ║          │  计算验证集 ROC-AUC、PR-AUC、正类F1（固定基线阈值）     ║
        ║          │  计算每个 LLM 候选特征的多维统计量（原始训练集上）：     ║
        ║          │    · LR 系数 · Pearson |r| · Spearman |ρ|             ║
        ║          │    · 互信息 MI · 与其他特征的最大 |r|                  ║
        ║          │    · 成对高相关特征对（|r| ≥ 0.5）                     ║
        ║          │    · 历史外层剪枝记录                                  ║
        ║          │                                                       ║
        ║          ▼  保存 outer_loop=k 快照（phase final + phase analyst） ║
        ║             → test_results.json / models/ / analysis/            ║
        ║          │                                                       ║
        ║          ▼  [非最后一轮] Phase llm_prune                         ║
        ║             → 输出 keep_features + prune_reasons                 ║
        ║             → 验证特征名合法性，应用 prune_max_remove 上限         ║
        ║             → 更新 cumulative_cols（仅保留 LLM 决定保留的特征）   ║
        ║             → 记录 OuterLoopLog                                  ║
        ║          │                                                       ║
        ║          ▼  外层停止条件：达到 outer_loop.max_rounds → 退出外层   ║
        ║             [最后一轮] 跳过剪枝，直接进入最终评估                  ║
        ╚══════════════════════════════════════════════════════════════════╝
        │
        ▼  Phase final
  过采样（base_cols + 最终 cumulative_cols 的训练集）
        │
        ▼
  最终 LR（在过采样训练集上训练，无二次精筛）
        │
        ▼
  使用 Phase init 确定的固定阈值（不对最终模型重新搜索）
        │
        ▼
  测试集最终评估（ROC-AUC / PR-AUC / 正类 P/R/F1 / 阈值）
        │
        ▼
  保存 test_results.json / logs/ / models/
        │
        ▼  Phase analyst（可选，LLM 交通分析者）
  读取 test_results.json + 日志，生成自然语言分析报告
  → analysis/analyst_report_final.md
  → analysis/analyst_report_best.md（最优外层轮次）
```

---

## 特征筛选逻辑

### 内层联合大筛（select_features，五步流程）

每轮将 `F_base + 当前 cumulative + 本轮新候选` 整体送入 `select_features()`，
参数与 `feature_selection` 配置块一致。联合大筛在**原始训练集**（未过采样）上执行，
保证 MI、相关性等统计量反映真实数据分布。

| 步骤 | 方法 | 配置项 |
|-----|------|--------|
| 0. 零方差剔除 | 常量列直接丢弃 | — |
| 1. 相关性过滤 | 特征对 \|Pearson r\| > 阈值，保留与 y 相关性更高的 | `feature_selection.correlation_threshold` |
| 2. MI 显著性过滤 | 互信息 < 阈值则丢弃 | `feature_selection.mi_threshold` |
| 3. VIF 过滤 | 迭代剔除 VIF 最高特征，直到全部 ≤ 阈值 | `feature_selection.vif_threshold` |
| 4. L1 精筛 | 稀疏 LR 系数为零的特征直接剔除 | `feature_selection.l1_C` |

筛选结果对**全部特征对称生效**，并拆分回两个集合：

- **`cumulative_cols`** ← 存活的非 F_base 特征：前轮已接纳的 LLM 特征若与本轮新特征冗余，也会被同步淘汰；
- **`base_cols`** ← 存活的 F_base 子集：基础特征若与 LLM 特征冗余（如近似线性变换、标准化变体），同样可被剔除，**不再强制保留**（被清空时回退完整 F_base 作为保护）。

筛选即接纳，无额外增益门控；最终建模使用 `base_cols + cumulative_cols`。

#### 设计决策：F_base 与 LLM 特征冗余时如何取舍（方案A vs 方案B）

当某个 LLM 构造特征与某个基础特征 F_base 高度相关时，二者只应保留其一，
否则会一起入模，带来多重共线性、系数解释不稳定。对此有两种处理方式：

- **方案A（`base_redundancy_policy: protect_base`）—— F_base 不可删，只删 LLM 侧冗余**：
  F_base 永远入模（实验三严格在实验一基线上做加法）。由于无条件塞回完整 F_base 会破坏
  联合大筛的 VIF 保证（往集合里加列只会抬高其余列的 VIF、永不降低），本方案在
  `[完整 F_base ∪ 存活 LLM 特征]` 上再跑一次**保护式 VIF 闸门**：F_base 受保护、永不删，
  只剔除与"受保护基线 ∪ 其它存活 LLM"多元共线（`VIF > vif_threshold`）的 LLM 衍生特征。
  VIF 是多元共线性度量，能识别"某 LLM 特征 ≈ 多个 F_base 的线性组合（和/差/比/加权）"
  这类**成对相关 `|r|` 看不出的共线性**——这正是旧成对实现（仅按 `|r| ≥ correlation_threshold`
  删除）的漏洞。改动小、基线恒定，删除方向恒为"强制留 F_base"，不由与目标相关性决定。
- **方案B（`base_redundancy_policy: joint_filter`，默认）—— 联合大筛对 F_base 同样生效**：
  `select_features` 的删除决策对 "F_base + cumulative + 新候选"对称作用，
  谁与目标相关性更低/更冗余就删谁，基础特征也可被剔除。真正实现"联合筛选"，
  代价是 F_base 不再恒定，**论文中需说明基线特征可能被联合筛选部分替换/删除**。

> 两种方案通过 `config.yaml` 的 `feature_selection.base_redundancy_policy` 切换
> （`joint_filter` = 方案B，默认；`protect_base` = 方案A）。

> `base_cols` 随每轮联合大筛重算并持久化到 `iter_state.json`，
> `outer_eval` / `final` 阶段均读取它来组装训练集与最终特征列表。

#### LLM 提案约束（减少冗余源头）

提案阶段已在提示词中明确约束 LLM：下游 pipeline 已对每个特征统一 `StandardScaler`，
因此**禁止提交标准化 / 归一化 / z-score / min-max 缩放，以及单字段纯线性变换（a·x+b）**——
这类特征与原始字段完全共线、对 LR 无表达力增益。鼓励提交跨字段交互、比率、
非线性变换、阈值 / 分箱、字段间差异等能带来新信号的特征。

### 外层 LLM 语义剪枝

内层完成后，将以下信息传给 LLM（参照 CAAFE 2023、FeatLLM 2024、OpenFE 2023、MLLM-FEA 2024）：

| 信息 | 用途 |
|-----|------|
| 当前全特征集验证集 ROC-AUC 与基线增益 | 让 LLM 了解整体模型效果 |
| 每个 LLM 候选特征的 \|LR系数\| | 线性重要性排序（核心剪枝依据）|
| 与目标的 Pearson \|r\| 和 Spearman \|ρ\| | 线性 + 单调关联强度 |
| 互信息 MI 得分 | 非线性关联强度 |
| 与其他特征的最大 \|r\| 及对应特征名 | 冗余信号 |
| 成对高相关特征对（|r| ≥ 0.5） | 帮助 LLM 识别冗余组 |
| 每个特征的语义理由（reason 字段） | 支持业务逻辑推理 |
| 历史外层剪枝记录 | 避免反复删除已验证特征 |

> **特征统计量的计算始终使用原始训练集（非过采样版本）**，
> 确保 Pearson |r|、Spearman |ρ|、MI 反映真实数据分布，
> 避免过采样引入的人工合成样本污染特征重要性判断。

LLM 以 JSON 格式返回 `keep_features`（保留列表）和 `prune_reasons`（删除理由）。
系统应用 `prune_max_remove` 上限：若 LLM 欲删除超过该数量的特征，则补回超额部分，
保证每轮外层剪枝的幅度可控。

> **`prune_reasons` 只反映实际被删除的特征**：当 `prune_max_remove` 把"LLM 想删但超额"的
> 特征补回 `keep_features` 时，这些特征会从 `prune_reasons` 中一并剔除，
> 因此 `prune_reasons`、`pruned_features`、`features_after_pruning` 三者始终一致，
> 解释剪枝结果时可直接以其中任一为准。

### 停止条件

**内层停止**（满足任意一条）：

| 条件 | 触发时机 | 配置项 |
|-----|---------|-------|
| **(a) 内层轮数上限** | 当前内层轮 = `inner_loop.max_rounds` | `inner_loop.max_rounds` |
| **(b) 无提案** | LLM 本轮未返回任何特征 | `inner_loop.early_stop` |
| **(c) 全部执行失败** | 所有提案表达式均报错 | `inner_loop.early_stop` |

**外层停止**：

| 条件 | 触发时机 | 配置项 |
|-----|---------|-------|
| **外层轮数上限** | 当前外层轮 = `outer_loop.max_rounds` | `outer_loop.max_rounds` |

最后一个外层轮次不进行 LLM 剪枝，直接进入最终评估。

---

## 阈值一致性设计

决策阈值仅在 **Phase init** 时在基线 LR（F_base）的验证集概率上搜索一次，
后续所有中间模型和最终模型均固定使用该阈值，保证跨步骤 F1 指标的可比性。

| 操作 | 时机 |
|-----|------|
| 阈值搜索 | Phase init，基线 LR 训练完成后，仅执行一次 |
| 外层中间模型 val_f1 | 用固定阈值直接计算，不重新搜索 |
| 最终模型测试集评估 | 用固定阈值，不重新搜索 |

---

## 无泄露设计

| 操作 | 使用数据 | 说明 |
|-----|---------|------|
| LLM 特征提案 | 仅字段名和语义描述 | 不依赖任何样本值 |
| 表达式执行 | train / val / test 均可 | 只用原始字段值，不含标签 |
| 内层联合大筛（select_features）| 原始训练集 | 含标签操作，仅在训练集执行 |
| 新特征 StandardScaler | 仅 fit 训练集 | 防止统计量泄露 |
| 过采样 | 仅训练集 | val/test 永远不过采样 |
| 特征统计量（LR系数、Pearson\|r\|、MI 等）| 原始训练集（非过采样）| 反映真实分布，不引入合成样本偏差 |
| 中间 LR 模型训练 | 过采样训练集 | 不接触测试集 |
| 验证集评分 | 原始验证集 | 不接触测试集 |
| 阈值搜索 | Phase init 基线模型的验证集概率 | 仅执行一次，全程固定 |
| 测试集 | 仅最终评估一次 | 全程锁定 |

---

## 日志记录

### IterationLog（内层，每内层轮一条）

| 字段 | 说明 |
|-----|------|
| `outer_round` | 所属外层轮次（从 1 开始）|
| `round_num` | 内层第几轮（每个外层轮次独立计数，从 1 开始）|
| `proposed_count` | LLM 提案数量 |
| `executable_count` | 表达式执行成功数 |
| `accepted_cols` | 本轮联合大筛新增的特征名列表 |
| `cumulative_new_cols` | 截至本轮累积接纳的全部新特征 |
| `stopped_reason` | 若触发停止条件，记录原因；否则为空字符串 |

### OuterLoopLog（外层，每外层轮一条）

| 字段 | 说明 |
|-----|------|
| `outer_round` | 外层第几轮（从 1 开始）|
| `inner_rounds_done` | 本外层轮次执行了多少内层轮 |
| `val_auc_before_pruning` | 剪枝前中间 LR 模型的验证集 ROC-AUC |
| `val_pr_auc_before_pruning` | 剪枝前中间 LR 模型的验证集 PR-AUC |
| `val_f1_before_pruning` | 剪枝前中间 LR 模型的验证集正类 F1（使用固定基线阈值计算）|
| `features_before_pruning` | 剪枝前的 LLM 累积特征列表 |
| `features_after_pruning` | 剪枝后保留的特征列表 |
| `pruned_features` | 被 LLM 删除的特征列表 |
| `prune_reasons` | LLM 给出的各特征删除理由（dict: name → reason）|

---

> **空特征集保护**：若 `select_features` 返回空列表（阈值过严），
> 程序在训练基线 LR 前立即抛出 `RuntimeError` 并给出明确提示。

---

## 配置项（config.yaml）

### 数据划分（`split`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `split.total_n` | 6000 | 总样本数，按比例自动计算 val/test/train 大小 |
| `split.val_ratio` | 0.10 | 验证集比例（固定，不参与敏感性分析）|
| `split.test_ratio` | 0.10 | 测试集比例（固定，不参与敏感性分析）|
| `split.random_state` | 42 | 所有实验共用同一种子，保证同一划分 |

### 特征选择（`feature_selection`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `feature_selection.correlation_threshold` | 0.90 | 每轮大筛 + F_base 精筛共用：特征对相关性上限 |
| `feature_selection.mi_threshold` | 0.003 | 每轮大筛 + F_base 精筛共用：互信息下限 |
| `feature_selection.vif_threshold` | 10.0 | 每轮大筛 + F_base 精筛共用：VIF 上限 |
| `feature_selection.l1_C` | 0.3 | 每轮大筛 + F_base 精筛共用：L1 正则化强度倒数 |

### 过采样（`oversampling`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `oversampling.method` | none | 过采样方法：`none` \| `smote` \| `borderline_smote` \| `adasyn` \| `random` |
| `oversampling.k_neighbors` | 5 | SMOTE / BorderlineSMOTE / ADASYN 邻居数；自动截断至 min(k, n_minority−1) |
| `oversampling.sampling_strategy` | auto | `"auto"`=上采样至 1:1；float=少数类/多数类目标比例（如 0.5）|

### 内层循环（`inner_loop`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `inner_loop.max_rounds` | 5 | 每个外层轮次内，LLM 最多提案多少轮 |
| `inner_loop.early_stop` | true | 是否对 no_proposals / all_exec_failed 触发内层早停 |

### 外层循环（`outer_loop`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `outer_loop.max_rounds` | 3 | 外层大循环最多轮数（0=退化为纯基线；最后一轮不剪枝）|
| `outer_loop.prune_max_remove` | 5 | 每次 LLM 剪枝最多删除的特征数（-1 = 不限制）|

### 模型保存（`model_save`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `model_save.enabled` | true | 是否在实验结束时保存模型文件 |
| `model_save.best_metric` | `val_f1_positive` | 选择最优外层轮次的验证集指标：`val_roc_auc` \| `val_pr_auc` \| `val_f1_positive` \| `val_accuracy` |

> **指标说明**：三个指标均在验证集上计算（不接触测试集）。
> `val_roc_auc` 和 `val_pr_auc` 阈值无关；`val_f1_positive` 和 `val_accuracy` 使用固定基线阈值计算。

### 类别不平衡（`class_imbalance`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `class_imbalance.pos_weight` | 1 | 正类权重：`1`=不加权；`"balanced"`=sklearn 自动；`N`（整数）→ `{0:1, 1:N}` |
| `class_imbalance.C` | 1.0 | L2 正则化强度倒数（越小正则越强）|
| `class_imbalance.l1_class_weight` | balanced | 步骤4 L1 精筛的类权重 |

### 阈值搜索（`threshold_search`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `threshold_search.enabled` | true | 是否在 Phase init 基线模型验证集上搜索最优决策阈值 |
| `threshold_search.fixed_threshold` | 0.5 | `enabled=false` 时生效的固定阈值 |
| `threshold_search.metric` | f1_positive | 阈值搜索目标函数 |
| `threshold_search.candidates` | [0.15, …, 0.85] | 离散候选阈值列表，从中选使 metric 最大的值 |

### LLM 特征技能（`feature_skill`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `feature_skill.max_proposals` | 12 | 每轮 LLM 最多提案数 |
| `feature_skill.min_train_corr` | 0.02 | 候选新特征与目标的 Pearson \|r\| 最低阈值（执行后快速过滤）|
| `feature_skill.corr_redundancy_threshold` | 0.85 | 候选与已有特征的相关性冗余阈值（快速过滤，联合大筛前）|

> 注：原 `feature_skill.top_k` 已移除——它仅在未被迭代流水线调用的 `filter_train()` 中生效，属死配置；每轮实际保留的新特征数由 `feature_selection` 的 corr/MI/VIF/L1 联合大筛决定。每轮提案数可用 `--max-proposals` 覆盖，每次剪枝上限可用 `--prune-max-remove` 覆盖（均已暴露在 sweep 脚本）。

---

## 运行

```bash
bash luban_start_main_LPMC.sh 42
# 或使用对应数据集的 sensitivity / ablation 入口

# 本地调试（单进程完整模式）
python3 -u step3_iterative/main.py \
    --data-dir    ./data/example \
    --output-dir  ./results/step3_iterative \
    --total-n     6000 \
    --val-ratio   0.10 \
    --test-ratio  0.10 \
    --device cpu

# 退化为纯基线
python3 -u step3_iterative/main.py \
    --data-dir ./data/example --total-n 6000 \
    --max-outer-rounds 0

# 多进程调度模式（生产环境，按 phase 拆分，使用专用 Python 环境）
PYTHON_ML=.../srui310/bin/python3
PYTHON_LLM=.../srui310_qwen/bin/python3

$PYTHON_ML  step3_iterative/main.py --phase init       --state-dir /tmp/s3_state --total-n 6000 ...
$PYTHON_LLM step3_iterative/llm_propose_round.py       --state-dir /tmp/s3_state --round 1
$PYTHON_ML  step3_iterative/main.py --phase ml_round   --state-dir /tmp/s3_state --round 1 --outer-round 1 ...
$PYTHON_ML  step3_iterative/main.py --phase outer_eval --state-dir /tmp/s3_state --outer-round 1 ...
$PYTHON_LLM step3_iterative/main.py --phase llm_prune  --state-dir /tmp/s3_state --outer-round 1
$PYTHON_ML  step3_iterative/main.py --phase final      --state-dir /tmp/s3_state --total-n 6000 ...
$PYTHON_LLM step3_iterative/main.py --phase analyst    --state-dir /tmp/s3_state --total-n 6000 ...
```

---

## 输出文件

`results/{timestamp}/step3_iterative/` 或 sweep 路径下的 `outer_loop=k/`

| 文件 | 内容 |
|-----|------|
| `test_results.json` | 测试集评估结果 + 紧凑元数据（`total_inner_rounds`、`total_outer_rounds`、`n_llm_in_final`、`val_base`、`chosen_threshold`、`oversampling_method` 等；不含原始日志）|
| `logs/inner_loop_log.json` | 内层循环日志，按外层轮次分组：`[{"outer_round": N, "inner_logs": [...]}, ...]`；每条 inner_log 包含 `outer_round`、`round_num`、`proposed_count`、`accepted_cols`、`proposals` 详情等 |
| `logs/outer_loop_log.json` | 外层循环日志：`[{"outer_round": N, "val_auc_before_pruning": ..., "pruned_features": [...], "prune_reasons": {...}}, ...]` |
| `models/final_model.pkl` | 最终逻辑回归模型（最后一个外层轮次产出）；joblib 格式，cuML 模型已转换为 sklearn CPU 对象 |
| `models/final_model_info.json` | final_model 元数据：特征列表、决策阈值、测试集 ROC-AUC / PR-AUC / F1、LR 方程系数 |
| `models/best_model.pkl` | 验证集指标最优的外层轮次的中间模型（由 `model_save.best_metric` 决定选哪轮）|
| `models/best_model_info.json` | best_model 元数据：选择指标、最优外层轮次编号、验证集评分、特征列表 |
| `analysis/analyst_report_final.md` | LLM 交通分析者对 final_model 的自然语言分析报告 |
| `analysis/analyst_report_best.md` | LLM 交通分析者对 best_model 的自然语言分析报告 |

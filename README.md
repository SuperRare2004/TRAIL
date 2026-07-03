# 网约车司机接单行为预测

预测网约车平台向司机播单后，司机是否会接单（二分类）。

本仓库围绕两条实验路线展开：

- **Step 3：LLM 迭代特征构建 + 逻辑回归**
  外层循环驱动 LLM 多轮提案 → ML 侧执行/筛选/评估 → LLM 语义剪枝，
  最终训练带阈值搜索的逻辑回归。

- **Step 4：LLM 直接预测**
  LLM 基于特征描述、few-shot 示例和 RAG 上下文，直接输出接单概率。
  支持 zero-shot / few-shot / rag / few-shot-rag 四种消融模式。

另提供 `luban_start_sweep_<dataset>.sh`（目前有 NHTS、swissmetro 两个数据集版本），
批量扫描不同总样本量与 Step 3 循环参数，用于敏感性分析。

---

## 数据目录结构

每个数据集目录由三类元数据文件和若干 CSV 组成：

```
data/<dataset>/
  columns.json       # 特征列和目标列
  description.json   # 字段说明、标签语义、LLM 任务描述
  rag.json           # 领域知识文本 + RAG 配置
  *.csv              # 预处理好的数据文件（可嵌套子目录）
```

仓库提供示例数据集 `data/example/`（已纳入 Git 跟踪），其余真实数据和 `results/` 均被 `.gitignore` 忽略。

### `columns.json`

```json
{
  "feature_cols": ["driver_price", "pickup_eda", "accept_rate_total", "..."],
  "target_col": "driver_take"
}
```

### `description.json`

```json
{
  "labels": {
    "positive":      "accept",
    "negative":      "reject",
    "record_unit":   "dispatch record",
    "task_context":  "LLM 角色与任务描述（step4 Prompt 使用）",
    "domain_context": "业务领域描述（feature_skill Prompt 使用）",
    "feature_hints":  "特征工程优先方向提示"
  },
  "field_descriptions": {
    "driver_price":  "Driver fixed fare for this order (yuan)",
    "pickup_eda":    "Estimated pickup road distance (metres)"
  }
}
```

### `rag.json`

```json
{
  "domain_knowledge": ["pickup_eda is the estimated road distance ..."],
  "rag_config": {
    "key_features":  [{"field": "driver_price", "display": "Price"}],
    "buckets":       {},
    "categoricals":  {},
    "interactions":  []
  }
}
```

`rag_config` 中引用的所有字段必须存在于加载后的训练集 DataFrame，否则 `KnowledgeBase.build()` 会直接抛出 `ValueError`。

---

## 数据加载与划分（`utils/data.py`）

| 函数 | 说明 |
|---|---|
| `load_meta(data_dir)` | 读取 `columns.json`，返回 `(feature_cols, target_col)` |
| `load_description(data_dir)` | 读取 `description.json` + `rag.json`，返回字段说明、领域知识、标签、RAG 配置 |
| `load_and_split(data_dir, ...)` | 递归扫描所有 `*.csv`，缺失值填充，三划分 |

**三划分策略（嵌套保证，便于敏感性分析）：**

```
total_n 条样本按 val_ratio / test_ratio / (1-两者) 的比例计算三划分大小：
  val_n   = round(total_n × val_ratio)
  test_n  = round(total_n × test_ratio)
  train_n = total_n − val_n − test_n

验证集：全量数据分层抽样 val_n 条（random_state）
测试集：剩余数据分层抽样 test_n 条（random_state + 1）
训练集：再剩余数据打乱取前 train_n 条（random_state + 2）
```

**无泄露约束：**

- 缺失值填充均值/中位数仅从训练集计算，再应用到验证/测试集
- `StandardScaler` 由各实验自行在切分后 `fit`，不在此处处理
- 过采样（SMOTE 等）仅作用于训练集
- 验证集用于超参搜索、阈值搜索和模型选择；测试集只在最终评估时使用

---

## LLM 客户端（`llm/client.py`）

支持本地 Qwen 模型推理，两种后端可通过 `config.yaml` 切换：

| 后端 | 原理 | 适用场景 |
|---|---|---|
| `transformers` | HuggingFace `generate()`，直接加载到 GPU | 单机单任务，开箱即用 |
| `vllm` | OpenAI 兼容 HTTP API，连接本地 vLLM 服务 | 高并发/多进程，推理速度快 3–5× |

对外接口：

```python
client = LocalLLMClient(cfg["llm"])
text = client.chat("请分析这个特征对接单的影响")
data = client.chat_json("请以 JSON 格式返回特征列表")
```

`chat_json()` 自动处理模型在 JSON 前后加说明文字的情况（三级降级解析）。

---

## RAG 模块（`llm/rag.py`）

`KnowledgeBase` 管理四层 Prompt 上下文，每条样本推理时依次注入：

| 层级 | 内容 | 实现 |
|---|---|---|
| ① 始终包含 | 全局正类率、类别不平衡比例、关键特征正/负类均值对比 | `format_always_include()` |
| ② 精准 Slice 命中 | 当前样本所在交叉格子的历史正类率（O(1) 查表） | `get_sample_slice_context()` |
| ③ 按需检索 | 领域知识 + 单变量统计，TF-IDF 或 Embedding 检索 top-k | `format_context()` |
| ④ 分位数快照 | 关键特征在训练集中的百分位排名（P0–P100） | `get_sample_percentile_context()` |

`rag_config` 支持三类维度：

- `buckets`：数值分桶（`quantile` 按训练集分位数 / `fixed` 固定边界）
- `categoricals`：类别派生（`direct` 直接映射 / `one_hot` 独热 / `cyclical` sin-cos 反算）
- `interactions`：任意两维度的交叉正类率统计

检索后端：
- `tfidf`：TF-IDF + 余弦相似度（无额外依赖，默认）
- `embedding`：句向量 + 余弦相似度（需 `sentence-transformers`，默认模型 `BAAI/bge-small-zh-v1.5`）

交互 slice 池设有保底机制，确保每次检索至少返回一条交互统计，防止被单变量片段完全占满。

---

## Step 3：LLM 迭代特征构建（`step3_iterative/`）

**启动：**

```bash
bash luban_start_step3.sh
```

**核心流程：**

```
Phase init
  加载数据 → 标准化 → 基线特征选择（相关性/MI/VIF/L1） → 基线 LR
  → 阈值搜索（在基线模型验证集上，后续全程固定）→ 保存 state

for outer_round in 1..max_outer_rounds:
  for inner_round in 1..max_rounds:
    llm_propose_round.py   # LLM 提案新特征（最多 max_proposals 条）
    main.py --phase ml_round   # 执行表达式 → 联合大筛 → 更新 state
  main.py --phase outer_eval   # 训练中间 LR → 计算特征统计 → 构造剪枝提示词
  main.py --phase llm_prune    # LLM 语义剪枝（最后一轮跳过）
  → 保存当前 outer 快照（phase final + phase analyst）

Phase final
  训练最终 LR → 使用固定阈值 → 测试集评估 → 保存结果

Phase analyst（可选）
  LLM 交通分析者读取结果，生成自然语言分析报告
```

**`feature_skill.py` 中的筛选规则（`FeatureSkill`）：**

- `min_train_corr`：候选特征与目标的 Pearson |r| 最低阈值（默认 0.02）
- `corr_redundancy_threshold`：与已有特征的相关性冗余阈值（默认 0.85）
- `top_k`：每轮通过相关性检验后最多保留的候选数（默认 8）

所有带标签的筛选只在训练集上进行，无数据泄露。

**`config.yaml` 关键参数：**

```yaml
split:
  total_n: 6000          # 总样本数（按 val_ratio/test_ratio 自动计算三划分）
  val_ratio: 0.10        # 验证集比例
  test_ratio: 0.10       # 测试集比例
inner_loop:
  max_rounds: 5          # 内层最多提案轮数
outer_loop:
  max_rounds: 3          # 外层大循环轮数（0=纯基线）
  prune_max_remove: 3    # LLM 剪枝每次最多删除的特征数
threshold_search:
  enabled: true
  metric: f1_positive
oversampling:
  method: smote          # none | smote | borderline_smote | adasyn | random
model_save:
  best_metric: val_f1_positive  # 选择最优外层轮次的指标
```

---

## Step 4：LLM 直接预测（`step4_direct/`）

**启动：**

```bash
bash luban_start_step4.sh
```

两个开关决定消融模式：

| `use_few_shot` | `use_rag` | 模式 |
|---|---|---|
| `false` | `false` | zero_shot |
| `true` | `false` | few_shot |
| `false` | `true` | rag |
| `true` | `true` | few_shot_rag |

**流程：**

1. 从训练集构建 few-shot 示例池（按 `frac` 比例采样）
2. 从训练集构建 RAG 知识库（`KnowledgeBase.build()`）
3. 在验证集上推理，搜索最优决策阈值（无泄露）
4. 对测试集逐样本调用 LLM，注入四层 RAG 上下文
5. 输出预测概率、理由和评估指标

**`config.yaml` 关键参数：**

```yaml
split:
  total_n: 14000         # 总样本数，按比例三划分
  val_ratio: 0.10
  test_ratio: 0.10
feature_selection:       # Prompt 特征精简（防止 context window 超限）
  enabled: true
  method: mutual_info    # mutual_info | pearson
  top_k: 30
rag:
  top_k: 3
  retrieval_method: embedding   # tfidf | embedding
  embedding_model: "BAAI/bge-small-zh-v1.5"
few_shot:
  frac: 0.001            # 按比例采样（各取 max(1, round(frac×类别数)) 条）
threshold_search:
  enabled: true
  metric: "f1_positive"
  n_val_samples: 0       # 0=全量验证集；>0 则抽样
```

---

## Sweep：敏感性分析

**启动（选择对应数据集的脚本）：**

```bash
bash luban_start_sweep_NHTS.sh        # NHTS 数据集
bash luban_start_sweep_swissmetro.sh  # Swissmetro 数据集
```

各数据集版本（`luban_start_sweep_<dataset>.sh`）结构相同，仅数据路径和扫描范围不同。

扫描两类任务：

- **Step 3**：`TOTAL_N_LIST × INNER_LOOP_LIST × outer_loop ∈ 0..MAX_OUTER`
- **Step 4**：`TOTAL_N_LIST`

**脚本顶部关键变量：**

```bash
RUN_STEP3=true
RUN_STEP4=true
TOTAL_N_LIST=(4000 6000 8000 10000)
INNER_LOOP_LIST=(1 2 3 4 5)
MAX_OUTER=5
MAX_PARALLEL=1
```

**输出目录结构：**

```
<BASE_OUTPUT_DIR>/<RUN_TS>/
  step3_iterative/total_n=<n>/inner_loop=<i>/outer_loop=0/   ← 纯基线
                                              outer_loop=1/
                                              ...
                                              outer_loop=5/
  step4_direct/total_n=<n>/
```

每个 `outer_loop=k/` 目录是一次完整的 `phase final` 快照，包含 `test_results.json`、`models/` 和 `analysis/`（analyst 报告）。

---

## 项目结构

```
.
├── data/
│   └── example/                 # 示例数据集（Git 跟踪）
├── llm/
│   ├── client.py                # 本地 LLM 客户端（transformers / vLLM 双后端）
│   ├── feature_skill.py         # LLM 特征提案 + 统计筛选流水线
│   └── rag.py                   # 四层 RAG 知识库（KnowledgeBase）
├── step3_iterative/
│   ├── config.yaml
│   ├── main.py
│   └── llm_propose_round.py
├── step4_direct/
│   ├── config.yaml
│   └── main.py
├── utils/
│   ├── data.py                  # 数据加载、元数据读取、三划分
│   ├── feature_selection.py     # 相关性/MI/VIF/L1 特征选择
│   ├── metrics.py               # 评估指标
│   ├── prepare_split.py         # 预生成 DataSplit 缓存（可选）
│   └── sampling.py              # 过采样
├── results/                     # 实验输出（gitignore）
├── luban_start_step3.sh
├── luban_start_step4.sh
├── luban_start_sweep_NHTS.sh         # sweep：NHTS 数据集
└── luban_start_sweep_swissmetro.sh   # sweep：Swissmetro 数据集
```

---

## 环境依赖

**基础（必须）：**

```
Python >= 3.10
pandas  numpy  scikit-learn  imbalanced-learn
PyYAML  joblib
```

**LLM 推理：**

```
torch  transformers  accelerate
openai          # vLLM 后端需要
vllm            # 可选，高并发推理
sentence-transformers   # Embedding RAG 需要
```

**GPU 加速 LR（可选）：**

```
RAPIDS / cuML   # GPU 逻辑回归
```

---

## 运行前检查

1. 确认 `data_dir` 中存在 `columns.json`、`description.json`、`rag.json` 和至少一个 `*.csv`

2. 确认 `columns.json` 中 `feature_cols` 和 `target_col` 与 CSV 列名一致

3. 确认 `rag.json` 中 `rag_config` 引用的字段均存在于加载后的特征列中

4. 根据机器环境修改启动脚本顶部的 Python 路径：

   ```bash
   PYTHON_ML=python3       # 运行 ML 侧代码的 Python
   PYTHON_LLM=python3      # 运行 LLM 侧代码的 Python（可单独指定带 GPU 的环境）
   ```

5. （可选）vLLM 后端需提前在另一终端启动服务：

   ```bash
   python -m vllm.entrypoints.openai.api_server \
       --model Qwen/Qwen3.5-9B \
       --dtype auto --port 8000
   ```

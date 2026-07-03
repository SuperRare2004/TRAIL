# Direct LLM baseline

## 目的

LLM 对每条播单样本构建自然语言 Prompt，直接输出司机接单概率，
不依赖任何传统分类器。通过四种消融模式对比各增强组件的贡献。

---

## 特征精简逻辑

**Prompt 特征精简（防 context window 超限）：**

当 `feature_selection.enabled=true` 时，在训练集上对所有特征评分，
只取前 `top_k` 个送入 Prompt；评分方法由 `feature_selection.method` 控制：

| 方法 | 原理 | 适用场景 |
|-----|------|---------|
| `mutual_info`（推荐）| 互信息，捕捉非线性关联 | 特征数多、有非线性依赖 |
| `pearson` | 绝对 Pearson 相关系数 | 计算速度快，线性假设 |

`top_k ≥ 总特征数` 时自动退化为全特征，不会报错。

---

## 模式开关

通过 `config.yaml` 中两个布尔开关的组合决定运行哪种消融模式：

| `use_few_shot` | `use_rag` | 模式名称 | 说明 |
|:--------------:|:---------:|---------|------|
| `false` | `false` | `zero_shot` | 零样本：仅样本特征，无任何辅助信息 |
| `true` | `false` | `few_shot` | 加入来自训练集的正/负例示例 |
| `false` | `true` | `rag` | 加入训练集统计摘要 + 检索的领域知识 |
| `true` | `true` | `few_shot_rag` | 完整版：few-shot + RAG |

每次运行只执行一种模式，模式名称由代码自动推导，用于命名日志和输出文件。

---

## RAG 两层设计（`use_rag=true` 时启用）

`use_rag` 是整个 RAG 检索层的总开关。**统计摘要（第一层）始终注入**，无论
`use_rag` 是否开启——它是 LLM 判断"不接单为主"的基准先验。

### 第一层：统计摘要（始终注入，不检索）

每条预测都固定展示，给 LLM 正确的数据先验：

| 内容 | 说明 |
|-----|------|
| 整体接单率 | 训练集真实接单率（如 3.2%）+ 未接单/接单比 + 预测基准提示 |
| 关键特征均值对比 | 接驾距离、司机一口价、当班接单率等在接单/未接单样本间的均值差异 |

> 这些数字全部来自**训练集实时计算**，不是硬编码，换数据集自动适配。

### 第二层：按需检索（`use_rag=true`，动态检索 top_k 条）

依据待预测样本的特征描述动态检索最相关片段，支持两种检索后端：

| 内容类型 | 具体内容 |
|---------|---------|
| 固定领域知识 | 字段含义、业务规则、接驾距离与价格的影响机制 |
| 时段分组统计 | 早高峰/午间/晚高峰/夜间的接单率（从 hour_sin/cos 还原）|
| 星期分组统计 | 周一至周日各天的接单率（从 day_of_week 独热列还原）|
| 距离分段统计 | 近程(<1km)、中程(1-3km)、远程(>3km) 各段接单率 |
| 价格分段统计 | 低价/中价/高价（三分位数）各段接单率 |
| 其他特征对比 | 其余数值特征的接单/未接单均值对比 |

#### 检索后端对比

通过 `rag.retrieval_method` 配置项切换：

| 后端 | 配置值 | 原理 | 优点 | 缺点 |
|-----|--------|------|------|------|
| TF-IDF | `tfidf`（默认） | 词频-逆文档频率 + 余弦相似度 | 无需额外依赖，构建快 | 关键词匹配，无法捕捉语义近义词 |
| Embedding | `embedding` | 句向量稠密编码 + 余弦相似度 | 语义理解更强，中文短语匹配更准确 | 需 `sentence-transformers`，首次运行需下载模型权重 |

使用 Embedding 后端需先安装依赖：

```bash
pip install sentence-transformers
```

默认 Embedding 模型为 `BAAI/bge-small-zh-v1.5`（专为中文优化，约 130MB），可通过 `rag.embedding_model` 更换。若 `sentence-transformers` 未安装，系统会自动回退到 TF-IDF 并输出警告。

---

## Prompt 结构

```
[角色设定]
"你是一位网约车平台的数据分析专家，请根据以下信息预测司机是否会接受这次播单。"

[① 统计摘要]（始终注入——无论 use_rag 是否开启）
"【数据统计摘要（基于训练集，供预测参考）】
 训练集共 X 条播单记录，整体接单率仅 3.2%（接单 N 条，未接单 M 条，比例约 30:1）。
 预测时请以「不接单」为默认基准…

 关键特征接单/未接单均值对比：
   · 接驾路面距离：接单时均值 1200 米，未接单时均值 2800 米
   ..."

[② 精准 Slice 命中]（use_rag=true 时注入）
当前样本所在交叉分组的历史接单率（O(1) 查表）

[③ RAG 背景知识]（use_rag=true 时，TF-IDF 或 Embedding 动态检索）
"【相关背景知识】（供参考）
 1. 按接驾距离分段接单率：近程 8.5%，中程 3.1%，远程 0.9%…
 2. …"

[Few-shot 案例]（use_few_shot=true 时注入）
"【参考历史案例（Few-shot）】
 --- 案例 1（实际结果：接单 ✓）---
 …"

[④ 样本分位数快照]（use_rag=true 时注入）
当前样本各关键特征相对训练集的百分位排名

[待预测样本]
"[Sample Features]
   - 接驾路面距离（米）：1200.00
   …"

[任务指令]
"Please provide:
 1. Probability of accept (0.0 = definitely not, 1.0 = definitely yes)
 2. A one-sentence analysis citing the 1-2 most critical factors

 Return strictly in JSON format:
 {"probability": 0.75, "reason": "..."}"
```

---

## 阈值标定设计

阈值标定在**验证集**上进行 LLM 推理，通过 `find_best_threshold()` 搜索最优阈值，
保证无数据泄露（测试集全程不可见）。

| 步骤 | 数据集 | 说明 |
|-----|--------|------|
| 构建 RAG / Few-shot | 仅训练集 | 不接触验证/测试集 |
| 阈值搜索推理 | 验证集（`n_val_samples=0` 即全量）| 确定最优决策阈值 |
| 测试集评估 | 测试集（唯一正式结果）| 使用搜索到的阈值 |

---

## 无泄露设计

| 组件 | 使用数据 | 说明 |
|-----|---------|------|
| RAG 统计摘要（第一层）| 仅训练集统计 | 接单率、特征均值等均只从训练集计算 |
| RAG 知识库（第二层）| 仅训练集统计 | 分组接单率等均只从训练集计算，use_rag=false 时不构建检索索引 |
| Few-shot 示例 | 仅从训练集采样 | 测试样本绝不出现在示例中 |
| 阈值搜索推理 | 验证集 | 不接触测试集 |
| 测试集 | 仅推理时作为查询样本 | 不参与任何知识库构建或示例选取 |

---

## 配置项（config.yaml）

### 数据划分（`split`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `split.total_n` | 14000 | 总样本数，按比例自动计算 val/test/train 大小 |
| `split.val_ratio` | 0.10 | 验证集比例 |
| `split.test_ratio` | 0.10 | 测试集比例 |
| `split.random_state` | 42 | 所有实验共用同一种子，保证同一划分 |

### Prompt 特征精简（`feature_selection`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `feature_selection.enabled` | true | 是否开启精简（false=全量特征送入 Prompt）|
| `feature_selection.method` | `mutual_info` | 评分方法：`mutual_info`（推荐）\| `pearson` |
| `feature_selection.top_k` | 30 | 保留的特征数；≥ 总特征数时自动退化为全特征 |

### 模式开关

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `use_few_shot` | `false` | 是否在 Prompt 中加入训练集正/负例示例 |
| `use_rag` | `false` | 是否启用 RAG 检索层（第二层 + Slice + 分位数快照）；统计摘要（第一层）始终注入 |

### 评估配置

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `n_test_samples` | 0 | 测试集评估样本数（0=全量；LLM 逐样本推理代价高，调试时可设为 200）|
| `eval_random_state` | 123 | 测试集抽样随机种子（n_test_samples > 0 时生效）|
| `progress_interval` | 20 | 每推理多少条样本打印一次进度 |

### 阈值搜索（`threshold_search`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `threshold_search.enabled` | true | 是否在验证集上推理搜索最优阈值 |
| `threshold_search.fixed_threshold` | 0.5 | `enabled=false` 时生效的固定阈值 |
| `threshold_search.metric` | `f1_positive` | 阈值搜索目标函数 |
| `threshold_search.n_val_samples` | 0 | 阈值标定所用验证集样本数（0=全量验证集）|
| `threshold_search.random_state` | 77 | 阈值标定抽样随机种子 |

### Few-shot 配置（`few_shot`，`use_few_shot=true` 时生效）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `few_shot.frac` | 0.001 | 从训练集按比例采样 few-shot 示例（各类取 max(1, round(frac × 类别数)) 条）|
| `few_shot.random_state` | 99 | 采样随机种子 |

### RAG 配置（`rag`，`use_rag=true` 时生效）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `rag.top_k` | 3 | 每次检索返回的知识片段数（第二层）|
| `rag.max_features` | 500 | TF-IDF 最大词数（仅 `retrieval_method=tfidf` 时生效）|
| `rag.retrieval_method` | `tfidf` | 检索后端：`tfidf`（默认）或 `embedding`（需 sentence-transformers）|
| `rag.embedding_model` | `BAAI/bge-small-zh-v1.5` | Embedding 后端使用的预训练模型（仅 `retrieval_method=embedding` 时生效）|

### LLM 配置（`llm`）

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `llm.backend` | `transformers` | 推理后端：`transformers` \| `vllm` |
| `llm.model_name_or_path` | `Qwen/Qwen3.5-9B` | 模型路径或 HuggingFace 模型名 |
| `llm.max_new_tokens` | 512 | 直接预测不需要长输出 |
| `llm.temperature` | 0.0 | 生成温度；0 表示贪心解码，尽量保证同一输入下输出一致 |

---

## 运行

```bash
bash luban_start_main_LPMC.sh 42
# 主实验脚本会在相同数据划分下同时运行 TRAIL、LR baseline 和 Direct LLM

# 本地调试（默认使用 config.yaml 中的 use_few_shot / use_rag 开关）
python3 -u step4_direct/main.py \
    --data-dir  ./data/example \
    --output-dir ./results/step4_direct \
    --total-n   6000 \
    --val-ratio  0.10 \
    --test-ratio 0.10

# 切换模式：在 config.yaml 中将 use_few_shot / use_rag 改为 true/false 后重跑
```

---

## 输出文件

`results/{timestamp}/step4_direct/` 或 sweep 路径下的 `total_n=<n>/`

| 文件 | 内容 |
|-----|------|
| `test_results.json` | 测试集评估结果（AUC、PR-AUC、正类F1、阈值、分类报告、逐样本概率和理由）+ 元数据（运行模式、特征精简配置、`use_few_shot`、`use_rag` 等）|
| `sample_cases_*.json` | 指定下标的样本案例详情（含特征值、真实标签、预测概率）；仅在传入 `--sample-indices` 时生成 |

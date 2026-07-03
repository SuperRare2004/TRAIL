# TRAIL

**Transportation Regression Agent with Iterative Learning**

TRAIL 是一个面向交通行为分析的、可审计的 LLM 与统计建模协同框架。它让
LLM Agent 提出具有行为含义且可执行的衍生特征，再通过确定性的统计筛选、验证集
评估和语义剪枝逐轮改进逻辑回归模型。

本仓库对应论文 **《Automating Transportation Behaviour Analysis with
Iterative Large Language Model Agents》**。

[English](README.md) · [复现实验](docs/reproduction.md) ·
[数据格式](docs/data.md) · [代码架构](docs/architecture.md)

## 论文与代码的对应关系

论文中的 TRAIL 主方法位于 step3_iterative，Direct LLM baseline 位于
step4_direct。内部目录名暂时保留，以兼容已有的 Luban 脚本、实验状态、结果目录
和模型元数据。

论文只包含两个数据集：

- LPMC：London Passenger Mode Choice；
- Swissmetro：瑞士交通方式选择陈述偏好数据。

## 实验入口

主实验、灵敏度分析和消融实验现在使用相互独立的入口：

| 实验 | LPMC | Swissmetro |
|---|---|---|
| 主实验 | luban_start_main_LPMC.sh | luban_start_main_swissmetro.sh |
| 灵敏度分析 | luban_start_sensitivity_LPMC.sh | luban_start_sensitivity_swissmetro.sh |
| 消融实验 | luban_start_ablation_LPMC.sh | luban_start_ablation_swissmetro.sh |

主实验固定为论文选定的 total_n=8000、inner_loop=2、outer_loop=2，并同时
生成 outer_loop=0 的 LR baseline、完整 TRAIL 结果和 Direct LLM baseline。
不传 seed 时默认依次运行论文使用的 0、1、7、42。

~~~bash
# 完整主实验
bash luban_start_main_LPMC.sh
bash luban_start_main_swissmetro.sh

# 单个 seed 的快速检查
bash luban_start_main_LPMC.sh 42

# 完整灵敏度分析
bash luban_start_sensitivity_LPMC.sh 0 1 7 42
bash luban_start_sensitivity_swissmetro.sh 0 1 7 42

# Proposal Agent × Pruning Agent 消融
bash luban_start_ablation_LPMC.sh 0 1 7 42
bash luban_start_ablation_swissmetro.sh 0 1 7 42
~~~

主实验包装器和灵敏度脚本共享完全相同的执行函数；主实验只覆盖扫描范围，不另写
计算逻辑，因此 Python 阶段顺序、参数传递和输出格式保持一致。

## 环境安装

Python 版本要求为 3.10 或更高。

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements/llm.txt
~~~

Luban 实验继续使用两个独立环境：TRAIL_PYTHON_ML 指向包含
scikit-learn、imbalanced-learn 和 RAPIDS/cuML 的环境；
TRAIL_PYTHON_LLM 指向包含 PyTorch、Transformers 和本地 Qwen 模型的环境。

机器路径可以在不编辑脚本的情况下覆盖：

~~~bash
export TRAIL_DATA_DIR=/path/to/LPMC
export TRAIL_OUTPUT_DIR=/path/to/results/LPMC
export TRAIL_PYTHON_ML=/path/to/ml-env/bin/python
export TRAIL_PYTHON_LLM=/path/to/llm-env/bin/python
bash luban_start_main_LPMC.sh 42
~~~

## 数据

真实 LPMC 和 Swissmetro 数据不纳入 Git。每个数据集目录需要包含
columns.json、description.json、rag.json，以及至少一个 CSV 文件。详细字段契约
见 [docs/data.md](docs/data.md)，data/example 提供不含研究数据的格式示例。

## 可复现性边界

数据划分、统计筛选、过采样和逻辑回归均使用显式随机种子。但即使
temperature=0，新的 LLM 推理也不能保证跨模型 revision、Transformers/CUDA
版本或 GPU 硬件逐字节一致。严格复现需要锁定完整环境，并保存 state 中的提案与
剪枝响应。

更完整的命令、输出目录和检查流程见
[docs/reproduction.md](docs/reproduction.md)。

## 许可证与引用

代码以 [MIT License](LICENSE) 发布。引用信息见 [CITATION.cff](CITATION.cff)。

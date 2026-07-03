"""
llm/rag.py  —  RAG（检索增强生成）模块
==========================================

【模块用途】
管理 LLM 预测时注入 Prompt 的四层上下文内容：

  ① 始终包含层  (format_always_include)
        全局正类率 + 关键特征正/负类均值对比。
        每条 Prompt 都注入，确保 LLM 始终持有正确的先验概率。

  ② 精准 Slice 命中  (get_sample_slice_context)
        预建的交叉查找表（_slice_lookup），存储每个
        (bucket_a × bucket_b) 格子的正类率。
        当前样本的标签直接查表，O(1) 命中，
        无需 LLM 自行在统计段落中定位自己所在的格子。

  ③ 按需检索层  (format_context)
        领域知识 + 单变量统计，通过 TF-IDF 或句向量余弦相似度检索。
        交互 slice 池设有保底机制（_N_INTERACTION_MIN），
        确保每次检索至少返回一条交互统计。

  ④ 样本分位数快照  (get_sample_percentile_context)
        当前样本各关键特征在训练集中的百分位排名（P0–P100），
        让 LLM 无需记住绝对值分布即可判断"这个值算高还是低"。

【配置驱动设计】
所有 RAG 专用信息存放在 rag.json 中，包括 domain_knowledge 和 rag_config。
更换数据集只需修改 JSON，代码不需要任何改动。

rag_config 结构（完整示例见 data/example/rag.json）：

  key_features   — [{field, display}] 列表。用于始终包含层均值对比
                   和分位数快照。

  buckets        — 命名的数值分桶规格。
                   method "quantile"：按训练集分位数切分。
                   method "fixed"   ：按配置中的固定边界切分。

  categoricals   — 命名的类别派生规格。
                   method "direct"  ：单列，值→标签映射。
                   method "one_hot" ：N 个二值列，取值为 1 的那列对应标签。
                   method "cyclical"：sin/cos 列对，经 arctan2 映射到标签。

  interactions   — [[name_a, name_b], ...] 列表，名称必须已在
                   buckets 或 categoricals 中定义。
                   对每对维度计算交叉正类率。

【错误处理策略】
rag_config 中引用的任何列，只要在训练集 DataFrame 中不存在，
build() 时立即抛出 ValueError，不做静默跳过。
JSON 配置与数据必须保持一致，由使用者负责维护。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# EmbeddingRetriever  —  稠密向量检索后端（可选）
# ============================================================

class EmbeddingRetriever:
    """
    基于句向量（sentence embeddings）+ 余弦相似度的稠密检索后端。

    需要安装 sentence-transformers（可选依赖）：
        pip install sentence-transformers

    默认模型 BAAI/bge-small-zh-v1.5 是一个轻量级双语双编码器（约 130 MB），
    适合中英混合文本。纯英文数据集可改用 BAAI/bge-small-en-v1.5。

    公共接口与 TF-IDF 后端保持一致，可在 KnowledgeBase 中无缝切换。

    设计要点
    --------
    · build()  — 将所有文本块编码为 L2 归一化的 float32 向量矩阵（N × D）。
                 归一化后点积即余弦相似度，无需额外除以模长。
    · get_top_indices()  — 对查询编码后，与矩阵的指定行区间做点积，
                 返回 top-k 的绝对行索引列表。
    · 通过 row_start / row_end 窗口参数，将单变量池和交互 slice 池
      分段检索，与 KnowledgeBase 的行布局约定保持一致。
    """

    # 默认使用的预训练模型名称（可在构造时覆盖）
    DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name  = model_name
        self._model      = None                        # SentenceTransformer，懒加载
        self._embeddings: Optional[np.ndarray] = None  # 向量矩阵，形状 (N, D)，float32
        self._is_built   = False

    # ── 懒加载：首次调用时下载模型权重 ──────────────────────────────────

    def _ensure_model(self) -> None:
        """确保模型已加载；尚未加载时执行导入和初始化。"""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Embedding 检索后端需要 sentence-transformers 库。\n"
                "安装命令：pip install sentence-transformers\n"
                f"原始错误：{e}"
            ) from e
        print(f"  [EmbeddingRetriever] 正在加载模型：{self.model_name}")
        self._model = SentenceTransformer(self.model_name)
        print("  [EmbeddingRetriever] 模型加载完成")

    # ── 构建向量矩阵 ──────────────────────────────────────────────────

    def build(self, texts: list[str]) -> None:
        """
        对所有文本块编码并存储归一化向量矩阵。

        参数
        ----
        texts : 文本块列表（单变量池在前，交互 slice 池在后）。
                行顺序必须与 KnowledgeBase 中构建 TF-IDF 矩阵时完全一致，
                确保 get_top_indices() 中的绝对行索引与文本对应关系正确。
        """
        if not texts:
            return
        self._ensure_model()
        print(f"  [EmbeddingRetriever] 正在编码 {len(texts)} 条文本块...")
        embs = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,   # 归一化使得点积 = 余弦相似度
            show_progress_bar=False,
            batch_size=64,
        )
        self._embeddings = embs.astype(np.float32)
        self._is_built   = True
        print(f"  [EmbeddingRetriever] 编码完成，向量维度 = {embs.shape[1]}")

    # ── 检索 ──────────────────────────────────────────────────────────

    def get_top_indices(
        self,
        query: str,
        row_start: int,
        row_end: int,
        top_k: int,
        require_positive: bool = False,
    ) -> list[int]:
        """
        在向量矩阵的 [row_start, row_end) 行区间内检索 top-k 条最相似文本，
        返回相对于整个矩阵的绝对行索引列表。

        参数
        ----
        query            : 检索查询串（build_retrieval_query 的输出）。
        row_start        : 检索窗口起始行（含）。
        row_end          : 检索窗口结束行（不含）。
        top_k            : 最多返回条数。
        require_positive : 若为 True，只保留相似度 > 0 的结果
                           （单变量池使用，过滤弱匹配）。
                           若为 False，即使相似度为 0 也保底返回
                           （交互 slice 池使用，保证至少返回一条）。
        """
        if not self._is_built or self._embeddings is None:
            # 索引未构建时，直接返回窗口头部行号作为兜底
            return list(range(row_start, min(row_start + top_k, row_end)))

        self._ensure_model()
        q_emb = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        # 取子矩阵后做点积，得到各行与查询的余弦相似度
        sub  = self._embeddings[row_start:row_end]    # 形状 (M, D)
        sims = (sub @ q_emb.T).flatten()              # 形状 (M,)

        order = sims.argsort()[::-1][:top_k]
        if require_positive:
            order = [i for i in order if sims[i] > 0]

        # 将子矩阵相对索引转换为整体矩阵的绝对索引
        return [int(i) + row_start for i in order]


# ============================================================
# rag_config 处理所用的内部数据结构
# ============================================================

@dataclass
class _BucketSpec:
    """
    单个数值分桶维度的已解析规格。

    由 KnowledgeBase._build_bucket_specs() 在 build() 阶段
    从 rag_config["buckets"][<名称>] 构建而来。

    属性
    ----
    field        : DataFrame 中的源列名。
    inner_edges  : 分桶边界的一维数组（n_bins − 1 个值），
                   用于 np.digitize(v, inner_edges, right=True)。
                   不含外侧的 ±inf 哨兵值。
    labels       : 每个分桶对应的字符串标签（长度 = len(inner_edges) + 1）。

    使用示例
    --------
    对标量值 v 求桶标签：
        idx   = np.digitize(v, spec.inner_edges, right=True)
        label = spec.labels[min(idx, len(spec.labels) - 1)]

    right=True 与 pandas pd.cut 默认行为一致：分桶为 (lo, hi] 区间。
    """
    field:       str
    inner_edges: np.ndarray   # 形状 (n_bins − 1,)
    labels:      list[str]    # 长度 = n_bins


@dataclass
class _CatSpec:
    """
    单个类别维度的已解析规格。

    由 KnowledgeBase._build_cat_specs() 在 build() 阶段
    从 rag_config["categoricals"][<名称>] 构建而来。

    三种派生方法
    ------------
    "direct"
        单列，整数值通过 direct_value_map 映射到字符串标签。
        字典键统一为 str(int(float(v)))，兼容 0/0.0/1/1.0 等格式。
        示例：is_weekend → {"1": "weekend", "0": "weekday"}

    "one_hot"
        N 个二值列（0 或 1）。取第一个等于 1 的列对应的标签。
        若所有列均为 0，返回 None（样本缺失该类别信息）。
        示例：day_of_week_1…7 → ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

    "cyclical"
        sin/cos 两列编码一个角度。经 arctan2 反算角度，
        缩放到 [0, modulus) 后，通过 [lo, hi, label] 区间列表
        （lo 含，hi 不含）映射到语义标签。
        示例：hour_sin + hour_cos → 小时（0–23）→ 时段标签。
    """
    method: str                                  # "direct" | "one_hot" | "cyclical"

    # ── "direct" 字段 ─────────────────────────────────────────────────
    direct_field:     Optional[str]       = None
    direct_value_map: Optional[dict]      = None  # str(整数值) → 标签

    # ── "one_hot" 字段 ────────────────────────────────────────────────
    onehot_columns: Optional[list[str]]   = None
    onehot_labels:  Optional[list[str]]   = None  # 与 onehot_columns 一一对应

    # ── "cyclical" 字段 ───────────────────────────────────────────────
    cyc_sin_col:  Optional[str]           = None
    cyc_cos_col:  Optional[str]           = None
    cyc_modulus:  Optional[float]         = None
    cyc_bins:     Optional[list]          = None  # [[lo, hi, 标签], ...]


# ============================================================
# KnowledgeBase  —  RAG 知识库主类
# ============================================================

class KnowledgeBase:
    """
    RAG 知识库，统一管理四层 Prompt 上下文内容。

    ─────────────────────────────────────────────────────────────
    典型用法
    --------
        kb = KnowledgeBase()
        kb.build(
            df=train_df,
            feature_cols=...,
            target_col=...,
            domain_knowledge=...,    # 来自 rag.json
            field_descriptions=...,  # 来自 description.json
            labels=...,              # 来自 description.json
            rag_config=...,          # 来自 rag.json
        )

        # 每条样本推理时：
        always_ctx = kb.format_always_include()              # ① 始终注入
        slice_ctx  = kb.get_sample_slice_context(row)        # ② 精准命中
        rag_ctx    = kb.format_context(                       # ③ TF-IDF 检索
                         kb.build_retrieval_query(row), top_k=3)
        pct_ctx    = kb.get_sample_percentile_context(row)   # ④ 分位数快照
    ─────────────────────────────────────────────────────────────
    """

    # 交互 slice 池保底槽位数：retrieve() 中至少有这么多结果来自交互池，
    # 即使相似度为 0 也强制包含，防止交互信息被单变量统计完全占满。
    _N_INTERACTION_MIN: int = 1

    def __init__(
        self,
        max_features: int = 500,
        retrieval_method: str = "tfidf",
        embedding_model: str = EmbeddingRetriever.DEFAULT_MODEL,
    ):
        """
        参数
        ----
        max_features     : TF-IDF 最大词表大小（仅 tfidf 后端生效）。
        retrieval_method : 检索后端。可选：
                             "tfidf"     — TF-IDF + 余弦相似度（默认，无额外依赖）
                             "embedding" — 句向量 + 余弦相似度（需 sentence-transformers）
        embedding_model  : Embedding 后端使用的预训练模型名称或本地路径。
                           默认：BAAI/bge-small-zh-v1.5。
        """
        if retrieval_method not in ("tfidf", "embedding"):
            raise ValueError(
                f"retrieval_method 必须为 'tfidf' 或 'embedding'，收到：{retrieval_method!r}"
            )
        self.max_features     = max_features
        self.retrieval_method = retrieval_method
        self.embedding_model  = embedding_model

        # ── 知识池 ────────────────────────────────────────────────────
        self._chunks: list[str] = []             # 领域知识 + 单变量统计片段
        self._interaction_chunks: list[str] = [] # 交互 slice 汇总文本（保底检索）
        self._always_include: list[str] = []     # 始终注入，不走检索

        # ── TF-IDF 索引（tfidf 后端）─────────────────────────────────
        # 行布局：[0, n_pool) → _chunks；[n_pool, total) → _interaction_chunks
        # 两个后端保持相同的行布局，确保 retrieve() 中的切片逻辑正确。
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None

        # ── Embedding 索引（embedding 后端）──────────────────────────
        self._emb_retriever: Optional[EmbeddingRetriever] = None

        self._is_built = False

        # ── 全局正类率（用于 slice 偏差计算的基准值）──────────────────
        self._global_take_rate: float = 0.05

        # ── 精准 Slice 查找表（第②层）──────────────────────────────────
        # 键：(交互键字符串, a标签, b标签)
        #     例如 ("price×pickup", "high(>45)", "short(<1km)")
        # 值：{"rate": float, "n": int}
        # 包含所有 n ≥ min_n 的格子，不限显著性，确保精准命中不遗漏。
        # 由 _build_interaction_slices() 在 build() 阶段填充。
        self._slice_lookup: dict[tuple[str, str, str], dict] = {}

        # ── 分位数快照数组（第④层）─────────────────────────────────────
        # 键：列名；值：该列训练集有效值的升序排列数组
        # 推理时用 np.searchsorted 计算百分位排名，时间复杂度 O(log N)。
        self._pct_arrays: dict[str, np.ndarray] = {}

        # ── 配置驱动的规格（由 build() 填充）──────────────────────────
        self._bucket_specs: dict[str, _BucketSpec] = {}      # 每个 buckets 条目一个
        self._cat_specs: dict[str, _CatSpec] = {}            # 每个 categoricals 条目一个
        self._interaction_specs: list[tuple[str, str]] = []  # (name_a, name_b) 对列表
        self._key_features: list[dict] = []                  # [{field, display}, ...]

    # ──────────────────────────────────────────────────────────────────
    # 公开接口：build()
    # ──────────────────────────────────────────────────────────────────

    def build(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        domain_knowledge: list[str],
        field_descriptions: dict[str, str],
        labels: dict[str, str],
        rag_config: dict,
        feature_insight: str = "",
        build_tfidf: bool = True,
    ) -> None:
        """
        从训练集一次性构建所有 RAG 组件。

        参数
        ----
        df                 : 训练集 DataFrame（必须含 target_col 列）。
                             严格只用训练集，不得混入验证/测试数据。
        feature_cols       : df 中存在的特征列名列表。
        target_col         : 目标变量列名（0 = 负类，1 = 正类）。
        domain_knowledge   : 来自 rag.json["domain_knowledge"] 的领域知识文本列表。
        field_descriptions : 来自 description.json 的 {列名: 说明} 字典。
        labels             : 来自 description.json["labels"] 的标签元数据字典。
                             关键键：positive（正类名）、negative（负类名）、
                             record_unit（记录单位名称）。
        rag_config         : 来自 rag.json["rag_config"] 的完整配置字典。
                             必须包含：key_features、buckets、categoricals、
                             interactions。引用了不存在于 df 中的列 → ValueError。
        feature_insight    : 可选的额外特征工程洞察文本，加入检索池
                             （例如来自迭代步骤的特征说明）。
        build_tfidf        : 是否构建检索索引。
                             use_rag=False 时传 False 以节省构建时间；
                             始终包含层、精准 slice 查找表、分位数数组
                             无论如何都会构建。
        """
        print("\n[RAG] 正在构建知识库...")
        df = df.copy()  # 防止后续辅助列操作污染调用方的 DataFrame

        # ── 检查 rag_config 必要键是否齐全 ────────────────────────────
        for key in ("key_features", "buckets", "categoricals", "interactions"):
            if key not in rag_config:
                raise KeyError(
                    f"[rag_config] rag.json 的 rag_config 中缺少必要键 '{key}'。"
                    f"请在 rag_config 节点下添加该字段。"
                )

        # ── 解析并验证配置（所有字段引用都在此处对 df 做存在性检查）──
        self._key_features      = rag_config["key_features"]
        self._bucket_specs      = self._build_bucket_specs(rag_config["buckets"], df)
        self._cat_specs         = self._build_cat_specs(rag_config["categoricals"], df)
        self._interaction_specs = self._parse_interaction_specs(
            rag_config["interactions"]
        )

        # ── 全局正类率（用于后续 slice 偏差计算的基准）────────────────
        self._global_take_rate = float(df[target_col].mean()) if len(df) > 0 else 0.05

        # ── 步骤 1：始终包含层 + 单变量统计池 ─────────────────────────
        always_stats, pool_stats = self._extract_statistics(
            df, feature_cols, target_col, field_descriptions, labels
        )
        self._always_include = always_stats
        print(f"  ✓ 始终包含层：{len(always_stats)} 条统计摘要")

        # ── 步骤 2：单变量检索池（领域知识 + 统计片段）────────────────
        self._chunks = []
        self.add_texts(domain_knowledge)
        self.add_texts(pool_stats)
        if feature_insight:
            self.add_text(feature_insight)
        print(
            f"  ✓ 单变量检索池：{len(domain_knowledge)} 条领域知识"
            f" + {len(pool_stats)} 条统计片段"
        )

        # ── 步骤 3：交互 slice 池 + 精准查找表 ────────────────────────
        # _build_interaction_slices 同时返回：
        #   格式化文本列表（_interaction_chunks）：用于检索，只含显著格子
        #   原始查找表（_slice_lookup）：用于精准命中，包含所有有效格子
        self._interaction_chunks, self._slice_lookup = self._build_interaction_slices(
            df, target_col
        )
        print(
            f"  ✓ 交互 slice 池：{len(self._interaction_chunks)} 个维度对，"
            f"精准查找表共 {len(self._slice_lookup)} 个格子"
        )

        # ── 步骤 4：分位数快照数组 ────────────────────────────────────
        # 对每个关键特征，存储训练集有效值的升序排列数组。
        # 推理时 np.searchsorted(arr, v) / len(arr) 即为百分位排名，O(log N)。
        self._pct_arrays = {}
        for kf in self._key_features:
            col = kf["field"]
            if col in df.columns:
                vals = df[col].dropna().values
                if len(vals) > 0:
                    self._pct_arrays[col] = np.sort(vals.astype(np.float64))
        print(f"  ✓ 分位数快照：{len(self._pct_arrays)} 个特征的排序数组已构建")

        # ── 步骤 5：检索索引（可选，use_rag=True 时构建）──────────────
        if build_tfidf and (self._chunks or self._interaction_chunks):
            self._rebuild_index()
            total   = len(self._chunks) + len(self._interaction_chunks)
            backend = (
                f"TF-IDF（max_features={self.max_features}）"
                if self.retrieval_method == "tfidf"
                else f"Embedding（model={self.embedding_model}）"
            )
            print(f"  ✓ {backend} 索引构建完成，检索池共 {total} 条片段")
        else:
            print("  ✓ 跳过检索索引（build_tfidf=False）")

    # ──────────────────────────────────────────────────────────────────
    # 公开接口：检索查询串构建
    # ──────────────────────────────────────────────────────────────────

    def build_retrieval_query(self, row: pd.Series) -> str:
        """
        将单条样本映射为紧凑的语义检索查询串。

        输出格式：每个维度（分桶或类别）产生一个 "名称=标签" 词项，
        用 " | " 连接。示例：
            "price=high(>45) | pickup=short(<1km) | period=Evening peak | weekend=weekend"

        与直接用完整样本描述作为查询相比：
          · 词项数量少，信息密度高，TF-IDF/Embedding 检索精度更好；
          · 避免大量低信息量字段值分散检索权重。

        维度按 rag_config 中的声明顺序遍历（先 buckets，再 categoricals）。
        字段不存在或值为 NaN 的维度静默跳过，不产生词项。
        """
        parts: list[str] = []

        # 遍历所有分桶维度
        for name in self._bucket_specs:
            lbl = self._get_bucket_label(name, row)
            if lbl:
                parts.append(f"{name}={lbl}")

        # 遍历所有类别维度
        for name in self._cat_specs:
            lbl = self._get_cat_label(name, row)
            if lbl:
                parts.append(f"{name}={lbl}")

        return " | ".join(parts) if parts else "prediction"

    # ──────────────────────────────────────────────────────────────────
    # 公开接口：精准 Slice 命中（第②层）
    # ──────────────────────────────────────────────────────────────────

    def get_sample_slice_context(self, row: pd.Series) -> str:
        """
        在预建查找表中直接定位当前样本所在的交互格子，注入精准正类率。

        与 TF-IDF 检索（format_context）的区别
        ----------------------------------------
        TF-IDF 返回的是含多个格子统计的文本段落，LLM 需自行判断
        "我这条样本属于哪个格子"，存在理解噪声。
        精准命中直接查表，告知 LLM "你的样本在 高价×近程 格子，
        该格子历史正类率为 7.8%"，消除了定位步骤。

        遍历 rag_config 中声明的所有交互对。
        以下情况静默跳过：
          · 任一维度字段不存在或为 NaN；
          · 该格子在查找表中不存在（样本数不足 min_n）。

        返回格式示例：
            [当前样本精准 Slice 命中（全局正类率 3.20%）]
              · price×pickup (high(>45) × short(<1km))：正类率 7.80%（↑144%，n=1,234）
        """
        if not self._slice_lookup:
            return ""

        global_rate = self._global_take_rate
        lines: list[str] = []

        for name_a, name_b in self._interaction_specs:
            a_lbl = self._get_dim_label(name_a, row)
            b_lbl = self._get_dim_label(name_b, row)
            if not a_lbl or not b_lbl:
                continue

            # 查找表键格式与 _build_interaction_slices 保持一致
            key   = (f"{name_a}×{name_b}", a_lbl, b_lbl)
            entry = self._slice_lookup.get(key)
            if entry is None:
                continue

            rate  = entry["rate"]
            n     = entry["n"]
            dev   = rate - global_rate
            rel   = abs(dev / global_rate) if global_rate > 0 else 0.0
            arrow = "↑" if dev >= 0 else "↓"
            lines.append(
                f"  · {name_a}×{name_b} ({a_lbl} × {b_lbl}): "
                f"positive rate {rate:.2%} ({arrow}{rel:.0%}, n={n:,})"
            )

        if not lines:
            return ""
        return (
            f"[Sample Slice Hit (global positive rate {global_rate:.2%})]\n"
            + "\n".join(lines)
        )

    # ──────────────────────────────────────────────────────────────────
    # 公开接口：分位数快照（第④层）
    # ──────────────────────────────────────────────────────────────────

    def get_sample_percentile_context(self, row: pd.Series) -> str:
        """
        计算当前样本各关键特征在训练集中的百分位排名，以 P 值格式返回。

        设计动机
        --------
        LLM 不记得训练集的绝对数值分布。看到 driver_price=40 时，
        无法判断这是高价还是低价。分位数快照提供无量纲的相对信号：
        P82 = "高于训练集 82% 的样本"，让模型直接基于历史分布判断大小。

        实现原理
        --------
        build() 时对每个关键特征存储训练集有效值的升序数组（_pct_arrays）。
        推理时：
            idx = np.searchsorted(arr, v, side='right')
            pct = int(round(idx / len(arr) * 100))
        时间复杂度 O(log N)，推理开销可忽略。

        返回格式示例：
            [Sample Feature Percentile Snapshot (relative to training set)]
            Price=P82 | Pickup dist.=P11 | Shift accept rate=P38
            (Higher P = larger than more training samples; P82 = larger than 82%)
        """
        if not self._pct_arrays:
            return ""

        parts: list[str] = []
        for kf in self._key_features:
            col     = kf["field"]
            display = kf.get("display", col)
            arr = self._pct_arrays.get(col)
            if arr is None or len(arr) == 0 or col not in row.index:
                continue
            val = float(row[col])
            if np.isnan(val):
                continue
            # searchsorted side='right'：返回 val 在有序数组中的插入位置
            # 除以数组长度得到百分位（0–100），截断防止浮点越界
            idx = int(np.searchsorted(arr, val, side="right"))
            pct = max(0, min(100, int(round(idx / len(arr) * 100))))
            parts.append(f"{display}=P{pct}")

        if not parts:
            return ""
        return (
            "[Sample Feature Percentile Snapshot (relative to training set)]\n"
            + " | ".join(parts) + "\n"
            + "(Higher P = larger than more training samples; "
            "P82 = larger than 82% of training set)"
        )

    # ──────────────────────────────────────────────────────────────────
    # 公开接口：格式化输出
    # ──────────────────────────────────────────────────────────────────

    def format_always_include(self) -> str:
        """
        返回「始终包含层」格式化文本，每条预测都插入 Prompt。

        内容：整体正类率 + 类别不平衡比例 + 预测基准提示
              + 关键特征正/负类均值对比。
        """
        if not self._always_include:
            return ""
        parts = ["[Data Statistics Summary (training set, for reference)]"]
        parts.extend(self._always_include)
        return "\n\n".join(parts)

    def format_context(self, query: str, top_k: int = 3) -> str:
        """
        检索与 query 最相关的 top_k 条片段，格式化为 Prompt 段落（第③层）。

        检索规则：
          · 至少 _N_INTERACTION_MIN 条来自交互 slice 池（保底）；
          · 其余从单变量统计 + 领域知识池检索（仅相似度 > 0 的结果）；
          · 每条片段截断到 250 字符，防止 Prompt 过长。

        build_tfidf=False 时返回空字符串。
        """
        chunks = self.retrieve(query, top_k)
        if not chunks:
            return ""
        lines = ["[Relevant Background Knowledge] (for reference)"]
        for i, chunk in enumerate(chunks, 1):
            truncated = chunk[:250] + "..." if len(chunk) > 250 else chunk
            lines.append(f"{i}. {truncated}")
        return "\n".join(lines)

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """
        返回最多 top_k 条相关文本片段（按相似度降序）。

        分配算法（以 top_k=3 为例）：
          n_inter = min(_N_INTERACTION_MIN, 交互池大小, top_k) = 1
          n_pool  = top_k − n_inter = 2
          → 从单变量池取 2 条 + 从交互池取 1 条

        索引未构建（build_tfidf=False）时直接截取各池头部片段。
        """
        n_inter = min(self._N_INTERACTION_MIN, len(self._interaction_chunks), top_k)
        n_pool  = max(0, top_k - n_inter)

        # 索引未构建时的兜底逻辑
        if not self._is_built:
            return self._chunks[:n_pool] + self._interaction_chunks[:n_inter]

        n_pool_total  = len(self._chunks)
        n_inter_total = len(self._interaction_chunks)
        n_total       = n_pool_total + n_inter_total

        if self.retrieval_method == "embedding" and self._emb_retriever is not None:
            return self._retrieve_embedding(query, n_pool, n_inter, n_pool_total, n_total)
        return self._retrieve_tfidf(query, n_pool, n_inter, n_pool_total, n_total)

    def _retrieve_tfidf(
        self,
        query: str,
        n_pool: int,
        n_inter: int,
        n_pool_total: int,
        n_total: int,
    ) -> list[str]:
        """TF-IDF 后端：计算余弦相似度并返回 top 结果。"""
        if self._vectorizer is None or self._tfidf_matrix is None:
            return self._chunks[:n_pool] + self._interaction_chunks[:n_inter]

        q_vec = self._vectorizer.transform([query])

        # 单变量池：只取相似度 > 0 的结果（弱相关片段不注入）
        pool_result: list[str] = []
        if n_pool > 0 and n_pool_total > 0:
            sims    = cosine_similarity(q_vec, self._tfidf_matrix[:n_pool_total]).flatten()
            top_idx = sims.argsort()[::-1][:n_pool]
            pool_result = [self._chunks[i] for i in top_idx if sims[i] > 0]

        # 交互 slice 池：保底包含，即使相似度为 0 也取最相关的一条
        inter_result: list[str] = []
        if n_inter > 0 and self._interaction_chunks:
            n_it  = len(self._interaction_chunks)
            sims  = cosine_similarity(
                q_vec, self._tfidf_matrix[n_pool_total: n_pool_total + n_it]
            ).flatten()
            top_i = sims.argsort()[::-1][:n_inter]
            inter_result = [self._interaction_chunks[i] for i in top_i]

        return pool_result + inter_result

    def _retrieve_embedding(
        self,
        query: str,
        n_pool: int,
        n_inter: int,
        n_pool_total: int,
        n_total: int,
    ) -> list[str]:
        """Embedding 后端：通过预计算向量矩阵的余弦相似度检索。"""
        retriever = self._emb_retriever
        assert retriever is not None

        # 单变量池：只取相似度 > 0 的结果
        pool_result: list[str] = []
        if n_pool > 0 and n_pool_total > 0:
            idx_list = retriever.get_top_indices(
                query, row_start=0, row_end=n_pool_total,
                top_k=n_pool, require_positive=True,
            )
            pool_result = [self._chunks[i] for i in idx_list]

        # 交互 slice 池：保底取，相似度为 0 也纳入
        inter_result: list[str] = []
        if n_inter > 0 and self._interaction_chunks:
            n_it     = len(self._interaction_chunks)
            idx_list = retriever.get_top_indices(
                query,
                row_start=n_pool_total,
                row_end=n_pool_total + n_it,
                top_k=n_inter,
                require_positive=False,
            )
            # 将绝对矩阵索引转换为 _interaction_chunks 的相对索引
            inter_result = [
                self._interaction_chunks[i - n_pool_total] for i in idx_list
            ]

        return pool_result + inter_result

    # ──────────────────────────────────────────────────────────────────
    # 知识池管理 + 索引重建
    # ──────────────────────────────────────────────────────────────────

    def add_text(self, text: str) -> None:
        """向单变量检索池添加一条文本片段，同时标记索引需要重建。"""
        self._chunks.append(text.strip())
        self._is_built = False

    def add_texts(self, texts: list[str]) -> None:
        """批量添加文本片段到单变量检索池。"""
        for t in texts:
            self.add_text(t)

    def _rebuild_index(self) -> None:
        """
        在「单变量池 + 交互 slice 池」的拼接序列上构建检索索引。

        行布局规则（TF-IDF 矩阵与 Embedding 矩阵保持一致）：
          rows 0 … len(_chunks)−1         → _chunks（单变量 + 领域知识）
          rows len(_chunks) … total−1     → _interaction_chunks（交互 slice）

        Embedding 后端：若 sentence-transformers 不可用，
        自动降级为 TF-IDF 并打印警告。
        """
        all_chunks = self._chunks + self._interaction_chunks
        if not all_chunks:
            return

        if self.retrieval_method == "embedding":
            try:
                self._emb_retriever = EmbeddingRetriever(self.embedding_model)
                self._emb_retriever.build(all_chunks)
                self._is_built = True
                return
            except ImportError as e:
                print(
                    f"\n  [警告] Embedding 后端初始化失败，自动降级为 TF-IDF。\n"
                    f"  原因：{e}\n"
                )
                self.retrieval_method = "tfidf"

        # TF-IDF（默认或降级）
        self._vectorizer   = TfidfVectorizer(max_features=self.max_features)
        self._tfidf_matrix = self._vectorizer.fit_transform(all_chunks)
        self._is_built     = True

    # ──────────────────────────────────────────────────────────────────
    # 配置解析：分桶规格
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_bucket_specs(
        buckets_cfg: dict,
        df: pd.DataFrame,
    ) -> dict[str, _BucketSpec]:
        """
        解析 rag_config["buckets"]，构建 _BucketSpec 字典。

        支持两种分桶方法
        ----------------
        "quantile"（按训练集分位数切分）
            必要键：field, quantiles（如 [0.33, 0.66]），
                    label_format（模板列表，长度 = len(quantiles)+1）。
            模板变量：{q1} = quantiles[0] 对应的实际值，{q2} = quantiles[1]，……
            示例：["low(<{q1:.0f})", "mid({q1:.0f}-{q2:.0f})", "high(>{q2:.0f})"]

        "fixed"（按固定边界切分）
            必要键：field, edges（如 [0, 1000, 3000, "inf"]），
                    labels（字符串列表，长度 = len(edges)−1）。
            "inf" / "-inf" 字符串会被解析为 float("inf") / float("-inf")。

        错误处理
        --------
        · field 不在 df.columns → ValueError
        · labels 数量与分桶数不符 → ValueError
        · method 不是 "quantile" 或 "fixed" → ValueError
        """
        specs: dict[str, _BucketSpec] = {}

        for name, cfg in buckets_cfg.items():
            field  = cfg["field"]
            method = cfg.get("method", "quantile")

            # 字段存在性检查——严格报错，不静默跳过
            if field not in df.columns:
                raise ValueError(
                    f"[rag_config.buckets.{name}] 字段 '{field}' 不在 DataFrame 中。\n"
                    f"  可用列：{sorted(df.columns.tolist())}"
                )

            if method == "quantile":
                q_list = cfg["quantiles"]
                # 从训练集计算实际分位数值
                q_vals = [float(df[field].quantile(q)) for q in q_list]
                # 解析标签模板：{q1}=q_vals[0], {q2}=q_vals[1], ……
                fmt_kw = {f"q{i+1}": v for i, v in enumerate(q_vals)}
                labels = [tmpl.format(**fmt_kw) for tmpl in cfg["label_format"]]
                # inner_edges：分位数值本身（不含外侧 ±inf）
                inner_edges = np.array(q_vals, dtype=np.float64)

            elif method == "fixed":
                raw = cfg["edges"]

                def _parse_edge(e):
                    if e in ("inf", float("inf")):  return float("inf")
                    if e in ("-inf", float("-inf")): return float("-inf")
                    return float(e)

                parsed = [_parse_edge(e) for e in raw]
                labels = list(cfg["labels"])
                # inner_edges：去掉首尾边界，只保留内部分割点
                inner_edges = np.array(parsed[1:-1], dtype=np.float64)

            else:
                raise ValueError(
                    f"[rag_config.buckets.{name}] 未知 method '{method}'。"
                    f"请使用 'quantile' 或 'fixed'。"
                )

            # 标签数量校验：必须等于内部边界数 + 1
            expected = len(inner_edges) + 1
            if len(labels) != expected:
                raise ValueError(
                    f"[rag_config.buckets.{name}] 标签数量应为 {expected}"
                    f"（{len(inner_edges)} 个内部边界 + 1），实际为 {len(labels)}。"
                )

            specs[name] = _BucketSpec(
                field=field,
                inner_edges=inner_edges,
                labels=labels,
            )

        return specs

    # ──────────────────────────────────────────────────────────────────
    # 配置解析：类别规格
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_cat_specs(
        cats_cfg: dict,
        df: pd.DataFrame,
    ) -> dict[str, _CatSpec]:
        """
        解析 rag_config["categoricals"]，构建 _CatSpec 字典。

        三种方法分别验证其所需列：
          "direct"   → 检查 field 是否存在
          "one_hot"  → 检查 columns 列表中所有列是否存在
          "cyclical" → 检查 sin_col 和 cos_col 是否存在

        任何所需列不存在 → ValueError。
        """
        specs: dict[str, _CatSpec] = {}

        for name, cfg in cats_cfg.items():
            method = cfg["method"]

            if method == "direct":
                field = cfg["field"]
                if field not in df.columns:
                    raise ValueError(
                        f"[rag_config.categoricals.{name}] 字段 '{field}' 不在 DataFrame 中。\n"
                        f"  可用列：{sorted(df.columns.tolist())}"
                    )
                specs[name] = _CatSpec(
                    method="direct",
                    direct_field=field,
                    # 统一使用字符串键，兼容 0/0.0/1/1.0 等不同格式
                    direct_value_map={str(k): v for k, v in cfg["value_map"].items()},
                )

            elif method == "one_hot":
                columns = cfg["columns"]
                labels  = cfg["labels"]
                missing = [c for c in columns if c not in df.columns]
                if missing:
                    raise ValueError(
                        f"[rag_config.categoricals.{name}] one_hot 列不在 DataFrame 中：{missing}\n"
                        f"  可用列：{sorted(df.columns.tolist())}"
                    )
                specs[name] = _CatSpec(
                    method="one_hot",
                    onehot_columns=columns,
                    onehot_labels=labels,
                )

            elif method == "cyclical":
                sin_col = cfg["sin_col"]
                cos_col = cfg["cos_col"]
                for col in (sin_col, cos_col):
                    if col not in df.columns:
                        raise ValueError(
                            f"[rag_config.categoricals.{name}] cyclical 列 '{col}' 不在 DataFrame 中。\n"
                            f"  可用列：{sorted(df.columns.tolist())}"
                        )
                # 验证并解析 bins：每条必须是 [lo, hi, 标签]
                parsed_bins = []
                for entry in cfg["bins"]:
                    if len(entry) != 3:
                        raise ValueError(
                            f"[rag_config.categoricals.{name}] bins 中每条必须为 [lo, hi, label]，"
                            f"实际收到：{entry}"
                        )
                    parsed_bins.append((int(entry[0]), int(entry[1]), str(entry[2])))
                specs[name] = _CatSpec(
                    method="cyclical",
                    cyc_sin_col=sin_col,
                    cyc_cos_col=cos_col,
                    cyc_modulus=float(cfg["modulus"]),
                    cyc_bins=parsed_bins,
                )

            else:
                raise ValueError(
                    f"[rag_config.categoricals.{name}] 未知 method '{method}'。"
                    f"请使用 'direct'、'one_hot' 或 'cyclical'。"
                )

        return specs

    # ──────────────────────────────────────────────────────────────────
    # 配置解析：交互规格
    # ──────────────────────────────────────────────────────────────────

    def _parse_interaction_specs(
        self,
        interactions_cfg: list,
    ) -> list[tuple[str, str]]:
        """
        解析 rag_config["interactions"]，返回 (name_a, name_b) 元组列表。

        JSON 中每条应为两元素数组，例如：["price", "pickup"]。
        两个名称必须已在 buckets 或 categoricals 中定义，否则报错。
        """
        known = set(self._bucket_specs) | set(self._cat_specs)
        specs: list[tuple[str, str]] = []

        for entry in interactions_cfg:
            if len(entry) != 2:
                raise ValueError(
                    f"[rag_config.interactions] 每条必须为 [name_a, name_b]，收到：{entry}"
                )
            a, b = str(entry[0]), str(entry[1])
            for dim in (a, b):
                if dim not in known:
                    raise ValueError(
                        f"[rag_config.interactions] 维度 '{dim}' 未在 buckets 或 categoricals 中定义。\n"
                        f"  已知维度：{sorted(known)}"
                    )
            specs.append((a, b))

        return specs

    # ──────────────────────────────────────────────────────────────────
    # 通用维度 API：单样本版本
    # ──────────────────────────────────────────────────────────────────

    def _get_dim_label(self, name: str, row: pd.Series) -> str:
        """
        返回维度 `name` 在单条样本中的字符串标签。

        自动分派到 _get_bucket_label 或 _get_cat_label，
        取决于 `name` 在 _bucket_specs 还是 _cat_specs 中。
        维度未知或字段不存在/为 NaN 时返回空字符串。
        """
        if name in self._bucket_specs:
            return self._get_bucket_label(name, row)
        if name in self._cat_specs:
            return self._get_cat_label(name, row)
        return ""

    def _get_bucket_label(self, name: str, row: pd.Series) -> str:
        """
        将 row[spec.field] 的数值映射为维度 `name` 的分桶标签。

        使用 np.digitize(v, inner_edges, right=True) 实现 (lo, hi] 分桶语义，
        与 pandas pd.cut 默认行为一致：
          right=True → bins[i-1] < v ≤ bins[i]
          返回 0 → 第一个标签；返回 n−1 → 最后一个标签。
        """
        spec = self._bucket_specs[name]
        if spec.field not in row.index:
            return ""
        val = row[spec.field]
        if pd.isna(val):
            return ""
        idx = int(np.digitize(float(val), spec.inner_edges, right=True))
        idx = max(0, min(idx, len(spec.labels) - 1))
        return spec.labels[idx]

    def _get_cat_label(self, name: str, row: pd.Series) -> str:
        """
        从单条样本行派生维度 `name` 的类别标签。

        处理三种方法（direct / one_hot / cyclical）。
        所需列不存在或值为 NaN 时返回空字符串。
        """
        spec = self._cat_specs[name]

        if spec.method == "direct":
            if spec.direct_field not in row.index:
                return ""
            raw = row[spec.direct_field]
            if pd.isna(raw):
                return ""
            # 将 0.0/1.0 等浮点格式统一转为整数字符串键
            key = str(int(float(raw)))
            return spec.direct_value_map.get(key, "")

        elif spec.method == "one_hot":
            # 返回第一个值为 1 的列对应的标签
            for col, label in zip(spec.onehot_columns, spec.onehot_labels):
                if col in row.index and float(row[col]) == 1.0:
                    return label
            return ""

        elif spec.method == "cyclical":
            if spec.cyc_sin_col not in row.index or spec.cyc_cos_col not in row.index:
                return ""
            sv = row[spec.cyc_sin_col]
            cv = row[spec.cyc_cos_col]
            if pd.isna(sv) or pd.isna(cv):
                return ""
            # arctan2 反算角度 → 缩放到 [0, modulus) → 区间匹配
            angle = np.arctan2(float(sv), float(cv))
            val   = int(round(angle / (2 * np.pi) * spec.cyc_modulus)) % int(spec.cyc_modulus)
            for lo, hi, label in spec.cyc_bins:
                if lo <= val < hi:
                    return label
            return ""

        return ""

    # ──────────────────────────────────────────────────────────────────
    # 通用维度 API：批量版本（DataFrame 整列）
    # ──────────────────────────────────────────────────────────────────

    def _assign_dim_col(self, df: pd.DataFrame, name: str) -> pd.Series:
        """
        为 df 中每行返回维度 `name` 的标签 Series。
        自动分派到 _assign_bucket_col 或 _assign_cat_col。
        缺失/NaN 值对应 None 条目。
        """
        if name in self._bucket_specs:
            return self._assign_bucket_col(df, name)
        if name in self._cat_specs:
            return self._assign_cat_col(df, name)
        return pd.Series([None] * len(df), index=df.index)

    def _assign_bucket_col(self, df: pd.DataFrame, name: str) -> pd.Series:
        """
        _get_bucket_label 的向量化版本，一次处理整列。

        使用 np.digitize 对整列数组操作，效率优于逐行调用。
        源列中的 NaN 值在结果 Series 中对应 None。
        """
        spec     = self._bucket_specs[name]
        if spec.field not in df.columns:
            return pd.Series([None] * len(df), index=df.index)

        vals     = df[spec.field].values.astype(float)
        n_labels = len(spec.labels)
        indices  = np.digitize(vals, spec.inner_edges, right=True)

        result = [
            spec.labels[max(0, min(int(i), n_labels - 1))] if not np.isnan(v) else None
            for i, v in zip(indices, vals)
        ]
        return pd.Series(result, index=df.index, dtype=object)

    def _assign_cat_col(self, df: pd.DataFrame, name: str) -> pd.Series:
        """
        _get_cat_label 的向量化版本，一次处理整列。

        "direct"   — 通过 pandas .map() 映射，效率最高。
        "one_hot"  — 逐列遍历，对值为 1 的行赋予对应标签；
                     后来的列会覆盖前面的列（理论上不应出现多列同时为 1）。
        "cyclical" — 向量化 arctan2 + 整数取模 + 区间循环匹配。
        """
        spec = self._cat_specs[name]

        if spec.method == "direct":
            if spec.direct_field not in df.columns:
                return pd.Series([None] * len(df), index=df.index)
            # 先转为整数字符串键，再做字典映射
            keys = df[spec.direct_field].apply(
                lambda v: str(int(float(v))) if not pd.isna(v) else None
            )
            return keys.map(spec.direct_value_map)

        elif spec.method == "one_hot":
            result = pd.Series([None] * len(df), index=df.index, dtype=object)
            for col, label in zip(spec.onehot_columns, spec.onehot_labels):
                if col in df.columns:
                    result[df[col] == 1] = label
            return result

        elif spec.method == "cyclical":
            sc, cc = spec.cyc_sin_col, spec.cyc_cos_col
            if sc not in df.columns or cc not in df.columns:
                return pd.Series([None] * len(df), index=df.index)
            angles     = np.arctan2(df[sc].values, df[cc].values)
            mod        = int(spec.cyc_modulus)
            int_vals   = (np.round(angles / (2 * np.pi) * mod) % mod).astype(int)
            labels_out = []
            for v in int_vals:
                lbl = None
                for lo, hi, label in spec.cyc_bins:
                    if lo <= v < hi:
                        lbl = label
                        break
                labels_out.append(lbl)
            return pd.Series(labels_out, index=df.index, dtype=object)

        return pd.Series([None] * len(df), index=df.index)

    # ──────────────────────────────────────────────────────────────────
    # 交互 Slice 构建
    # ──────────────────────────────────────────────────────────────────

    def _build_interaction_slices(
        self,
        df: pd.DataFrame,
        target_col: str,
    ) -> tuple[list[str], dict[tuple[str, str, str], dict]]:
        """
        计算 rag_config["interactions"] 中每对维度的交叉正类率。

        对每对 (a, b)：
          1. 为 a 和 b 分别生成标签列 _dim_a / _dim_b。
          2. 按 (_dim_a, _dim_b) 分组计算正类率和样本数。
          3. 将所有 n ≥ min_n 的格子存入精准查找表（不限显著性）。
          4. 将通过显著性筛选的格子格式化为文本 chunk（最多 8 行，
             按绝对偏差降序排列）。

        显著性阈值
        ----------
        min_n   = max(50, 训练集 0.3%)
                  防止极少样本格子（个位数记录）产生噪声统计。
        min_dev = 0.005（0.5 个百分点绝对偏差）
                  过滤接近全局基线的格子，只保留有信息量的格子。

        返回值
        ------
        (chunks, lookup)
          chunks : 格式化文本列表，加入检索池。
          lookup : {(交互键, a标签, b标签): {rate, n}}，用于 O(1) 精准命中。
        """
        global_rate = self._global_take_rate
        min_n       = max(50, int(len(df) * 0.003))
        min_dev     = 0.005

        df = df.copy()

        # 一次性为所有维度生成标签列，后续交互直接复用
        for name in list(self._bucket_specs) + list(self._cat_specs):
            df[f"_dim_{name}"] = self._assign_dim_col(df, name)

        chunks: list[str] = []
        lookup: dict[tuple[str, str, str], dict] = {}

        for name_a, name_b in self._interaction_specs:
            col_a = f"_dim_{name_a}"
            col_b = f"_dim_{name_b}"

            # 若任一维度列全为 NaN（字段缺失），跳过该交互
            if col_a not in df.columns or col_b not in df.columns:
                continue
            if not df[col_a].notna().any() or not df[col_b].notna().any():
                continue

            # 交互键：在查找表和格式化文本中保持一致
            interaction_key = f"{name_a}×{name_b}"
            title = (
                f"{name_a.replace('_', ' ').title()} × "
                f"{name_b.replace('_', ' ').title()} interaction (training set)"
            )

            chunk, grp_lookup = self._fmt_interaction_chunk(
                df=df,
                col_a=col_a,
                col_b=col_b,
                target_col=target_col,
                global_rate=global_rate,
                min_n=min_n,
                min_dev=min_dev,
                title=title,
                col_a_name=name_a,
                col_b_name=name_b,
                interaction_key=interaction_key,
            )
            if chunk:
                chunks.append(chunk)
            lookup.update(grp_lookup)

        return chunks, lookup

    @staticmethod
    def _fmt_interaction_chunk(
        df: pd.DataFrame,
        col_a: str,
        col_b: str,
        target_col: str,
        global_rate: float,
        min_n: int,
        min_dev: float,
        title: str,
        col_a_name: str,
        col_b_name: str,
        interaction_key: str,
    ) -> tuple[str, dict[tuple[str, str, str], dict]]:
        """
        对 col_a × col_b 的每个 (a, b) 组合计算正类率，
        同时返回「格式化文本 chunk」和「原始查找表条目」。

        格式化文本（chunk，用于检索池）
        --------------------------------
        · 只含同时满足 n ≥ min_n AND |偏差| ≥ min_dev 的"显著"格子。
        · 按绝对偏差降序排列，最多取 8 条（控制 chunk 长度）。
        · 无显著格子时返回空字符串，但查找表条目仍然返回。

        查找表条目（用于精准命中）
        --------------------------
        · 包含所有 n ≥ min_n 的格子（不限显著性）。
        · 键：(interaction_key, str(a标签), str(b标签))
        · 值：{"rate": float, "n": int}
        · interaction_key 必须与 get_sample_slice_context 中的完全一致
          （均由 f"{name_a}×{name_b}" 派生，在两处保持一致）。
        """
        # 聚合：计算每个 (col_a, col_b) 组合的均值和样本数
        grp = (
            df.groupby([col_a, col_b], observed=True)[target_col]
            .agg(["mean", "count"])
            .reset_index()
        )
        grp.columns = [col_a, col_b, "rate", "n"]
        grp = grp.dropna(subset=["rate"])

        # 构建查找表：所有样本数足够的格子
        entries: dict[tuple[str, str, str], dict] = {}
        for _, r in grp.iterrows():
            if int(r["n"]) >= min_n:
                key = (interaction_key, str(r[col_a]), str(r[col_b]))
                entries[key] = {"rate": float(r["rate"]), "n": int(r["n"])}

        # 筛选显著格子（同时满足样本数 + 偏差阈值）
        sig = grp[
            (grp["n"] >= min_n) &
            ((grp["rate"] - global_rate).abs() >= min_dev)
        ].copy()

        if sig.empty:
            # 无显著格子：不产生文本 chunk，但查找表条目仍然返回
            return "", entries

        # 按绝对偏差降序排列，取前 8 条
        sig["abs_dev"] = (sig["rate"] - global_rate).abs()
        sig = sig.sort_values("abs_dev", ascending=False).head(8)

        lines = [f"{title} (global positive rate {global_rate:.2%}):"]
        for _, r in sig.iterrows():
            rate  = float(r["rate"])
            n     = int(r["n"])
            dev   = rate - global_rate
            rel   = dev / global_rate if global_rate > 0 else 0.0
            arrow = "↑" if dev > 0 else "↓"
            lines.append(
                f"  {col_a_name}={r[col_a]} × {col_b_name}={r[col_b]}: "
                f"positive rate {rate:.2%} ({arrow}{abs(rel):.0%}, n={n:,})"
            )

        return "\n".join(lines), entries

    # ──────────────────────────────────────────────────────────────────
    # 单变量统计提取
    # ──────────────────────────────────────────────────────────────────

    def _extract_statistics(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        field_desc: dict[str, str],
        labels: dict[str, str],
    ) -> tuple[list[str], list[str]]:
        """
        从训练集提取单变量统计信息，分两层返回。

        返回值
        ------
        (always_include, pool_chunks)

        始终包含层（always_include）：
          · 整体正类率 + 类别不平衡比例 + 预测基准提示。
          · 关键特征正/负类均值对比（字段来自 rag_config["key_features"]，
            不再硬编码列名）。

        按需检索层（pool_chunks）：
          A. 每个类别维度（categoricals）各值对应的正类率。
          B. 每个分桶维度（buckets）各桶对应的正类率。
          C. 其余数值特征的正/负类均值对比（最多 4 个，
             使用 field_desc 提供显示名称）。
        """
        always: list[str] = []
        pool:   list[str] = []
        _lbl     = labels or {}
        pos_lbl  = _lbl.get("positive",    "positive class")
        neg_lbl  = _lbl.get("negative",    "negative class")
        rec_unit = _lbl.get("record_unit", "sample")

        total     = len(df)
        n_pos     = int(df[target_col].sum())
        n_neg     = total - n_pos
        take_rate = n_pos / total if total > 0 else 0.0
        ratio     = int(round(n_neg / max(n_pos, 1)))

        # ── 始终包含 1：整体正类率 + 不平衡提示 ──────────────────────
        always.append(
            f"Training set: {total:,} {rec_unit}s, overall {pos_lbl} rate {take_rate:.2%}"
            f" ({pos_lbl}: {n_pos:,}, {neg_lbl}: {n_neg:,}, "
            f"{neg_lbl}/{pos_lbl} ratio ≈ {ratio}:1). "
            f"Use '{neg_lbl}' as the default baseline; only raise the probability "
            f"when features show a clear {pos_lbl} signal."
        )

        # ── 始终包含 2：关键特征均值对比 ──────────────────────────────
        # 字段列表和显示名称来自 rag_config["key_features"]，无硬编码。
        comparisons: list[str] = []
        for kf in self._key_features:
            col     = kf["field"]
            display = kf.get("display", col)
            if col not in df.columns:
                continue
            grp = df.groupby(target_col)[col].mean()
            if 0 not in grp.index or 1 not in grp.index:
                continue
            t_mean, f_mean = grp[1], grp[0]
            if pd.notna(t_mean) and pd.notna(f_mean):
                comparisons.append(
                    f"  · {display}: {pos_lbl} mean {t_mean:.3f}, "
                    f"{neg_lbl} mean {f_mean:.3f}"
                )
        if comparisons:
            always.append(
                f"Key feature means ({pos_lbl} vs {neg_lbl}, training set):\n"
                + "\n".join(comparisons)
            )

        # ── 检索池 A：各类别维度的正类率分布 ─────────────────────────
        # 遍历所有声明的类别维度（categoricals），计算每个标签值的正类率。
        for cat_name in self._cat_specs:
            col_labels = self._assign_cat_col(df, cat_name)
            if col_labels.isna().all():
                continue
            tmp = df[[target_col]].copy()
            tmp["_cat"] = col_labels
            tmp = tmp.dropna(subset=["_cat"])
            if tmp.empty:
                continue
            rates = tmp.groupby("_cat")[target_col].agg(["mean", "count"])
            rate_strs = [
                f"  {idx}: {row['mean']:.2%} (n={int(row['count']):,})"
                for idx, row in rates.iterrows()
            ]
            if rate_strs:
                pool.append(
                    f"Positive rate by {cat_name} (training set):\n"
                    + "\n".join(rate_strs)
                )

        # ── 检索池 B：各分桶维度的正类率分布 ─────────────────────────
        # 遍历所有声明的分桶维度（buckets），按标签顺序（从低到高）输出正类率。
        for bucket_name, spec in self._bucket_specs.items():
            col_labels = self._assign_bucket_col(df, bucket_name)
            if col_labels.isna().all():
                continue
            tmp = df[[target_col]].copy()
            tmp["_bkt"] = col_labels
            tmp = tmp.dropna(subset=["_bkt"])
            if tmp.empty:
                continue
            rates = tmp.groupby("_bkt")[target_col].mean()
            # 按 spec.labels 声明顺序输出，保证低→高的直观呈现
            rate_strs = [
                f"  {lbl}: {rates[lbl]:.2%}"
                for lbl in spec.labels
                if lbl in rates.index and pd.notna(rates[lbl])
            ]
            if rate_strs:
                pool.append(
                    f"Positive rate by {bucket_name} (training set):\n"
                    + "\n".join(rate_strs)
                )

        # ── 检索池 C：其余数值特征均值对比（最多 4 个）────────────────
        # 排除已被 key_features / buckets / categoricals 覆盖的字段，
        # 对剩余数值列计算正/负类均值差异，作为补充统计。
        used_fields: set[str] = {kf["field"] for kf in self._key_features}
        for s in self._bucket_specs.values():
            used_fields.add(s.field)
        for cs in self._cat_specs.values():
            if cs.direct_field:   used_fields.add(cs.direct_field)
            if cs.onehot_columns: used_fields.update(cs.onehot_columns)
            if cs.cyc_sin_col:    used_fields.add(cs.cyc_sin_col)
            if cs.cyc_cos_col:    used_fields.add(cs.cyc_cos_col)

        remaining = [
            c for c in feature_cols
            if c in df.columns
            and c not in used_fields
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        count = 0
        for col in remaining:
            if count >= 4:
                break
            grp = df.groupby(target_col)[col].mean()
            if 0 not in grp.index or 1 not in grp.index:
                continue
            t_mean, f_mean = grp[1], grp[0]
            if pd.notna(t_mean) and pd.notna(f_mean) and f_mean != 0:
                ratio_val = t_mean / f_mean
                direction = "higher" if ratio_val > 1 else "lower"
                pool.append(
                    f"{field_desc.get(col, col)}: "
                    f"{pos_lbl} mean {t_mean:.3f}, {neg_lbl} mean {f_mean:.3f} "
                    f"({pos_lbl} is {direction} by {abs(ratio_val - 1):.1%})."
                )
                count += 1

        return always, pool

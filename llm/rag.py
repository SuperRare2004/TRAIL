"""Implementation details are documented by the public API and repository guide."""


from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================

# ============================================================

class EmbeddingRetriever:
    """Implementation details are documented by the public API and repository guide."""

    DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name  = model_name
        self._model      = None
        self._embeddings: Optional[np.ndarray] = None
        self._is_built   = False

    def _ensure_model(self) -> None:
        """Implementation details are documented by the public API and repository guide."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "The embedding backend requires sentence-transformers.\n"
                "Install with:pip install sentence-transformers\n"
                f"Original error:{e}"
            ) from e
        print(f"  [EmbeddingRetriever] Loading model: {self.model_name}")
        self._model = SentenceTransformer(self.model_name)
        print("  [EmbeddingRetriever] Model loaded")

    def build(self, texts: list[str]) -> None:
        """Implementation details are documented by the public API and repository guide."""

        if not texts:
            return
        self._ensure_model()
        print(f"  [EmbeddingRetriever] Encoding {len(texts)} text chunks...")
        embs = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )
        self._embeddings = embs.astype(np.float32)
        self._is_built   = True
        print(f"  [EmbeddingRetriever] Encoding complete; vector dimension = {embs.shape[1]}")

    def get_top_indices(
        self,
        query: str,
        row_start: int,
        row_end: int,
        top_k: int,
        require_positive: bool = False,
    ) -> list[int]:
        """Implementation details are documented by the public API and repository guide."""

        if not self._is_built or self._embeddings is None:

            return list(range(row_start, min(row_start + top_k, row_end)))

        self._ensure_model()
        q_emb = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        sub  = self._embeddings[row_start:row_end]
        sims = (sub @ q_emb.T).flatten()

        order = sims.argsort()[::-1][:top_k]
        if require_positive:
            order = [i for i in order if sims[i] > 0]

        return [int(i) + row_start for i in order]


# ============================================================

# ============================================================

@dataclass
class _BucketSpec:
    """Implementation details are documented by the public API and repository guide."""

    field:       str
    inner_edges: np.ndarray
    labels:      list[str]


@dataclass
class _CatSpec:
    """Implementation details are documented by the public API and repository guide."""

    method: str                                  # "direct" | "one_hot" | "cyclical"

    direct_field:     Optional[str]       = None
    direct_value_map: Optional[dict]      = None

    onehot_columns: Optional[list[str]]   = None
    onehot_labels:  Optional[list[str]]   = None

    cyc_sin_col:  Optional[str]           = None
    cyc_cos_col:  Optional[str]           = None
    cyc_modulus:  Optional[float]         = None
    cyc_bins:     Optional[list]          = None


# ============================================================

# ============================================================

class KnowledgeBase:
    """Implementation details are documented by the public API and repository guide."""

    _N_INTERACTION_MIN: int = 1

    def __init__(
        self,
        max_features: int = 500,
        retrieval_method: str = "tfidf",
        embedding_model: str = EmbeddingRetriever.DEFAULT_MODEL,
    ):
        """Implementation details are documented by the public API and repository guide."""

        if retrieval_method not in ("tfidf", "embedding"):
            raise ValueError(
                f"retrieval_method must be 'tfidf' or 'embedding'; received: {retrieval_method!r}"
            )
        self.max_features     = max_features
        self.retrieval_method = retrieval_method
        self.embedding_model  = embedding_model

        self._chunks: list[str] = []
        self._interaction_chunks: list[str] = []
        self._always_include: list[str] = []

        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None

        self._emb_retriever: Optional[EmbeddingRetriever] = None

        self._is_built = False

        self._global_take_rate: float = 0.05

        self._slice_lookup: dict[tuple[str, str, str], dict] = {}

        self._pct_arrays: dict[str, np.ndarray] = {}

        self._bucket_specs: dict[str, _BucketSpec] = {}
        self._cat_specs: dict[str, _CatSpec] = {}
        self._interaction_specs: list[tuple[str, str]] = []
        self._key_features: list[dict] = []                  # [{field, display}, ...]

    # ──────────────────────────────────────────────────────────────────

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
        """Implementation details are documented by the public API and repository guide."""

        print("\n[RAG] Building knowledge base...")
        df = df.copy()

        for key in ("key_features", "buckets", "categoricals", "interactions"):
            if key not in rag_config:
                raise KeyError(
                    f"[rag_config] rag.json is missing required key '{key}'. "
                    f"Add it under the rag_config node."
                )

        self._key_features      = rag_config["key_features"]
        self._bucket_specs      = self._build_bucket_specs(rag_config["buckets"], df)
        self._cat_specs         = self._build_cat_specs(rag_config["categoricals"], df)
        self._interaction_specs = self._parse_interaction_specs(
            rag_config["interactions"]
        )

        self._global_take_rate = float(df[target_col].mean()) if len(df) > 0 else 0.05

        always_stats, pool_stats = self._extract_statistics(
            df, feature_cols, target_col, field_descriptions, labels
        )
        self._always_include = always_stats
        print(f"  Always-included layer: {len(always_stats)} statistical summaries")

        self._chunks = []
        self.add_texts(domain_knowledge)
        self.add_texts(pool_stats)
        if feature_insight:
            self.add_text(feature_insight)
        print(
            f"  Univariate retrieval pool: {len(domain_knowledge)} knowledge chunks"
            f" + {len(pool_stats)} statistical chunks"
        )

        self._interaction_chunks, self._slice_lookup = self._build_interaction_slices(
            df, target_col
        )
        print(
            f"  Interaction-slice pool: {len(self._interaction_chunks)} dimension pairs, "
            f"exact lookup table contains {len(self._slice_lookup)} cells"
        )

        self._pct_arrays = {}
        for kf in self._key_features:
            col = kf["field"]
            if col in df.columns:
                vals = df[col].dropna().values
                if len(vals) > 0:
                    self._pct_arrays[col] = np.sort(vals.astype(np.float64))
        print(f"  Percentile snapshot: built sorted arrays for {len(self._pct_arrays)} features")

        if build_tfidf and (self._chunks or self._interaction_chunks):
            self._rebuild_index()
            total   = len(self._chunks) + len(self._interaction_chunks)
            backend = (
                f"TF-IDF（max_features={self.max_features}）"
                if self.retrieval_method == "tfidf"
                else f"Embedding（model={self.embedding_model}）"
            )
            print(f"  {backend} index built with {total} chunks")
        else:
            print("  Skipping retrieval index (build_tfidf=False)")

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    def build_retrieval_query(self, row: pd.Series) -> str:
        """Implementation details are documented by the public API and repository guide."""

        parts: list[str] = []

        for name in self._bucket_specs:
            lbl = self._get_bucket_label(name, row)
            if lbl:
                parts.append(f"{name}={lbl}")

        for name in self._cat_specs:
            lbl = self._get_cat_label(name, row)
            if lbl:
                parts.append(f"{name}={lbl}")

        return " | ".join(parts) if parts else "prediction"

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    def get_sample_slice_context(self, row: pd.Series) -> str:
        """Implementation details are documented by the public API and repository guide."""

        if not self._slice_lookup:
            return ""

        global_rate = self._global_take_rate
        lines: list[str] = []

        for name_a, name_b in self._interaction_specs:
            a_lbl = self._get_dim_label(name_a, row)
            b_lbl = self._get_dim_label(name_b, row)
            if not a_lbl or not b_lbl:
                continue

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

    # ──────────────────────────────────────────────────────────────────

    def get_sample_percentile_context(self, row: pd.Series) -> str:
        """Implementation details are documented by the public API and repository guide."""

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

    # ──────────────────────────────────────────────────────────────────

    def format_always_include(self) -> str:
        """Implementation details are documented by the public API and repository guide."""

        if not self._always_include:
            return ""
        parts = ["[Data Statistics Summary (training set, for reference)]"]
        parts.extend(self._always_include)
        return "\n\n".join(parts)

    def format_context(self, query: str, top_k: int = 3) -> str:
        """Implementation details are documented by the public API and repository guide."""

        chunks = self.retrieve(query, top_k)
        if not chunks:
            return ""
        lines = ["[Relevant Background Knowledge] (for reference)"]
        for i, chunk in enumerate(chunks, 1):
            truncated = chunk[:250] + "..." if len(chunk) > 250 else chunk
            lines.append(f"{i}. {truncated}")
        return "\n".join(lines)

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """Implementation details are documented by the public API and repository guide."""

        n_inter = min(self._N_INTERACTION_MIN, len(self._interaction_chunks), top_k)
        n_pool  = max(0, top_k - n_inter)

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
        """Implementation details are documented by the public API and repository guide."""
        if self._vectorizer is None or self._tfidf_matrix is None:
            return self._chunks[:n_pool] + self._interaction_chunks[:n_inter]

        q_vec = self._vectorizer.transform([query])

        pool_result: list[str] = []
        if n_pool > 0 and n_pool_total > 0:
            sims    = cosine_similarity(q_vec, self._tfidf_matrix[:n_pool_total]).flatten()
            top_idx = sims.argsort()[::-1][:n_pool]
            pool_result = [self._chunks[i] for i in top_idx if sims[i] > 0]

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
        """Implementation details are documented by the public API and repository guide."""
        retriever = self._emb_retriever
        assert retriever is not None

        pool_result: list[str] = []
        if n_pool > 0 and n_pool_total > 0:
            idx_list = retriever.get_top_indices(
                query, row_start=0, row_end=n_pool_total,
                top_k=n_pool, require_positive=True,
            )
            pool_result = [self._chunks[i] for i in idx_list]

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

            inter_result = [
                self._interaction_chunks[i - n_pool_total] for i in idx_list
            ]

        return pool_result + inter_result

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    def add_text(self, text: str) -> None:
        """Implementation details are documented by the public API and repository guide."""
        self._chunks.append(text.strip())
        self._is_built = False

    def add_texts(self, texts: list[str]) -> None:
        """Implementation details are documented by the public API and repository guide."""
        for t in texts:
            self.add_text(t)

    def _rebuild_index(self) -> None:
        """Implementation details are documented by the public API and repository guide."""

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
                    f"\n  [Warning] Embedding backend initialization failed; falling back to TF-IDF.\n"
                    f"  Reason: {e}\n"
                )
                self.retrieval_method = "tfidf"

        self._vectorizer   = TfidfVectorizer(max_features=self.max_features)
        self._tfidf_matrix = self._vectorizer.fit_transform(all_chunks)
        self._is_built     = True

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_bucket_specs(
        buckets_cfg: dict,
        df: pd.DataFrame,
    ) -> dict[str, _BucketSpec]:
        """Implementation details are documented by the public API and repository guide."""

        specs: dict[str, _BucketSpec] = {}

        for name, cfg in buckets_cfg.items():
            field  = cfg["field"]
            method = cfg.get("method", "quantile")

            if field not in df.columns:
                raise ValueError(
                    f"[rag_config.buckets.{name}] field '{field}' is not in the DataFrame.\n"
                    f"  Available columns: {sorted(df.columns.tolist())}"
                )

            if method == "quantile":
                q_list = cfg["quantiles"]

                q_vals = [float(df[field].quantile(q)) for q in q_list]

                fmt_kw = {f"q{i+1}": v for i, v in enumerate(q_vals)}
                labels = [tmpl.format(**fmt_kw) for tmpl in cfg["label_format"]]

                inner_edges = np.array(q_vals, dtype=np.float64)

            elif method == "fixed":
                raw = cfg["edges"]

                def _parse_edge(e):
                    if e in ("inf", float("inf")):  return float("inf")
                    if e in ("-inf", float("-inf")): return float("-inf")
                    return float(e)

                parsed = [_parse_edge(e) for e in raw]
                labels = list(cfg["labels"])

                inner_edges = np.array(parsed[1:-1], dtype=np.float64)

            else:
                raise ValueError(
                    f"[rag_config.buckets.{name}] unknown method '{method}'. "
                    f"Use 'quantile' or 'fixed'."
                )

            expected = len(inner_edges) + 1
            if len(labels) != expected:
                raise ValueError(
                    f"[rag_config.buckets.{name}] label count must be {expected}"
                    f"（{len(inner_edges)} internal boundaries + 1); received {len(labels)}。"
                )

            specs[name] = _BucketSpec(
                field=field,
                inner_edges=inner_edges,
                labels=labels,
            )

        return specs

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_cat_specs(
        cats_cfg: dict,
        df: pd.DataFrame,
    ) -> dict[str, _CatSpec]:
        """Implementation details are documented by the public API and repository guide."""

        specs: dict[str, _CatSpec] = {}

        for name, cfg in cats_cfg.items():
            method = cfg["method"]

            if method == "direct":
                field = cfg["field"]
                if field not in df.columns:
                    raise ValueError(
                        f"[rag_config.categoricals.{name}] field '{field}' is not in the DataFrame.\n"
                        f"  Available columns: {sorted(df.columns.tolist())}"
                    )
                specs[name] = _CatSpec(
                    method="direct",
                    direct_field=field,

                    direct_value_map={str(k): v for k, v in cfg["value_map"].items()},
                )

            elif method == "one_hot":
                columns = cfg["columns"]
                labels  = cfg["labels"]
                missing = [c for c in columns if c not in df.columns]
                if missing:
                    raise ValueError(
                        f"[rag_config.categoricals.{name}] one_hot columns are not in the DataFrame: {missing}\n"
                        f"  Available columns: {sorted(df.columns.tolist())}"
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
                            f"[rag_config.categoricals.{name}] cyclical column '{col}' is not in the DataFrame.\n"
                            f"  Available columns: {sorted(df.columns.tolist())}"
                        )

                parsed_bins = []
                for entry in cfg["bins"]:
                    if len(entry) != 3:
                        raise ValueError(
                            f"[rag_config.categoricals.{name}] each bins entry must be [lo, hi, label]; "
                            f"received: {entry}"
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
                    f"[rag_config.categoricals.{name}] unknown method '{method}'. "
                    f"Use 'direct', 'one_hot', or 'cyclical'."
                )

        return specs

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    def _parse_interaction_specs(
        self,
        interactions_cfg: list,
    ) -> list[tuple[str, str]]:
        """Implementation details are documented by the public API and repository guide."""

        known = set(self._bucket_specs) | set(self._cat_specs)
        specs: list[tuple[str, str]] = []

        for entry in interactions_cfg:
            if len(entry) != 2:
                raise ValueError(
                    f"[rag_config.interactions] each entry must be [name_a, name_b]; received: {entry}"
                )
            a, b = str(entry[0]), str(entry[1])
            for dim in (a, b):
                if dim not in known:
                    raise ValueError(
                        f"[rag_config.interactions] dimension '{dim}' is not defined in buckets or categoricals.\n"
                        f"  Known dimensions: {sorted(known)}"
                    )
            specs.append((a, b))

        return specs

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    def _get_dim_label(self, name: str, row: pd.Series) -> str:
        """Implementation details are documented by the public API and repository guide."""

        if name in self._bucket_specs:
            return self._get_bucket_label(name, row)
        if name in self._cat_specs:
            return self._get_cat_label(name, row)
        return ""

    def _get_bucket_label(self, name: str, row: pd.Series) -> str:
        """Implementation details are documented by the public API and repository guide."""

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
        """Implementation details are documented by the public API and repository guide."""

        spec = self._cat_specs[name]

        if spec.method == "direct":
            if spec.direct_field not in row.index:
                return ""
            raw = row[spec.direct_field]
            if pd.isna(raw):
                return ""

            key = str(int(float(raw)))
            return spec.direct_value_map.get(key, "")

        elif spec.method == "one_hot":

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

            angle = np.arctan2(float(sv), float(cv))
            val   = int(round(angle / (2 * np.pi) * spec.cyc_modulus)) % int(spec.cyc_modulus)
            for lo, hi, label in spec.cyc_bins:
                if lo <= val < hi:
                    return label
            return ""

        return ""

    # ──────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────

    def _assign_dim_col(self, df: pd.DataFrame, name: str) -> pd.Series:
        """Implementation details are documented by the public API and repository guide."""

        if name in self._bucket_specs:
            return self._assign_bucket_col(df, name)
        if name in self._cat_specs:
            return self._assign_cat_col(df, name)
        return pd.Series([None] * len(df), index=df.index)

    def _assign_bucket_col(self, df: pd.DataFrame, name: str) -> pd.Series:
        """Implementation details are documented by the public API and repository guide."""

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
        """Implementation details are documented by the public API and repository guide."""

        spec = self._cat_specs[name]

        if spec.method == "direct":
            if spec.direct_field not in df.columns:
                return pd.Series([None] * len(df), index=df.index)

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

    # ──────────────────────────────────────────────────────────────────

    def _build_interaction_slices(
        self,
        df: pd.DataFrame,
        target_col: str,
    ) -> tuple[list[str], dict[tuple[str, str, str], dict]]:
        """Implementation details are documented by the public API and repository guide."""

        global_rate = self._global_take_rate
        min_n       = max(50, int(len(df) * 0.003))
        min_dev     = 0.005

        df = df.copy()

        for name in list(self._bucket_specs) + list(self._cat_specs):
            df[f"_dim_{name}"] = self._assign_dim_col(df, name)

        chunks: list[str] = []
        lookup: dict[tuple[str, str, str], dict] = {}

        for name_a, name_b in self._interaction_specs:
            col_a = f"_dim_{name_a}"
            col_b = f"_dim_{name_b}"

            if col_a not in df.columns or col_b not in df.columns:
                continue
            if not df[col_a].notna().any() or not df[col_b].notna().any():
                continue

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
        """Implementation details are documented by the public API and repository guide."""

        grp = (
            df.groupby([col_a, col_b], observed=True)[target_col]
            .agg(["mean", "count"])
            .reset_index()
        )
        grp.columns = [col_a, col_b, "rate", "n"]
        grp = grp.dropna(subset=["rate"])

        entries: dict[tuple[str, str, str], dict] = {}
        for _, r in grp.iterrows():
            if int(r["n"]) >= min_n:
                key = (interaction_key, str(r[col_a]), str(r[col_b]))
                entries[key] = {"rate": float(r["rate"]), "n": int(r["n"])}

        sig = grp[
            (grp["n"] >= min_n) &
            ((grp["rate"] - global_rate).abs() >= min_dev)
        ].copy()

        if sig.empty:

            return "", entries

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

    # ──────────────────────────────────────────────────────────────────

    def _extract_statistics(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        field_desc: dict[str, str],
        labels: dict[str, str],
    ) -> tuple[list[str], list[str]]:
        """Implementation details are documented by the public API and repository guide."""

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

        always.append(
            f"Training set: {total:,} {rec_unit}s, overall {pos_lbl} rate {take_rate:.2%}"
            f" ({pos_lbl}: {n_pos:,}, {neg_lbl}: {n_neg:,}, "
            f"{neg_lbl}/{pos_lbl} ratio ≈ {ratio}:1). "
            f"Use '{neg_lbl}' as the default baseline; only raise the probability "
            f"when features show a clear {pos_lbl} signal."
        )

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

# llm 包：本地 LLM 推理客户端、特征构建技能、RAG 知识库
from .client import LocalLLMClient
from .feature_skill import FeatureSkill, FeatureProposal, recompute_prior_features
from .rag import KnowledgeBase

__all__ = ["LocalLLMClient", "FeatureSkill", "FeatureProposal", "recompute_prior_features", "KnowledgeBase"]

"""
RAG 层 —— HyDE 检索 + Self-Reflection 自纠错 + 自动知识沉淀
这是这个项目技术差异化的核心模块
"""
from .retriever import HyDERetriever
from .self_reflection import SelfReflectionLoop
from .knowledge_store import KnowledgeStore

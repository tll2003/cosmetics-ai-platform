"""
自动知识沉淀 —— 当用户确认答案正确后，自动写入向量库

这样知识库会随着使用越来越丰富，形成"越用越聪明"的正向循环。
"""

import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class KnowledgeStore:
    """知识沉淀管理器 —— 自动将高质量问答对写入向量库"""

    def __init__(self, retriever=None):
        self.retriever = retriever  # HyDERetriever 实例
        self.pending_queue = []     # 待确认的知识条目

    def queue_for_review(self, question: str, answer: str, confidence: float):
        """将问答对加入待确认队列"""
        entry = {
            "question": question,
            "answer": answer,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
        }
        self.pending_queue.append(entry)
        logger.info(f"知识待确认：confidence={confidence}, q={question[:50]}...")

    def auto_commit_if_confident(self, threshold: float = 8.0) -> int:
        """自动提交高置信度的知识（评分 >= threshold）"""
        committed = 0
        for entry in self.pending_queue[:]:
            if entry["confidence"] >= threshold:
                self._commit(entry)
                self.pending_queue.remove(entry)
                committed += 1
        if committed:
            logger.info(f"自动沉淀 {committed} 条高置信度知识")
        return committed

    def _commit(self, entry: dict):
        """将单个条目写入向量库"""
        if self.retriever is None:
            logger.warning("retriever 未初始化，跳过知识沉淀")
            return
        text = f"Q: {entry['question']}\nA: {entry['answer']}"
        self.retriever.add_document(
            text=text,
            metadata={
                "type": "qa_pair",
                "confidence": entry["confidence"],
                "timestamp": entry["timestamp"],
            },
            source="self_reflection",
        )

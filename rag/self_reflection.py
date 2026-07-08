"""
Self-Reflection 自纠错循环 —— 让 Agent 学会自我评估和修正

核心逻辑：
1. Agent 生成答案 → 自我评估（打分 1-10 + 指出不足）
2. 分数 < REFLECTION_THRESHOLD → 分析不足 → 重新生成
3. 最多回环 MAX_RETRY_ROUNDS 次
4. 每次回环的反思会注入下一轮的 Prompt

这就是"会自我进化的 RAG"——不是简单的查文档回答，而是
答案不对就自己找问题、自己修正、自己验证。
"""

import logging
from typing import Tuple, Optional
from langchain_openai import ChatOpenAI
from config import config

logger = logging.getLogger(__name__)


class SelfReflectionLoop:
    """Self-Reflection 循环 —— Agent 自己给自己的回答打分并修正"""

    REFLECTION_PROMPT = """你是一位严格的 QA 评审专家。请对以下 AI 生成的回答进行客观评估。

## 原始问题
{question}

## AI 生成回答
{answer}

## 评估标准
1. 准确性 (1-10)：回答的事实是否准确、有据可查
2. 完整性 (1-10)：是否覆盖了问题的所有方面
3. 实用性 (1-10)：对提问者是否有实际指导价值
4. 专业性 (1-10)：是否使用了正确的专业术语和行业知识

请按以下格式输出：
综合评分：X/10
主要不足：
- 不足1
- 不足2
改进建议：
- 建议1
- 建议2
是否需要重写：是/否"""

    REVISE_PROMPT = """## 原始问题
{question}

## 你之前的回答
{previous_answer}

## 评审意见
{reflection}

请根据评审意见重新生成一份更完善的回答。重点改进指出的不足。"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=0.2,  # 反思时需要更稳定的输出
        )

    def reflect(self, question: str, answer: str) -> dict:
        """评估答案质量，返回评分和反思意见"""
        prompt = self.REFLECTION_PROMPT.format(question=question, answer=answer)
        response = self.llm.invoke(prompt)
        content = response.content

        # 解析评估结果
        score = self._parse_score(content)
        needs_revision = score < config.REFLECTION_THRESHOLD or "是" in content.split("是否需要重写")[-1][:10] if "是否需要重写" in content else score < config.REFLECTION_THRESHOLD

        return {
            "raw_reflection": content,
            "score": score,
            "needs_revision": needs_revision,
        }

    def revise(self, question: str, previous_answer: str, reflection: str) -> str:
        """基于反思意见重新生成答案"""
        prompt = self.REVISE_PROMPT.format(
            question=question,
            previous_answer=previous_answer,
            reflection=reflection,
        )
        response = self.llm.invoke(prompt)
        return response.content

    def run(self, question: str, generate_fn) -> Tuple[str, list]:
        """
        执行完整的 Self-Reflection 循环

        参数:
        - question: 用户问题
        - generate_fn: 答案生成函数，签名为 fn(question, context_hint: str = None) -> str

        返回:
        - final_answer: 最终答案（经过最多 2 轮修正）
        - reflection_log: 每轮的评估记录（面试时这些 log 就是最好的故事素材）
        """
        reflection_log = []

        # 第 0 轮：初始生成
        current_answer = generate_fn(question)
        reflection_log.append({"round": 0, "type": "initial", "answer": current_answer[:200] + "..."})

        # 最多回环 MAX_RETRY_ROUNDS 次
        for round_num in range(1, config.MAX_RETRY_ROUNDS + 1):
            reflection = self.reflect(question, current_answer)
            reflection_log.append({
                "round": round_num,
                "type": "reflection",
                "score": reflection["score"],
                "needs_revision": reflection["needs_revision"],
                "reflection_preview": reflection["raw_reflection"][:150] + "...",
            })

            if not reflection["needs_revision"]:
                logger.info(f"Self-Reflection: 评分 {reflection['score']}/10，无需修正")
                break

            logger.info(
                f"Self-Reflection 第 {round_num} 轮：评分 {reflection['score']}/10，触发修正"
            )
            current_answer = self.revise(
                question, current_answer, reflection["raw_reflection"]
            )
            reflection_log.append({
                "round": round_num,
                "type": "revised",
                "answer": current_answer[:200] + "...",
            })

        return current_answer, reflection_log

    @staticmethod
    def _parse_score(content: str) -> int:
        """从评估文本中提取评分"""
        import re
        # 匹配 "综合评分：8/10" 或 "综合评分: 8/10" 或 "score: 8/10"
        patterns = [
            r'综合评分[：:]\s*(\d+)\s*/?\s*10',
            r'总分[：:]\s*(\d+)',
            r'评分[：:]\s*(\d+)\s*/?\s*10',
            r'score\s*[：:]\s*(\d+)',
            r'(\d+)\s*/?\s*10\s*分',
        ]
        for pat in patterns:
            match = re.search(pat, content, re.IGNORECASE)
            if match:
                return int(match.group(1))
        return 5  # 默认中等，触发反思更保险

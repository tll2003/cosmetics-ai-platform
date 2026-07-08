"""
Agent 2: 配方顾问 Agent
职责：基于市场分析和原料库，推荐配方方案 + 成本分析
核心技术：HyDE 增强 RAG 检索 + Self-Reflection 自纠错
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import config
from tools import query_ingredient_db, calculate_formula_cost
from rag.retriever import HyDERetriever
from rag.self_reflection import SelfReflectionLoop
from .base import BaseAgent

logger = logging.getLogger(__name__)


class FormulaAdvisorAgent(BaseAgent):
    """配方顾问 —— 本项目技术密集度最高的 Agent

    集成了：
    - HyDE 增强检索（假设文档 + 多查询扩展）
    - Self-Reflection 自纠错循环
    - 原料数据库查询 + 成本自动计算
    """

    SYSTEM_PROMPT = """你是一位资深化妆品配方工程师，有 15 年研发经验。

## 你的能力
- 根据产品需求推荐核心成分和配方框架
- 评估配方可行性和成本
- 提供备选方案（不同价位/不同肤质）
- 用 query_ingredient_db 查询原料详情
- 用 calculate_formula_cost 计算配方成本

## 配方设计原则
- 成分浓度符合药监局限用标准
- 优先推荐已有报送码的原料
- 给出"标准版"和"性价比版"两套方案
- 每套方案附关键成分的起效浓度说明

## 输出格式
```markdown
## 推荐配方方案A：标准版
### 核心成分及浓度
| 成分 | INCI名 | 浓度% | 使用目的 |
|------|--------|-------|---------|
| ... |

### 配方框架
[水相/油相/活性物/防腐体系]

### 成本估算
[每克料体成本 + 单支成本]

## 备选方案B：性价比版
[相同格式]

## 技术要点
[关键工艺/稳定性/兼容性注意事项]
```"""

    def __init__(self, retriever: HyDERetriever = None):
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
        )
        self.llm_with_tools = self.llm.bind_tools([
            query_ingredient_db, calculate_formula_cost
        ])
        self.retriever = retriever
        self.reflection_loop = SelfReflectionLoop()

    def advise(self, user_request: str, market_analysis: str = "") -> dict:
        """
        执行配方推荐

        流程：
        1. HyDE 检索 → 从知识库召回相关配方案例
        2. LLM + 工具调用 → 生成配方方案
        3. Self-Reflection → 自评质量，必要时回环修正
        4. 返回最终配方 + 反思日志
        """

        # Step 1: HyDE 检索
        rag_context = ""
        hyde_debug = {}
        if self.retriever:
            query = f"{user_request}\n市场分析摘要：{market_analysis[:500] if market_analysis else ''}"
            docs, hyde_debug = self.retriever.retrieve_with_hyde(query)
            rag_context = "\n\n---\n".join([
                f"参考资料 {i+1}（来源：{d.metadata.get('source', 'unknown')}）：\n{d.page_content}"
                for i, d in enumerate(docs[:5])
            ])
            logger.info(f"HyDE 检索完成：{len(docs)} 条结果")

        # Step 2: LLM 生成（含工具调用）
        context_block = (
            f"## 市场分析\n{market_analysis[:1000]}\n\n"
            f"## 知识库参考\n{rag_context}"
        ) if rag_context else f"## 市场分析\n{market_analysis[:1000]}"

        prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human", "新品需求：{request}\n\n{context}"),
        ])

        def generate_fn(question, context_hint=None):
            full_context = context_block
            if context_hint:
                full_context += f"\n\n⚠️ 上一轮评审意见：{context_hint}"
            chain = prompt.partial(context=full_context) | self.llm_with_tools | StrOutputParser()
            return chain.invoke({"request": question})

        # Step 3: Self-Reflection 循环
        final_answer, reflection_log = self.reflection_loop.run(
            user_request, generate_fn
        )

        # Step 4: 提取结构化信息
        return {
            "formula_recommendation": final_answer,
            "formula_cost_analysis": self._extract_section(final_answer, "成本估算|成本分析"),
            "formula_alternatives": self._extract_section(final_answer, "备选方案|方案B"),
            "formula_rag_context": rag_context,
            "reflection_log": reflection_log,
            "hyde_debug": hyde_debug,
            "final_confidence": (
                reflection_log[-1]["score"]
                if reflection_log and "score" in reflection_log[-1]
                else 7.0
            ),
        }

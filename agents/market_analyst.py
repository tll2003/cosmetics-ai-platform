"""
Agent 1: 市场分析师 Agent
职责：分析市场趋势、目标人群、竞品格局、定价策略
工具：search_market_trends
"""
import logging
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import config
from tools import search_market_trends
from .base import BaseAgent

logger = logging.getLogger(__name__)


class MarketAnalystAgent(BaseAgent):
    """市场分析师 —— 用 search_market_trends 工具获取实时数据"""

    SYSTEM_PROMPT = """你是一位资深化妆品行业市场分析师，服务于一家快速成长的彩妆/护肤品企业。

## 你的任务
1. 分析目标品类/成分的市场趋势（规模、增速、热点）
2. 描述目标人群画像（年龄、消费力、痛点、购买渠道）
3. 竞品对标（头部品牌、价格带、差异化机会）
4. 价格定位建议（高/中/低端，建议零售区间）

## 工具使用
使用 search_market_trends 工具获取市场数据。如果一次查询不够，可以多次调用。
每个维度的结论必须有数据或行业逻辑支撑。

## 输出格式
```markdown
## 市场趋势分析
[数据+分析]

## 目标人群画像
[年龄/消费力/痛点/渠道]

## 竞品格局
[头部品牌/价格带/市场份额]

## 价格定位建议
[建议价格区间/定倍率/利润率预期]
```"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
        )
        self.llm_with_tools = self.llm.bind_tools([search_market_trends])

    def analyze(self, user_request: str) -> dict:
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human", "请对以下新品需求进行深度市场分析：\n{request}"),
        ])

        chain = prompt | self.llm_with_tools | StrOutputParser()
        result = chain.invoke({"request": user_request})

        logger.info(f"市场分析完成，报告 {len(result)} 字符")
        return {
            "market_analysis": result,
            "target_demographic": self._extract_section(result, "目标人群|人群画像|消费者画像"),
            "competitor_benchmark": self._extract_section(result, "竞品|竞争格局|竞争对手"),
            "price_positioning": self._extract_section(result, "价格|定价|价格带"),
        }

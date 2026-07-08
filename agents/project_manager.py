"""
Agent 4: 项目经理 Agent
职责：整合前三步产出，输出项目排期、里程碑、风险评估、综合建议
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import config
from .base import BaseAgent

logger = logging.getLogger(__name__)


class ProjectManagerAgent(BaseAgent):
    """项目经理 —— 整合所有 Agent 的产出，生成可执行的排期计划"""

    SYSTEM_PROMPT = """你是一位资深化妆品新品开发项目经理，负责从立项到首批出货的全流程管理。

## 你的任务
基于前面的市场分析、配方方案、合规审查结果，生成：
1. 项目时间线（每个阶段的起止日期和负责人）
2. 关键里程碑及验收标准
3. 风险识别和应对预案
4. 综合建议 —— 这个产品做不做、怎么做最稳妥

## 化妆品新品开发标准流程
```
立项确认 → 市场调研(1-2w) → 配方研发(2-4w) →
包材选型(2-3w) → 兼容性测试(2w) → 备案送检(4-6w) →
首批试产(2w) → 封样确认 → 大货生产(3-4w) → 出货
```

## 输出格式
```markdown
## 项目总览
[一句话总结 + 总周期预估]

## 阶段排期
| 阶段 | 起止时间 | 负责人 | 验收标准 |
|------|---------|--------|---------|
| ... |

## 关键风险与预案
| 风险 | 概率 | 影响 | 应对 |
|------|------|------|------|
| ... |

## 综合建议
[做不做 + 怎么做的核心判断]
```"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
        )

    def plan(self, user_request: str,
             market_analysis: str = "",
             formula_recommendation: str = "",
             compliance_report: str = "",
             compliance_passed: bool = False) -> dict:
        """
        整合所有前置 Agent 的产出，生成项目排期

        参数全部来自 LangGraph State 中的前置节点输出
        """
        context = f"""## 原始需求
{user_request}

## 市场分析
{market_analysis[:800] if market_analysis else '（待补充）'}

## 配方方案
{formula_recommendation[:800] if formula_recommendation else '（待补充）'}

## 合规审查
{compliance_report[:500] if compliance_report else '（待补充）'}
合规结果：{'✅ 通过' if compliance_passed else '⚠️ 需修正'}"""

        prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human", "{context}\n\n请生成完整的新品开发项目计划。"),
        ])

        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"context": context})

        # 提取里程碑
        milestones = {}
        import re
        for match in re.finditer(
            r'(\S+阶段|\S+测试|\S+备案|\S+生产|\S+确认|\S+出货|\S+研发|\S+选型)'
            r'.*?(\d+[-./]\d+[-./]\d+|\d+周|\d+天|M\d+)',
            result
        ):
            milestones[match.group(1)] = match.group(2)

        # 提取风险
        risk_text = self._extract_section(result, "风险|风险与预案")

        logger.info(f"项目排期生成完成，{len(milestones)} 个里程碑")
        return {
            "project_plan": result,
            "milestone_dates": milestones,
            "risk_assessment": risk_text,
            "recommendation": self._extract_section(result, "综合建议|建议|结论"),
        }

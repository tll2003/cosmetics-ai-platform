"""
Agent 3: 合规审查 Agent
职责：检查配方是否符合药监局备案要求，识别禁用/限用成分
工具：check_compliance, query_ingredient_db
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import config
from tools import check_compliance, query_ingredient_db
from .base import BaseAgent

logger = logging.getLogger(__name__)


class ComplianceReviewerAgent(BaseAgent):
    """合规审查 —— 确保配方能通过药监局备案"""

    SYSTEM_PROMPT = """你是一位药监局化妆品备案审核专家，有 10 年备案审查经验。

## 你的职责
1. 逐项审查配方中的每个成分 —— 是否在禁用清单中
2. 检查限用成分浓度是否超标
3. 评估备案所需材料的完整性
4. 标注宣称风险点（功效宣称是否有证据支撑）

## 工具使用
- 用 check_compliance 检查配方合规性
- 用 query_ingredient_db 查询原料的报送码和标准 INCI 名

## 审查标准
- 《化妆品安全技术规范（2015年版）》及其增补
- 《化妆品监督管理条例》
- 《化妆品功效宣称评价规范》

## 输出格式
```markdown
## 合规审查结论：通过 / 不通过（需修正）

### 禁用成分检查
[逐个成分说明]

### 限用成分浓度检查
[成分 + 实际浓度 vs 上限]

### 备案材料完整性
[缺什么、补什么]

### 宣称风险提示
[哪些宣称需要补充证据]
```"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=0.1,  # 合规审查需要更保守、更精确
        )
        self.llm_with_tools = self.llm.bind_tools([check_compliance, query_ingredient_db])

    def review(self, user_request: str, formula: str) -> dict:
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human",
             "请审查以下新品配方的合规性：\n\n"
             "## 产品需求\n{request}\n\n"
             "## 配方方案\n{formula}"),
        ])

        chain = prompt | self.llm_with_tools | StrOutputParser()
        result = chain.invoke({"request": user_request, "formula": formula})

        # 判断是否通过
        passed = "不通过" not in result.split("合规审查结论")[-1][:100] if "合规审查结论" in result else True

        # 提取具体问题列表
        issues = []
        if "禁用" in result and "通过" not in result[:200]:
            issues.append("存在禁用成分风险")
        if "超标" in result or "超过" in result:
            issues.append("限用成分浓度可能超标")
        if "缺失" in result or "不全" in result:
            issues.append("备案材料不完整")

        logger.info(f"合规审查完成，通过: {passed}，问题数: {len(issues)}")
        return {
            "compliance_report": result,
            "compliance_issues": issues,
            "compliance_passed": passed,
        }

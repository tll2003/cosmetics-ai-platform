"""
LangGraph 工作流 —— 多 Agent 协作编排引擎

这是整个项目的大脑，面试时讲清楚这个图 = 证明你掌握了 Agent 编排的核心能力。

Graph 结构：
```
  START
    │
    ▼
[市场分析] ──→ [配方顾问] ──→ [合规审查] ──→ [项目经理]
   Agent1         Agent2          Agent3          Agent4
   (工具调用)     (HyDE+RAG       (规则+LLM)      (整合输出)
                  +SelfReflection)
                                                  │
                                     ┌────────────┤
                                     ▼            ▼
                               [合规通过?]   [合规不通过]
                                     │            │
                                     ▼            ▼
                              [人工审核]    [回退配方节点]
                                     │       (修改配方→重审)
                                     ▼
                                   END
```

关键设计决策：
1. 每个 Agent 是独立节点 —— 可单独测试、替换、升级
2. 条件路由 (conditional_edges) —— 合规不通过自动回退
3. Human-in-the-Loop —— 最终方案需人工确认
4. State 全局共享 —— 后续 Agent 直接读前面 Agent 的产出
"""

import logging
from typing import Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from config import config
from . import DevelopmentState, initial_state
from agents import (
    MarketAnalystAgent,
    FormulaAdvisorAgent,
    ComplianceReviewerAgent,
    ProjectManagerAgent,
)
from rag.retriever import HyDERetriever
from rag.knowledge_store import KnowledgeStore

logger = logging.getLogger(__name__)


class CosmeticsDevWorkflow:
    """化妆品新品开发多 Agent 协作工作流"""

    def __init__(self):
        # 初始化所有 Agent
        self.retriever = HyDERetriever()
        self.knowledge_store = KnowledgeStore(retriever=self.retriever)
        self.market_analyst = MarketAnalystAgent()
        self.formula_advisor = FormulaAdvisorAgent(retriever=self.retriever)
        self.compliance_reviewer = ComplianceReviewerAgent()
        self.project_manager = ProjectManagerAgent()

        # 构建 LangGraph
        self.graph = self._build_graph()

    # ──────────────────────── 节点函数 ────────────────────────

    def _node_market_analysis(self, state: DevelopmentState) -> dict:
        """节点1：市场分析"""
        logger.info("▶ 节点1：市场分析师 Agent 启动...")
        state["current_stage"] = "market_analysis"
        state["stage_history"].append("market_analysis")

        result = self.market_analyst.analyze(state["user_request"])
        return {
            "market_analysis": result["market_analysis"],
            "target_demographic": result["target_demographic"],
            "competitor_benchmark": result["competitor_benchmark"],
            "price_positioning": result["price_positioning"],
            "current_stage": "market_analysis",
            "stage_history": state["stage_history"],
        }

    def _node_formula_advice(self, state: DevelopmentState) -> dict:
        """节点2：配方推荐（HyDE + Self-Reflection）"""
        logger.info("▶ 节点2：配方顾问 Agent 启动（含 HyDE + Self-Reflection）...")
        state["current_stage"] = "formula_advice"
        state["stage_history"].append("formula_advice")

        result = self.formula_advisor.advise(
            user_request=state["user_request"],
            market_analysis=state.get("market_analysis", ""),
        )

        return {
            "formula_recommendation": result["formula_recommendation"],
            "formula_cost_analysis": result["formula_cost_analysis"],
            "formula_alternatives": result["formula_alternatives"],
            "formula_rag_context": result["formula_rag_context"],
            "reflection_log": result.get("reflection_log", []),
            "final_confidence": result.get("final_confidence", 7.0),
            "current_stage": "formula_advice",
            "stage_history": state["stage_history"],
        }

    def _node_compliance_review(self, state: DevelopmentState) -> dict:
        """节点3：合规审查"""
        logger.info("▶ 节点3：合规审查 Agent 启动...")
        state["current_stage"] = "compliance_review"
        state["stage_history"].append("compliance_review")

        result = self.compliance_reviewer.review(
            user_request=state["user_request"],
            formula=state.get("formula_recommendation", ""),
        )

        return {
            "compliance_report": result["compliance_report"],
            "compliance_issues": result["compliance_issues"],
            "compliance_passed": result["compliance_passed"],
            "needs_regulation_revision": not result["compliance_passed"],
            "current_stage": "compliance_review",
            "stage_history": state["stage_history"],
        }

    def _node_revise_formula(self, state: DevelopmentState) -> dict:
        """节点3b：配方回退修正（合规不通过时触发）

        这个节点是 LangGraph 高级特性 —— 条件回退循环。
        Agent 不是一次性线性执行，而是根据结果动态调整流程。
        """
        logger.info("⟳ 节点3b：合规不通过，回退修正配方...")
        issues = state.get("compliance_issues", [])
        issues_text = "\n".join(f"- {i}" for i in issues)

        revised = self.formula_advisor.advise(
            user_request=f"{state['user_request']}\n\n⚠️ 合规审查未通过，以下问题需要修正：\n{issues_text}",
            market_analysis=state.get("market_analysis", ""),
        )

        return {
            "formula_recommendation": revised["formula_recommendation"],
            "formula_cost_analysis": revised["formula_cost_analysis"],
            "needs_regulation_revision": False,  # 重置，等待重新审查
            "current_stage": "formula_revision",
            "stage_history": state["stage_history"] + ["formula_revision"],
        }

    def _node_project_plan(self, state: DevelopmentState) -> dict:
        """节点4：项目经理整合"""
        logger.info("▶ 节点4：项目经理 Agent 生成排期...")
        state["current_stage"] = "project_plan"
        state["stage_history"].append("project_plan")

        result = self.project_manager.plan(
            user_request=state["user_request"],
            market_analysis=state.get("market_analysis", ""),
            formula_recommendation=state.get("formula_recommendation", ""),
            compliance_report=state.get("compliance_report", ""),
            compliance_passed=state.get("compliance_passed", False),
        )

        # 自动沉淀高置信度知识
        if state.get("final_confidence", 0) >= 8.0:
            self.knowledge_store.queue_for_review(
                question=state["user_request"],
                answer=state.get("formula_recommendation", ""),
                confidence=state["final_confidence"],
            )
            self.knowledge_store.auto_commit_if_confident()

        return {
            "project_plan": result["project_plan"],
            "milestone_dates": result["milestone_dates"],
            "risk_assessment": result["risk_assessment"],
            "recommendation": result["recommendation"],
            "needs_human_review": True,
            "current_stage": "project_plan",
            "stage_history": state["stage_history"],
        }

    def _node_human_review(self, state: DevelopmentState) -> dict:
        """节点5：人工审核点（Human-in-the-Loop）

        这是生产级 Agent 的必要环节 —— 不让 AI 直接做最终决策。
        在这个节点处，LangGraph 会暂停等待外部输入（通过 update_state）。
        """
        logger.info("⏸ 节点5：等待人工审核...")
        return {
            "current_stage": "human_review",
            "stage_history": state["stage_history"] + ["human_review"],
        }

    # ──────────────────────── 路由函数 ────────────────────────

    def _route_after_compliance(self, state: DevelopmentState) -> Literal["revise_formula", "project_plan"]:
        """条件路由：合规是否通过？"""
        if state.get("needs_regulation_revision", False):
            logger.info("↳ 路由：合规不通过 → 回退修正配方")
            return "revise_formula"
        logger.info("↳ 路由：合规通过 → 项目经理排期")
        return "project_plan"

    def _route_after_revision(self, state: DevelopmentState) -> Literal["compliance_review", "project_plan"]:
        """修正后：回合规审查还是跳过"""
        if state.get("compliance_passed", True):
            logger.info("↳ 路由：修正完成，合规已通过 → 项目经理")
            return "project_plan"
        logger.info("↳ 路由：重新合规审查")
        return "compliance_review"

    # ──────────────────────── 构建 Graph ────────────────────────

    def _build_graph(self) -> StateGraph:
        """组装 LangGraph

        图形结构直观表示：
        ┌─────────────────────────────────────────────────┐
        │  market → formula → compliance ─┬→ project ─→ human ─→ END  │
        │                         ↓ (不通过)   ↑                     │
        │                      revise ─────→ (重新审查)              │
        └─────────────────────────────────────────────────┘
        """
        workflow = StateGraph(DevelopmentState)

        # 添加节点
        workflow.add_node("market_analysis", self._node_market_analysis)
        workflow.add_node("formula_advice", self._node_formula_advice)
        workflow.add_node("compliance_review", self._node_compliance_review)
        workflow.add_node("revise_formula", self._node_revise_formula)
        workflow.add_node("project_plan", self._node_project_plan)
        workflow.add_node("human_review", self._node_human_review)

        # 设置入口
        workflow.set_entry_point("market_analysis")

        # 连线：线性流程
        workflow.add_edge("market_analysis", "formula_advice")
        workflow.add_edge("formula_advice", "compliance_review")

        # 条件路由：合规审查 → 通过→排期 / 不通过→修正
        workflow.add_conditional_edges(
            "compliance_review",
            self._route_after_compliance,
            {
                "revise_formula": "revise_formula",
                "project_plan": "project_plan",
            },
        )

        # 修正后 → 回到合规审查
        workflow.add_edge("revise_formula", "compliance_review")

        # 排期 → 人工审核 → 结束
        workflow.add_edge("project_plan", "human_review")
        workflow.add_edge("human_review", END)

        # 编译（带记忆，支持中断和恢复）
        memory = MemorySaver()
        compiled = workflow.compile(checkpointer=memory, interrupt_before=["human_review"])
        #                                                        ↑
        #                              在 human_review 节点前暂停
        #                              等待外部 approve/reject

        logger.info("LangGraph 工作流编译完成")
        return compiled

    # ──────────────────────── 便捷调用 ────────────────────────

    def run(self, user_request: str, thread_id: str = "default") -> dict:
        """
        运行完整工作流

        参数:
        - user_request: 新品需求描述
        - thread_id: 会话ID（支持多会话并发）

        返回: DevelopmentState（包含所有 Agent 的产出）
        """
        state = initial_state(user_request)

        # 执行到人工审核节点前暂停
        config_dict = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(state, config_dict)

        logger.info(f"工作流执行完成，当前阶段: {result.get('current_stage')}")
        return result

    def approve(self, thread_id: str = "default", feedback: str = None) -> dict:
        """人工审核通过后继续执行"""
        config_dict = {"configurable": {"thread_id": thread_id}}

        # 更新状态：批准
        self.graph.update_state(
            config_dict,
            {
                "human_approved": True,
                "human_feedback": feedback,
                "needs_human_review": False,
            },
        )

        # 继续执行（从 human_review 后面继续）
        result = self.graph.invoke(None, config_dict)
        logger.info(f"人工批准后工作流完成: {result.get('current_stage')}")
        return result

    def reject(self, thread_id: str = "default", feedback: str = "需要修改配方成本") -> dict:
        """人工审核驳回，可附带反馈"""
        config_dict = {"configurable": {"thread_id": thread_id}}

        self.graph.update_state(
            config_dict,
            {
                "human_approved": False,
                "human_feedback": feedback,
                "needs_human_review": True,
            },
        )
        logger.info(f"人工驳回: {feedback}")
        return self.graph.get_state(config_dict)

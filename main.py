"""
化妆品新品开发多 Agent 协作系统 —— FastAPI 主入口

启动方式:
    uvicorn main:app --reload --port 8000

API 端点:
    POST /api/dev/start     —— 启动新品开发全流程
    POST /api/dev/approve   —— 人工审核通过
    POST /api/dev/reject    —— 人工审核驳回
    GET  /api/dev/state/{id}—— 查询流程状态
    GET  /api/dev/health    —— 健康检查

演示场景（面试时展示这个顺序）:
    1. POST /api/dev/start  → 4个Agent依次执行，停在人工审核
    2. GET /api/dev/state/xxx → 查看所有Agent的产出
    3. POST /api/dev/approve → 人工确认，输出最终方案
"""

import uuid
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graph.workflow import CosmeticsDevWorkflow

# ── 日志配置 ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("cosmetics-ai")

# ── FastAPI 初始化 ──
app = FastAPI(
    title="化妆品新品开发多Agent协作系统",
    description="""
## 技术架构
- **LangGraph StateGraph** 编排 4-Agent 协作
- **HyDE 增强检索** + Self-Reflection 自纠错
- **Human-in-the-Loop** 人工审核节点
- **自动知识沉淀** 高置信度问答写入向量库

## 四个 Agent
| Agent | 职责 | 核心技术 |
|-------|------|---------|
| 市场分析师 | 品类趋势/人群画像/竞品分析 | LLM + search_market_trends |
| 配方顾问 | 成分推荐/成本/备选方案 | HyDE RAG + Self-Reflection |
| 合规审查 | 药监局备案审查 | check_compliance + 法规知识 |
| 项目经理 | 整合排期/风险/建议 | LLM 整合 |
    """,
    version="1.0.0",
)

# 全局工作流实例（生产环境改为依赖注入）
workflow = CosmeticsDevWorkflow()

# 存储运行中的会话
sessions: dict[str, dict] = {}


# ── Pydantic 模型 ──

class DevRequest(BaseModel):
    """新品开发请求"""
    request: str = Field(
        description="新品需求描述",
        examples=["开发一款面向25-35岁职场女性的抗衰精华，主打成分玻色因+胜肽，定价200-300元"]
    )
    thread_id: Optional[str] = Field(default=None, description="会话ID，不传则自动生成")


class ReviewAction(BaseModel):
    """人工审核操作"""
    thread_id: str = Field(description="会话ID（从 start 接口返回）")
    feedback: Optional[str] = Field(None, description="审核备注或驳回原因")


class DevResponse(BaseModel):
    """开发流程响应"""
    thread_id: str
    status: str
    current_stage: str
    stages_completed: list[str]
    summary: Optional[dict] = None
    message: str


# ── API 端点 ──

@app.get("/api/dev/health")
async def health():
    """健康检查"""
    return {
        "status": "ok",
        "service": "cosmetics-ai-platform",
        "agents": ["market_analyst", "formula_advisor", "compliance_reviewer", "project_manager"],
        "capabilities": ["HyDE retrieval", "Self-Reflection", "Human-in-the-Loop", "auto knowledge commit"],
    }


@app.post("/api/dev/start", response_model=DevResponse)
async def start_development(req: DevRequest):
    """
    启动新品开发全流程

    执行顺序：市场分析 → 配方推荐 → 合规审查 → 项目排期 → 暂停等待人工审核
    """
    thread_id = req.thread_id or str(uuid.uuid4())[:8]

    try:
        logger.info(f"🚀 启动新品开发（thread={thread_id}）：{req.request[:80]}...")
        state = workflow.run(req.request, thread_id=thread_id)

        # 提取摘要
        summary = {
            "市场分析": state.get("market_analysis", "")[:300] + "..." if state.get("market_analysis") else "待生成",
            "配方推荐": state.get("formula_recommendation", "")[:300] + "..." if state.get("formula_recommendation") else "待生成",
            "合规审查": "✅ 通过" if state.get("compliance_passed") else f"⚠️ 需修正（{len(state.get('compliance_issues', []))}个问题）",
            "项目排期": state.get("project_plan", "")[:200] + "..." if state.get("project_plan") else "待生成",
            "置信度": state.get("final_confidence", 0),
            "反思轮次": len([r for r in state.get("reflection_log", []) if r.get("type") == "reflection"]),
        }

        sessions[thread_id] = {
            "state": state,
            "status": "awaiting_review",
            "created_at": __import__("datetime").datetime.now().isoformat(),
        }

        return DevResponse(
            thread_id=thread_id,
            status="awaiting_review",
            current_stage=state.get("current_stage", "unknown"),
            stages_completed=state.get("stage_history", []),
            summary=summary,
            message=f"开发流程已完成，等待人工审核。调用 POST /api/dev/approve 通过或 POST /api/dev/reject 驳回。",
        )

    except Exception as e:
        logger.exception(f"开发流程异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/dev/approve", response_model=DevResponse)
async def approve_development(action: ReviewAction):
    """人工审核通过 —— 继续执行并结束流程"""
    thread_id = action.thread_id

    if thread_id not in sessions:
        raise HTTPException(status_code=404, detail=f"会话 {thread_id} 不存在")

    try:
        logger.info(f"✅ 人工批准（thread={thread_id}）")
        state = workflow.approve(thread_id, action.feedback)

        sessions[thread_id]["state"] = state
        sessions[thread_id]["status"] = "completed"

        return DevResponse(
            thread_id=thread_id,
            status="completed",
            current_stage=state.get("current_stage", "completed"),
            stages_completed=state.get("stage_history", []),
            summary={
                "项目计划": state.get("project_plan", "")[:500],
                "综合建议": state.get("recommendation", ""),
                "风险评估": state.get("risk_assessment", "")[:300],
            },
            message="✅ 开发方案已确认。所有产出已就绪，可查看完整 State。",
        )

    except Exception as e:
        logger.exception(f"审核异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/dev/reject", response_model=DevResponse)
async def reject_development(action: ReviewAction):
    """人工驳回 —— 附带反馈意见"""
    thread_id = action.thread_id

    if thread_id not in sessions:
        raise HTTPException(status_code=404, detail=f"会话 {thread_id} 不存在")

    try:
        logger.info(f"❌ 人工驳回（thread={thread_id}）：{action.feedback}")
        state = workflow.reject(thread_id, action.feedback or "未提供具体原因")

        sessions[thread_id]["state"] = state
        sessions[thread_id]["status"] = "rejected"

        return DevResponse(
            thread_id=thread_id,
            status="rejected",
            current_stage=state.get("current_stage", "unknown"),
            stages_completed=state.get("stage_history", []),
            message=f"已驳回。原因：{action.feedback or '未提供'}。修改后可重新提交。",
        )

    except Exception as e:
        logger.exception(f"驳回异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/dev/state/{thread_id}")
async def get_state(thread_id: str):
    """查询某个会话的完整状态（面试时给面试官看这个）"""
    if thread_id not in sessions:
        raise HTTPException(status_code=404, detail=f"会话 {thread_id} 不存在")

    state = sessions[thread_id]["state"]

    return {
        "thread_id": thread_id,
        "status": sessions[thread_id]["status"],
        "current_stage": state.get("current_stage"),
        "stages_completed": state.get("stage_history", []),
        "full_state": {
            "user_request": state.get("user_request"),
            "market_analysis": state.get("market_analysis", "")[:500],
            "target_demographic": state.get("target_demographic"),
            "competitor_benchmark": state.get("competitor_benchmark"),
            "price_positioning": state.get("price_positioning"),
            "formula_recommendation": state.get("formula_recommendation", "")[:500],
            "formula_cost_analysis": state.get("formula_cost_analysis"),
            "formula_alternatives": state.get("formula_alternatives"),
            "compliance_report": state.get("compliance_report", "")[:300],
            "compliance_passed": state.get("compliance_passed"),
            "project_plan": state.get("project_plan", "")[:500],
            "recommendation": state.get("recommendation"),
            "risk_assessment": state.get("risk_assessment"),
            "final_confidence": state.get("final_confidence"),
            "reflection_log": state.get("reflection_log", [])[-3:],  # 最近3条
        },
    }


@app.get("/api/dev/sessions")
async def list_sessions():
    """列出所有会话"""
    return {
        "total": len(sessions),
        "sessions": [
            {
                "thread_id": tid,
                "status": s["status"],
                "created_at": s["created_at"],
                "request": s["state"].get("user_request", "")[:80] + "...",
            }
            for tid, s in sessions.items()
        ],
    }


# ── 启动入口 ──
if __name__ == "__main__":
    import uvicorn
    logger.info("💄 化妆品新品开发多Agent协作系统启动中...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

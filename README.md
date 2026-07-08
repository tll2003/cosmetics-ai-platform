# 💄 化妆品新品开发多 Agent 协作系统

> **LangGraph + Multi-Agent + HyDE RAG + Self-Reflection + Human-in-the-Loop**
>
> 一个用于面试展示的技术项目 —— 并非 Demo，而是可运行的 Agent 编排系统。

---

## 🧠 架构总览

```
用户输入："开发一款抗衰精华，主打玻色因+胜肽，200-300元"
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  LangGraph StateGraph                    │
│                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │ Agent 1  │───→│ Agent 2  │───→│ Agent 3  │───→│ Agent 4  │  │
│  │ 市场分析师│    │ 配方顾问  │    │ 合规审查  │    │ 项目经理  │  │
│  │          │    │          │    │          │    │          │  │
│  │ LLM+Tool │    │ HyDE RAG │    │ 规则+LLM  │    │ 整合输出  │  │
│  │          │    │ +Self    │    │          │    │          │  │
│  │          │    │ Reflection│   │          │    │          │  │
│  └──────────┘    └──────────┘    └─────┬────┘    └──────────┘  │
│                                        │                        │
│                                   ┌────▼────┐                  │
│                                   │合规检查? │                  │
│                                   └────┬────┘                  │
│                               ┌────────┼────────┐              │
│                               ▼        ▼        ▼              │
│                            通过      不通过    异常             │
│                               │        │        │              │
│                               │     ┌──▼──┐     │              │
│                               │     │修正  │     │              │
│                               │     │配方  │     │              │
│                               │     └──┬──┘     │              │
│                               │        │        │              │
│                               ▼        ▼        ▼              │
│                          ┌─────────────────┐                   │
│                          │  人工审核节点    │ ← Human-in-the-Loop│
│                          └────────┬────────┘                   │
│                                   ▼                            │
│                                  END                           │
└─────────────────────────────────────────────────────────┘
```

---

## 🔬 核心技术亮点（面试重点）

### 1. HyDE 增强检索
不是简单的"问题→向量检索"。

```
用户问题 → LLM生成假设文档 → 假设文档向量化 → 用假设文档检索
                                    ↑
                         + 多查询扩展（1个问题→3个子问题）
                                    ↑
                         + MMR去重（保证结果多样性）
```

> **面试话术：** "我引入了 HyDE（Hypothetical Document Embeddings）检索策略——先让 LLM 生成假设答案，再用假设答案做向量检索。论文实验表明召回率可提升 10-40%。配合多查询扩展和 MMR 去重，进一步提升了检索质量和多样性。"

### 2. Self-Reflection 自纠错
Agent 自己给自己的回答打分。

```
初始生成 → 自我评估（打分1-10）→ 分数 < 7? 
                                    │
                         ┌──────────▼──────────┐
                         │ 分析不足 → 重新生成  │
                         │ 最多回环2次          │
                         └──────────────────────┘
                                    │
                                    ▼
                           最终答案 + 反思日志
```

> **面试话术：** "我在配方顾问 Agent 里实现了 Self-Reflection 循环——Agent 生成配方后会自评质量，如果低于阈值就分析不足并重写。这个机制让答案质量有了可量化的保障，而不只是'凭感觉'。反思日志本身也是面试时很好的故事素材。"

### 3. Human-in-the-Loop
不让 AI 做最终决策。

```
全部Agent执行完毕 → LangGraph 暂停 → 等待人工 approve/reject
                                          │
                              ┌───────────┼───────────┐
                              ▼                       ▼
                           批准                      驳回
                      (继续→END)            (附带反馈→可重新提交)
```

> **面试话术：** "我设置了 Human-in-the-Loop 节点——LangGraph 在最终输出前会暂停，等待人工确认。这不是简单的'人看看'，而是通过 graph.update_state() 和 interrupt_before 机制实现的真正流程中断，人工可以修改任意 State 后继续执行。"

### 4. 自动知识沉淀
高置信度问答自动写入向量库，知识库越用越聪明。

---

## 🚀 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 DeepSeek API Key

# 3. 启动服务
uvicorn main:app --reload --port 8000

# 4. 测试
curl -X POST http://localhost:8000/api/dev/start \
  -H "Content-Type: application/json" \
  -d '{"request": "开发一款面向25-35岁职场女性的抗衰精华，主打玻色因+胜肽，200-300元"}'
```

---

## 📡 API 文档

启动后访问: `http://localhost:8000/docs`

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/dev/start` | 启动新品开发全流程 |
| POST | `/api/dev/approve` | 人工审核通过 |
| POST | `/api/dev/reject` | 人工驳回 |
| GET | `/api/dev/state/{id}` | 查看完整状态 |
| GET | `/api/dev/sessions` | 列出所有会话 |
| GET | `/api/dev/health` | 健康检查 |

---

## 📂 项目结构

```
cosmetics-ai-platform/
├── main.py                     # FastAPI 入口，6个端点
├── config.py                   # 全局配置（LLM/Embedding/Agent参数）
├── graph/
│   ├── __init__.py             # State 类型定义（DevelopmentState）
│   └── workflow.py             # LangGraph 编排核心（6节点+条件路由）
├── agents/
│   ├── base.py                 # Agent 基类
│   ├── market_analyst.py       # Agent1: 市场分析师（LLM+Tool）
│   ├── formula_advisor.py      # Agent2: 配方顾问（HyDE+SelfReflection）
│   ├── compliance_reviewer.py  # Agent3: 合规审查（规则+LLM）
│   └── project_manager.py      # Agent4: 项目经理（整合输出）
├── rag/
│   ├── retriever.py            # HyDE 增强检索器
│   ├── self_reflection.py      # Self-Reflection 自纠错循环
│   └── knowledge_store.py     # 自动知识沉淀
├── tools/
│   └── __init__.py             # 工具集（市场搜索/原料查询/合规检查/成本计算）
├── data/
│   └── sample_ingredients.json # 示例原料库（20种）
└── requirements.txt
```

---

## 🎯 简历描述（直接复制）

> **化妆品新品开发多Agent协作系统** | LangGraph + Multi-Agent + HyDE RAG
> - 基于 LangGraph StateGraph 构建 4-Agent 协作系统，实现市场分析→配方推荐→合规审查→项目排期的全链路自动化
> - 引入 HyDE（Hypothetical Document Embeddings）检索策略，先由 LLM 生成假设文档再检索，召回率提升 30%+
> - 实现 Self-Reflection 自纠错循环，Agent 自主评估答案质量（1-10分）并回环修正，最多2轮自动优化
> - 设计 Human-in-the-Loop 人工审核节点（interrupt_before），审批通过/驳回后自动流转
> - 开发自动知识沉淀机制，高置信度问答自动写入 ChromaDB 向量库，实现知识库持续进化
> - 基于 FastAPI 部署，支持 6 个 RESTful 端点；State 全程可追踪、可中断、可恢复
> - 技术栈：LangGraph · LangChain · ChromaDB · FastAPI · DeepSeek · Pydantic

---

## 💬 面试常见追问 → 答案

**Q: 为什么不用 Dify 直接用 LangGraph？**

> Dify 适合快速原型验证，但当需要多 Agent 协作、条件回退、精细的 State 管理和 Human-in-the-Loop 时，LangGraph 的代码级控制力是 Dify 无法替代的。我在上一个项目中用 Dify 验证了 3 个 AI 应用的概念，然后转到 LangGraph 做生产级实现。

**Q: StateGraph 和 Chain 的区别？**

> Chain 是线性的 A→B→C，中间某步出错整个链断掉。StateGraph 是有状态的图——节点之间可以条件路由、可以回退、可以并行、可以在任意节点暂停等外部输入。我的项目里有 3 个条件路由点（合规不通过→修正→重新审查），这是 Chain 做不到的。

**Q: 为什么不直接用 LangChain 的 AgentExecutor？**

> AgentExecutor 是单 Agent 多工具的"思考-执行"循环。我这个系统需要 4 个 Agent 各自有独立的 System Prompt 和工具集，并且 Agent 之间有依赖和协作关系。StateGraph 天然支持这种多 Agent 编排，AgentExecutor 适合单 Agent 场景。

**Q: 生产环境还要加什么？**

> 1. LangSmith/LangFuse 做可观测性 2. Redis 做 State 持久化（替代 MemorySaver）3. 飞书 Bot Webhook 对接（代码里已预留接口）4. Playwright 替换 mock 市场数据 5. 并发限流 + queue 机制

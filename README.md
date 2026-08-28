# AgentForPaper 🔬

> **面向 AI 研究者的「代码 ↔ 论文知识图谱」个人研究助手**

与普通 ChatGPT 对话不同，AgentForPaper 能**记忆并检索你上传的论文与代码**，在本地知识库与 arXiv/Web 之间架桥，回答「我的代码实现了哪篇论文？」「与我研究方向相关的最新论文有哪些？」等个性化问题。

---

## 项目定位

```
自己的论文库 + 代码仓库
       ↕  向量检索 (ChromaDB)
   AI Agent  ←→  arXiv / Web
       ↕  流式对话
   可视化知识图谱 (React Flow)
```

**核心价值**：把分散的论文 PDF、本地代码、arXiv 最新成果整合进一个可交互的研究工作台。

---

## 整体架构

```
浏览器 (localhost:3000)
  │
  ├─ KnowledgeGraph  ←──→  FastAPI Backend (localhost:8000)
  │   React Flow              ├─ /ingest/pdf   → PyMuPDF → ChromaDB
  │                           ├─ /ingest/repo  → AST 解析 → ChromaDB
  ├─ ChatPanel                ├─ /search       → 向量语义搜索
  │   Vercel AI SDK           ├─ /recommend    → 相关性排序
  │       │                   ├─ /graph        → NetworkX JSON
  │       ▼                   └─ /profile      → USER.md
  │   Next.js /api/chat (SSE 转换代理)
  │       │
  │       ▼
  │   LangGraph API (localhost:2024 / langgraph dev)
  │       │
  │       └─ AgentForPaper Graph
  │           ├─ date_injector（实时日期注入）
  │           └─ supervisor（langgraph-supervisor）
  │               ├─ paper_search_expert   arXiv + Web 搜索
  │               ├─ paper_analyze_expert  深度论文解析
  │               ├─ graph_expert          知识图谱构建与查询
  │               ├─ rag_expert            本地论文库语义检索
  │               ├─ code_expert           本地代码分析与关联
  │               └─ profile_expert        用户画像管理
  │
  └─ LangSmith Studio（可视化调试）
```

### 科研假设流水线（第一阶段）

`langgraph.json` 还注册了独立的 `hypothesis` graph。它不是自由路由的角色扮演群聊，而是一个有界状态机：

```text
证据策展（唯一可检索） → 模式发现 ┐
                              ├→ 实验设计 → 科学计算 → 独立证伪审稿
                    机制推演 ┘                             ↓
确定性控制器 ← 引用/数据/推理/方法/结果校验 ←──────────────┘
      ├─ 只返工失败产物（最多 2 轮）
      ├─ 无变化或超预算时明确停止
      └─ 通过后确定性编译 ScientificResearchPlan
```

智能体通过版本化 Pydantic 产物协作，不共享冗长聊天记录。引用核验、数据集元数据和科学计算由普通代码校验，不能由模型自行宣布正确。每次运行的中间产物保存在 `data/artifacts/<run_id>/`。

比赛演示问题使用版本化证据包
`evidence_packs/uncertainty-tool-reliability-v1.json`。调用 `hypothesis`
graph 时在 `ResearchBrief` 中设置：

```json
{
  "question": "Can uncertainty-aware verification improve tool-calling reliability in large language model agents?",
  "evidence_pack_id": "uncertainty-tool-reliability-v1"
}
```

该模式会通过 arXiv API 核验论文，并联合 Hugging Face 仓库 API 与
datasets-server 核验数据集版本、许可证、字段、切分和样本量；任一标题、
标识符或数据可加载性无法确认时，证据策展直接失败，不降级为模型猜测。

旧版本如果在 `backend/data/` 留有数据，可先预览再迁移：

```powershell
python scripts/migrate_data.py
python scripts/migrate_data.py --apply
```

正式迁移会先备份目标目录，不覆盖冲突文件；重复执行不会再次复制相同文件。

---

## 技术栈

| 层级 | 技术选型 |
|-----|---------|
| **LLM** | Qwen `qwen-plus`（通义千问，DashScope / OpenAI 兼容接口） |
| **Agent 框架** | LangGraph + langgraph-supervisor |
| **向量数据库** | ChromaDB（本地持久化） |
| **文本嵌入** | DashScope `text-embedding-v3` |
| **PDF 解析** | PyMuPDF（fitz） |
| **代码解析** | Python AST（内置标准库） |
| **后端** | FastAPI + uvicorn |
| **前端** | Next.js 15 (App Router) + React Flow + Vercel AI SDK v4 |
| **样式** | Tailwind CSS |
| **部署目标** | LangGraph Cloud / Railway（后端）/ Vercel（前端） |

---

## 模块详细说明与完成度

### 1. LangGraph Agent 系统 `src/agent/` ✅ 完成

| 文件 | 内容 | 状态 |
|-----|------|------|
| `graph.py` | Supervisor + 6 个专家 Agent 定义，date_injector 节点 | ✅ 完成，已联调 |
| `state.py` | `InputState`（隐藏内部状态字段，避免 Studio 必填） | ✅ |
| `tools/arxiv.py` | `arxiv_search`、`arxiv_fetch` | ✅ |
| `tools/web_search.py` | `web_search`（基于 ddgs/DuckDuckGo） | ✅ |
| `tools/file_ops.py` | `read/write_user_profile`、`read/write_analysis` | ✅ |
| `tools/paper_graph.py` | `build_graph_from_knowledge`、`query_graph`、`list_graphs` | ✅ |
| `tools/rag.py` | `rag_search`、`code_search`、`recommend_papers`（调用 FastAPI） | ✅ |
| `workspace/SOUL.md` | Agent 人格与研究哲学定义 | ✅ |
| `skills/*.md` | 各专家 Agent 的 System Prompt | ✅ |

**Agent 路由逻辑**

```
用户输入
  │
  ├─ 闲聊/问候 → Supervisor 直接回答
  ├─ 搜索新论文 → paper_search_expert
  ├─ 分析具体论文 → paper_analyze_expert
  ├─ 我的论文库相关 → rag_expert
  ├─ 我的代码相关 → code_expert
  ├─ 知识图谱 → graph_expert
  └─ 用户画像 → profile_expert
```

---

### 2. FastAPI 后端 `backend/` ✅ 完成

#### REST API 端点

| 端点 | 方法 | 功能 |
|-----|-----|------|
| `/ingest/pdf` | POST | 上传 PDF → 解析 → 向量化 → 存入 ChromaDB |
| `/ingest/repo` | POST | 本地路径或 GitHub URL → AST 解析 → 向量化 |
| `/search` | GET | 语义搜索（`collection=papers` 或 `code`） |
| `/search/papers` | GET | 列出所有已入库论文 |
| `/recommend` | GET | 按查询相关性对论文排序 |
| `/graph/list` | GET | 列出所有知识图谱 |
| `/graph/{name}` | GET/PUT | 加载/替换知识图谱 |
| `/graph/{name}/node` | POST | 添加/更新节点 |
| `/graph/{name}/edge` | POST | 添加边 |
| `/profile` | GET/PATCH | 读写 USER.md 用户画像 |
| `/health` | GET | 健康检查 |

#### 核心服务

| 服务 | 内容 |
|-----|------|
| `services/pdf_parser.py` | PyMuPDF 提取标题、摘要、分节正文 |
| `services/code_analyzer.py` | Python AST：函数/类/TODO/docstring/注释解析 |
| `services/embedder.py` | DashScope `text-embedding-v3`，支持批量异步 |
| `services/chroma_store.py` | ChromaDB 集合管理，余弦相似度检索 |

---

### 3. Next.js 前端 `frontend/` ✅ 完成

#### 组件

| 组件 | 功能 |
|-----|------|
| `app/page.tsx` | 主布局：左侧 60% 知识图谱 + 右侧 40% 对话 |
| `components/KnowledgeGraph.tsx` | React Flow 画布，圆形=论文节点，方块=代码节点，PDF 拖拽上传，节点点击侧边栏 |
| `components/ChatPanel.tsx` | Vercel AI SDK `useChat`，自动注入选中节点上下文 |
| `components/PaperDropZone.tsx` | PDF 文件上传 + 代码仓库路径/GitHub URL 输入 |
| `lib/api.ts` | FastAPI 全端点 TypeScript 客户端，含节点格式自动正规化 |
| `lib/graph-utils.ts` | 后端 JSON ↔ React Flow 节点/边转换，年份颜色编码 |
| `app/api/chat/route.ts` | LangGraph SSE 流转换代理（`\r\n` 正规化，Vercel AI SDK v4 协议） |

#### 已修复的关键 Bug

| Bug | 根因 | 修复方案 |
|-----|-----|---------|
| 发送消息无回复 | LangGraph SSE 用 `\r\n` 换行，解析器只处理 `\n`，导致事件块无法切割 | 响应文本先做 `\r\n → \n` 正规化 |
| `Content-Type` 不兼容 | 返回了 `text/event-stream`，Vercel AI SDK v4 需要 `text/plain; charset=utf-8` | 修正响应头 |
| 上传 PDF 后崩溃 | 后端图谱以平铺格式存储节点，前端期望嵌套 `data` 字段 | 在 `api.ts` 增加 `normalizeGraph()` 自动转换 |
| HumanMessage 被渲染 | 缺少消息类型过滤 | 增加 `isAiMsg()` 过滤器 |

---

## 快速启动

### 环境要求

- Python 3.10+，conda 环境 `nanobot`
- Node.js 18+
- DashScope API Key（通义千问）

首次配置或重建 `nanobot` 环境时，在仓库根目录安装统一依赖：

```powershell
conda activate nanobot
python -m pip install -e ".[dev]"
python -m pip install -r backend/requirements.txt
```

### 1. 启动 LangGraph Agent

```powershell
conda activate nanobot
cd D:\AgentForPaper_dachuang\Agent-for-paper
langgraph dev
# → http://127.0.0.1:2024
# → LangSmith Studio 自动打开
```

### 2. 启动 FastAPI 后端

```powershell
conda activate nanobot
cd D:\AgentForPaper_dachuang\Agent-for-paper\backend
python -m uvicorn main:app --reload --port 8000
# → http://127.0.0.1:8000
```

### 3. 启动 Next.js 前端

```powershell
cd frontend
Copy-Item .env.local.example .env.local   # 首次需要复制并填写配置
npm install
npm run dev
# → http://localhost:3000
```

前端环境变量（`frontend/.env.local`）说明：

```env
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000   # FastAPI 后端地址
LANGGRAPH_API_URL=http://127.0.0.1:2024         # LangGraph 本地服务
LANGGRAPH_API_KEY=                               # 本地开发留空
LANGGRAPH_ASSISTANT_ID=agent                     # 图名称，与 langgraph.json 一致
```

---

## 核心使用场景

| # | 场景描述 | 所用 Agent |
|---|---------|-----------|
| 1 | 上传论文 PDF，自动入库并添加到知识图谱 | 前端直接调用后端 |
| 2 | 「帮我搜索最近扩散模型的论文」 | `paper_search_expert` |
| 3 | 「分析这篇论文的核心贡献」 | `paper_analyze_expert` |
| 4 | 「在我上传的论文里找 attention mechanism」 | `rag_expert` |
| 5 | 「推荐与我研究方向相关的论文」 | `rag_expert` + 用户画像 |
| 6 | 「我的代码实现了哪篇论文的方法？」 | `code_expert` + `rag_expert` |
| 7 | 「找出代码里的 TODO，看看有没有论文解决了这些问题」 | `code_expert` + `paper_search_expert` |
| 8 | 「构建我的研究知识图谱」 | `graph_expert` |
| 9 | 「梳理 GAN → Diffusion 的技术发展脉络」 | `paper_search_expert` |
| 10 | 「记住我的研究方向，以后推荐时参考」 | `profile_expert` |

---

## 待改进事项

| 事项 | 优先级 | 说明 |
|-----|-------|------|
| 对话实时流式输出 | 中 | 当前为完成后一次性显示，体验稍差 |
| 论文间引用关系自动生成边 | 高 | 目前图谱节点孤立，需要解析 references |
| 论文发表年份自动提取 | 低 | 当前 year 字段为空，影响颜色编码 |
| langgraph dev 日志噪声 | 低 | node_modules 变更被误检测，导致大量 "X changes detected" |
| 生产环境部署 | 按需 | Railway（后端）+ Vercel（前端）+ LangGraph Cloud，参见 `DEPLOY.md` |

---

## 目录结构

```
Agent-for-paper/
├── src/agent/              # LangGraph Agent 核心
│   ├── graph.py            #   多 Agent Supervisor 图
│   ├── state.py            #   状态定义
│   └── tools/              #   工具集
│       ├── arxiv.py
│       ├── web_search.py
│       ├── file_ops.py
│       ├── paper_graph.py
│       └── rag.py
├── backend/                # FastAPI 后端
│   ├── main.py
│   ├── routers/            #   路由
│   └── services/           #   核心服务（PDF/代码/向量）
├── frontend/               # Next.js 前端
│   ├── app/
│   │   ├── page.tsx        #   主页面
│   │   └── api/chat/       #   LangGraph SSE 代理
│   ├── components/         #   React 组件
│   └── lib/                #   API 客户端 + 图谱工具
├── workspace/
│   ├── SOUL.md             # Agent 人格定义
│   └── USER.md             # 用户画像（自动更新）
├── skills/                 # 各专家 Agent 提示词
├── langgraph.json          # LangGraph 配置
├── pyproject.toml          # Python 依赖
└── DEPLOY.md               # 生产部署指南
```

---

*AgentForPaper · 让每一篇论文都与你的研究产生连接 🔬*

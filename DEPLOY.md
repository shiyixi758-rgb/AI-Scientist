# AgentForPaper — Deployment Guide

## Architecture

```
[Next.js Frontend (Vercel)]
       |
       |--- REST/multipart -----> [FastAPI Backend (Railway)]
       |                               |-- ChromaDB volume (persistent)
       |                               |-- PDF parser (PyMuPDF)
       |                               |-- Code analyzer (AST)
       |--- SSE stream ---------> [LangGraph Cloud (LangSmith)]
                                       |-- rag_expert / code_expert
                                       |-- paper_search / analyze
                                       |-- graph / profile experts
```

---

## 1. Deploy Backend to Railway

### Steps

1. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub Repo  
2. Select the repo, set **Root Directory** to `backend/`
3. Add **Environment Variables** in Railway dashboard:

| Variable | Value |
|---|---|
| `DASHSCOPE_API_KEY` | your DashScope API key |
| `CHROMA_DIR` | `/data/.chroma` |
| `WORKSPACE_DIR` | `/data` |
| `ALLOWED_ORIGINS` | `https://your-app.vercel.app` |

4. Add a **Volume** in Railway: mount path = `/data`
5. Once deployed, copy the Railway URL (e.g. `https://backend-production-xxxx.railway.app`)

---

## 2. Deploy Frontend to Vercel

### Steps

1. Go to [vercel.com](https://vercel.com) → New Project → Import from GitHub  
2. Set **Root Directory** to `frontend/`
3. Add **Environment Variables** in Vercel dashboard:

| Variable | Value |
|---|---|
| `NEXT_PUBLIC_BACKEND_URL` | Railway backend URL from step above |
| `LANGGRAPH_API_URL` | `https://api.smith.langchain.com` |
| `LANGGRAPH_API_KEY` | `lsv2_pt_xxxx...`（从 LangSmith 获取你的 API Key） |
| `LANGGRAPH_ASSISTANT_ID` | `agent` |

4. Deploy → Vercel will build and give you a `*.vercel.app` URL

---

## 3. Configure LangGraph Cloud Agent

In [LangSmith](https://smith.langchain.com) → your deployment → Environment Variables, add:

| Variable | Value |
|---|---|
| `BACKEND_URL` | Railway backend URL |
| `DASHSCOPE_API_KEY` | your DashScope API key |

---

## 4. Local Development

### Backend
```bash
cd backend
pip install -r requirements.txt
# Copy .env from parent or set env vars
uvicorn main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
# Edit .env.local with your values
npm run dev   # opens http://localhost:3000
```

### LangGraph Agent
```bash
cd ..  # repo root
# Make sure .env has DASHSCOPE_API_KEY
langgraph dev   # or use LangGraph Studio
```

---

## 5. Usage Flow (MVP Demo)

1. **Open** `http://localhost:3000` — you see the split layout (Graph | Chat)
2. **Drop a PDF** onto the knowledge graph canvas → paper node appears automatically
3. **Add a code repo** via the `</>` button → paste a local folder path
4. **Ask in chat**: "Which paper does my noise-reduction function implement?"  
   → `code_expert` searches your code, `rag_expert` matches to your papers
5. **Click a node** in the graph → sidebar shows details + "ask about this" context
6. **Scene 6 demo**: Upload 100 PDFs + paste repo path → ask "Generate a project overview"

---

## Data Persistence

- ChromaDB is stored in `/data/.chroma` on the Railway volume
- Graph JSON files are stored in `/data/*.json`  
- User profile is at `/data/USER.md`
- All persist across Railway deploys as long as the volume is attached

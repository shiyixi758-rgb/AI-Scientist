/**
 * API client for the AgentForPaper FastAPI backend.
 * All functions communicate with NEXT_PUBLIC_BACKEND_URL.
 */

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL ?? 'http://localhost:8000'

// ── Types ──────────────────────────────────────────────────────────────────────

export interface PaperNode {
  id: string
  type: 'paper'
  position?: { x: number; y: number }
  data: {
    label: string
    abstract?: string
    year?: string
    file_path?: string
  }
}

export interface CodeNode {
  id: string
  type: 'code'
  position?: { x: number; y: number }
  data: {
    label: string
    path?: string
    python_files?: number
  }
}

export type GraphNode = PaperNode | CodeNode

export interface GraphEdge {
  id?: string
  source: string
  target: string
  label: string
}

export interface KnowledgeGraph {
  nodes: GraphNode[]
  edges: GraphEdge[]
}

export interface IngestPdfResult {
  status: string
  paper_id: string
  title: string
  abstract: string
  num_pages: number
  node: GraphNode
}

export interface RecommendResult {
  paper_id: string
  title: string
  section: string
  snippet: string
  score: number
}

// ── Normalisation ──────────────────────────────────────────────────────────────

/**
 * The backend stores graph nodes in a flat format:
 *   { id, type, label, year, abstract, ... }
 * The frontend expects a nested format:
 *   { id, type, data: { label, year, abstract, ... } }
 *
 * This function converts either format to the nested GraphNode format.
 */
function normalizeNode(raw: Record<string, unknown>): GraphNode {
  // Already nested
  if (raw.data && typeof raw.data === 'object') {
    return raw as unknown as GraphNode
  }
  // Flat format — promote all fields except id/type into data
  const { id, type, ...rest } = raw
  return {
    id: String(id ?? ''),
    type: (type === 'code' ? 'code' : 'paper') as 'paper' | 'code',
    data: { label: String(rest.label ?? id ?? ''), ...rest } as { label: string },
  }
}

function normalizeGraph(raw: { nodes?: unknown[]; edges?: unknown[] }): KnowledgeGraph {
  return {
    nodes: (raw.nodes ?? []).map(n => normalizeNode(n as Record<string, unknown>)),
    edges: (raw.edges ?? []) as GraphEdge[],
  }
}

// ── PDF Ingestion ──────────────────────────────────────────────────────────────

export async function ingestPdf(file: File): Promise<IngestPdfResult> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BACKEND}/ingest/pdf`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.text()
    throw new Error(`PDF ingestion failed: ${err}`)
  }
  return res.json()
}

// ── Repo Ingestion ─────────────────────────────────────────────────────────────

export async function ingestRepo(payload: { path?: string; github_url?: string }) {
  const res = await fetch(`${BACKEND}/ingest/repo`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

// ── Knowledge Graph ────────────────────────────────────────────────────────────

export async function fetchGraph(name: string): Promise<KnowledgeGraph> {
  const res = await fetch(`${BACKEND}/graph/${name}`)
  if (!res.ok) return { nodes: [], edges: [] }
  return normalizeGraph(await res.json())
}

export async function listGraphs(): Promise<string[]> {
  const res = await fetch(`${BACKEND}/graph/list`)
  if (!res.ok) return []
  const data = await res.json()
  return data.graphs ?? []
}

export async function saveGraph(name: string, graph: KnowledgeGraph): Promise<void> {
  await fetch(`${BACKEND}/graph/${name}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(graph),
  })
}

export async function addNodeToGraph(name: string, node: GraphNode): Promise<KnowledgeGraph> {
  const res = await fetch(`${BACKEND}/graph/${name}/node`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(node),
  })
  if (!res.ok) throw new Error(await res.text())
  return normalizeGraph(await res.json())
}

// ── Recommend ──────────────────────────────────────────────────────────────────

export async function recommend(query: string, n = 5): Promise<RecommendResult[]> {
  const url = new URL(`${BACKEND}/recommend`)
  url.searchParams.set('query', query)
  url.searchParams.set('n', String(n))
  const res = await fetch(url)
  if (!res.ok) return []
  const data = await res.json()
  return data.recommendations ?? []
}

// ── Ingested Papers ────────────────────────────────────────────────────────────

export async function listPapers(): Promise<PaperNode[]> {
  const res = await fetch(`${BACKEND}/search/papers`)
  if (!res.ok) return []
  const data = await res.json()
  return (data.papers ?? []).map((m: Record<string, string>) => ({
    id: m.paper_id,
    type: 'paper' as const,
    data: { label: m.title ?? m.paper_id, abstract: '', year: m.year ?? '', file_path: m.file_path ?? '' },
  }))
}

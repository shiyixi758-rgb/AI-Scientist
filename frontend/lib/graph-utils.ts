/**
 * Utilities to convert backend graph JSON ↔ React Flow nodes/edges.
 */

import type { Node, Edge } from '@xyflow/react'
import type { GraphNode, GraphEdge, KnowledgeGraph } from './api'

// Year → hue for paper node colour coding
const YEAR_COLORS: Record<string, string> = {
  '2024': '#4f6ef7',
  '2023': '#7c3aed',
  '2022': '#db2777',
  '2021': '#d97706',
  '2020': '#059669',
}
const DEFAULT_PAPER_COLOR = '#6b7280'
const CODE_COLOR = '#16a34a'

export function toFlowNodes(graphNodes: GraphNode[]): Node[] {
  return graphNodes.map((n, idx) => {
    const col = n.type === 'paper'
      ? (YEAR_COLORS[(n.data as { year?: string }).year ?? ''] ?? DEFAULT_PAPER_COLOR)
      : CODE_COLOR

    return {
      id: n.id,
      type: n.type === 'paper' ? 'paperNode' : 'codeNode',
      position: n.position ?? { x: (idx % 5) * 220, y: Math.floor(idx / 5) * 160 },
      data: {
        ...n.data,
        type: n.type,
        color: col,
      },
      style: {
        background: col + '22',
        border: `2px solid ${col}`,
        borderRadius: n.type === 'paper' ? '50%' : '8px',
        width: 140,
        height: 140,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        textAlign: 'center',
        fontSize: 11,
        padding: 8,
        cursor: 'pointer',
      },
    }
  })
}

export function toFlowEdges(graphEdges: GraphEdge[]): Edge[] {
  const EDGE_COLORS: Record<string, string> = {
    cites: '#4f6ef7',
    implements: '#16a34a',
    contradicts: '#ef4444',
    'evolves-from': '#f59e0b',
    'todo-relates-to': '#8b5cf6',
    'relates-to': '#9ca3af',
  }

  return graphEdges.map((e, idx) => ({
    id: e.id ?? `e-${idx}`,
    source: e.source,
    target: e.target,
    label: e.label,
    animated: e.label === 'todo-relates-to',
    style: { stroke: EDGE_COLORS[e.label] ?? '#9ca3af', strokeWidth: 2 },
    labelStyle: { fontSize: 10, fill: '#374151' },
    labelBgStyle: { fill: '#ffffff', fillOpacity: 0.8 },
  }))
}

export function fromFlowGraph(nodes: Node[], edges: Edge[]): KnowledgeGraph {
  return {
    nodes: nodes.map(n => {
      const { color: _color, type: _type, ...data } = n.data
      return {
        id: n.id,
        type: n.type === 'codeNode' ? 'code' : 'paper',
        data: data as { label: string },
        position: n.position,
      }
    }),
    edges: edges.map(e => ({
      id: e.id,
      source: e.source,
      target: e.target,
      label: (e.label as string) ?? 'relates-to',
    })),
  }
}

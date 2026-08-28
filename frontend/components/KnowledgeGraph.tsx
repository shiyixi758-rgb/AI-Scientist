'use client'

/**
 * KnowledgeGraph — React Flow canvas for the paper + code knowledge graph.
 *
 * Features:
 * - Loads graph from backend on mount
 * - Renders paper nodes (circles) and code nodes (squares)
 * - Supports drag-and-drop PDF files directly onto the canvas
 * - Saves layout changes back to the backend
 * - Emits onNodeSelect when a node is clicked
 */

import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  addEdge,
  useNodesState,
  useEdgesState,
  BackgroundVariant,
  type Connection,
  type NodeTypes,
  type Node as FlowNode,
  type Edge as FlowEdge,
  type NodeProps,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'

import { fetchGraph, ingestPdf, addNodeToGraph, saveGraph } from '@/lib/api'
import { toFlowNodes, toFlowEdges, fromFlowGraph } from '@/lib/graph-utils'
import type { GraphNode } from '@/lib/api'

// ── Node data types ────────────────────────────────────────────────────────────

type PaperData = { label: string; abstract?: string; year?: string; color?: string; type?: string }
type CodeData = { label: string; path?: string; python_files?: number; color?: string; type?: string }
type AnyNodeData = PaperData & CodeData

// ── Custom node renderers ──────────────────────────────────────────────────────

function PaperNodeComponent({ data }: NodeProps<FlowNode<AnyNodeData>>) {
  return (
    <div className="flex items-center justify-center text-center p-2 w-full h-full" style={{ fontSize: 11, lineHeight: 1.3 }}>
      <span className="text-[#e2e8f0] font-medium leading-tight">
        {(data.label ?? '').slice(0, 60)}{(data.label ?? '').length > 60 ? '…' : ''}
      </span>
    </div>
  )
}

function CodeNodeComponent({ data }: NodeProps<FlowNode<AnyNodeData>>) {
  return (
    <div className="flex flex-col items-center justify-center text-center p-2 w-full h-full gap-1" style={{ fontSize: 11, lineHeight: 1.3 }}>
      <span style={{ fontSize: 18 }}>{'</>'}</span>
      <span className="text-[#e2e8f0] font-medium leading-tight">
        {(data.label ?? '').slice(0, 40)}{(data.label ?? '').length > 40 ? '…' : ''}
      </span>
    </div>
  )
}

const NODE_TYPES: NodeTypes = {
  paperNode: PaperNodeComponent as unknown as NodeTypes[string],
  codeNode: CodeNodeComponent as unknown as NodeTypes[string],
}

// ── Main component ─────────────────────────────────────────────────────────────

interface Props {
  graphName: string
  pendingNodes: GraphNode[]
  onPendingNodesConsumed: () => void
  onNodeSelect: (node: GraphNode | null) => void
}

export default function KnowledgeGraph({
  graphName,
  pendingNodes,
  onPendingNodesConsumed,
  onNodeSelect,
}: Props) {
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode<AnyNodeData>>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<FlowEdge>([])
  const [isDraggingOver, setIsDraggingOver] = useState(false)
  const [status, setStatus] = useState('')
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const graphLoaded = useRef(false)

  // ── Load graph on mount ───────────────────────────────────────────────────────

  useEffect(() => {
    let cancelled = false
    graphLoaded.current = false
    fetchGraph(graphName).then(g => {
      if (cancelled) return
      setNodes(toFlowNodes(g.nodes) as FlowNode<AnyNodeData>[])
      setEdges(toFlowEdges(g.edges))
      graphLoaded.current = true
    })
    return () => {
      cancelled = true
    }
  }, [graphName, setNodes, setEdges])

  // ── Consume pending nodes (from PDF drop zone) ────────────────────────────────

  useEffect(() => {
    if (!pendingNodes.length) return
    const run = async () => {
      for (const pn of pendingNodes) {
        const updatedGraph = await addNodeToGraph(graphName, pn)
        setNodes(toFlowNodes(updatedGraph.nodes) as FlowNode<AnyNodeData>[])
        setEdges(toFlowEdges(updatedGraph.edges))
      }
    }
    run()
    onPendingNodesConsumed()
  }, [pendingNodes, graphName, setNodes, setEdges, onPendingNodesConsumed])

  // ── Auto-save on layout change ───────────────────────────────────────────────

  useEffect(() => {
    if (!graphLoaded.current) return
    if (saveTimer.current) clearTimeout(saveTimer.current)
    saveTimer.current = setTimeout(() => {
      saveGraph(graphName, fromFlowGraph(nodes, edges))
    }, 500)
    return () => {
      if (saveTimer.current) clearTimeout(saveTimer.current)
    }
  }, [nodes, edges, graphName])

  // ── Edge creation ────────────────────────────────────────────────────────────

  const onConnect = useCallback(
    (connection: Connection) =>
      setEdges(eds =>
        addEdge(
          { ...connection, label: 'relates-to', animated: false } as FlowEdge,
          eds
        )
      ),
    [setEdges]
  )

  // ── Drag-over canvas for PDF drop ────────────────────────────────────────────

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    e.dataTransfer.dropEffect = 'copy'
    setIsDraggingOver(true)
  }, [])

  const onDragLeave = useCallback(() => setIsDraggingOver(false), [])

  const onDrop = useCallback(
    async (e: React.DragEvent) => {
      e.preventDefault()
      setIsDraggingOver(false)
      const files = Array.from(e.dataTransfer.files).filter(f => f.name.endsWith('.pdf'))
      if (!files.length) return

      for (const file of files) {
        setStatus(`Ingesting ${file.name}…`)
        try {
          const result = await ingestPdf(file)
          await addNodeToGraph(graphName, result.node)
          const updated = await fetchGraph(graphName)
          setNodes(toFlowNodes(updated.nodes) as FlowNode<AnyNodeData>[])
          setEdges(toFlowEdges(updated.edges))
          setStatus(`Added: ${result.title}`)
          setTimeout(() => setStatus(''), 3000)
        } catch (err) {
          setStatus(`Error: ${String(err)}`)
          setTimeout(() => setStatus(''), 4000)
        }
      }
    },
    [graphName, setNodes, setEdges]
  )

  // ── Node click ───────────────────────────────────────────────────────────────

  const onNodeClick = useCallback(
    (_: React.MouseEvent, node: FlowNode<AnyNodeData>) => {
      onNodeSelect({
        id: node.id,
        type: node.type === 'codeNode' ? 'code' : 'paper',
        data: node.data as { label: string },
        position: node.position,
      } as GraphNode)
    },
    [onNodeSelect]
  )

  const onPaneClick = useCallback(() => onNodeSelect(null), [onNodeSelect])

  return (
    <div
      className="w-full h-full relative"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      {isDraggingOver && (
        <div className="absolute inset-0 z-50 bg-[#4f6ef7]/10 border-2 border-dashed border-[#4f6ef7] flex items-center justify-center pointer-events-none">
          <span className="text-[#4f6ef7] text-lg font-semibold">Drop PDF to add to graph</span>
        </div>
      )}

      {status && (
        <div className="absolute top-4 left-1/2 -translate-x-1/2 z-40 bg-[#1a1d27] border border-[#4f6ef7] rounded-full px-4 py-1 text-xs text-[#4f6ef7]">
          {status}
        </div>
      )}

      <ReactFlow
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        onNodeClick={onNodeClick as (e: React.MouseEvent, n: FlowNode) => void}
        onPaneClick={onPaneClick}
        nodeTypes={NODE_TYPES}
        fitView
        fitViewOptions={{ padding: 0.2 }}
        deleteKeyCode="Delete"
      >
        <Background variant={BackgroundVariant.Dots} gap={24} size={1} color="#2a2d3e" />
        <Controls style={{ background: '#1a1d27', border: '1px solid #2a2d3e' }} />
        <MiniMap
          style={{ background: '#1a1d27', border: '1px solid #2a2d3e' }}
          nodeColor={n => (n.type === 'codeNode' ? '#16a34a' : '#4f6ef7')}
        />
      </ReactFlow>

      {/* Legend */}
      <div className="absolute bottom-20 left-3 flex flex-col gap-1 text-[10px] text-[#94a3b8] bg-[#1a1d2799] px-3 py-2 rounded-lg border border-[#2a2d3e]">
        <div className="flex items-center gap-2">
          <span className="inline-block w-3 h-3 rounded-full bg-[#4f6ef7]" /> Paper
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-block w-3 h-3 rounded bg-[#16a34a]" /> Code
        </div>
        <div className="mt-1 text-[9px] text-[#64748b]">Drag PDF onto canvas • Delete key removes</div>
      </div>
    </div>
  )
}

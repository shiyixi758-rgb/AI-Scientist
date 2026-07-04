'use client'

import { useState, useCallback } from 'react'
import KnowledgeGraph from '@/components/KnowledgeGraph'
import ChatPanel from '@/components/ChatPanel'
import PaperDropZone from '@/components/PaperDropZone'
import type { GraphNode, GraphEdge } from '@/lib/api'

export default function Home() {
  const [graphName, setGraphName] = useState('main')
  const [pendingNodes, setPendingNodes] = useState<GraphNode[]>([])
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)

  const handlePdfIngested = useCallback((node: GraphNode) => {
    setPendingNodes(prev => [...prev, node])
  }, [])

  const handleNodeSelect = useCallback((node: GraphNode | null) => {
    setSelectedNode(node)
    setSidebarOpen(!!node)
  }, [])

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#0f1117]">
      {/* Left panel: Knowledge Graph (60%) */}
      <div className="relative flex flex-col" style={{ width: '60%', minWidth: 400 }}>
        {/* Top bar */}
        <div className="flex items-center gap-3 px-4 py-3 border-b border-[#2a2d3e] bg-[#1a1d27]">
          <span className="text-xs font-semibold text-[#4f6ef7] tracking-widest uppercase">
            Knowledge Graph
          </span>
          <div className="flex-1" />
          <input
            className="bg-[#0f1117] border border-[#2a2d3e] rounded-md px-2 py-1 text-xs text-[#e2e8f0] w-32"
            value={graphName}
            onChange={e => setGraphName(e.target.value)}
            placeholder="graph name"
            title="Graph name"
          />
          <span className="text-[10px] text-[#94a3b8]">Drop PDFs onto graph</span>
        </div>

        {/* Graph canvas */}
        <div className="flex-1 relative">
          <KnowledgeGraph
            graphName={graphName}
            pendingNodes={pendingNodes}
            onPendingNodesConsumed={() => setPendingNodes([])}
            onNodeSelect={handleNodeSelect}
          />
          {/* PDF drop zone overlay (bottom strip) */}
          <div className="absolute bottom-4 left-1/2 -translate-x-1/2 w-72">
            <PaperDropZone onIngested={handlePdfIngested} />
          </div>
        </div>

        {/* Node detail sidebar */}
        {sidebarOpen && selectedNode && (
          <div className="absolute right-0 top-0 h-full w-72 bg-[#1a1d27] border-l border-[#2a2d3e] z-50 flex flex-col overflow-hidden shadow-2xl">
            <div className="flex items-center justify-between px-4 py-3 border-b border-[#2a2d3e]">
              <span className="text-xs font-semibold text-[#e2e8f0] truncate">
                {selectedNode.data.label}
              </span>
              <button
                onClick={() => setSidebarOpen(false)}
                className="text-[#94a3b8] hover:text-white text-lg ml-2 leading-none"
              >
                ×
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-4 text-xs text-[#94a3b8] space-y-3">
              <div>
                <span className="text-[#4f6ef7] font-medium">Type: </span>
                <span className="capitalize">{selectedNode.type}</span>
              </div>
              <div>
                <span className="text-[#4f6ef7] font-medium">ID: </span>
                <span className="font-mono">{selectedNode.id}</span>
              </div>
              {selectedNode.type === 'paper' && (
                <>
                  {selectedNode.data.year && (
                    <div><span className="text-[#4f6ef7] font-medium">Year: </span>{selectedNode.data.year}</div>
                  )}
                  {selectedNode.data.abstract && (
                    <div>
                      <span className="text-[#4f6ef7] font-medium block mb-1">Abstract:</span>
                      <p className="leading-relaxed">{selectedNode.data.abstract}</p>
                    </div>
                  )}
                </>
              )}
              {selectedNode.type === 'code' && (
                <div>
                  <span className="text-[#4f6ef7] font-medium">Path: </span>
                  <span className="font-mono break-all">{(selectedNode.data as { path?: string }).path}</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Divider */}
      <div className="w-px bg-[#2a2d3e] flex-shrink-0" />

      {/* Right panel: Chat (40%) */}
      <div className="flex flex-col" style={{ width: '40%' }}>
        <ChatPanel selectedNode={selectedNode} />
      </div>
    </div>
  )
}

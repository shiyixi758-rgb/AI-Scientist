'use client'

/**
 * ChatPanel — streaming chat with the AgentForPaper LangGraph agent.
 *
 * Uses the Vercel AI SDK `useChat` hook which calls /api/chat (our proxy route).
 * When a graph node is selected, it is automatically injected as context into
 * the next user message.
 */

import React, { useEffect, useRef, useState } from 'react'
import { useChat } from 'ai/react'
import type { GraphNode } from '@/lib/api'

interface Props {
  selectedNode: GraphNode | null
}

export default function ChatPanel({ selectedNode }: Props) {
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const [threadId, setThreadId] = useState<string | undefined>()
  const [nodeContext, setNodeContext] = useState<string>('')

  const { messages, input, handleInputChange, handleSubmit, isLoading, error } = useChat({
    api: '/api/chat',
    body: { thread_id: threadId },
    onResponse(response) {
      const tid = response.headers.get('X-Thread-Id')
      if (tid) setThreadId(tid)
    },
  })

  // Inject selected node context into the input when node changes
  useEffect(() => {
    if (!selectedNode) {
      setNodeContext('')
      return
    }
    const ctx =
      selectedNode.type === 'paper'
        ? `[Context: Paper "${selectedNode.data.label}" (ID: ${selectedNode.id})] `
        : `[Context: Code file "${selectedNode.data.label}" (ID: ${selectedNode.id})] `
    setNodeContext(ctx)
  }, [selectedNode])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const onSubmit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    if (!input.trim()) return
    // Prepend node context to the actual message
    const originalInput = input
    if (nodeContext) {
      // Temporarily modify the form value — we pass it via the input object
      handleSubmit(e, {
        data: { prefixedContent: nodeContext + originalInput },
      })
    } else {
      handleSubmit(e)
    }
  }

  return (
    <div className="flex flex-col h-full bg-[#0f1117]">
      {/* Header */}
      <div className="flex items-center gap-3 px-4 py-3 border-b border-[#2a2d3e] bg-[#1a1d27]">
        <div className="w-2 h-2 rounded-full bg-[#22c55e] animate-pulse" />
        <span className="text-xs font-semibold text-[#4f6ef7] tracking-widest uppercase">
          AgentForPaper
        </span>
        {selectedNode && (
          <span className="ml-auto text-[10px] text-[#94a3b8] bg-[#2a2d3e] rounded-full px-2 py-0.5 truncate max-w-[140px]">
            @ {selectedNode.data.label}
          </span>
        )}
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-4 space-y-3">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full gap-4 text-center">
            <div className="text-4xl">🔬</div>
            <p className="text-[#94a3b8] text-sm max-w-xs">
              Ask me about papers, your code, or connections between them.
              <br />
              <span className="text-[10px] mt-2 block text-[#64748b]">
                Drag PDFs onto the graph • Drop a repo path to analyze code
              </span>
            </p>
            <div className="grid grid-cols-1 gap-2 w-full max-w-xs">
              {SUGGESTIONS.map(s => (
                <button
                  key={s}
                  onClick={() => handleInputChange({ target: { value: s } } as React.ChangeEvent<HTMLInputElement>)}
                  className="text-left text-xs bg-[#1a1d27] border border-[#2a2d3e] rounded-xl px-3 py-2 text-[#94a3b8] hover:border-[#4f6ef7] hover:text-[#e2e8f0] transition-colors"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map(m => (
          <div key={m.id} className={m.role === 'user' ? 'flex justify-end' : 'flex justify-start'}>
            <div className={m.role === 'user' ? 'msg-user' : 'msg-assistant'}>
              <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed">
                {m.content}
              </pre>
            </div>
          </div>
        ))}

        {isLoading && (
          <div className="flex justify-start">
            <div className="msg-assistant">
              <div className="dot-blink flex gap-1 py-1">
                <span className="w-1.5 h-1.5 rounded-full bg-[#94a3b8] inline-block" />
                <span className="w-1.5 h-1.5 rounded-full bg-[#94a3b8] inline-block" />
                <span className="w-1.5 h-1.5 rounded-full bg-[#94a3b8] inline-block" />
              </div>
            </div>
          </div>
        )}

        {error && (
          <div className="text-xs text-red-400 bg-red-900/20 border border-red-800 rounded-xl px-3 py-2">
            Error: {error.message}
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input */}
      <div className="border-t border-[#2a2d3e] p-3 bg-[#1a1d27]">
        {nodeContext && (
          <div className="text-[10px] text-[#4f6ef7] mb-1.5 px-1">
            Context: {nodeContext}
          </div>
        )}
        <form onSubmit={onSubmit} className="flex gap-2">
          <input
            className="flex-1 bg-[#0f1117] border border-[#2a2d3e] rounded-xl px-4 py-2.5 text-sm text-[#e2e8f0] placeholder-[#475569] focus:outline-none focus:border-[#4f6ef7] transition-colors"
            value={input}
            onChange={handleInputChange}
            placeholder="Ask about papers, code, or research…"
            disabled={isLoading}
            autoFocus
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="bg-[#4f6ef7] hover:bg-[#3b55e6] disabled:opacity-40 disabled:cursor-not-allowed text-white rounded-xl px-4 py-2.5 text-sm font-medium transition-colors"
          >
            Send
          </button>
        </form>
      </div>
    </div>
  )
}

const SUGGESTIONS = [
  '📄 Recommend papers from my library based on my current work',
  '🔍 Which paper does my noise-reduction code implement?',
  '📊 Find TODOs in my code that recent papers might address',
  '🔗 Explain the connection between transformer attention and my model',
]

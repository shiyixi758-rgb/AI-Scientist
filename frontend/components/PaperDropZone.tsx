'use client'

/**
 * PaperDropZone — compact bottom bar for uploading PDFs.
 *
 * Also doubles as a repo ingestion trigger (text input for local path / GitHub URL).
 * Emits onIngested(node) when a PDF is successfully processed.
 */

import React, { useCallback, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { ingestPdf, ingestRepo } from '@/lib/api'
import type { GraphNode } from '@/lib/api'

interface Props {
  onIngested: (node: GraphNode) => void
}

export default function PaperDropZone({ onIngested }: Props) {
  const [status, setStatus] = useState<{ text: string; ok: boolean } | null>(null)
  const [repoInput, setRepoInput] = useState('')
  const [showRepo, setShowRepo] = useState(false)

  const showMsg = (text: string, ok: boolean) => {
    setStatus({ text, ok })
    setTimeout(() => setStatus(null), 3500)
  }

  const onDrop = useCallback(
    async (accepted: File[]) => {
      const pdfs = accepted.filter(f => f.name.toLowerCase().endsWith('.pdf'))
      if (!pdfs.length) { showMsg('Only PDF files are accepted.', false); return }
      for (const file of pdfs) {
        showMsg(`Ingesting ${file.name}…`, true)
        try {
          const result = await ingestPdf(file)
          onIngested(result.node)
          showMsg(`Added: ${result.title.slice(0, 40)}`, true)
        } catch (err) {
          showMsg(`Failed: ${String(err).slice(0, 60)}`, false)
        }
      }
    },
    [onIngested]
  )

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'application/pdf': ['.pdf'] },
    noClick: false,
  })

  const handleRepoSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!repoInput.trim()) return
    showMsg('Analyzing repo…', true)
    try {
      const isGithub = repoInput.startsWith('http')
      const result = await ingestRepo(
        isGithub ? { github_url: repoInput } : { path: repoInput }
      )
      onIngested(result.node)
      showMsg(`Repo added: ${result.node.data.label}`, true)
      setRepoInput('')
      setShowRepo(false)
    } catch (err) {
      showMsg(`Repo error: ${String(err).slice(0, 60)}`, false)
    }
  }

  return (
    <div className="flex flex-col gap-2">
      {/* Status toast */}
      {status && (
        <div
          className={`text-xs px-3 py-1.5 rounded-full text-center border ${
            status.ok
              ? 'bg-[#1a2533] border-[#4f6ef7] text-[#4f6ef7]'
              : 'bg-[#2a1a1a] border-red-700 text-red-400'
          }`}
        >
          {status.text}
        </div>
      )}

      <div className="flex gap-2">
        {/* PDF drop zone */}
        <div
          {...getRootProps()}
          className={`flex-1 flex items-center justify-center gap-2 px-3 py-2 rounded-xl border-2 border-dashed cursor-pointer text-xs transition-colors ${
            isDragActive
              ? 'border-[#4f6ef7] bg-[#4f6ef7]/10 text-[#4f6ef7]'
              : 'border-[#2a2d3e] text-[#64748b] hover:border-[#4f6ef7] hover:text-[#94a3b8]'
          }`}
        >
          <input {...getInputProps()} />
          <span className="text-base">📄</span>
          <span>{isDragActive ? 'Drop PDF here' : 'Upload PDF'}</span>
        </div>

        {/* Repo button */}
        <button
          onClick={() => setShowRepo(s => !s)}
          className="px-3 py-2 rounded-xl border-2 border-dashed border-[#2a2d3e] text-xs text-[#64748b] hover:border-[#16a34a] hover:text-[#94a3b8] transition-colors"
          title="Add code repository"
        >
          {'</>'}
        </button>
      </div>

      {/* Repo input */}
      {showRepo && (
        <form onSubmit={handleRepoSubmit} className="flex gap-2">
          <input
            className="flex-1 bg-[#0f1117] border border-[#2a2d3e] rounded-xl px-3 py-1.5 text-xs text-[#e2e8f0] placeholder-[#475569] focus:outline-none focus:border-[#16a34a]"
            value={repoInput}
            onChange={e => setRepoInput(e.target.value)}
            placeholder="Local path or GitHub URL"
            autoFocus
          />
          <button
            type="submit"
            className="bg-[#16a34a] hover:bg-[#15803d] text-white rounded-xl px-3 py-1.5 text-xs font-medium transition-colors"
          >
            Add
          </button>
        </form>
      )}
    </div>
  )
}

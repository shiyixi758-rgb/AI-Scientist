/**
 * Next.js API route: proxies chat to LangGraph, returns Vercel AI SDK data stream.
 *
 * Strategy: collect the full LangGraph SSE stream, extract the AI reply,
 * then return it in one shot as a valid Vercel AI SDK v4 data stream.
 * This avoids all real-time transform complexity and is easier to debug.
 */

import { NextRequest } from 'next/server'

const LANGGRAPH_API_URL = process.env.LANGGRAPH_API_URL ?? ''
const LANGGRAPH_API_KEY = process.env.LANGGRAPH_API_KEY ?? ''
const ASSISTANT_ID   = process.env.LANGGRAPH_ASSISTANT_ID ?? 'agent'

/* ------------------------------------------------------------------ */
/* Helpers                                                              */
/* ------------------------------------------------------------------ */

function msgContentToStr(msg: Record<string, unknown>): string {
  const c = msg.content
  if (typeof c === 'string') return c
  if (Array.isArray(c)) {
    return c
      .map((p) =>
        typeof p === 'string'
          ? p
          : p && typeof p === 'object' && 'text' in p
            ? String((p as { text?: string }).text ?? '')
            : ''
      )
      .join('')
  }
  return ''
}

function isAiMsg(msg: Record<string, unknown>): boolean {
  const t = String(msg.type ?? msg.role ?? '').toLowerCase()
  return t === 'ai' || t === 'assistant' || t === 'aimessage' || t === 'aimessagechunk'
}

/** Parse a raw SSE text blob into {event, data} objects.
 *  Handles \n, \r\n, and \r line endings. */
function parseSse(raw: string): Array<{ event: string; data: unknown }> {
  const results: Array<{ event: string; data: unknown }> = []
  let currentEvent = ''
  const dataParts: string[] = []

  // Normalise to \n so empty lines are always '' regardless of origin OS
  const lines = raw.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n')

  function flush() {
    if (currentEvent || dataParts.length > 0) {
      const joined = dataParts.join('\n')
      let data: unknown = null
      if (joined) {
        try { data = JSON.parse(joined) } catch { data = joined }
      }
      results.push({ event: currentEvent || 'message', data })
    }
    currentEvent = ''
    dataParts.length = 0
  }

  for (const line of lines) {
    if (line === '')            { flush(); continue }
    if (line.startsWith('event:')) { currentEvent = line.slice(6).trim(); continue }
    if (line.startsWith('data:'))  { dataParts.push(line.slice(5).replace(/^ /, '')); continue }
  }
  flush() // handle trailing block without final empty line
  return results
}

/** Extract the AI reply text from all parsed SSE events. */
function extractReply(events: Array<{ event: string; data: unknown }>): string {
  // Prefer messages-tuple events (streaming tokens) — collect all AI chunks
  const chunks: string[] = []
  for (const { event, data } of events) {
    if (event === 'messages' && Array.isArray(data) && data.length >= 1) {
      const msg = data[0] as Record<string, unknown>
      if (isAiMsg(msg)) {
        const t = msgContentToStr(msg)
        if (t) chunks.push(t)
      }
    }
  }
  if (chunks.length > 0) {
    // LangGraph may send cumulative chunks (each contains the full text so far).
    // Return the longest one (= final accumulated content).
    return chunks.reduce((a, b) => (b.length > a.length ? b : a), '')
  }

  // Fallback: use the final "values" snapshot
  for (let i = events.length - 1; i >= 0; i--) {
    const { event, data } = events[i]
    if (event === 'values' && data && typeof data === 'object') {
      const msgs = (data as { messages?: unknown[] }).messages
      if (Array.isArray(msgs)) {
        for (let j = msgs.length - 1; j >= 0; j--) {
          const m = msgs[j] as Record<string, unknown>
          if (isAiMsg(m)) {
            const t = msgContentToStr(m)
            if (t) return t
          }
        }
      }
    }
  }

  return ''
}

/* ------------------------------------------------------------------ */
/* Route handler                                                        */
/* ------------------------------------------------------------------ */

export async function POST(req: NextRequest) {
  const body = await req.json()
  const messages = [...(body.messages ?? [])]
  const thread_id: string | undefined = body.thread_id
  const prefixedContent = body.data?.prefixedContent
  if (typeof prefixedContent === 'string' && messages.length > 0) {
    messages[messages.length - 1] = {
      ...messages[messages.length - 1],
      content: prefixedContent,
    }
  }

  console.log('[chat] POST —', messages.length, 'msg(s), thread:', thread_id ?? 'new')

  /* --- Dev-mode stub when LangGraph is not configured --- */
  if (!LANGGRAPH_API_URL) {
    const lastMsg = String(messages[messages.length - 1]?.content ?? '')
    return aiDataStreamResponse(
      `[LangGraph not configured]\n\nYou said: "${lastMsg}"\n\nSet LANGGRAPH_API_URL in .env.local.`,
      undefined
    )
  }

  const hdrs: Record<string, string> = { 'Content-Type': 'application/json' }
  if (LANGGRAPH_API_KEY) hdrs['x-api-key'] = LANGGRAPH_API_KEY

  /* --- Create or reuse thread --- */
  let threadId = thread_id
  if (!threadId) {
    const tr = await fetch(`${LANGGRAPH_API_URL}/threads`, {
      method: 'POST', headers: hdrs, body: JSON.stringify({}),
    })
    if (!tr.ok) {
      console.error('[chat] thread create failed:', tr.status, await tr.text())
      return new Response('Failed to create LangGraph thread', { status: 502 })
    }
    threadId = (await tr.json()).thread_id as string
    console.log('[chat] created thread', threadId)
  }

  /* --- Stream from LangGraph --- */
  const runRes = await fetch(
    `${LANGGRAPH_API_URL}/threads/${threadId}/runs/stream`,
    {
      method: 'POST',
      headers: { ...hdrs, Accept: 'text/event-stream' },
      body: JSON.stringify({
        assistant_id: ASSISTANT_ID,
        input: { messages },
        stream_mode: ['messages-tuple', 'values'],
      }),
    }
  )

  if (!runRes.ok || !runRes.body) {
    const err = await runRes.text().catch(() => '')
    console.error('[chat] LangGraph run failed:', runRes.status, err.slice(0, 200))
    return new Response(`LangGraph error: ${runRes.status}`, { status: 502 })
  }

  /* --- Collect full SSE response text --- */
  const rawText = await runRes.text()
  console.log('[chat] raw SSE length:', rawText.length, 'chars')
  console.log('[chat] raw SSE preview:', rawText.slice(0, 500))

  /* --- Parse and extract reply --- */
  const events = parseSse(rawText)
  console.log('[chat] parsed', events.length, 'SSE events:', events.map(e => e.event).join(', '))

  const reply = extractReply(events)
  console.log('[chat] extracted reply:', reply.slice(0, 200))

  return aiDataStreamResponse(reply || '（Agent 无回复）', threadId)
}

/* ------------------------------------------------------------------ */
/* Build a Vercel AI SDK v4 data stream response                        */
/* ------------------------------------------------------------------ */
function aiDataStreamResponse(text: string, threadId: string | undefined): Response {
  const encoder = new TextEncoder()
  const stream = new ReadableStream({
    start(controller) {
      // text delta
      controller.enqueue(encoder.encode(`0:${JSON.stringify(text)}\n`))
      // finish signal
      controller.enqueue(
        encoder.encode(`d:${JSON.stringify({ finishReason: 'stop', usage: { promptTokens: 0, completionTokens: 0 } })}\n`)
      )
      controller.close()
    },
  })

  const headers: Record<string, string> = {
    'Content-Type': 'text/plain; charset=utf-8',
    'Cache-Control': 'no-cache',
    'X-Vercel-AI-Data-Stream': 'v1',
  }
  if (threadId) headers['X-Thread-Id'] = threadId

  return new Response(stream, { headers })
}

import React, { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import VideoPlayer from './VideoPlayer.jsx'
import SegmentedText from './SegmentedText.jsx'
import Modal from './Modal.jsx'
import Popover from './Popover.jsx'
import { useAuth } from '../contexts/AuthContext.jsx'
import { useThreads } from '../contexts/ThreadsContext.jsx'
import { apiA2aQuery, apiGetThumbnailUrl } from '../api/client.js'

const MARKDOWN_COMPONENTS = {
  p: ({ children }) => <p className="text-[16px] leading-7 mb-3 last:mb-0" style={{ color: 'var(--text-primary)' }}>{children}</p>,
  strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
  em: ({ children }) => <em>{children}</em>,
  ul: ({ children }) => <ul className="list-disc pl-5 space-y-1 mb-3 text-[16px]" style={{ color: 'var(--text-primary)' }}>{children}</ul>,
  ol: ({ children }) => <ol className="list-decimal pl-5 space-y-1 mb-3 text-[16px]" style={{ color: 'var(--text-primary)' }}>{children}</ol>,
  li: ({ children }) => <li className="leading-7">{children}</li>,
  h1: ({ children }) => <h3 className="text-base font-semibold mt-4 mb-2 first:mt-0" style={{ color: 'var(--text-primary)' }}>{children}</h3>,
  h2: ({ children }) => <h3 className="text-base font-semibold mt-4 mb-2 first:mt-0" style={{ color: 'var(--text-primary)' }}>{children}</h3>,
  h3: ({ children }) => <h4 className="text-[16px] font-semibold mt-3 mb-1.5 first:mt-0" style={{ color: 'var(--text-primary)' }}>{children}</h4>,
  code: ({ children }) => <code className="text-[14px] px-1 py-0.5 rounded font-mono" style={{ background: 'var(--bg-overlay)', color: 'var(--accent-text)' }}>{children}</code>,
  a: ({ children, href }) => <a href={href} target="_blank" rel="noreferrer" className="underline" style={{ color: 'var(--accent-text)' }}>{children}</a>,
}

function MarkdownAnswer({ text }) {
  return <ReactMarkdown components={MARKDOWN_COMPONENTS}>{text}</ReactMarkdown>
}

// Plain-language descriptions, not the implementation detail ("smolagents
// CodeAgent") a tooltip used to be the only explanation for -- flagged in
// design critique raptor-demo-frontend-v2 2026-11-29 as unexplained jargon
// as primary copy on the app's own flagship screen.
const MODES = [
  { id: 'direct', label: 'Direct', desc: 'Searches your knowledge base and answers directly.' },
  { id: 'agent',  label: 'Agent',  desc: 'The assistant plans and runs its own steps to answer.' },
  { id: 'tool',   label: 'Tool',   desc: 'The assistant calls specific tools to answer.' },
]
const DEFAULT_MODE = 'direct', DEFAULT_TOP_K = 5

export default function ChatScreen() {
  const { token } = useAuth()
  const { activeThread, sendFirstMessage, appendMessages } = useThreads()
  const [input, setInput] = useState('')
  const [mode, setMode] = useState(DEFAULT_MODE)
  const [topK, setTopK] = useState(DEFAULT_TOP_K)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const settingsBtnRef = useRef(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [pendingQ, setPendingQ] = useState('')
  const bottomRef = useRef(null)
  const messages = activeThread?.messages || []
  const tuned = mode !== DEFAULT_MODE || topK !== DEFAULT_TOP_K

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, loading])

  const handleAsk = async () => {
    const q = input.trim()
    if (!q || loading) return
    setInput('')
    setError('')
    setPendingQ(q)
    setLoading(true)

    const threadId = activeThread ? activeThread.id : sendFirstMessage(q)

    try {
      const data = await apiA2aQuery(token, { question: q, topK, mode })
      appendMessages(threadId, [{
        question: q,
        answer: data.answer || data.response || JSON.stringify(data),
        sources: data.sources || [],
        chunks_used: data.chunks_used,
      }])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
      setPendingQ('')
    }
  }

  const isEmpty = messages.length === 0 && !loading

  return (
    <div className="flex flex-col flex-1 min-h-0" style={{ background: 'var(--bg-canvas)' }}>
      {/* Slim top bar -- calm default per the pattern already proven on
          Upload/Video Search/History: one small Settings button, not a
          permanently-visible mode switcher + number field on every screen
          including the empty state. */}
      <div className="flex items-center justify-end px-6 py-3 flex-shrink-0 relative" style={{ borderBottom: '1px solid var(--border)' }}>
        <button ref={settingsBtnRef} onClick={() => setSettingsOpen(v => !v)}
          className="btn-secondary text-xs gap-1.5" title="Chat settings">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" className="w-3.5 h-3.5">
            <circle cx="8" cy="8" r="2.2"/>
            <path strokeLinecap="round" d="M8 2v1.3M8 12.7V14M14 8h-1.3M3.3 8H2M12.1 3.9l-.9.9M4.8 11.2l-.9.9M12.1 12.1l-.9-.9M4.8 4.8l-.9-.9"/>
          </svg>
          {MODES.find(m => m.id === mode)?.label}
          {tuned && <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ background: 'var(--accent)' }} />}
        </button>
        <Popover open={settingsOpen} onClose={() => setSettingsOpen(false)} anchorRef={settingsBtnRef} align="right" width={280}>
          <div className="space-y-3">
            <div>
              <span className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Mode</span>
              <div className="space-y-1.5">
                {MODES.map(m => (
                  <button key={m.id} onClick={() => setMode(m.id)}
                    className="w-full text-left px-2.5 py-2 rounded-lg transition-colors"
                    style={{ background: mode === m.id ? 'var(--accent-dim)' : 'transparent' }}>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium" style={{ color: mode === m.id ? 'var(--accent-text)' : 'var(--text-primary)' }}>{m.label}</span>
                    </div>
                    <p className="text-[12px] mt-0.5" style={{ color: 'var(--text-muted)' }}>{m.desc}</p>
                  </button>
                ))}
              </div>
            </div>
            <label className="block">
              <span className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>
                Top K <span className="font-normal" style={{ color: 'var(--text-muted)' }}>(how many sources to retrieve)</span>
              </span>
              <input type="number" min={1} max={50} value={topK}
                onChange={e => setTopK(Number(e.target.value))}
                className="input-field w-20 text-xs py-1" />
            </label>
          </div>
        </Popover>
      </div>

      {/* Transcript */}
      <div className="flex-1 min-h-0 overflow-y-auto">
        {isEmpty ? (
          <div className="h-full flex items-center justify-center">
            <div className="text-center max-w-md px-6">
              <h2 className="text-2xl font-semibold mb-2" style={{ color: 'var(--text-primary)' }}>What can I help with?</h2>
              <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>
                Ask a question about your knowledge base.
              </p>
            </div>
          </div>
        ) : (
          <div className="max-w-[760px] mx-auto px-6 py-8 space-y-8">
            {messages.map((item, i) => <QAItem key={i} item={item} />)}
            {loading && (
              <div className="space-y-4">
                <UserBubble text={pendingQ} />
                <div className="flex items-center gap-2 pl-1">
                  <span className="dot-pulse"><span/><span/><span/></span>
                  <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Thinking… (15–60s)</span>
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {error && <div className="error-box text-xs max-w-[760px] mx-auto w-full mb-3 flex-shrink-0">{error}</div>}

      {/* Composer */}
      <div className="px-6 pb-6 pt-2 flex-shrink-0">
        <div className="max-w-[760px] mx-auto flex gap-2 items-end rounded-2xl p-2"
          style={{ border: '1px solid var(--border-md)', background: 'var(--bg-canvas)' }}>
          <textarea
            className="flex-1 resize-none bg-transparent outline-none text-[16px] px-2 py-1.5 min-h-[28px] max-h-36"
            placeholder="Message Raptor…"
            style={{ color: 'var(--text-primary)' }}
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleAsk() } }}
            rows={1}
            disabled={loading}
          />
          <button onClick={handleAsk} disabled={loading || !input.trim()}
            className="btn-primary w-9 h-9 !p-0 rounded-xl flex-shrink-0">
            <svg viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
              <path d="M3.105 2.289a.75.75 0 00-.826.95l1.414 4.925A1.5 1.5 0 005.135 9.25h6.115a.75.75 0 010 1.5H5.135a1.5 1.5 0 00-1.442 1.086l-1.414 4.926a.75.75 0 00.826.95 28.896 28.896 0 0015.293-7.154.75.75 0 000-1.115A28.897 28.897 0 003.105 2.289z"/>
            </svg>
          </button>
        </div>
      </div>
    </div>
  )
}


function UserBubble({ text }) {
  return (
    <div className="flex justify-end">
      <div className="rounded-2xl rounded-br-md px-4 py-2.5 text-[16px] max-w-[75%] whitespace-pre-wrap break-words"
        style={{ background: 'var(--accent)', color: 'var(--text-on-accent)' }}>
        {text}
      </div>
    </div>
  )
}

function QAItem({ item }) {
  const [showSources, setShowSources] = useState(false)
  return (
    <div className="space-y-4">
      <UserBubble text={item.question} />

      <div>
        <div className="break-words">
          <MarkdownAnswer text={item.answer} />
        </div>
        {(item.chunks_used != null || item.sources?.length > 0) && (
          <div className="flex items-center gap-3 mt-1">
            {item.chunks_used != null && (
              <span className="text-xs" style={{ color: 'var(--text-muted)' }}>{item.chunks_used} chunks</span>
            )}
            {item.sources?.length > 0 && (
              <button onClick={() => setShowSources(true)}
                className="flex items-center gap-1 text-xs font-medium transition-colors"
                style={{ color: 'var(--accent-text)' }}>
                <svg viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.4" className="w-3 h-3">
                  <path strokeLinecap="round" d="M4 7h6M7 4v6"/>
                </svg>
                {item.sources.length} source{item.sources.length !== 1 ? 's' : ''}
              </button>
            )}
          </div>
        )}
      </div>

      {showSources && item.sources?.length > 0 && (
        <SourcesModal sources={item.sources} onClose={() => setShowSources(false)} />
      )}
    </div>
  )
}

function SourcesModal({ sources, onClose }) {
  return (
    <Modal onClose={onClose} maxWidth="max-w-2xl">
      <div className="flex items-center justify-between mb-4 flex-shrink-0">
        <h3 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
          {sources.length} source{sources.length !== 1 ? 's' : ''}
        </h3>
        <button onClick={onClose} aria-label="Close"
          className="btn-ghost w-7 h-7 !p-0">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-4 h-4">
            <path strokeLinecap="round" d="M4 4l8 8M12 4l-8 8"/>
          </svg>
        </button>
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto space-y-2 -mx-1 px-1">
        {sources.map((src, i) => <SourceCard key={i} src={src} rank={i + 1} />)}
      </div>
    </Modal>
  )
}

// Thumbnail-on-top treatment, matching the Video Search segment list this
// was asked to look like -- same reasoning applies here too: a cramped
// side-by-side (or, before that, a one-line header crammed with filename +
// time + score + play) doesn't get any more room in this modal than it did
// in that sidebar, so it reads just as cluttered. A real preview frame also
// gives someone scanning several sources something to recognize a clip by
// before committing to playing it.
function SourceCard({ src, rank }) {
  const { token } = useAuth()
  const [showPlayer, setShowPlayer] = useState(false)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [videoError, setVideoError] = useState(false)
  const [thumbUrl, setThumbUrl] = useState(null)
  const [thumbFailed, setThumbFailed] = useState(false)
  const objectUrlRef = useRef(null)
  const videoRef = useRef(null)
  const meta = src.metadata || {}
  const filename = meta.filename || src.asset_path?.split('/').pop() || `Source ${rank}`
  const isVideo = meta.type === 'videos' || /\.(mp4|mov|avi|mkv|webm|ts|m2ts|mts)$/i.test(filename)
  const hasUrl = !!(src.storage_uri || src.asset_url)
  const videoUrl = src.storage_uri || src.asset_url
  const timeStr = t => t != null ? `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}` : null
  const t0 = timeStr(src.start_time), t1 = timeStr(src.end_time)

  useEffect(() => {
    if (!isVideo || !src.asset_path || !src.version_id) { setThumbFailed(true); return }
    let cancelled = false
    apiGetThumbnailUrl(token, src.asset_path, src.version_id, Math.max(1, Math.round(src.start_time ?? 1)))
      .then(url => {
        if (cancelled) { URL.revokeObjectURL(url); return }
        objectUrlRef.current = url
        setThumbUrl(url)
      })
      .catch(() => { if (!cancelled) setThumbFailed(true) })
    return () => { cancelled = true; if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current) }
  }, [token, isVideo, src.asset_path, src.version_id, src.start_time])

  const handlePlay = () => {
    setShowPlayer(true)
    setVideoError(false)
    setTimeout(() => {
      if (videoRef.current && src.start_time != null) {
        videoRef.current.currentTime = src.start_time
        videoRef.current.play().catch(() => {})
      }
    }, 100)
  }

  return (
    <div className="rounded-xl overflow-hidden" style={{ background: 'var(--bg-raised)', border: '1px solid var(--border)' }}>
      {isVideo && hasUrl && (
        showPlayer ? (
          <div className="bg-black">
            {!videoError ? (
              <VideoPlayer ref={videoRef} src={videoUrl} assetPath={src.asset_path} className="w-full max-h-64"
                onError={() => setVideoError(true)} />
            ) : (
              <div className="rounded-xl px-3 py-2 flex items-center justify-between gap-2"
                style={{ background: 'var(--warning-dim)', border: `1px solid var(--warning-border)` }}>
                <p className="text-[12px]" style={{ color: 'var(--warning-text)' }}>This format can’t play in the browser. Download it to open in a separate player.</p>
                <a href={videoUrl} target="_blank" rel="noreferrer" className="badge text-[11px] flex-shrink-0">↓ Download</a>
              </div>
            )}
          </div>
        ) : (
          <button type="button" onClick={handlePlay} aria-label="Play source" className="relative block w-full aspect-video" style={{ background: '#000' }}>
            {thumbUrl && <img src={thumbUrl} alt="" className="w-full h-full object-cover" />}
            {!thumbUrl && !thumbFailed && <div className="absolute inset-0" style={{ background: 'var(--bg-overlay)' }} />}
            {t0 && (
              <span className="absolute left-2 bottom-2 text-[11px] font-mono font-semibold px-1.5 py-0.5 rounded"
                style={{ background: 'rgba(0,0,0,0.65)', color: 'white' }}>{t0}{t1 ? ` – ${t1}` : ''}</span>
            )}
            <div className="absolute inset-0 flex items-center justify-center transition-opacity opacity-0 hover:opacity-100" style={{ background: 'rgba(0,0,0,0.35)' }}>
              <div className="w-9 h-9 rounded-full flex items-center justify-center" style={{ background: 'rgba(255,255,255,0.9)' }}>
                <svg viewBox="0 0 10 10" fill="black" className="w-3 h-3 ml-0.5"><path d="M2 1.5l6 3.5-6 3.5z"/></svg>
              </div>
            </div>
          </button>
        )
      )}

      <button type="button" onClick={() => setDetailsOpen(v => !v)} aria-expanded={detailsOpen} className="w-full text-left p-3.5">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="text-sm font-medium break-words" style={{ color: 'var(--text-primary)' }}>{filename}</p>
            <div className="flex items-center gap-2 mt-1 flex-wrap">
              <span className="badge text-[11px]">#{rank}</span>
              {!isVideo && t0 && <span className="text-[12px] font-mono" style={{ color: 'var(--accent-text)' }}>{t0}{t1 ? ` – ${t1}` : ''}</span>}
              <span className="text-[12px] font-mono" style={{ color: 'var(--text-secondary)' }}>score {Number(src.score).toFixed(4)}</span>
            </div>
          </div>
          <svg viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.4" className="w-3 h-3 flex-shrink-0 mt-1"
            style={{ color: 'var(--text-muted)', transform: detailsOpen ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s' }}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M3.5 5.25L7 8.75l3.5-3.5"/>
          </svg>
        </div>
      </button>
      {detailsOpen && src.content && (
        <div className="px-3.5 pb-3.5 pt-0 -mt-1">
          <SegmentedText text={src.content} />
        </div>
      )}
    </div>
  )
}

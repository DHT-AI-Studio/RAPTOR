import React, { useState, useRef, useCallback } from 'react'
import { useAuth } from '../contexts/AuthContext.jsx'
import { apiUploadAnalysis, apiGetProgress } from '../api/client.js'
import FileTypeIcon, { fileCategory } from '../components/FileTypeIcon.jsx'
import Popover from '../components/Popover.jsx'

const PROCESSING_MODES = ['default','ocr','transcribe','summarize']
const ACCEPT_TYPES = '.pdf,.docx,.doc,.txt,.csv,.xlsx,.xls,.jpg,.jpeg,.png,.mp4,.mp3,.wav,.m4a'
const STEP_LABELS = { queued:'Queued', analyzing:'Analyzing', complete:'Complete', failed:'Failed' }

function getMType(filename) { return fileCategory(filename) === 'video' ? 'video' : fileCategory(filename) === 'audio' ? 'audio' : fileCategory(filename) === 'image' ? 'image' : 'document' }

function fmtSize(bytes) {
  return bytes > 1048576 ? `${(bytes/1048576).toFixed(1)} MB` : `${(bytes/1024).toFixed(1)} KB`
}

// End-truncate preserving the extension (the pattern real attachment chips
// use -- a mid-truncated name hides the one part worth keeping).
function truncateName(name, max = 28) {
  if (name.length <= max) return name
  const dot = name.lastIndexOf('.')
  const ext = dot > 0 ? name.slice(dot) : ''
  const stem = dot > 0 ? name.slice(0, dot) : name
  const keep = Math.max(4, max - ext.length - 1)
  return `${stem.slice(0, keep)}…${ext}`
}

let _id = 0
function makeEntry(file) {
  return { id: ++_id, file, status: 'pending', result: null, error: '' }
}

export default function UploadPanel() {
  const { token } = useAuth()
  const [queue, setQueue] = useState([])
  const [mode, setMode] = useState('default')
  const [archiveTtl, setArchiveTtl] = useState('')
  const [destroyTtl, setDestroyTtl] = useState('')
  const [uploading, setUploading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [optionsOpen, setOptionsOpen] = useState(false)
  const fileInputRef = useRef(null)
  const optionsBtnRef = useRef(null)

  const addFiles = useCallback(files => {
    const entries = Array.from(files).map(makeEntry)
    setQueue(q => [...q, ...entries])
  }, [])

  const removeEntry = id => setQueue(q => q.filter(e => e.id !== id))

  const handleDrop = e => {
    e.preventDefault(); setDragging(false)
    if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files)
  }

  const updateEntry = (id, patch) => setQueue(q => q.map(e => e.id === id ? { ...e, ...patch } : e))

  const handleUpload = async () => {
    const pending = queue.filter(e => e.status === 'pending')
    if (!pending.length) return
    setUploading(true)
    for (const entry of pending) {
      updateEntry(entry.id, { status: 'uploading' })
      try {
        const data = await apiUploadAnalysis(token, entry.file, {
          processingMode: mode,
          archiveTtl: archiveTtl || undefined,
          destroyTtl: destroyTtl || undefined,
        })
        // The processing mode chosen here isn't returned by this API or the
        // commit-list endpoint, so once this result scrolls away it's gone
        // for good -- Upload History shows Archived/Deletes dates but never
        // which mode produced them (design critique raptor-demo-frontend-v2
        // 2026-11-29, working-memory violation). Frontend-only fix: record
        // it locally keyed by version_id, read back in HistoryScreen.
        const versionId = data?.upload_result?.version_id
        if (versionId) {
          try { localStorage.setItem(`raptor_upload_mode:${versionId}`, mode) } catch {}
        }
        updateEntry(entry.id, { status: 'done', result: { ...data, _filename: entry.file.name } })
      } catch (err) {
        updateEntry(entry.id, { status: 'error', error: err.message })
      }
    }
    setUploading(false)
  }

  const pendingCount = queue.filter(e => e.status === 'pending').length
  const nonDefaultOptions = mode !== 'default' || archiveTtl || destroyTtl

  return (
    <div className="flex-1 flex flex-col min-h-0">
      <div className="page-header">
        <h1 className="page-title">File Upload</h1>
        <p className="page-desc">Upload files for analysis and AI processing.</p>
      </div>

      <div className="flex-1 overflow-y-auto px-6 py-6">
        {/* Calm default: just the dropzone and attached-file chips. Processing
            options are a progressive disclosure behind "Options", not a
            permanent form -- most uploads never touch them. */}
        <div
          role="button" tabIndex={0}
          className="rounded-2xl p-10 text-center cursor-pointer transition-all duration-200 focus-visible:outline focus-visible:outline-2"
          style={dragging ? {
            background: 'var(--accent-dim)',
            border: '2px dashed var(--accent)',
            boxShadow: '0 0 0 4px var(--accent-dim)',
            outlineColor: 'var(--accent)',
          } : {
            background: 'var(--bg-raised)',
            border: '2px dashed var(--border-md)',
            outlineColor: 'var(--accent)',
          }}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInputRef.current?.click() } }}
          onDragOver={e => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onMouseEnter={e => { if (!dragging) e.currentTarget.style.borderColor = 'var(--border-lg)' }}
          onMouseLeave={e => { if (!dragging) e.currentTarget.style.borderColor = 'var(--border-md)' }}
        >
          <input ref={fileInputRef} type="file" className="hidden" accept={ACCEPT_TYPES} multiple
            onChange={e => { if (e.target.files.length) addFiles(e.target.files); e.target.value = '' }} />
          <div className="w-12 h-12 rounded-2xl flex items-center justify-center mx-auto mb-3 relative"
            style={{ background: 'var(--accent-dim)', border: '1px solid var(--accent-glow)' }}>
            <svg viewBox="0 0 24 24" fill="none" stroke="var(--accent-text)" strokeWidth="1.5" className="w-6 h-6">
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"/>
            </svg>
          </div>
          <p className="text-sm font-medium mb-1" style={{ color: 'var(--text-primary)' }}>Drop files here or click to browse</p>
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>PDF, DOCX, CSV, JPG, MP4, MP3 and more · Multiple files supported</p>
        </div>

        {/* Attached files as compact chips (icon + end-truncated name + size,
            dismiss on hover) -- not a column of full-width bordered rows. */}
        {queue.length > 0 && (
          <div className="flex flex-wrap gap-2 mt-4">
            {queue.map(entry => (
              <FileChip key={entry.id} entry={entry} onRemove={() => removeEntry(entry.id)} />
            ))}
          </div>
        )}

        {/* Action row: Options popover trigger + Upload. The one row that is
            always visible, kept to two controls. */}
        {queue.length > 0 && (
          <div className="flex items-center gap-2 mt-4 relative">
            <button ref={optionsBtnRef} onClick={() => setOptionsOpen(v => !v)}
              className="btn-secondary text-xs gap-1.5">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" className="w-3.5 h-3.5">
                <circle cx="8" cy="8" r="2.2"/>
                <path strokeLinecap="round" d="M8 2v1.3M8 12.7V14M14 8h-1.3M3.3 8H2M12.1 3.9l-.9.9M4.8 11.2l-.9.9M12.1 12.1l-.9-.9M4.8 4.8l-.9-.9"/>
              </svg>
              Options{nonDefaultOptions && <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ background: 'var(--accent)' }} />}
            </button>
            <Popover open={optionsOpen} onClose={() => setOptionsOpen(false)} anchorRef={optionsBtnRef} width={300}>
              <div className="space-y-3">
                <div>
                  <label className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Processing mode</label>
                  <select className="input-field" value={mode} onChange={e => setMode(e.target.value)}>
                    {PROCESSING_MODES.map(m => <option key={m} value={m}>{m}</option>)}
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>
                    Archive TTL <span className="font-normal text-[12px]" style={{ color: 'var(--text-muted)' }}>(days or date)</span>
                  </label>
                  <input className="input-field" placeholder="e.g. 30 or 2025-01-01" value={archiveTtl} onChange={e => setArchiveTtl(e.target.value)}/>
                </div>
                <div>
                  <label className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Destroy TTL</label>
                  <input className="input-field" placeholder="e.g. 365 or 2026-01-01" value={destroyTtl} onChange={e => setDestroyTtl(e.target.value)}/>
                </div>
              </div>
            </Popover>

            <div className="flex-1" />
            <button onClick={handleUpload} disabled={!pendingCount || uploading} className="btn-primary px-5 py-2.5">
              {uploading ? (
                <span className="flex items-center gap-2"><Spinner /> Uploading…</span>
              ) : (
                <span className="flex items-center gap-2">
                  <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-4 h-4">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M10 13V4m0 0L7 7m3-3l3 3"/>
                    <path strokeLinecap="round" d="M3 14.5v.5a3 3 0 003 3h8a3 3 0 003-3v-.5"/>
                  </svg>
                  Upload{pendingCount > 0 ? ` (${pendingCount})` : ''}
                </span>
              )}
            </button>
          </div>
        )}

        {/* Results -- a slim one-line status per file, not another boxed card
            per entry. */}
        {queue.some(e => e.status === 'done' || e.status === 'error') && (
          <div className="mt-6 pt-5 space-y-4" style={{ borderTop: '1px solid var(--border)' }}>
            {queue.filter(e => e.status === 'done' || e.status === 'error').map(entry => (
              <ResultRow key={entry.id} entry={entry} token={token} />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

function FileChip({ entry, onRemove }) {
  const { file, status } = entry
  const dotColor = {
    pending: 'var(--text-muted)', uploading: 'var(--accent-text)',
    done: 'var(--success-text)', error: 'var(--danger)',
  }[status]
  return (
    <div className="inline-flex items-center gap-2 pl-2 pr-1 h-9 rounded-full"
      style={{ background: 'var(--bg-raised)', border: '1px solid var(--border)' }}
      title={`${file.name} · ${fmtSize(file.size)}`}>
      <FileTypeIcon filename={file.name} className="w-3.5 h-3.5 flex-shrink-0" />
      <span className="text-xs font-medium" style={{ color: 'var(--text-primary)' }}>{truncateName(file.name)}</span>
      <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ background: dotColor }} />
      {status === 'uploading' ? <Spinner /> : status === 'pending' ? (
        <button onClick={onRemove} aria-label={`Remove ${file.name}`}
          className="flex-shrink-0 w-6 h-6 rounded-full flex items-center justify-center transition-colors"
          style={{ color: 'var(--text-muted)' }}
          onMouseEnter={e => { e.currentTarget.style.color = 'var(--danger)'; e.currentTarget.style.background = 'var(--danger-dim)' }}
          onMouseLeave={e => { e.currentTarget.style.color = 'var(--text-muted)'; e.currentTarget.style.background = 'transparent' }}>
          <svg viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.5" className="w-3 h-3">
            <path strokeLinecap="round" d="M2 2l10 10M12 2L2 12"/>
          </svg>
        </button>
      ) : <span className="w-2" />}
    </div>
  )
}

function ResultRow({ entry, token }) {
  const { file, status, error, result } = entry
  return (
    <div>
      <div className="flex items-center gap-2">
        <FileTypeIcon filename={file.name} className="w-4 h-4 flex-shrink-0" />
        <p className="text-xs font-medium truncate flex-1 min-w-0" style={{ color: 'var(--text-primary)' }}>{file.name}</p>
      </div>
      {status === 'error' && <p className="text-xs mt-1 pl-6" style={{ color: 'var(--danger)' }}>{error}</p>}
      {status === 'done' && result && <UploadResultView result={result} token={token} />}
    </div>
  )
}

function UploadResultView({ result, token }) {
  const upload = result?.upload_result || {}
  const proc   = result?.processing_result || {}
  const filename = result?._filename || upload.primary_filename || ''
  const isSkipped = proc.status === 'skipped'
  const correlationId = proc.correlation_id || proc.kafka_result?.correlation_id
  const mType = getMType(filename)

  if (isSkipped) {
    return (
      <p className="text-xs mt-1 pl-6" style={{ color: 'var(--warning-text)' }}>
        {proc.message || 'This file was previously uploaded and processed. Reusing existing index.'}
      </p>
    )
  }
  if (!correlationId) {
    return <p className="text-[12px] mt-1 pl-6" style={{ color: 'var(--text-muted)' }}>No correlation_id returned. Cannot track progress.</p>
  }
  return <ProcessingTracker token={token} correlationId={correlationId} mType={mType} />
}

// A single status line -- step label, a thin progress bar, and a plain-text
// details disclosure -- instead of a bordered card holding a 3-circle
// stepper, badges, and a JSON pane: the per-file status in a results list
// doesn't need its own dashboard widget.
function ProcessingTracker({ token, correlationId, mType }) {
  const [status, setStatus] = useState(null)
  const [step, setStep] = useState('queued')
  const [done, setDone] = useState(false)
  const [pollError, setPollError] = useState('')
  const [detailsOpen, setDetailsOpen] = useState(false)
  const intervalRef = useRef(null)

  const poll = async () => {
    try {
      const res = await apiGetProgress(token, mType, correlationId)
      const val = res?.value ?? {}
      setStatus(val)
      const s = (typeof val==='string'?val:val?.step||val?.status||'').toLowerCase()
      if (s) setStep(s)
      if (s.includes('complete')||s.includes('done')||s.includes('failed')||s.includes('error')) {
        setDone(true); clearInterval(intervalRef.current)
      }
    } catch (err) {
      if (err.message.includes('404')||err.message.includes('not found')) setStep('queued')
      else { setPollError(err.message); clearInterval(intervalRef.current) }
    }
  }

  React.useEffect(() => {
    poll()
    intervalRef.current = setInterval(poll, 5000)
    return () => clearInterval(intervalRef.current)
  }, [correlationId])

  const isFailed   = step.includes('fail') || step.includes('error')
  const isComplete = step.includes('complete') || step.includes('done')
  const pct = isFailed ? 100 : isComplete ? 100 : step === 'analyzing' ? 60 : 20

  return (
    <div className="pl-6 mt-1.5">
      <div className="flex items-center gap-2">
        <div className="flex-1 h-1 rounded-full overflow-hidden" style={{ background: 'var(--bg-overlay)' }}>
          <div className="h-full rounded-full transition-all duration-500"
            style={{ width: `${pct}%`, background: isFailed ? 'var(--danger)' : 'var(--success-text)' }} />
        </div>
        <span className="text-[12px] font-medium flex-shrink-0" style={{ color: isFailed ? 'var(--danger)' : isComplete ? 'var(--success-text)' : 'var(--accent-text)' }}>
          {isFailed ? 'Failed' : STEP_LABELS[step] || step}
        </span>
        {!done && <Spinner />}
      </div>

      {pollError && <p className="text-xs mt-1" style={{ color: 'var(--danger)' }}>Polling error: {pollError}</p>}

      <button onClick={() => setDetailsOpen(v => !v)}
        className="text-[12px] mt-1.5 transition-colors" style={{ color: 'var(--text-muted)' }}
        onMouseEnter={e => e.currentTarget.style.color = 'var(--text-secondary)'}
        onMouseLeave={e => e.currentTarget.style.color = 'var(--text-muted)'}>
        {detailsOpen ? '▾' : '▸'} {mType} · {correlationId.slice(0,12)}…
      </button>
      {detailsOpen && status && typeof status === 'object' && (
        <pre className="text-[12px] mt-1.5 p-2 rounded-lg overflow-auto max-h-40 whitespace-pre-wrap"
          style={{ background: 'var(--bg-overlay)', color: 'var(--text-secondary)' }}>
          {JSON.stringify(status, null, 2)}
        </pre>
      )}
    </div>
  )
}

function Spinner() {
  return (
    <svg className="animate-spin h-3.5 w-3.5 flex-shrink-0" viewBox="0 0 24 24" fill="none">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4l3-3-3-3v4a8 8 0 00-8 8h4z"/>
    </svg>
  )
}

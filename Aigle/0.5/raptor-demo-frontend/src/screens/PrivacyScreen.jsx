import React, { useEffect, useState } from 'react'
import { useAuth } from '../contexts/AuthContext.jsx'
import { apiGetConsent, apiSetConsent } from '../api/client.js'
import ConfirmDialog from '../components/ConfirmDialog.jsx'

const GENERAL_IDS = ['memory', 'analytics', 'benchmark']
const BIOMETRIC_IDS = ['voice_recording', 'face_detection', 'voice_clone']

const PURPOSE_LABELS = {
  memory: 'Conversation Memory',
  analytics: 'Usage Analytics',
  benchmark: 'Benchmark Data',
  voice_recording: 'Voice Recording',
  face_detection: 'Face Detection',
  voice_clone: 'Voice Cloning',
}

// Only purposes with a real deletion cascade on withdrawal need the confirm
// step -- matches the backend's own withdrawal_store mapping (analytics has
// none, its data is already aggregate).
const WITHDRAWAL_CONSEQUENCES = {
  memory: 'Your stored conversation history will be permanently deleted.',
  benchmark: 'Your saved benchmark schemas and results will be permanently deleted.',
  voice_recording: 'Your recorded voice sessions will be permanently deleted.',
  face_detection: 'Your face data will be permanently deleted: face groups, named people, and People Search results for your videos will stop working.',
  voice_clone: 'Your cloned-voice data will be permanently deleted, and voice cloning will stop working until you turn this back on.',
}

// The backend's own consent descriptions sometimes include internal
// implementation references ("(Module 26 MemVID)") that have no business
// in consumer-facing consent copy -- flagged in design critique
// raptor-demo-frontend-v2 2026-11-29. Frontend-only fix (no backend
// change): strip the reference, keep the rest of the backend's wording.
function stripInternalRefs(text) {
  return (text || '').replace(/\s*\(Module\s+\d+[^)]*\)/gi, '').trim()
}

function formatDate(iso) {
  if (!iso) return ''
  try {
    return new Date(iso).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
  } catch {
    return iso
  }
}

function ShieldIcon({ className }) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className={className}>
      <path strokeLinecap="round" strokeLinejoin="round"
        d="M10 2.3l6.3 2.4v4.3c0 4.2-2.7 7-6.3 8.5-3.6-1.5-6.3-4.3-6.3-8.5V4.7z" />
    </svg>
  )
}

function Switch({ checked, disabled, onClick, label }) {
  return (
    <button
      type="button" role="switch" aria-checked={checked} aria-label={label}
      onClick={onClick} disabled={disabled}
      className="relative inline-flex items-center flex-shrink-0 rounded-full transition-colors
                 duration-150 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2
                 disabled:opacity-40 disabled:cursor-not-allowed"
      style={{
        width: 40, height: 22,
        background: checked ? 'var(--accent)' : 'var(--bg-overlay)',
        border: `1px solid ${checked ? 'var(--accent-2)' : 'var(--border-md)'}`,
        outlineColor: 'var(--accent)',
      }}
    >
      <span
        className="absolute rounded-full transition-transform duration-150"
        style={{
          width: 16, height: 16, background: '#fff',
          boxShadow: '0 1px 2px rgba(0,0,0,0.35)',
          transform: checked ? 'translateX(20px)' : 'translateX(2px)',
        }}
      />
    </button>
  )
}

function ConsentRow({ record, pending, onToggle }) {
  const { id, granted, description, granted_at } = record
  return (
    <div className="flex items-start justify-between gap-4 py-4">
      <div className="min-w-0">
        <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
          {PURPOSE_LABELS[id] || id}
        </p>
        <p className="text-xs mt-0.5" style={{ color: 'var(--text-secondary)' }}>{stripInternalRefs(description)}</p>
        <p className="text-[12px] mt-1.5 inline-flex items-center gap-1" style={{ color: granted ? 'var(--success-text)' : 'var(--text-muted)' }}>
          <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ background: 'currentColor' }} />
          {granted ? `Granted${granted_at ? ' on ' + formatDate(granted_at) : ''}` : 'Not granted'}
        </p>
      </div>
      <Switch checked={granted} disabled={pending} onClick={() => onToggle(id, granted)}
        label={PURPOSE_LABELS[id] || id} />
    </div>
  )
}

// A titled, divider-separated row list -- not another bordered card nested
// inside the page -- the hairline divider between rows is enough structure;
// wrapping each section in its own box on top of that was double framing.
function ConsentSection({ title, intro, icon, ids, byId, pendingId, onToggle }) {
  const rows = ids.filter(id => byId[id])
  if (!rows.length) return null
  return (
    <section>
      <div className="flex items-center gap-1.5 mb-1">
        {icon}
        <h2 className="text-[12px] font-semibold uppercase tracking-widest" style={{ color: 'var(--text-muted)' }}>
          {title}
        </h2>
      </div>
      {intro && <p className="text-xs mb-2 max-w-xl" style={{ color: 'var(--text-secondary)' }}>{intro}</p>}
      <div>
        {rows.map((id, i) => (
          <div key={id} style={i > 0 ? { borderTop: '1px solid var(--border)' } : undefined}>
            <ConsentRow record={byId[id]} pending={pendingId === id} onToggle={onToggle} />
          </div>
        ))}
      </div>
    </section>
  )
}

function ConfirmWithdrawModal({ purposeId, busy, onConfirm, onCancel }) {
  return (
    <ConfirmDialog
      title={`Turn off ${PURPOSE_LABELS[purposeId] || purposeId}?`}
      confirmLabel={busy ? 'Turning off…' : 'Turn off and delete'}
      danger busy={busy} onConfirm={onConfirm} onCancel={onCancel}
    >
      {WITHDRAWAL_CONSEQUENCES[purposeId]}
    </ConfirmDialog>
  )
}

export default function PrivacyPanel() {
  const { token } = useAuth()
  const [purposes, setPurposes] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [pendingId, setPendingId] = useState(null)
  const [confirmId, setConfirmId] = useState(null)

  const load = () => {
    setLoading(true); setError('')
    apiGetConsent(token)
      .then(data => setPurposes(data.purposes))
      .catch(err => setError(err.message || 'Could not load your privacy settings.'))
      .finally(() => setLoading(false))
  }

  useEffect(load, [])

  const applyChange = async (id, granted) => {
    setPendingId(id); setError('')
    try {
      await apiSetConsent(token, id, granted)
      const data = await apiGetConsent(token)
      setPurposes(data.purposes)
    } catch (err) {
      setError(err.message || `Could not update ${PURPOSE_LABELS[id] || id}.`)
    } finally {
      setPendingId(null); setConfirmId(null)
    }
  }

  const handleToggle = (id, currentlyGranted) => {
    if (currentlyGranted && WITHDRAWAL_CONSEQUENCES[id]) {
      setConfirmId(id)
      return
    }
    applyChange(id, !currentlyGranted)
  }

  const byId = Object.fromEntries((purposes || []).map(p => [p.id, p]))

  return (
    <div className="flex-1 flex flex-col min-h-0">
      <div className="page-header">
        <h1 className="page-title">Privacy</h1>
        <p className="page-desc">Control what Raptor is allowed to do with your data.</p>
      </div>

      <div className="flex-1 overflow-y-auto px-6 py-5">
        {error && <div className="error-box mb-4">{error}</div>}

        {loading && !purposes ? (
          <div className="flex flex-col items-center justify-center py-20">
            <svg className="animate-spin h-8 w-8 mb-4" viewBox="0 0 24 24" fill="none" style={{ color: 'var(--accent)' }}>
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4l3-3-3-3v4a8 8 0 00-8 8h4z" />
            </svg>
            <p className="text-sm" style={{ color: 'var(--text-muted)' }}>Loading your privacy settings…</p>
          </div>
        ) : !purposes ? null : (
          <div className="max-w-2xl space-y-10">
            <ConsentSection title="General" ids={GENERAL_IDS} byId={byId}
              pendingId={pendingId} onToggle={handleToggle} />
            <ConsentSection title="Biometric Data" icon={<ShieldIcon className="w-3.5 h-3.5" />}
              // Not "stay off until you turn them on" -- that's a claim about
              // a default this screen can't verify for the signed-in
              // account, and it visibly contradicted an account where these
              // were already granted (design critique raptor-demo-frontend-v2
              // 2026-11-29). Describes the mechanism, not an assumed state.
              intro="These identify you personally and fall under GDPR Article 9 — you control each one below."
              ids={BIOMETRIC_IDS} byId={byId} pendingId={pendingId} onToggle={handleToggle} />
          </div>
        )}
      </div>

      {confirmId && (
        <ConfirmWithdrawModal
          purposeId={confirmId}
          busy={pendingId === confirmId}
          onConfirm={() => applyChange(confirmId, false)}
          onCancel={() => setConfirmId(null)}
        />
      )}
    </div>
  )
}

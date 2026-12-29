import React from 'react'
import Modal from './Modal.jsx'

// Shared themed confirm dialog -- replaces every native window.confirm() in the
// app (PrivacyPanel's consent-withdrawal flow, HistoryPanel's Archive/Delete)
// so a destructive action always gets the same look, not a jarring unstyled
// OS dialog on some screens and a themed modal on others.
export default function ConfirmDialog({ title, children, confirmLabel = 'Confirm', danger = false, busy = false, onConfirm, onCancel }) {
  return (
    <Modal onClose={onCancel}>
      <h3 className="text-sm font-semibold mb-2" style={{ color: 'var(--text-primary)' }}>{title}</h3>
      <div className="text-sm mb-5" style={{ color: 'var(--text-secondary)' }}>{children}</div>
      <div className="flex justify-end gap-2">
        <button className="btn-secondary" onClick={onCancel} disabled={busy}>Cancel</button>
        <button className="btn-primary" style={danger ? { background: '#ef4444' } : undefined}
          onClick={onConfirm} disabled={busy}>
          {confirmLabel}
        </button>
      </div>
    </Modal>
  )
}

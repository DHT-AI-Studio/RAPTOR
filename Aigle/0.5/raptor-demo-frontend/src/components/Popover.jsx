import React, { useEffect, useRef } from 'react'

// Anchored dropdown panel -- closes on outside click or Escape. Used to move
// secondary controls (upload processing options, search tuning params)
// out of the page's permanent layout and into something opened on demand,
// instead of every control being visible as its own row all the time.
export default function Popover({ open, onClose, anchorRef, children, align = 'left', width = 320 }) {
  const panelRef = useRef(null)

  useEffect(() => {
    if (!open) return
    const onDown = e => {
      if (panelRef.current?.contains(e.target) || anchorRef.current?.contains(e.target)) return
      onClose()
    }
    const onKey = e => { if (e.key === 'Escape') onClose() }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open, onClose, anchorRef])

  if (!open) return null

  return (
    <div ref={panelRef}
      className="absolute z-40 mt-2 rounded-xl shadow-popover p-4"
      style={{
        top: '100%', [align]: 0, width,
        background: 'var(--bg-overlay)', border: '1px solid var(--border-md)',
      }}>
      {children}
    </div>
  )
}

import React, { useEffect } from 'react'
import { createPortal } from 'react-dom'

// Generic overlay shell shared by ConfirmDialog and anything else that needs
// a centered dialog (e.g. ChatPanel's source viewer) -- backdrop click and
// Escape both close it, so every dialog in the app gets the same keyboard
// escape hatch instead of each one having to remember to wire it up.
//
// Portal to <body>: a caller can render this from inside a card that has
// (even only on :hover) a `transform`/`filter`/`backdrop-filter` -- that
// makes the card a containing block for this modal's position:fixed, so
// without the portal the modal gets trapped inside that card's bounds, and
// if the hover state flips while it's open (e.g. the modal now covers the
// cursor) it visibly jumps between the two positions on every toggle. Confirmed
// live with HistoryScreen's FileCard (hover:-translate-y-1) before this fix.
export default function Modal({ onClose, children, maxWidth = 'max-w-sm' }) {
  useEffect(() => {
    const onKeyDown = e => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  return createPortal((
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: 'rgba(0,0,0,0.55)' }} onClick={onClose}>
      {/* A dark drop-shadow separates a card from its surroundings by
          darkening the area around it -- measured pixel-by-pixel, that
          falloff is real here but imperceptible, because the backdrop is
          already near-black (dark theme) or already mid-gray (light theme):
          there isn't enough room left to darken into. A light ring instead
          reads as contrast in both themes, since it's always lighter than
          either backdrop. */}
      <div className={`card w-full ${maxWidth} max-h-[85vh] flex flex-col`}
        style={{ background: 'var(--bg-overlay)', border: '1px solid var(--border-md)', boxShadow: '0 0 0 1.5px rgba(255,255,255,0.3), 0 25px 70px -10px rgba(0,0,0,0.8)' }}
        onClick={e => e.stopPropagation()}>
        {children}
      </div>
    </div>
  ), document.body)
}

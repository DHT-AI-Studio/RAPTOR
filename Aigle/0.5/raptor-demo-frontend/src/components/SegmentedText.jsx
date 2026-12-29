import React from 'react'

// Shared with SearchPanel.jsx, VideoSearchPanel.jsx and ChatPanel.jsx -- was
// three copies of the same parser/label-color map/renderer before being
// extracted here. A retrieved chunk's raw text is either plain prose, or the
// pipeline's own structured "label:{...} / label:{...}" format (one label per
// source signal: contextual summary, OCR, ASR transcript, vision-model
// description).
export function parseSegText(raw) {
  if (!raw?.trim()) return []
  const s = raw.trim()
  if (/^\w+:\{/.test(s)) {
    return s.split(' / ').reduce((acc, part) => {
      const m = part.match(/^(\w+):\{([\s\S]*)\}$/)
      if (m && m[2].trim()) acc.push({ label: m[1], content: m[2].trim() })
      return acc
    }, [])
  }
  return [{ label: null, content: s }]
}

export const SEG_LABEL_CLASS = { contextual: 'badge-accent', asr: 'badge-green', ocr: 'badge-yellow', lvlm: 'badge-purple' }

// contextual is a short, human/model-curated summary; ocr/asr/lvlm are raw
// machine output (garbled OCR text, verbatim transcripts) that can run very
// long. The caller (e.g. ChatScreen's SourceCard) already gates this whole
// block behind its own "show details" toggle, so there's no second collapse
// here -- once someone opts into a source's details they get all of them.
// They used to share no scroll area (one independent scrollbox per part),
// which read as 3 separate cramped boxes stacked on top of each other --
// merged into one shared scroll area instead, same fix applied to the
// Video Search segment list this was copied from.
const LEAD_LABEL = 'contextual'

export default function SegmentedText({ text, className = 'text-sm leading-relaxed' }) {
  const parts = parseSegText(text)
  if (parts.length === 0) return null

  if (parts.length === 1 && !parts[0].label) {
    return <p className={className} style={{ color: 'var(--text-primary)' }}>{parts[0].content}</p>
  }

  const lead = parts.find(p => p.label === LEAD_LABEL)
  const rest = parts.filter(p => p !== lead && p.label)

  return (
    <div className="space-y-2">
      {/* No label badge on the lead -- it's the one thing shown by default,
          not one signal among equals, so tagging it "CONTEXTUAL" just reads
          as noise. Same convention as the Video Search segment list. */}
      {lead && <p className={className} style={{ color: 'var(--text-primary)' }}>{lead.content}</p>}
      {rest.length > 0 && (
        <div className="space-y-3 max-h-56 overflow-y-auto rounded-lg p-2.5" style={{ background: 'var(--bg-overlay)' }}>
          {rest.map((p, i) => <Segment key={i} part={p} className={className} />)}
        </div>
      )}
    </div>
  )
}

function Segment({ part, className }) {
  return (
    <div>
      {part.label && (
        <span className={`badge text-[11px] uppercase tracking-widest font-bold mb-1 ${SEG_LABEL_CLASS[part.label] || 'badge-accent'}`}>
          {part.label}
        </span>
      )}
      <p className={className} style={{ color: 'var(--text-primary)' }}>{part.content}</p>
    </div>
  )
}

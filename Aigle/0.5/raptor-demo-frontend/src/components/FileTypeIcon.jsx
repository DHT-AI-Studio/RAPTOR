import React from 'react'

// Shared by UploadScreen and HistoryScreen -- one consistent, drawn icon set
// per file category instead of each screen keying its own emoji map by
// extension (🎬🎵📄📊🖼📎), which also reads inconsistently across platforms/
// fonts.
export function fileCategory(filename) {
  const ext = (filename || '').split('.').pop().toLowerCase()
  if (['mp4', 'mov', 'avi', 'mkv', 'webm'].includes(ext)) return 'video'
  if (['mp3', 'wav', 'm4a', 'aac', 'flac'].includes(ext)) return 'audio'
  if (['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp'].includes(ext)) return 'image'
  if (['csv', 'xlsx', 'xls'].includes(ext)) return 'spreadsheet'
  if (['pdf', 'doc', 'docx', 'txt'].includes(ext)) return 'document'
  return 'file'
}

const ICONS = {
  video: <><rect x="2" y="4.5" width="12" height="11" rx="1.5"/><path strokeLinecap="round" strokeLinejoin="round" d="M14 8l4-2.5v7L14 10.5"/></>,
  audio: <><path strokeLinecap="round" strokeLinejoin="round" d="M7 14V5.5l9-2v8.5"/><circle cx="5.5" cy="14" r="2"/><circle cx="14.5" cy="11.5" r="2"/></>,
  image: <><rect x="2.5" y="3" width="15" height="14" rx="1.5"/><circle cx="7" cy="8" r="1.5"/><path strokeLinecap="round" strokeLinejoin="round" d="M3 14l4-4 3 3 3.5-4.5L17.5 13"/></>,
  spreadsheet: <><rect x="3" y="2.5" width="14" height="15" rx="1.5"/><path strokeLinecap="round" d="M3 8h14M3 12.5h14M8 8v9.5"/></>,
  document: <><path d="M5 2.5h7l3 3v12a1 1 0 01-1 1H5a1 1 0 01-1-1v-14a1 1 0 011-1z"/><path strokeLinecap="round" d="M7.5 10h5M7.5 13h5"/></>,
  file: <><path d="M5 2.5h7l3 3v12a1 1 0 01-1 1H5a1 1 0 01-1-1v-14a1 1 0 011-1z"/></>,
}

export default function FileTypeIcon({ filename, className = 'w-4 h-4' }) {
  const cat = fileCategory(filename)
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" className={className}>
      {ICONS[cat] || ICONS.file}
    </svg>
  )
}

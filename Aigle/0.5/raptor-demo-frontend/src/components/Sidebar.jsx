import React, { useEffect, useState } from 'react'
import { useAuth } from '../contexts/AuthContext.jsx'
import { useTheme, THEMES } from '../contexts/ThemeContext.jsx'
import { useThreads } from '../contexts/ThreadsContext.jsx'
import { apiLogout, resolveApiVersion } from '../api/client.js'
import { groupThreadsByDate } from '../store/threads.js'
import ConfirmDialog from './ConfirmDialog.jsx'

// Chat has its own entry points above (New Chat, thread history), but it
// had no nameable entry in the persistent nav at all -- reported as making
// the app's own flagship feature invisible as a concept, not just a click
// away. This doesn't replace those entry points; it just makes "Chat" a
// visible destination like every other screen, returning to whatever
// thread (or the empty composer) is already active.
const TOOL_ITEMS = [
  {
    id: 'chat', label: 'Chat',
    icon: <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-[17px] h-[17px]"><path strokeLinecap="round" strokeLinejoin="round" d="M2.5 5.5a2 2 0 012-2h11a2 2 0 012 2v6a2 2 0 01-2 2H6.5l-4 3V5.5z"/></svg>,
  },
  {
    id: 'upload', label: 'File Upload',
    icon: <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-[17px] h-[17px]"><path strokeLinecap="round" strokeLinejoin="round" d="M10 13V4m0 0L7 7m3-3l3 3"/><path strokeLinecap="round" d="M3 14.5v.5a3 3 0 003 3h8a3 3 0 003-3v-.5"/></svg>,
  },
  {
    id: 'video', label: 'Video Search',
    icon: <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-[17px] h-[17px]"><rect x="2" y="4.5" width="12" height="11" rx="1.5"/><path strokeLinecap="round" strokeLinejoin="round" d="M14 8l4-2.5v7L14 10.5"/></svg>,
  },
  {
    id: 'history', label: 'Upload History',
    icon: <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-[17px] h-[17px]"><circle cx="10" cy="10" r="7.5"/><path strokeLinecap="round" strokeLinejoin="round" d="M10 6v4.5l2.5 1.5"/></svg>,
  },
  {
    id: 'privacy', label: 'Privacy',
    icon: <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-[17px] h-[17px]"><path strokeLinecap="round" strokeLinejoin="round" d="M10 2.3l6.3 2.4v4.3c0 4.2-2.7 7-6.3 8.5-3.6-1.5-6.3-4.3-6.3-8.5V4.7z"/></svg>,
  },
]

export default function Sidebar({ activeTab, setActiveTab }) {
  const { user, token, logout } = useAuth()
  const { themeKey, setThemeKey } = useTheme()
  const { threads, activeId, setActiveId, newThread, deleteThread } = useThreads()
  const [collapsed, setCollapsed] = useState(false)
  const [apiVersion, setApiVersion] = useState(null)
  const [deleteTarget, setDeleteTarget] = useState(null)

  useEffect(() => { resolveApiVersion().then(setApiVersion).catch(() => setApiVersion(null)) }, [])

  const handleLogout = async () => {
    try { await apiLogout(token) } catch {}
    logout()
  }

  const handleNewChat = () => {
    newThread()
    setActiveTab('chat')
  }

  const selectThread = (id) => {
    setActiveId(id)
    setActiveTab('chat')
  }

  const grouped = groupThreadsByDate(threads)
  const initials = (user?.preferred_username || user?.sub || '?')[0].toUpperCase()
  const displayName = user?.preferred_username || user?.sub || 'User'

  return (
    <aside className="flex-shrink-0 flex flex-col h-screen transition-all duration-200"
      style={{ width: collapsed ? 56 : 260, background: 'var(--bg-sidebar)', borderRight: '1px solid var(--border)' }}>

      {/* Logo + collapse */}
      <div className="px-3 py-3.5 flex items-center gap-2" style={{ minHeight: 56 }}>
        <button onClick={() => setCollapsed(v => !v)} title={collapsed ? 'Expand' : 'Collapse'}
          className="btn-ghost w-8 h-8 flex-shrink-0 !px-0">
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-[18px] h-[18px]">
            <rect x="3" y="4" width="14" height="12" rx="2"/>
            <path d="M8 4v12"/>
          </svg>
        </button>
        {!collapsed && (
          <div className="flex items-center gap-2 overflow-hidden">
            <img src="/raptor-logo.png" alt="" className="w-6 h-6 object-contain flex-shrink-0"
              style={themeKey === 'light' ? { mixBlendMode: 'multiply' } : { filter: 'invert(1) brightness(1.15)', mixBlendMode: 'screen' }} />
            <span className="text-sm font-semibold truncate" style={{ color: 'var(--text-primary)' }}>Raptor</span>
            {apiVersion && <span className="text-[11px] flex-shrink-0" style={{ color: 'var(--text-muted)' }}>v{apiVersion}</span>}
          </div>
        )}
      </div>

      {/* New chat */}
      <div className="px-2">
        <button onClick={handleNewChat}
          className={`w-full flex items-center gap-2.5 rounded-lg text-sm font-medium transition-colors ${collapsed ? 'justify-center px-0 py-2.5' : 'px-3 py-2.5'}`}
          style={{ border: '1px solid var(--border-md)', color: 'var(--text-primary)' }}
          onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-sidebar-hover)'}
          onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
          title="New Chat">
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" className="w-4 h-4 flex-shrink-0"><path strokeLinecap="round" d="M10 4v12M4 10h12"/></svg>
          {!collapsed && 'New chat'}
        </button>
      </div>

      {/* Tool nav -- fixed set of destinations, same position ChatGPT gives
          its own persistent nav items (GPTs/Projects): right below New
          Chat, above the history list, not sandwiched after it. */}
      <div className="px-2 py-2 space-y-0.5" style={{ borderBottom: '1px solid var(--border)' }}>
        {TOOL_ITEMS.map(item => (
          <button key={item.id} onClick={() => setActiveTab(item.id)} title={collapsed ? item.label : undefined}
            className={`sidebar-item w-full ${activeTab === item.id ? 'active' : ''} ${collapsed ? 'justify-center' : ''}`}>
            <span className="flex-shrink-0">{item.icon}</span>
            {!collapsed && <span>{item.label}</span>}
          </button>
        ))}
      </div>

      {/* Thread history -- fills whatever space is left below the fixed
          nav above, same as ChatGPT's own history list; account stays
          pinned to the very bottom regardless of how many threads exist. */}
      {!collapsed && (
        <nav className="flex-1 min-h-0 overflow-y-auto px-2 py-3 space-y-3">
          {grouped.length === 0 && (
            <p className="text-xs px-3 py-2" style={{ color: 'var(--text-muted)' }}>No conversations yet</p>
          )}
          {grouped.map(([label, list]) => (
            <div key={label}>
              <p className="text-[12px] font-medium px-3 mb-1" style={{ color: 'var(--text-muted)' }}>{label}</p>
              <div className="space-y-0.5">
                {list.map(t => (
                  <div key={t.id} className={`sidebar-item group justify-between ${activeId === t.id ? 'active' : ''}`}
                    onClick={() => selectThread(t.id)}>
                    <span className="truncate flex-1">{t.title}</span>
                    <button onClick={e => { e.stopPropagation(); setDeleteTarget(t) }}
                      className="opacity-0 group-hover:opacity-100 flex-shrink-0 p-0.5 rounded transition-opacity"
                      style={{ color: 'var(--text-muted)' }} title="Delete chat">
                      <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" className="w-3.5 h-3.5">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M3.5 5h9M6.5 5V3.5h3V5M6.8 7v4M9.2 7v4M4.3 5l.5 7.5a1 1 0 001 .9h4.4a1 1 0 001-.9L11.7 5"/>
                      </svg>
                    </button>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </nav>
      )}
      {collapsed && <div className="flex-1" />}

      {/* Theme */}
      <div className={`px-2 pt-2 pb-1 flex gap-2 ${collapsed ? 'flex-col items-center' : 'px-4'}`}
        style={{ borderTop: '1px solid var(--border)' }}>
        {Object.values(THEMES).map(t => (
          <button key={t.key} onClick={() => setThemeKey(t.key)} title={t.label}
            className="relative transition-transform duration-150 hover:scale-110 flex-shrink-0"
            style={{
              width: 18, height: 18, borderRadius: '50%', background: t.swatch,
              boxShadow: themeKey === t.key
                ? `0 0 0 2px var(--bg-sidebar), 0 0 0 4px var(--accent)`
                : '0 0 0 1px var(--border-md)',
            }} />
        ))}
      </div>

      {/* Account */}
      <div className="px-2 pb-3 pt-2" style={{ borderTop: '1px solid var(--border)' }}>
        {!collapsed ? (
          <button onClick={handleLogout}
            className="w-full flex items-center gap-2.5 rounded-lg px-2 py-2 transition-colors"
            onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-sidebar-hover)'}
            onMouseLeave={e => e.currentTarget.style.background = 'transparent'}>
            <div className="w-7 h-7 rounded-full flex items-center justify-center text-xs font-semibold flex-shrink-0"
              style={{ background: 'var(--accent)', color: 'var(--text-on-accent)' }}>{initials}</div>
            <div className="flex-1 min-w-0 text-left">
              <div className="text-xs font-medium truncate" style={{ color: 'var(--text-primary)' }}>{displayName}</div>
              <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>Sign out</div>
            </div>
          </button>
        ) : (
          <button onClick={handleLogout} title="Sign Out" className="w-full flex justify-center py-1.5">
            <div className="w-7 h-7 rounded-full flex items-center justify-center text-xs font-semibold"
              style={{ background: 'var(--accent)', color: 'var(--text-on-accent)' }}>{initials}</div>
          </button>
        )}
      </div>

      {deleteTarget && (
        <ConfirmDialog title="Delete this chat?" danger confirmLabel="Delete"
          onCancel={() => setDeleteTarget(null)}
          onConfirm={() => { deleteThread(deleteTarget.id); setDeleteTarget(null) }}>
          "{deleteTarget.title}" will be permanently deleted. This can't be undone.
        </ConfirmDialog>
      )}
    </aside>
  )
}

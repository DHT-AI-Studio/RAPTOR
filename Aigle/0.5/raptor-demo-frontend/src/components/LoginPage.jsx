import React, { useState } from 'react'
import { useAuth } from '../contexts/AuthContext.jsx'
import { useTheme } from '../contexts/ThemeContext.jsx'
import { apiLogin } from '../api/client.js'

export default function LoginPage({ sessionExpired = false }) {
  const { login } = useAuth()
  const { themeKey } = useTheme()
  const [form, setForm] = useState({ username: '', password: '', realmName: 'dhtsolution' })
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [apiBase, setApiBase] = useState(() => localStorage.getItem('raptor_api_base') || '')

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    localStorage.setItem('raptor_api_base', apiBase.trim())
    try {
      const data = await apiLogin(form)
      const token = data.access_token
      let userInfo = { sub: 'unknown' }
      try {
        const payload = JSON.parse(atob(token.split('.')[1]))
        userInfo = { sub: payload.sub || payload.preferred_username || 'user', ...payload }
      } catch {}
      login(token, userInfo)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center p-4" style={{ background: 'var(--bg-sidebar)' }}>
      <div className="w-full max-w-sm">
        <div className="text-center mb-8">
          <img src="/raptor-logo.png" alt="Raptor" className="w-14 h-14 object-contain mx-auto mb-4"
            style={themeKey === 'light' ? { mixBlendMode: 'multiply' } : { filter: 'invert(1) brightness(1.15)', mixBlendMode: 'screen' }} />
          <h1 className="text-xl font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>Raptor</h1>
          <p className="text-sm mt-1" style={{ color: 'var(--text-secondary)' }}>AI-Powered Knowledge Platform</p>
        </div>

        {sessionExpired && (
          <div className="rounded-lg px-4 py-3 text-sm mb-5 text-center"
            style={{ background: 'var(--warning-dim)', border: `1px solid var(--warning-border)`, color: 'var(--warning-text)' }}>
            Your session has expired. Please log in again.
          </div>
        )}

        <div className="card p-7">
          <h2 className="text-base font-semibold mb-6" style={{ color: 'var(--text-primary)' }}>Sign in</h2>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Username</label>
              <input className="input-field" type="text" placeholder="Enter username"
                value={form.username} onChange={e => setForm(f => ({ ...f, username: e.target.value }))}
                required autoFocus autoComplete="username" />
            </div>
            <div>
              <label className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Password</label>
              <input className="input-field" type="password" placeholder="Enter password"
                value={form.password} onChange={e => setForm(f => ({ ...f, password: e.target.value }))}
                required autoComplete="current-password" />
            </div>

            <button type="button" className="flex items-center gap-1.5 text-xs transition-colors"
              style={{ color: 'var(--text-muted)' }} onClick={() => setShowAdvanced(v => !v)}>
              <svg viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.5"
                className={`w-3 h-3 transition-transform duration-150 ${showAdvanced ? 'rotate-90' : ''}`}>
                <path strokeLinecap="round" d="M4 2l4 4-4 4" />
              </svg>
              Advanced Settings
            </button>

            {showAdvanced && (
              <div className="space-y-3 pt-1">
                <div>
                  <label className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Realm Name</label>
                  <input className="input-field" value={form.realmName}
                    onChange={e => setForm(f => ({ ...f, realmName: e.target.value }))} />
                </div>
                <div>
                  <label className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>
                    API Base URL <span className="font-normal" style={{ color: 'var(--text-muted)' }}>(empty = same origin)</span>
                  </label>
                  <input className="input-field" placeholder="http://192.168.x.x:8012"
                    value={apiBase} onChange={e => setApiBase(e.target.value)} />
                </div>
              </div>
            )}

            {error && <div className="error-box">{error}</div>}

            <button type="submit" disabled={loading} className="btn-primary w-full py-2.5 mt-2">
              {loading ? <span className="flex items-center gap-2"><Spinner /> Signing in…</span> : 'Sign In'}
            </button>
          </form>
        </div>

        <p className="text-center text-[12px] mt-6" style={{ color: 'var(--text-muted)' }}>
          © 2026 DHT Solution. All rights reserved.
        </p>
      </div>
    </div>
  )
}

function Spinner() {
  return (
    <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4l3-3-3-3v4a8 8 0 00-8 8h4z" />
    </svg>
  )
}

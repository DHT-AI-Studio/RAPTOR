import React, { createContext, useContext, useEffect, useState } from 'react'

// OpenWebUI/ChatGPT/Claude convention: flat near-black canvas in dark mode,
// not the sibling project's navy glassmorphism -- same restrained,
// one-accent language as the light theme, just inverted.
export const THEMES = {
  light: {
    key: 'light',
    label: 'Light',
    swatch: '#ffffff',
    vars: {
      '--bg-canvas':        '#ffffff',
      '--bg-sidebar':       '#f0f1f4',
      '--bg-sidebar-hover': '#e2e4e9',
      '--bg-sidebar-active':'#dbe6fd',
      '--bg-raised':        '#eceef2',
      '--bg-overlay':       '#e0e2e8',
      '--border':           'rgba(0,0,0,0.13)',
      '--border-md':        'rgba(0,0,0,0.22)',
      '--text-primary':     '#0d0d0f',
      '--text-secondary':   '#595a63',
      '--text-muted':       '#5f6470',
      '--text-on-accent':   '#ffffff',
      '--accent':           '#2563eb',
      '--accent-hover':     '#1d4ed8',
      '--accent-dim':       'rgba(37,99,235,0.08)',
      '--accent-text':      '#2563eb',
      '--danger':           '#dc2626',
      '--danger-dim':       'rgba(220,38,38,0.08)',
      '--warning-text':     '#92400e',
      '--warning-dim':      'rgba(217,119,6,0.08)',
      '--warning-border':   'rgba(217,119,6,0.25)',
      '--success-text':     '#15803d',
      '--border-lg':        'rgba(0,0,0,0.3)',
      '--shadow-card':      '0 2px 6px rgba(0,0,0,0.1), 0 1px 2px rgba(0,0,0,0.08)',
    },
  },
  dark: {
    key: 'dark',
    label: 'Dark',
    swatch: '#1a1a1a',
    vars: {
      '--bg-canvas':        '#1a1a1a',
      '--bg-sidebar':       '#111111',
      '--bg-sidebar-hover': '#2f2f2f',
      '--bg-sidebar-active':'rgba(59,130,246,0.25)',
      '--bg-raised':        '#2c2c2f',
      '--bg-overlay':       '#3a3a3e',
      '--border':           'rgba(255,255,255,0.14)',
      '--border-md':        'rgba(255,255,255,0.24)',
      '--text-primary':     '#ececec',
      '--text-secondary':   '#b4b4b8',
      '--text-muted':       '#8e8e96',
      '--text-on-accent':   '#ffffff',
      '--accent':           '#3b82f6',
      '--accent-hover':     '#60a5fa',
      '--accent-dim':       'rgba(59,130,246,0.16)',
      '--accent-text':      '#60a5fa',
      '--danger':           '#f87171',
      '--danger-dim':       'rgba(248,113,113,0.12)',
      '--warning-text':     '#fbbf24',
      '--warning-dim':      'rgba(251,191,36,0.1)',
      '--warning-border':   'rgba(251,191,36,0.3)',
      '--success-text':     '#4ade80',
      '--border-lg':        'rgba(255,255,255,0.32)',
      '--shadow-card':      '0 2px 8px rgba(0,0,0,0.5), 0 1px 2px rgba(0,0,0,0.4)',
    },
  },
}

const ThemeContext = createContext(null)

export function ThemeProvider({ children }) {
  const [themeKey, setThemeKey] = useState(() => localStorage.getItem('raptor_theme') || 'light')

  useEffect(() => {
    const root = document.documentElement
    const vars = THEMES[themeKey].vars
    for (const [k, v] of Object.entries(vars)) root.style.setProperty(k, v)
    root.style.colorScheme = themeKey
    root.setAttribute('data-theme', themeKey)
    localStorage.setItem('raptor_theme', themeKey)
  }, [themeKey])

  return (
    <ThemeContext.Provider value={{ themeKey, setThemeKey }}>
      {children}
    </ThemeContext.Provider>
  )
}

export function useTheme() {
  return useContext(ThemeContext)
}

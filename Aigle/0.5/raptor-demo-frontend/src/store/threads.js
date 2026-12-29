// Chat threads are frontend-only state (see PRODUCT.md) -- the backend has
// no session/thread concept, chat is single-shot and stateless per request.
// Clearing browser storage loses this history; nothing here should imply a
// durable, synced record.
const STORAGE_KEY = 'raptor_chat_threads_v1'

export function loadThreads() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]')
    return Array.isArray(raw) ? raw : []
  } catch {
    return []
  }
}

export function saveThreads(threads) {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(threads)) } catch {}
}

export function newThreadId() {
  return (crypto.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`)
}

// ChatGPT/Claude convention: the thread's own name auto-derives from the
// first user message rather than asking the user to title it up front.
export function titleFromFirstMessage(text) {
  const clean = text.trim().replace(/\s+/g, ' ')
  return clean.length > 48 ? clean.slice(0, 48) + '…' : (clean || 'New chat')
}

export function groupThreadsByDate(threads) {
  const now = new Date()
  const startOf = d => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
  const today = startOf(now)
  const yesterday = today - 86400000
  const weekAgo = today - 7 * 86400000

  const groups = { Today: [], Yesterday: [], 'Previous 7 Days': [], Older: [] }
  for (const t of threads) {
    const day = startOf(new Date(t.updatedAt))
    if (day === today) groups.Today.push(t)
    else if (day === yesterday) groups.Yesterday.push(t)
    else if (day >= weekAgo) groups['Previous 7 Days'].push(t)
    else groups.Older.push(t)
  }
  return Object.entries(groups).filter(([, list]) => list.length > 0)
}

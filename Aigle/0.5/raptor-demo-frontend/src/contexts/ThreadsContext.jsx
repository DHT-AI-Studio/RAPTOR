import React, { createContext, useContext, useState, useCallback, useEffect } from 'react'
import { loadThreads, saveThreads, newThreadId, titleFromFirstMessage } from '../store/threads.js'

const ThreadsContext = createContext(null)

export function ThreadsProvider({ children }) {
  const [threads, setThreads] = useState(loadThreads)
  const [activeId, setActiveId] = useState(null)

  useEffect(() => { saveThreads(threads) }, [threads])

  const newThread = useCallback(() => {
    setActiveId(null) // null = composer-only empty state until the first message is sent
  }, [])

  const activeThread = threads.find(t => t.id === activeId) || null

  // Creates the thread lazily on the first message, not on "New Chat" click --
  // avoids a sidebar full of empty untitled threads from clicking around.
  const sendFirstMessage = useCallback((text) => {
    const id = newThreadId()
    const now = Date.now()
    const thread = { id, title: titleFromFirstMessage(text), createdAt: now, updatedAt: now, messages: [] }
    setThreads(prev => [thread, ...prev])
    setActiveId(id)
    return id
  }, [])

  const appendMessages = useCallback((id, newMessages) => {
    setThreads(prev => prev.map(t => t.id === id
      ? { ...t, messages: [...t.messages, ...newMessages], updatedAt: Date.now() }
      : t))
  }, [])

  const deleteThread = useCallback((id) => {
    setThreads(prev => prev.filter(t => t.id !== id))
    setActiveId(prev => prev === id ? null : prev)
  }, [])

  const renameThread = useCallback((id, title) => {
    setThreads(prev => prev.map(t => t.id === id ? { ...t, title } : t))
  }, [])

  return (
    <ThreadsContext.Provider value={{
      threads, activeId, activeThread,
      setActiveId, newThread, sendFirstMessage, appendMessages, deleteThread, renameThread,
    }}>
      {children}
    </ThreadsContext.Provider>
  )
}

export function useThreads() {
  return useContext(ThreadsContext)
}

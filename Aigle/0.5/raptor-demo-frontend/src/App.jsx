import React, { useState } from 'react'
import { AuthProvider, useAuth } from './contexts/AuthContext.jsx'
import { ThemeProvider } from './contexts/ThemeContext.jsx'
import { ThreadsProvider } from './contexts/ThreadsContext.jsx'
import LoginPage from './components/LoginPage.jsx'
import Sidebar from './components/Sidebar.jsx'
import ChatScreen from './components/ChatScreen.jsx'
import UploadScreen from './screens/UploadScreen.jsx'
import VideoSearchScreen from './screens/VideoSearchScreen.jsx'
import HistoryScreen from './screens/HistoryScreen.jsx'
import PrivacyScreen from './screens/PrivacyScreen.jsx'

function AppContent() {
  const { isAuthenticated, sessionExpired } = useAuth()
  // Chat is this product's stated center of gravity and the one screen its
  // whole visual brief (OpenWebUI/ChatGPT/Claude) is modeled on -- those
  // products always land on the composer. Landing on Upload instead was a
  // real reported issue, not a style preference.
  const [activeTab, setActiveTab] = useState('video')

  if (!isAuthenticated) return <LoginPage sessionExpired={sessionExpired} />

  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} />
      <main className="flex-1 min-h-0 flex flex-col overflow-hidden">
        <div className={`flex-1 min-h-0 flex flex-col ${activeTab === 'chat'    ? '' : 'hidden'}`}><ChatScreen /></div>
        <div className={`flex-1 min-h-0 flex flex-col ${activeTab === 'upload'  ? '' : 'hidden'}`}><UploadScreen /></div>
        <div className={`flex-1 min-h-0 flex flex-col ${activeTab === 'video'   ? '' : 'hidden'}`}><VideoSearchScreen /></div>
        <div className={`flex-1 min-h-0 flex flex-col ${activeTab === 'history' ? '' : 'hidden'}`}><HistoryScreen /></div>
        <div className={`flex-1 min-h-0 flex flex-col ${activeTab === 'privacy' ? '' : 'hidden'}`}><PrivacyScreen /></div>
      </main>
    </div>
  )
}

export default function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <ThreadsProvider>
          <AppContent />
        </ThreadsProvider>
      </AuthProvider>
    </ThemeProvider>
  )
}

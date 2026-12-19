import { useEffect, useState } from 'react'
import {
  Bot,
  Command,
  ClipboardList,
  GitBranch,
  Menu,
  X,
} from 'lucide-react'
import { BrowserRouter, Navigate, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { getStatus } from './api'
import { CasesPage } from './pages'
import type { LlmStatus } from './types'
import './App.css'
import './theme.css'

const navigation = [
  { label: 'Case review', path: '/cases', icon: ClipboardList },
]
const topbarDate = new Intl.DateTimeFormat(undefined, { weekday: 'short', month: 'short', day: 'numeric' }).format(new Date())

function Application() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [status, setStatus] = useState<LlmStatus | null>(null)
  const [statusError, setStatusError] = useState<string | null>(null)
  const location = useLocation()
  const activePage = navigation.find((item) => item.path === location.pathname)

  useEffect(() => {
    getStatus()
      .then(setStatus)
      .catch((error: unknown) => setStatusError(
        error instanceof Error ? error.message : 'The local API status could not be loaded.',
      ))
  }, [])

  return (
    <div className={`app-shell${sidebarOpen ? ' sidebar-open' : ''}`}>
      <button
        className="mobile-backdrop"
        aria-label="Close navigation"
        onClick={() => setSidebarOpen(false)}
      />
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark"><Command size={19} strokeWidth={2.2} /></div>
          <div className="brand-wordmark">finsight<span>ai</span></div>
          <button className="icon-button sidebar-close" aria-label="Close navigation" onClick={() => setSidebarOpen(false)}>
            <X size={18} />
          </button>
        </div>

        <div className="workspace-picker">
          <div className="workspace-avatar">F</div>
          <div className="workspace-details">
            <strong>FinSight workspace</strong>
            <span>Local environment</span>
          </div>
        </div>

        <nav className="side-nav" aria-label="Main navigation">
          <div className="nav-group">
            <div className="nav-group-title">AP investigation</div>
            {navigation.map(({ label, path, icon: Icon }) => (
              <NavLink
                key={path}
                to={path}
                className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
                onClick={() => setSidebarOpen(false)}
              >
                <Icon size={17} strokeWidth={1.8} />
                <span>{label}</span>
              </NavLink>
            ))}
          </div>
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-model-card">
            <div className="model-card-heading">
              <span className={`status-dot ${status?.available ? 'online' : ''}`} />
              <strong>{status?.available ? 'Model connected' : 'Local mode'}</strong>
            </div>
            <p>
              {statusError
                ? 'Could not reach the local API.'
                : status?.available
                  ? `${status.provider} · ${status.model}`
                  : 'Retrieval and analysis are ready.'}
            </p>
            <div className="provider-progress"><span className={status?.available ? 'provider-active' : ''} /></div>
          </div>
          <div className="sidebar-user">
            <div className="user-avatar">B</div>
            <div className="user-details"><strong>FinSight analyst</strong><span>Personal workspace</span></div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setSidebarOpen(true)}>
              <Menu size={19} />
            </button>
            <div className="breadcrumb"><span>FinSight AI</span><span className="breadcrumb-divider">/</span><strong>{activePage?.label ?? 'Workspace'}</strong></div>
          </div>
          <div className="topbar-right">
            <div className="topbar-date">{topbarDate}</div>
            <div className={`api-indicator${statusError ? ' api-offline' : ''}`} title={statusError ?? 'Local API status'}>
              <span className={`status-dot${statusError ? '' : ' online'}`} />{statusError ? 'API unavailable' : 'Local API'}
            </div>
          </div>
        </header>

        <div className="page-scroll">
          <div className="page-container">
            <Routes>
              <Route path="/" element={<Navigate to="/cases" replace />} />
              <Route path="/cases" element={<CasesPage />} />
              <Route path="*" element={<Navigate to="/cases" replace />} />
            </Routes>
            <footer className="app-footer">
              <span><GitBranch size={13} /> Accounts payable exception investigation</span>
              <span><Bot size={13} /> AI outputs should be verified against source evidence</span>
            </footer>
          </div>
        </div>
      </main>
    </div>
  )
}

export default function App() {
  return <BrowserRouter><Application /></BrowserRouter>
}

import React from 'react'
import { createRoot } from 'react-dom/client'
import { FlaskConical } from 'lucide-react'
import AlphaResearchLab from './alpha/AlphaResearchLab'
import './index.css'

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <div className="min-h-screen bg-slate-900">
      <header className="border-b border-slate-700 bg-slate-800/50">
        <div className="mx-auto flex max-w-7xl items-center gap-3 px-4 py-4">
          <FlaskConical className="h-7 w-7 text-emerald-400" aria-hidden="true" />
          <h1 className="text-2xl font-bold text-white">Alpha Research Lab</h1>
          <span className="ml-auto text-sm text-slate-400">Paper trading only</span>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6"><AlphaResearchLab /></main>
    </div>
  </React.StrictMode>,
)

import { NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { Activity, FlaskConical, Info, LayoutDashboard, Telescope, Upload } from 'lucide-react'
import { useEffect, useState } from 'react'
import Overview from './pages/Overview'
import NewAnalysis from './pages/NewAnalysis'
import ResultsExplorer from './pages/ResultsExplorer'
import ModelInformation from './pages/ModelInformation'
import About from './pages/About'
import { api } from './services/api'
import type { AnalysisResult, HealthResponse } from './types'

const nav = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/analyze', label: 'New Analysis', icon: Upload },
  { to: '/results', label: 'Results Explorer', icon: Telescope },
  { to: '/model', label: 'Model Information', icon: FlaskConical },
  { to: '/about', label: 'About Project', icon: Info },
]

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null)
  const loc = useLocation()
  useEffect(() => { api.health().then(setHealth).catch(() => setHealth(null)) }, [])
  return (
    <div className="min-h-screen starfield text-slate-100">
      <div className="flex min-h-screen">
        <aside className="w-64 hidden md:flex flex-col border-r border-white/10 bg-space-900/70 backdrop-blur-xl p-4 sticky top-0 h-screen">
          <div className="mb-8 px-2">
            <div className="text-xs tracking-[0.35em] text-cyan-300/80">ASTRO AI PLATFORM</div>
            <div className="text-2xl font-bold mt-2 bg-gradient-to-r from-violet-300 via-cyan-200 to-blue-300 bg-clip-text text-transparent">GALAXY LAB</div>
            <div className="text-xs text-slate-400 mt-1">AI-Powered Galaxy Structure Segmentation</div>
          </div>
          <nav className="space-y-1 flex-1">
            {nav.map(({to,label,icon:Icon}) => (
              <NavLink key={to} to={to} end={to==='/'} className={({isActive}) => `flex items-center gap-3 px-3 py-2.5 rounded-xl transition ${isActive?'bg-violet-500/20 text-white border border-violet-400/30':'text-slate-300 hover:bg-white/5 hover:text-white'}`}>
                <Icon size={18} /><span>{label}</span>
              </NavLink>
            ))}
          </nav>
          <div className="glass rounded-xl p-3 text-xs text-slate-300">
            <div className="flex items-center gap-2 mb-1"><Activity size={14} className={health?.status==='ok'?'text-emerald-400':'text-amber-400'} /><span>Backend {health?.status==='ok'?'Online':'Offline'}</span></div>
            <div>Model: {health?.model_available ? 'Available' : 'Unavailable'}</div>
            <div>Devices: {health?.devices?.join(', ') || '—'}</div>
          </div>
        </aside>
        <main className="flex-1 min-w-0">
          <header className="sticky top-0 z-20 border-b border-white/10 bg-space-950/70 backdrop-blur-xl px-4 md:px-8 py-4 flex items-center justify-between">
            <div>
              <div className="md:hidden text-lg font-bold bg-gradient-to-r from-violet-300 to-cyan-200 bg-clip-text text-transparent">GALAXY LAB</div>
              <div className="text-sm text-slate-400">{nav.find(n => n.to===loc.pathname)?.label || 'GALAXY LAB'}</div>
            </div>
            <div className="flex items-center gap-3 text-xs">
              <span className={`px-2.5 py-1 rounded-full border ${health?.checkpoint_available?'border-emerald-400/30 text-emerald-300 bg-emerald-400/10':'border-amber-400/30 text-amber-300 bg-amber-400/10'}`}>D9.1 Checkpoint {health?.checkpoint_available?'Ready':'Missing'}</span>
              <span className="hidden sm:inline text-slate-400">v{health?.app_version || '1.0.0-d12.5'}</span>
            </div>
          </header>
          <div className="p-4 md:p-8 max-w-[1600px] mx-auto">
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/analyze" element={<NewAnalysis onResult={setAnalysis} />} />
              <Route path="/results" element={<ResultsExplorer analysis={analysis} setAnalysis={setAnalysis} />} />
              <Route path="/model" element={<ModelInformation />} />
              <Route path="/about" element={<About />} />
            </Routes>
          </div>
        </main>
      </div>
    </div>
  )
}

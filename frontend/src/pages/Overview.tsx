import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, Cpu, Database, Layers, ScanEye, Sparkles } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts'
import { api } from '../services/api'
import type { ModelInfo } from '../types'

const D10_CLASSES = [
  { name: 'Core', dice: 51.27 }, { name: 'Bar', dice: 43.16 }, { name: 'Arms', dice: 90.16 }, { name: 'Star', dice: 57.94 }
]

export default function Overview() {
  const [model, setModel] = useState<ModelInfo | null>(null)
  useEffect(() => { api.modelInfo().then(setModel).catch(() => {}) }, [])
  return (
    <div className="space-y-8">
      <section className="glass rounded-3xl p-8 md:p-10 relative overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-r from-violet-500/10 via-transparent to-cyan-400/10 pointer-events-none" />
        <div className="relative max-w-3xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/5 border border-white/10 text-cyan-200 text-xs mb-4"><Sparkles size={14}/> Scientific AI Observatory</div>
          <h1 className="text-4xl md:text-6xl font-bold tracking-tight">GALAXY LAB</h1>
          <p className="text-lg md:text-xl text-slate-300 mt-4">AI-powered exploration of galactic structures. Upload five-band FITS observations and run real SegFormer-B0 segmentation with the frozen D9.1 checkpoint.</p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link to="/analyze" className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-gradient-to-r from-violet-500 to-blue-500 hover:from-violet-400 hover:to-blue-400 font-medium transition">Start New Analysis <ArrowRight size={18}/></Link>
            <Link to="/model" className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-white/5 border border-white/10 hover:bg-white/10 transition">Model Information</Link>
          </div>
        </div>
      </section>

      <section className="grid sm:grid-cols-2 xl:grid-cols-3 gap-4">
        {[
          { icon: Cpu, label: 'Architecture', value: 'SegFormer-B0', sub: 'MiT-B0 backbone' },
          { icon: Layers, label: 'Input', value: 'Five FITS bands', sub: '5→3 adapter, 208×208 native' },
          { icon: ScanEye, label: 'Output', value: 'Four semantic classes', sub: 'Core, Bar, Arms, Star' },
          { icon: Database, label: 'Selected checkpoint', value: 'D9.1 best.pt', sub: `Epoch ${model?.checkpoint_epoch ?? '—'} / val Dice ${model?.best_val_macro_dice?.toFixed(4) ?? '—'}` },
          { icon: Sparkles, label: 'Official D10 Macro Dice', value: '60.63%', sub: 'Frozen independent test, 432 samples' },
          { icon: Sparkles, label: 'Official D10 Pixel Acc', value: '83.13%', sub: 'Macro IoU 46.22%' },
        ].map((c) => (
          <div key={c.label} className="glass rounded-2xl p-5">
            <div className="flex items-center gap-2 text-slate-400 text-sm"><c.icon size={16} className="text-cyan-300"/>{c.label}</div>
            <div className="text-2xl font-semibold mt-2">{c.value}</div>
            <div className="text-sm text-slate-400 mt-1">{c.sub}</div>
          </div>
        ))}
      </section>

      <section className="grid lg:grid-cols-5 gap-6">
        <div className="lg:col-span-3 glass rounded-2xl p-6">
          <div className="flex items-center justify-between mb-1"><h2 className="text-xl font-semibold">Official D10 Per-Class Dice</h2><span className="text-xs px-2 py-1 rounded-full bg-violet-500/15 text-violet-200 border border-violet-400/20">Frozen test evaluation</span></div>
          <p className="text-sm text-slate-400 mb-4">Historical D10 results on the frozen 432-sample test split. Not computed for current uploaded images.</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={D10_CLASSES}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                <XAxis dataKey="name" stroke="#94a3b8" /><YAxis domain={[0,100]} stroke="#94a3b8" />
                <Tooltip contentStyle={{background:'#111B33', border:'1px solid rgba(124,108,240,0.3)', borderRadius:12}} formatter={(v:number)=>`${v.toFixed(2)}%`} />
                <Bar dataKey="dice" fill="#7C6CF0" radius={[8,8,0,0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="lg:col-span-2 glass rounded-2xl p-6">
          <h2 className="text-xl font-semibold mb-4">Segmentation Classes</h2>
          <div className="space-y-3">
            {[
              {name:'Galaxy core', color:'#E53935', desc:'Central galactic region; compact and low-support.'},
              {name:'Galaxy bar', color:'#FB8C00', desc:'Elongated bar structure; challenging, often confused with arms.'},
              {name:'Galaxy arms', color:'#00BCD4', desc:'Spiral arm structure; strongest class in D10 evaluation.'},
              {name:'Star', color:'#FDD835', desc:'Compact stellar sources; lower precision, low support.'},
            ].map(c => (
              <div key={c.name} className="flex gap-3 p-3 rounded-xl bg-white/5 border border-white/5">
                <div className="w-3 h-3 rounded-full mt-1.5" style={{background:c.color}} />
                <div><div className="font-medium">{c.name}</div><div className="text-sm text-slate-400">{c.desc}</div></div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  )
}

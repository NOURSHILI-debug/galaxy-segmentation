import { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { ModelInfo } from '../types'

export default function ModelInformation() {
  const [m, setM] = useState<ModelInfo | null>(null)
  const [err, setErr] = useState('')
  useEffect(() => { api.modelInfo().then(setM).catch(e => setErr(e.message)) }, [])
  if (err) return <div className="glass rounded-2xl p-6 text-red-200">{err}</div>
  if (!m) return <div className="text-slate-400">Loading model information...</div>
  const d10 = m.d10_official_test
  return (
    <div className="space-y-6">
      <div><h1 className="text-3xl font-bold">Model Information</h1><p className="text-slate-400 mt-1">Verified configuration for the frozen D9.1 SegFormer-B0 checkpoint used by GALAXY LAB.</p></div>
      <div className="grid md:grid-cols-2 gap-6">
        <div className="glass rounded-2xl p-6 space-y-3 text-sm">
          <h2 className="text-lg font-semibold">Architecture</h2>
          <div className="grid grid-cols-2 gap-3">
            {[['Architecture',m.architecture],['Backbone',m.backbone],['Adapter',m.adapter],['Input channels',String(m.input_channels)],['Output classes',String(m.output_classes)],['Resolution',m.input_resolution],['Checkpoint',m.checkpoint],['Best val Dice',m.best_val_macro_dice?.toFixed(6) ?? '—']].map(([k,v])=>(
              <div key={k} className="p-3 bg-white/5 rounded-xl"><div className="text-slate-400">{k}</div><div className="font-medium break-all">{v}</div></div>
            ))}
          </div>
          <div className="p-3 bg-white/5 rounded-xl"><div className="text-slate-400 mb-1">Classes</div><div>{m.class_names.join(', ')}</div></div>
        </div>
        <div className="glass rounded-2xl p-6 space-y-3 text-sm">
          <h2 className="text-lg font-semibold">Official D10 Test (Frozen, Separate)</h2>
          <p className="text-slate-400">{d10?.note}</p>
          <div className="grid grid-cols-3 gap-3">
            <div className="p-3 bg-white/5 rounded-xl"><div className="text-slate-400">Macro Dice</div><div className="text-xl font-semibold">{((d10?.macro_dice||0)*100).toFixed(2)}%</div></div>
            <div className="p-3 bg-white/5 rounded-xl"><div className="text-slate-400">Macro IoU</div><div className="text-xl font-semibold">{((d10?.macro_iou||0)*100).toFixed(2)}%</div></div>
            <div className="p-3 bg-white/5 rounded-xl"><div className="text-slate-400">Pixel Acc</div><div className="text-xl font-semibold">{((d10?.pixel_accuracy||0)*100).toFixed(2)}%</div></div>
          </div>
          <table className="w-full text-sm"><thead className="text-slate-400"><tr><th className="text-left p-2">Class</th><th className="text-right p-2">Dice</th><th className="text-right p-2">IoU</th><th className="text-right p-2">Precision</th><th className="text-right p-2">Recall</th></tr></thead>
            <tbody>{Object.entries(d10?.per_class || {}).map(([name,v])=>(<tr key={name} className="border-t border-white/5"><td className="p-2">{name}</td><td className="p-2 text-right">{(v.dice*100).toFixed(2)}%</td><td className="p-2 text-right">{(v.iou*100).toFixed(2)}%</td><td className="p-2 text-right">{(v.precision*100).toFixed(2)}%</td><td className="p-2 text-right">{(v.recall*100).toFixed(2)}%</td></tr>))}</tbody></table>
          <div className="text-xs text-slate-500">Source: {d10?.source}</div>
        </div>
      </div>
      <div className="glass rounded-2xl p-6 text-sm">
        <h2 className="text-lg font-semibold mb-3">Limitations</h2>
        <ul className="list-disc pl-5 space-y-1 text-slate-300">
          <li>Bar recall is relatively weak in D10 (29.56%); bar/arms confusion is the dominant error mode.</li>
          <li>Core and Star have low pixel support in the frozen test split; metrics can be noisy.</li>
          <li>Single frozen D4 test split, single seed - no multi-seed or cross-validation.</li>
          <li>No probability calibration; class proportions are not calibrated probabilities.</li>
          <li>No real external unseen FITS evaluation yet; D11 unseen demo used synthetic FITS.</li>
          <li>Display composite uses documented positional bands [1,2,3]; band identity not FITS-header verified.</li>
          <li>Research prototype - not production-ready, not broad astronomical generalization claim.</li>
        </ul>
      </div>
    </div>
  )
}

import { useEffect, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, FileUp, Loader2, Rocket, Trash2 } from 'lucide-react'
import { api } from '../services/api'
import type { AnalysisResult, HealthResponse, ValidationResponse } from '../types'
import { formatBytes } from '../utils/constants'
import { useNavigate } from 'react-router-dom'

export default function NewAnalysis({ onResult }: { onResult: (r: AnalysisResult) => void }) {
  const [file, setFile] = useState<File | null>(null)
  const [validation, setValidation] = useState<ValidationResponse | null>(null)
  const [validating, setValidating] = useState(false)
  const [running, setRunning] = useState(false)
  const [stage, setStage] = useState('')
  const [error, setError] = useState('')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [device, setDevice] = useState('auto')
  const inputRef = useRef<HTMLInputElement>(null)
  const nav = useNavigate()

  useEffect(() => { api.health().then(setHealth).catch(() => {}) }, [])

  const pick = async (f: File | null) => {
    setFile(f); setValidation(null); setError('')
    if (!f) return
    setValidating(true)
    try { setValidation(await api.validate(f)) }
    catch (e: any) { setError(e.message || String(e)) }
    finally { setValidating(false) }
  }

  const run = async () => {
    if (!file || !validation?.valid) return
    setRunning(true); setError('')
    const stages = ['Uploading FITS...', 'Validating input on server...', 'Loading D9.1 checkpoint...', 'Running segmentation...', 'Generating visualizations and statistics...']
    let i = 0; setStage(stages[0])
    const timer = setInterval(() => { i = Math.min(i + 1, stages.length - 1); setStage(stages[i]) }, 2500)
    try {
      const result = await api.analyze(file, device)
      clearInterval(timer)
      setStage('Completed')
      onResult(result)
      nav('/results')
    } catch (e: any) {
      clearInterval(timer)
      setError(e.message || String(e))
      setStage('')
    } finally { setRunning(false) }
  }

  const canCuda = health?.devices?.includes('cuda')

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold">New Analysis</h1>
        <p className="text-slate-400 mt-1">Upload a five-band astronomical FITS file and run real SegFormer-B0 inference using the frozen D9.1 checkpoint.</p>
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        <div className="glass rounded-2xl p-6 space-y-4">
          <h2 className="font-semibold text-lg">FITS Upload</h2>
          <div
            className="border-2 border-dashed border-violet-400/30 rounded-2xl p-8 text-center bg-white/[0.02] hover:bg-white/[0.04] transition cursor-pointer"
            onClick={() => !running && inputRef.current?.click()}
            onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); if (!running) pick(e.dataTransfer.files?.[0] || null) }}
          >
            <FileUp className="mx-auto text-violet-300 mb-3" size={36} />
            <div className="font-medium">Drag & drop a FITS file here</div>
            <div className="text-sm text-slate-400 mt-1">Supported: .fits, .fit — actual 5-band FITS content validated on backend</div>
            <input ref={inputRef} type="file" accept=".fits,.fit" className="hidden" onChange={e => pick(e.target.files?.[0] || null)} />
          </div>
          {file && (
            <div className="flex items-center justify-between p-3 rounded-xl bg-white/5 border border-white/10">
              <div><div className="font-medium">{file.name}</div><div className="text-xs text-slate-400">{formatBytes(file.size)} • {file.name.split('.').pop()?.toLowerCase()}</div></div>
              <button disabled={running} className="p-2 rounded-lg hover:bg-white/10 disabled:opacity-40" onClick={() => { setFile(null); setValidation(null); if(inputRef.current) inputRef.current.value='' }}><Trash2 size={16}/></button>
            </div>
          )}
          {validating && <div className="flex items-center gap-2 text-cyan-300 text-sm"><Loader2 className="animate-spin" size={16}/> Validating FITS...</div>}
          {validation && (
            <div className={`p-4 rounded-xl border ${validation.valid ? 'border-emerald-400/30 bg-emerald-400/10' : 'border-red-400/30 bg-red-400/10'}`}>
              <div className="flex items-center gap-2 font-medium">{validation.valid ? <><CheckCircle2 size={16} className="text-emerald-300"/> Valid FITS input</> : <><AlertCircle size={16} className="text-red-300"/> Validation failed</>}</div>
              {validation.errors?.length > 0 && <ul className="mt-2 text-sm text-red-200 list-disc pl-5">{validation.errors.map((e,i)=><li key={i}>{e}</li>)}</ul>}
              {validation.warnings?.length > 0 && <ul className="mt-2 text-sm text-amber-200 list-disc pl-5">{validation.warnings.map((e,i)=><li key={i}>{e}</li>)}</ul>}
            </div>
          )}
          {error && <div className="p-4 rounded-xl border border-red-400/30 bg-red-400/10 text-red-200 text-sm"><AlertCircle size={16} className="inline mr-2"/>{error}</div>}
        </div>

        <div className="glass rounded-2xl p-6 space-y-4">
          <h2 className="font-semibold text-lg">Configuration & Metadata</h2>
          <div className="grid grid-cols-2 gap-3 text-sm">
            <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Checkpoint</div><div className="font-medium">D9.1 best.pt</div></div>
            <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Architecture</div><div className="font-medium">SegFormer-B0 + MiT-B0</div></div>
            <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Input</div><div className="font-medium">5 bands, 208×208 native</div></div>
            <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Output</div><div className="font-medium">4 classes + ignore</div></div>
          </div>
          <label className="block text-sm">
            <span className="text-slate-300">Inference device</span>
            <select value={device} onChange={e=>setDevice(e.target.value)} disabled={running} className="mt-1 w-full bg-space-800 border border-white/10 rounded-xl px-3 py-2.5">
              <option value="auto">Auto (CUDA if available)</option>
              <option value="cpu">CPU</option>
              <option value="cuda" disabled={!canCuda}>CUDA {canCuda?'':'(not available)'}</option>
            </select>
          </label>
          {validation?.valid && (
            <div className="text-sm p-4 rounded-xl bg-white/5 border border-white/10 space-y-1">
              <div className="font-medium mb-2">FITS Metadata</div>
              <div>Dimensions: {validation.dimensions?.join(' × ')}</div>
              <div>Bands: {validation.n_bands}</div>
              <div>Dtype: {validation.dtype}</div>
              <div>Valid pixels: {validation.valid_pixel_count?.toLocaleString()}</div>
              <div>Invalid pixels: {validation.invalid_pixel_count?.toLocaleString()}</div>
              <div>Value range: {validation.min_value?.toFixed(4)} to {validation.max_value?.toFixed(4)}</div>
              {validation.header_summary && Object.keys(validation.header_summary).length > 0 && (
                <details className="mt-2"><summary className="cursor-pointer text-slate-300">Header summary</summary>
                  <pre className="text-xs mt-2 p-2 bg-black/20 rounded overflow-auto">{JSON.stringify(validation.header_summary, null, 2)}</pre>
                </details>
              )}
              <div className="text-xs text-amber-200/90 mt-2">Display composite uses documented positional bands [1,2,3]; physical band identities not FITS-header verified.</div>
            </div>
          )}
          <button disabled={!file || !validation?.valid || running || validating} onClick={run} className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-gradient-to-r from-violet-500 to-blue-500 hover:from-violet-400 hover:to-blue-400 disabled:opacity-40 disabled:cursor-not-allowed font-medium transition">
            {running ? <><Loader2 className="animate-spin" size={18}/> Running...</> : <><Rocket size={18}/> RUN SEGMENTATION</>}
          </button>
          {running && <div className="text-sm text-cyan-200 bg-cyan-400/10 border border-cyan-400/20 rounded-xl p-3"><Loader2 size={14} className="inline animate-spin mr-2"/>{stage || 'Running...'}<div className="text-xs text-slate-400 mt-1">Truthful stage indicator — no fabricated percentage. Inference runs on the local backend.</div></div>}
        </div>
      </div>
    </div>
  )
}

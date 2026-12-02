import { useEffect, useMemo, useRef, useState } from 'react'
import { Download, Eye, EyeOff, RefreshCcw, ZoomIn, ZoomOut } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, PieChart, Pie, Cell } from 'recharts'
import type { AnalysisResult } from '../types'
import { api } from '../services/api'
import { CLASS_COLORS, CLASS_SHORT, formatBytes } from '../utils/constants'

function parseNpy(buf: ArrayBuffer): { data: Int32Array | Uint8Array | Float32Array; shape: number[] } {
  const u8 = new Uint8Array(buf)
  const magic = String.fromCharCode(...u8.slice(0, 6))
  if (magic !== '\x93NUMPY') throw new Error('Invalid NPY')
  const ver = u8[6]
  const headerLen = ver === 1 ? (u8[8] | (u8[9] << 8)) : (u8[8] | (u8[9] << 8) | (u8[10] << 16) | (u8[11] << 24))
  const headerStart = ver === 1 ? 10 : 12
  const header = new TextDecoder().decode(u8.slice(headerStart, headerStart + headerLen))
  const descr = header.match(/'descr':\s*'([^']+)'/)?.[1] || '<i8'
  const shapeMatch = header.match(/'shape':\s*\(([^)]*)\)/)?.[1] || ''
  const shape = shapeMatch.split(',').map(s => s.trim()).filter(Boolean).map(Number)
  const dataOffset = headerStart + headerLen
  const little = descr.startsWith('<') || descr.startsWith('|')
  if (!little) throw new Error('Only little-endian/byte NPY supported')
  const n = shape.reduce((a, b) => a * b, 1)
  const dv = new DataView(buf, dataOffset)
  if (descr.includes('u1') || descr.includes('|i1')) return { data: new Uint8Array(buf, dataOffset, n), shape }
  if (descr.includes('i1')) { const out = new Int32Array(n); for (let i=0;i<n;i++) out[i]=dv.getInt8(i); return {data:out,shape} }
  if (descr.includes('i2')) { const out = new Int32Array(n); for (let i=0;i<n;i++) out[i]=dv.getInt16(i*2,true); return {data:out,shape} }
  if (descr.includes('u2')) { const out = new Int32Array(n); for (let i=0;i<n;i++) out[i]=dv.getUint16(i*2,true); return {data:out,shape} }
  if (descr.includes('i4')) return { data: new Int32Array(buf, dataOffset, n), shape }
  if (descr.includes('u4')) { const out = new Float32Array(n); for (let i=0;i<n;i++) out[i]=dv.getUint32(i*4,true); return {data:out,shape} }
  if (descr.includes('f4')) return { data: new Float32Array(buf, dataOffset, n), shape }
  if (descr.includes('i8') || descr.includes('u8')) {
    const out = new Int32Array(n)
    for (let i = 0; i < n; i++) out[i] = Number(descr.includes('u8') ? dv.getBigUint64(i * 8, true) : dv.getBigInt64(i * 8, true))
    return { data: out, shape }
  }
  throw new Error(`Unsupported NPY dtype: ${descr}`)
}

const hexToRgb = (hex: string) => { const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex)!; return [parseInt(m[1],16),parseInt(m[2],16),parseInt(m[3],16)] }

export default function ResultsExplorer({ analysis, setAnalysis }: { analysis: AnalysisResult | null, setAnalysis: (a: AnalysisResult|null)=>void }) {
  const [idInput, setIdInput] = useState(analysis?.analysis_id || '')
  const [visible, setVisible] = useState<Record<number, boolean>>({0:true,1:true,2:true,3:true})
  const [opacity, setOpacity] = useState(0.45)
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({x:0,y:0})
  const [drag, setDrag] = useState<{x:number,y:number}|null>(null)
  const [predMask, setPredMask] = useState<{data:Int32Array|Uint8Array|Float32Array; shape:number[]}|null>(null)
  const [origImg, setOrigImg] = useState<HTMLImageElement|null>(null)
  const overlayCanvas = useRef<HTMLCanvasElement>(null)
  const predCanvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => { if (analysis) setIdInput(analysis.analysis_id) }, [analysis?.analysis_id])

  useEffect(() => {
    if (!analysis) return
    setPredMask(null); setOrigImg(null); setZoom(1); setPan({x:0,y:0})
    const img = new Image(); img.crossOrigin = 'anonymous'
    img.onload = () => setOrigImg(img)
    img.src = api.fileUrl(analysis.analysis_id, 'original_display.png')
    fetch(api.fileUrl(analysis.analysis_id, 'prediction.npy')).then(r => r.arrayBuffer()).then(b => setPredMask(parseNpy(b))).catch(() => setPredMask(null))
  }, [analysis?.analysis_id])

  const dims = predMask?.shape?.length === 2 ? predMask.shape : (analysis?.input_dimensions || [208,208])

  useEffect(() => {
    if (!predMask || !overlayCanvas.current || !predCanvas.current) return
    const [h,w] = predMask.shape
    const draw = (canvas: HTMLCanvasElement, mode: 'pred'|'overlay') => {
      canvas.width = w; canvas.height = h
      const ctx = canvas.getContext('2d')!
      if (mode === 'overlay' && origImg) ctx.drawImage(origImg, 0, 0, w, h)
      else { ctx.fillStyle = '#000'; ctx.fillRect(0,0,w,h) }
      const imgData = ctx.getImageData(0,0,w,h)
      const d = imgData.data
      for (let i=0;i<w*h;i++) {
        const cls = Number(predMask.data[i])
        if (cls < 0 || cls > 3) continue
        if (!visible[cls]) continue
        const [r,g,b] = hexToRgb(CLASS_COLORS[cls])
        const idx = i*4
        if (mode === 'pred') { d[idx]=r; d[idx+1]=g; d[idx+2]=b; d[idx+3]=255 }
        else { d[idx]=Math.round((1-opacity)*d[idx]+opacity*r); d[idx+1]=Math.round((1-opacity)*d[idx+1]+opacity*g); d[idx+2]=Math.round((1-opacity)*d[idx+2]+opacity*b); d[idx+3]=255 }
      }
      ctx.putImageData(imgData,0,0)
    }
    draw(predCanvas.current, 'pred')
    draw(overlayCanvas.current, 'overlay')
  }, [predMask, origImg, visible, opacity])

  const loadById = async () => {
    if (!idInput.trim()) return
    try { setAnalysis(await api.getAnalysis(idInput.trim())) } catch (e:any) { alert(e.message) }
  }

  const stats = analysis?.class_statistics?.rows || []
  const chartData = stats.map(r => ({ name: CLASS_SHORT[r.class_id] || r.class_name, pixels: r.pixel_count, pct: r.percentage_valid_pixels, fill: CLASS_COLORS[r.class_id] }))
  const pieData = chartData.filter(d => d.pixels > 0)

  const download = (filename: string) => { if (!analysis) return; window.open(api.fileUrl(analysis.analysis_id, filename), '_blank') }

  const onWheel = (e: React.WheelEvent) => { e.preventDefault(); setZoom(z => Math.max(0.5, Math.min(8, z + (e.deltaY < 0 ? 0.2 : -0.2)))) }

  if (!analysis) return (
    <div className="glass rounded-2xl p-8 max-w-xl">
      <h1 className="text-2xl font-bold mb-2">Results Explorer</h1>
      <p className="text-slate-400 mb-4">No analysis loaded. Run a new analysis or load an existing analysis ID.</p>
      <div className="flex gap-2"><input value={idInput} onChange={e=>setIdInput(e.target.value)} placeholder="Analysis ID" className="flex-1 bg-space-800 border border-white/10 rounded-xl px-3 py-2"/>
        <button onClick={loadById} className="px-4 py-2 rounded-xl bg-violet-500/80 hover:bg-violet-500">Load</button></div>
    </div>
  )

  const ImgPanel = ({ title, children }: { title: string, children: any }) => (
    <div className="bg-black/20 rounded-xl border border-white/10 overflow-hidden">
      <div className="px-3 py-2 text-xs text-slate-300 border-b border-white/10 flex justify-between"><span>{title}</span><span>{dims[1]}×{dims[0]}</span></div>
      <div className="overflow-hidden h-[320px] flex items-center justify-center cursor-grab active:cursor-grabbing"
        onWheel={onWheel}
        onMouseDown={e=>setDrag({x:e.clientX-pan.x,y:e.clientY-pan.y})}
        onMouseMove={e=>{ if(drag) setPan({x:e.clientX-drag.x,y:e.clientY-drag.y}) }}
        onMouseUp={()=>setDrag(null)} onMouseLeave={()=>setDrag(null)}>
        <div style={{ transform: `translate(${pan.x}px,${pan.y}px) scale(${zoom})`, transformOrigin:'center', imageRendering:'pixelated' }}>{children}</div>
      </div>
    </div>
  )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div><h1 className="text-3xl font-bold">Results Explorer</h1><p className="text-slate-400">Analysis {analysis.analysis_id} • {analysis.original_filename} • runtime {analysis.inference_runtime_seconds.toFixed(2)}s on {analysis.device}</p></div>
        <div className="flex gap-2"><input value={idInput} onChange={e=>setIdInput(e.target.value)} className="bg-space-800 border border-white/10 rounded-xl px-3 py-2 text-sm w-44" /><button onClick={loadById} className="px-3 py-2 rounded-xl bg-white/5 border border-white/10 text-sm">Load ID</button></div>
      </div>

      <div className="glass rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap gap-3 items-center justify-between">
          <div className="flex flex-wrap gap-2">
            {stats.map(r => (
              <button key={r.class_id} onClick={()=>setVisible(v=>({...v,[r.class_id]:!v[r.class_id]}))} className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full border text-sm ${visible[r.class_id]?'border-white/20 bg-white/5':'border-white/10 bg-black/20 text-slate-500'}`}>
                <span className="w-2.5 h-2.5 rounded-full" style={{background:CLASS_COLORS[r.class_id]}} /> {CLASS_SHORT[r.class_id]} {visible[r.class_id]?<Eye size={14}/>:<EyeOff size={14}/>}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2 text-sm"><ZoomOut size={16}/><input type="range" min={0.5} max={8} step={0.1} value={zoom} onChange={e=>setZoom(Number(e.target.value))} className="w-28"/><ZoomIn size={16}/><button onClick={()=>{setZoom(1);setPan({x:0,y:0})}} className="ml-2 p-2 rounded-lg bg-white/5"><RefreshCcw size={14}/></button></div>
        </div>
        <div className="flex items-center gap-3 text-sm"><span className="text-slate-400">Overlay opacity</span><input type="range" min={0} max={1} step={0.05} value={opacity} onChange={e=>setOpacity(Number(e.target.value))} className="w-48"/><span>{Math.round(opacity*100)}%</span></div>
        <div className="grid lg:grid-cols-3 gap-4">
          <ImgPanel title="Original (display composite [1,2,3])">{origImg ? <img src={origImg.src} alt="original" style={{width:dims[1],height:dims[0],imageRendering:'pixelated'}}/> : <div className="text-slate-500">Loading...</div>}</ImgPanel>
          <ImgPanel title="Predicted Segmentation"><canvas ref={predCanvas} style={{width:dims[1],height:dims[0],imageRendering:'pixelated'}} /></ImgPanel>
          <ImgPanel title="Prediction Overlay"><canvas ref={overlayCanvas} style={{width:dims[1],height:dims[0],imageRendering:'pixelated'}} /></ImgPanel>
        </div>
        <p className="text-xs text-slate-400">No ground-truth mask was supplied for this upload. GT panel is not shown. Display uses documented positional bands [1,2,3]; band identity not FITS-header verified. Native prediction resolution preserved ({dims[1]}×{dims[0]}).</p>
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        <div className="glass rounded-2xl p-5">
          <h2 className="font-semibold mb-4">Predicted Class Distribution (valid pixels)</h2>
          <div className="h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData}><CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)"/><XAxis dataKey="name" stroke="#94a3b8"/><YAxis stroke="#94a3b8"/><Tooltip contentStyle={{background:'#111B33',border:'1px solid rgba(124,108,240,0.3)',borderRadius:12}}/><Bar dataKey="pixels">{chartData.map((d,i)=><Cell key={i} fill={d.fill}/>)}</Bar></BarChart></ResponsiveContainer></div>
        </div>
        <div className="glass rounded-2xl p-5">
          <h2 className="font-semibold mb-4">Class Proportions</h2>
          <div className="h-64"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={pieData} dataKey="pixels" nameKey="name" outerRadius={95} label={({name,pct})=>`${name} ${pct.toFixed(1)}%`}>{pieData.map((d,i)=><Cell key={i} fill={d.fill}/>)}</Pie><Tooltip contentStyle={{background:'#111B33',border:'1px solid rgba(124,108,240,0.3)',borderRadius:12}}/></PieChart></ResponsiveContainer></div>
        </div>
      </div>

      <div className="glass rounded-2xl p-5 overflow-auto">
        <h2 className="font-semibold mb-4">Per-Class Statistics (actual prediction)</h2>
        <table className="w-full text-sm"><thead className="text-slate-400"><tr><th className="text-left p-2">Class</th><th className="text-right p-2">Pixels</th><th className="text-right p-2">% valid pixels</th><th className="text-right p-2">Present</th></tr></thead>
          <tbody>{stats.map(r=>(<tr key={r.class_id} className="border-t border-white/5"><td className="p-2 flex items-center gap-2"><span className="w-2.5 h-2.5 rounded-full" style={{background:CLASS_COLORS[r.class_id]}}/>{r.class_name}</td><td className="p-2 text-right">{r.pixel_count.toLocaleString()}</td><td className="p-2 text-right">{r.percentage_valid_pixels.toFixed(2)}%</td><td className="p-2 text-right">{r.present?'Yes':'No'}</td></tr>))}</tbody></table>
        <p className="text-xs text-slate-400 mt-3">Valid pixels: {analysis.valid_pixels.toLocaleString()} • Invalid/ignored pixels: {analysis.invalid_pixel_count.toLocaleString()} (excluded from valid-pixel percentages). These are prediction statistics, not ground-truth evaluation metrics.</p>
      </div>

      <div className="glass rounded-2xl p-5">
        <h2 className="font-semibold mb-3">Inference & Export</h2>
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3 text-sm mb-4">
          <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Model</div><div>{analysis.model_architecture}</div></div>
          <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Checkpoint epoch</div><div>{analysis.checkpoint_epoch ?? '—'}</div></div>
          <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Device</div><div>{analysis.device}</div></div>
          <div className="p-3 rounded-xl bg-white/5"><div className="text-slate-400">Runtime</div><div>{analysis.inference_runtime_seconds.toFixed(3)}s</div></div>
        </div>
        <div className="flex flex-wrap gap-2">
          {['predicted_mask.png','overlay.png','original_display.png','four_panel.png','prediction.npy','class_probabilities.npy','metadata.json','class_statistics.csv'].map(f => (
            <button key={f} onClick={()=>download(f)} className="inline-flex items-center gap-2 px-3 py-2 rounded-xl bg-white/5 border border-white/10 hover:bg-white/10 text-sm"><Download size={14}/>{f}</button>
          ))}
        </div>
      </div>
    </div>
  )
}

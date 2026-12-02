import type { AnalysisResult, HealthResponse, ModelInfo, ValidationResponse } from '../types'

const BASE = ''
async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail: any = undefined
    try { detail = await res.json() } catch {}
    const msg = detail?.detail?.message || detail?.detail || detail?.error || `Request failed (${res.status})`
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg))
  }
  return res.json()
}
export const api = {
  health: () => fetch(`${BASE}/api/health`).then(r => handle<HealthResponse>(r)),
  modelInfo: () => fetch(`${BASE}/api/model-info`).then(r => handle<ModelInfo>(r)),
  validate: async (file: File) => {
    const fd = new FormData(); fd.append('file', file)
    return fetch(`${BASE}/api/analysis/validate`, { method: 'POST', body: fd }).then(r => handle<ValidationResponse>(r))
  },
  analyze: async (file: File, device: string) => {
    const fd = new FormData(); fd.append('file', file); fd.append('device', device)
    return fetch(`${BASE}/api/analysis`, { method: 'POST', body: fd }).then(r => handle<AnalysisResult>(r))
  },
  getAnalysis: (id: string) => fetch(`${BASE}/api/analysis/${id}`).then(r => handle<AnalysisResult>(r)),
  fileUrl: (id: string, filename: string) => `${BASE}/api/analysis/${id}/files/${filename}`,
}

export const CLASS_COLORS: Record<number, string> = {
  0: '#E53935', // Core - red
  1: '#FB8C00', // Bar - orange
  2: '#00BCD4', // Arms - cyan
  3: '#FDD835', // Star - yellow
}
export const CLASS_NAMES = ['Galaxy center or core', 'Galaxy bar', 'Galaxy arms', 'Star']
export const CLASS_SHORT = ['Core', 'Bar', 'Arms', 'Star']
export const IGNORE_COLOR = '#1A1A1A'
export const formatBytes = (n: number) => {
  if (n < 1024) return `${n} B`
  if (n < 1024*1024) return `${(n/1024).toFixed(1)} KB`
  return `${(n/1024/1024).toFixed(2)} MB`
}
export const pct = (v: number) => `${(v*100).toFixed(2)}%`

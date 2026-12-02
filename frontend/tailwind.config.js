/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        space: { 950: '#070B18', 900: '#0B1224', 800: '#111B33', 700: '#182544' },
        accent: { violet: '#7C6CF0', cyan: '#38D6E8', blue: '#4D8DFF', pink: '#C084FC' }
      },
      boxShadow: {
        glass: '0 8px 32px rgba(0,0,0,0.35)',
      }
    },
  },
  plugins: [],
}

import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The existing options dashboard uses 3000 and 5001, so this runs beside it on 3001 and 5002.
export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', port: 3001, proxy: { '/api/alpha': 'http://127.0.0.1:5002' } },
})

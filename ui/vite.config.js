import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// During development (npm run dev) the page runs on port 5173 and the Python API
// on port 8000. The proxy sends every /api/... request on to the API.
// In the Docker image there is no proxy: FastAPI serves the built page and /api itself.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
  test: {
    environment: 'jsdom',
  },
})

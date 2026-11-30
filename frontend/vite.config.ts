import { defineConfig } from 'vite';

const backendHost = process.env.VITE_BACKEND_HOST || '127.0.0.1:8090';

export default defineConfig({
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: `http://${backendHost}`,
        changeOrigin: true,
      },
      '/ws': {
        target: `ws://${backendHost}`,
        ws: true,
      },
    },
  },
});

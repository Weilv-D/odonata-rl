import { defineConfig, loadEnv } from 'vite';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '');
  const backendHost = env.VITE_BACKEND_HOST || '127.0.0.1:8090';

  const proxyConfig = {
    '/api': {
      target: `http://${backendHost}`,
      changeOrigin: true,
    },
    '/ws': {
      target: `ws://${backendHost}`,
      changeOrigin: true,
      ws: true,
    },
  };

  return {
    build: {
      chunkSizeWarningLimit: 560,
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (id.includes('node_modules/three/examples/')) {
              return 'three-addons';
            }
            if (id.includes('node_modules/three/')) {
              return 'three';
            }
            return undefined;
          },
        },
      },
    },
    server: {
      port: 5173,
      proxy: proxyConfig,
    },
    preview: {
      port: 4173,
      proxy: proxyConfig,
    },
  };
});

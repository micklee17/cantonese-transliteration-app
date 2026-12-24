import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { VitePWA } from 'vite-plugin-pwa';

const base = process.env.VITE_BASE_PATH || '/cantonese-transliteration-app/';

export default defineConfig({
  base,
  plugins: [
    react(),
    VitePWA({
      registerType: 'autoUpdate',
      includeAssets: ['favicon.svg', 'coi-headers.js', 'fonts/*.woff2', 'data/*'],
      manifest: {
        name: '粵語音譯 CANTON-DEX',
        short_name: '粵語音譯',
        description: '香港粵語普拼擬音與相機掃描工具',
        theme_color: '#0f2419',
        background_color: '#0f2419',
        display: 'standalone',
        orientation: 'portrait',
        start_url: base,
        scope: base,
        icons: [
          {
            src: 'pwa-192.png',
            sizes: '192x192',
            type: 'image/png',
          },
          {
            src: 'pwa-512.png',
            sizes: '512x512',
            type: 'image/png',
          },
        ],
      },
      workbox: {
        importScripts: ['coi-headers.js'],
        maximumFileSizeToCacheInBytes: 12 * 1024 * 1024,
        globPatterns: ['**/*.{js,css,html,svg,png,woff2,json,txt}'],
        runtimeCaching: [
          {
            urlPattern: /^https:\/\/huggingface\.co\/.*\.(onnx|json)$/i,
            handler: 'CacheFirst',
            options: {
              cacheName: 'canton-dex-hf-models',
              expiration: {
                maxEntries: 16,
                maxAgeSeconds: 60 * 60 * 24 * 30,
              },
              cacheableResponse: {
                statuses: [0, 200],
              },
            },
          },
        ],
      },
    }),
  ],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
  },
  test: {
    environment: 'node',
    globals: false,
  },
});

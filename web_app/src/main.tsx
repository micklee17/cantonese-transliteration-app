import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.tsx';
import './styles/pixel.css';

// Trigger one guarded reload after our Service Worker attaches COOP/COEP headers
// so SharedArrayBuffer unlocks multi-threaded SIMD WASM on GitHub Pages.
if (typeof window !== 'undefined' && 'serviceWorker' in navigator && !window.crossOriginIsolated) {
  const RELOAD_FLAG = 'canton-dex.coiReloaded';
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    try {
      if (!window.crossOriginIsolated && !sessionStorage.getItem(RELOAD_FLAG)) {
        sessionStorage.setItem(RELOAD_FLAG, '1');
        window.location.reload();
      }
    } catch {
      // ignore storage errors
    }
  });
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

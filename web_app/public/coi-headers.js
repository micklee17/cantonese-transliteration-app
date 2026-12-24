// Cross-Origin Isolation headers for GitHub Pages (enables SharedArrayBuffer -> multi-thread WASM).
// Uses COEP "credentialless" so Hugging Face & Cloudflare CORS fetches continue working unchanged.
function withCoiHeaders(response) {
  if (!response || response.status === 0 || response.type === 'opaque') {
    return response;
  }
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
  headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }
  if (url.origin !== self.location.origin) return;

  const isDoc = req.mode === 'navigate' || req.destination === 'document';
  const isScriptOrWasm =
    req.destination === 'script' ||
    req.destination === 'worker' ||
    url.pathname.endsWith('.js') ||
    url.pathname.endsWith('.wasm') ||
    url.pathname.endsWith('.html');

  if (!isDoc && !isScriptOrWasm) return;

  event.respondWith(
    (async () => {
      try {
        const cached = await caches.match(req, { ignoreSearch: isDoc });
        if (cached) {
          return withCoiHeaders(cached);
        }
        const net = await fetch(req);
        return withCoiHeaders(net);
      } catch (err) {
        const fallback = await caches.match(req, { ignoreSearch: true });
        if (fallback) return withCoiHeaders(fallback);
        throw err;
      }
    })(),
  );
});

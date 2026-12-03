/*! coi-serviceworker — enables Cross-Origin-Isolation (COOP/COEP) on static hosts like GitHub Pages */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

  self.addEventListener('fetch', (e) => {
    const req = e.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
    e.respondWith(
      fetch(req).then((res) => {
        if (!res || res.status === 0 || res.type === 'opaque') return res;
        const headers = new Headers(res.headers);
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers,
        });
      }).catch((err) => {
        console.error('[coi-sw]', err);
        throw err;
      })
    );
  });
} else {
  (() => {
    if (window.crossOriginIsolated) return;
    if (!('serviceWorker' in navigator)) return;
    if (sessionStorage.getItem('coi_sw_reloaded') === '1') return;

    const swUrl = new URL('./coi-serviceworker.js', window.location.href).href;
    navigator.serviceWorker.register(swUrl).then((reg) => {
      const reloadOnce = () => {
        if (sessionStorage.getItem('coi_sw_reloaded') === '1') return;
        sessionStorage.setItem('coi_sw_reloaded', '1');
        window.location.reload();
      };
      if (reg.active && !navigator.serviceWorker.controller) {
        reloadOnce();
        return;
      }
      reg.addEventListener('updatefound', () => {
        const nw = reg.installing;
        if (!nw) return;
        nw.addEventListener('statechange', () => {
          if (nw.state === 'activated') reloadOnce();
        });
      });
    }).catch((err) => console.warn('[coi-sw] register skipped:', err));
  })();
}

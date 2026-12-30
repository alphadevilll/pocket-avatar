// Makes the page a proper web app: it opens at once and works without a connection. Only programs, models and ready-made pictures are
// kept here; nothing a visitor makes passes through. The biggest models keep themselves (src/photo/files.ts, src/speech/*.ts).
const KEPT = 'pocket-avatar-1',
  AT = new URL('./', location).pathname;
const ours = u =>
  u.origin === location.origin
    ? u.pathname.startsWith(AT) && /\/(assets|people|say|photo\/(run|py)|speech\/clean)\/|\.(webmanifest|png|txt)$/.test(u.pathname)
    : u.host === 'cdn.jsdelivr.net' ||
      (u.host === 'huggingface.co' &&
        /^\/darlow\/pocket-avatar\/resolve\/[^/]+\/(people|say|photo\/py|speech\/clean|words\.txt)/.test(u.pathname));
addEventListener('install', () => skipWaiting());
addEventListener('activate', e => e.waitUntil(clients.claim()));
addEventListener('fetch', e => {
  const { request } = e,
    u = new URL(request.url);
  if (request.method !== 'GET') return; // words of a talk: not our business
  if (request.mode === 'navigate')
    return e.respondWith(
      (async () => {
        const c = await caches.open(KEPT);
        try {
          const r = await fetch(request);
          if (r.ok) await c.put(AT, r.clone());
          return r;
        } catch (error) {
          const old = await c.match(AT);
          if (old) return old;
          throw error;
        }
      })(),
    );
  if (request.headers.has('range') || !ours(u)) return;
  e.respondWith(
    (async () => {
      const c = await caches.open(KEPT),
        old = await c.match(request.url);
      if (old) return old;
      const r = await (u.origin === location.origin ? fetch(request) : fetch(request.url, { mode: 'cors', credentials: 'omit' }));
      if (r.status === 200) await c.put(request.url, r.clone()).catch(() => {});
      return r;
    })(),
  );
});

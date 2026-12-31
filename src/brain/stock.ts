// The models that answer on the visitor's own device: fetched in pieces of 16 MB, each checked and kept in the browser's own store.
// A download that is broken off goes on where it stopped. Nothing is loaded from anywhere else afterwards.
import { hub } from '../assets';
import LIST from './files.json';
export type Kind = 'small' | 'big';
type Model = { name: string; rev: string; size: number; files: Record<string, [number, string[]]> };
export const MODELS = LIST.models as unknown as Record<Kind, Model>;
const PIECE = LIST.piece,
  store = (k: Kind) => caches.open(`brain-${k}-${MODELS[k].rev.slice(0, 8)}`);
const from = (m: Model, f: string) => hub(m.name, m.rev, f),
  key = (f: string, i: number) => `https://brain.local/${f}?${i}`;
const all = (m: Model) =>
  Object.entries(m.files).flatMap(([f, [size, sums]]) =>
    sums.map((sum, i) => ({ f, i, sum, at: i * PIECE, n: Math.min(PIECE, size - i * PIECE) })),
  );

/** How much of it is here, in bytes. */
async function have(k: Kind) {
  const c = await store(k),
    keys = new Set((await c.keys()).map(r => r.url));
  return all(MODELS[k]).filter(p => keys.has(new URL(key(p.f, p.i)).href));
}
export const whole = async (k: Kind) => {
  try {
    return (await caches.has(`brain-${k}-${MODELS[k].rev.slice(0, 8)}`)) && (await have(k)).length === all(MODELS[k]).length;
  } catch {
    return false;
  }
};
export const gone = async (k?: Kind) => {
  for (const n of await caches.keys()) if (k ? n.startsWith(`brain-${k}-`) : n.startsWith('brain-')) await caches.delete(n);
};

/** Loads what is missing, three pieces at a time. */
export async function fill(k: Kind, share: (bytes: number) => void, stop: AbortSignal) {
  const m = MODELS[k],
    c = await store(k),
    here = new Set((await have(k)).map(p => key(p.f, p.i))),
    left = all(m).filter(p => !here.has(key(p.f, p.i)));
  let done = m.size - left.reduce((a, p) => a + p.n, 0);
  share(done);
  const one = async (p: (typeof left)[number]) => {
    for (let turn = 0; ; turn++) {
      let got = 0;
      try {
        const quiet = new AbortController(),
          either = AbortSignal.any ? AbortSignal.any([stop, quiet.signal]) : stop; // nothing for half a minute: ask again
        let late = setTimeout(() => quiet.abort(), 30000);
        try {
          const r = await fetch(from(m, p.f), {
            headers: m.files[p.f][0] > PIECE ? { Range: `bytes=${p.at}-${p.at + p.n - 1}` } : {},
            signal: either,
            cache: 'no-store',
          });
          if (!r.ok) throw new Error(`load ${r.status}`);
          const b = new Uint8Array(p.n),
            read = r.body!.getReader();
          for (let part; (part = await read.read()).value;) {
            if (got + part.value.length > p.n) {
              void read.cancel();
              throw new Error('load length');
            }
            b.set(part.value, got);
            got += part.value.length;
            done += part.value.length;
            share(done);
            clearTimeout(late);
            late = setTimeout(() => quiet.abort(), 30000);
          }
          const sum =
            crypto.subtle &&
            Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', b)), v => v.toString(16).padStart(2, '0')).join('');
          if (got !== p.n || (sum && sum !== p.sum)) throw new Error('load check');
          await c.put(key(p.f, p.i), new Response(b));
          return;
        } finally {
          clearTimeout(late);
        }
      } catch (e) {
        done -= got;
        if (stop.aborted || (e as Error).name === 'QuotaExceededError' || turn > 5) throw e;
        console.warn('brain', p.f, p.i, e);
        await new Promise(r => setTimeout(r, 1000 * 2 ** turn));
      }
    }
  };
  await Promise.all(
    [0, 1, 2].map(async () => {
      for (let p; !stop.aborted && (p = left.shift());) await one(p);
    }),
  );
  if (stop.aborted) throw new DOMException('stopped', 'AbortError');
}
/** One file, put together again while it is read. */
export async function file(k: Kind, f: string): Promise<Response | undefined> {
  const m = MODELS[k].files[f];
  if (!m) return;
  const c = await store(k);
  let i = 0;
  return new Response(
    new ReadableStream<Uint8Array>({
      async pull(to) {
        if (i >= m[1].length) return to.close();
        const r = await c.match(key(f, i++));
        if (!r) return to.error(new Error('the download is not complete'));
        to.enqueue(new Uint8Array(await r.arrayBuffer()));
      },
    }),
    { headers: { 'content-length': String(m[0]) } },
  );
}

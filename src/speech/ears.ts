// Understands what a visitor says, on their own device and on a thread of its own: TinyASR by Telegram (Apache 2.0), its own
// WebAssembly engine and the English, Spanish, Italian and Portuguese pack. 16 kHz mono in, words out. The sound never leaves this thread.
import '../assets';
import plain from './tiny/tinyasr.wasm?url';
import relaxed from './tiny/tinyasr-relaxed.wasm?url';

export type Listen = { load: true } | { sound: Float32Array; job: number };
export type Heard = { share: number } | { ready: true } | { job: number; words: string } | { failed: string; job?: number };

const FROM =
  import.meta.env.VITE_EARS ?? 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/';
const FILES: [string, number, string][] = [
  // bytes, SHA-256
  ['en-es-it-pt.tzf.gz', 32201841, '7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20'],
  ['silero_vad.onnx.gz', 1936861, '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13'],
];
const tell = (t: Heard) => postMessage(t);

const total = FILES.reduce((a, f) => a + f[1], 0);
let got = 0,
  told = 0;
const add = (n: number) => {
  got += n;
  if (got - told > total / 100 || got === total) {
    told = got;
    tell({ share: got / total });
  }
};
async function file([name, size, sum]: (typeof FILES)[number]) {
  const url = FROM + name,
    store = await self.caches?.open('speech-model').catch(() => undefined),
    kept = await store?.match(url);
  if (kept) {
    const b = new Uint8Array(await kept.arrayBuffer());
    if (b.length === size) {
      add(size);
      return b;
    }
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`load ${name}`);
  const bytes = new Uint8Array(size),
    reader = r.body!.getReader();
  let at = 0;
  for (let part; (part = await reader.read()).value; at += part.value.length) {
    bytes.set(part.value, at);
    add(part.value.length);
  }
  const hash =
    crypto.subtle &&
    Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), b => b.toString(16).padStart(2, '0')).join('');
  if (at !== size || (hash && hash !== sum)) throw new Error(`not ${name}`);
  await store?.put(url, new Response(bytes)).catch(() => {});
  return bytes;
}
const unpack = async (b: Uint8Array) =>
  new Uint8Array(
    await new Response(new Blob([b as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),
  );
/** The quicker engine where the browser has relaxed SIMD, the plain one elsewhere (Safari). */
async function program() {
  for (const url of [relaxed, plain])
    try {
      return await WebAssembly.compile(await (await fetch(url)).arrayBuffer());
    } catch (e) {
      if (url === plain) throw e;
    }
  throw new Error('program');
}
type X = Record<string, (...a: number[]) => number> & { memory: WebAssembly.Memory };
async function start() {
  got = told = 0;
  const [mod, pack, quiet] = (await Promise.all([program(), ...FILES.map(f => file(f).then(unpack))])) as [
    WebAssembly.Module,
    Uint8Array,
    Uint8Array,
  ];
  const x = (await WebAssembly.instantiate(mod, { env: { now: () => performance.now() / 1000 } })).exports as unknown as X,
    mem = () => new Uint8Array(x.memory.buffer);
  const put = (b: Uint8Array) => {
    const p = x.tinyasr_alloc(b.length);
    mem().set(b, p);
    return [p, b.length] as const;
  };
  const str = (p: number) => {
    if (!p) return '';
    const m = mem();
    let e = p;
    while (m[e]) e++;
    return new TextDecoder().decode(m.slice(p, e));
  };
  const a = put(pack),
    v = put(quiet),
    why = x.tinyasr_alloc(512),
    lang = put(new TextEncoder().encode('en\0'))[0];
  mem()[why] = 0;
  const models = x.tinyasr_load(...a, ...v, why, 512);
  if (!models) throw new Error(str(why) || 'model');
  x.tinyasr_dealloc(...a);
  x.tinyasr_dealloc(...v);
  tell({ ready: true });
  return (sound: Float32Array) => {
    mem()[why] = 0;
    const f = x.tinyasr_file_new(models, lang, 1, why, 512); // 1: greedy, as good as its slower way
    if (!f) throw new Error(str(why) || 'listen');
    const n = sound.length * 4,
      p = x.tinyasr_alloc(n),
      words: string[] = [];
    new Float32Array(x.memory.buffer, p, sound.length).set(sound);
    x.tinyasr_file_push(f, p, sound.length);
    x.tinyasr_dealloc(p, n);
    x.tinyasr_file_finish(f);
    for (let r; (r = x.tinyasr_file_next(f));) for (const w of JSON.parse(str(r)) as { text: string }[]) words.push(w.text);
    x.tinyasr_file_free(f);
    return words
      .join(' ')
      .replace(/\s*(\.\.\.|…)/g, '.')
      .trim();
  };
}
let engine: ReturnType<typeof start> | undefined;

let line: Promise<unknown> = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<Listen>) => {
  engine ??= start();
  engine.catch(e => {
    if (engine) tell({ failed: String(e) });
    engine = undefined;
  });
  if ('sound' in data)
    line = line
      .then(async () => tell({ job: data.job, words: (await engine!)(data.sound) }))
      .catch(e => tell({ failed: String(e), job: data.job }));
};

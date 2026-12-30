// Pocket TTS (Kyutai, CC BY 4.0) in the browser, on a thread of its own: a voice from some seconds of speech, and any
// sentence in it. Models: its 18M version as ONNX, by vidalmaxime (CC BY 4.0). The recording never leaves this thread.
import { runtime as from } from '../assets';
import * as ort from 'onnxruntime-web/wasm';
import mjs from '../ort/ort-wasm-simd-threaded.mjs?url';
import { readPieces, toPieces } from './pieces';

export type Ask =
  | { hear: Float32Array } // 24 kHz mono; asked of a thread of its own, which is closed again: together with the speaking part it needs more memory than there is
  | { voice: string; known: Float32Array } // what was heard
  | { forget: string }
  | { say: string; voice: string; job: number; more?: boolean } // more: another piece of the same speech follows
  | { stop: true };
export type Tell =
  | { share: number }
  | { part: number }
  | { heard: Float32Array }
  | { ready: true }
  | { voice: string }
  | { failed: string; job?: number }
  | { job: number; text: string }
  | { job: number; sound: Float32Array }
  | { job: number; end: true };

const FROM =
  import.meta.env.VITE_SPEECH ??
  'https://huggingface.co/maxime/pocket-tts-18m-onnx/resolve/9b874ef8e0be4a95a352a0fe0455e064e75404e0/english_18m_refl_2026-10/';
const FILES: Record<string, [number, string]> = {
  // bytes, SHA-256
  'bos_before_voice.npy': [2176, 'd97e3da56daa983e0413ba4ef0658f5a62882b3096ad55e8c84508924c5fc2d4'],
  'flow_lm_flow.onnx': [3402841, '328ad17e38feafd0f4bd23022d4c62d3066e826d1028305a7710a561aa2ff61d'],
  'flow_lm_main_int8.onnx': [13321868, '64a79e04a020b0719eb8e2f21474d1b0ca9d8e94c14f7091bf57b8f787e3040a'],
  'mimi_decoder.onnx': [10806594, '93a0020ea8e55a51921bf3f2c49234b6aace265b13a8123e4af10dd6d1b352da'],
  'mimi_encoder.onnx': [39127272, 'd112b95bf28e6c9971fb1bfde5982b4fc11e89594367891ed6d5b736bb298c32'],
  'text_conditioner.onnx': [8194294, '48f1d6edfaebced28b110992625a29209eb96dd303ae70fed0538a50f59e62ec'],
  'tokenizer.model': [59339, 'd461765ae179566678c93091c5fa6f2984c31bbe990bf1aa62d92c64d91bc3f6'],
};
const EAR = 'mimi_encoder.onnx',
  SMALL = 32,
  WIDE = 512,
  LAYERS = 8;
const HEAT = 0.3,
  END = -1,
  LEAST = 6,
  FRAME = 1920;

const tell = (t: Tell, move: Transferable[] = []) => postMessage(t, { transfer: move });
/** Loads these together and tells how far it is. */
function files<T extends string[]>(...names: T) {
  const total = names.reduce((a, n) => a + FILES[n][0], 0);
  let got = 0,
    told = 0;
  const add = (n: number) => {
    got += n;
    if (got - told > total / 100 || got === total) {
      told = got;
      tell({ share: got / total });
    }
  };
  return Promise.all(names.map(n => file(n, add)));
}
async function file(name: string, add: (n: number) => void) {
  const url = FROM + name,
    [size, sum] = FILES[name],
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

type State = Record<string, ort.Tensor>;
const floats = (data: Float32Array, dims: number[]) => new ort.Tensor('float32', data, dims);
const next = (state: State, out: ort.InferenceSession.OnnxValueMapType) => {
  for (const name in state) state[name] = out[`out_${name}`] as ort.Tensor;
};
/** The memory of the speaking part, with room for so many steps. */
function room(steps: number, from?: State): State {
  const state: State = { state_offset: from?.state_offset ?? new ort.Tensor('int64', new BigInt64Array(1), [1]) };
  for (let i = 0; i < LAYERS; i++) {
    const all = new Float32Array(2 * steps * WIDE),
      old = from?.[`state_cache_${i}`];
    if (old) {
      const d = old.data as Float32Array,
        n = d.length / 2;
      all.set(d.subarray(0, n));
      all.set(d.subarray(n), steps * WIDE);
    }
    state[`state_cache_${i}`] = floats(all, [2, 1, steps, 8, 64]);
  }
  return state;
}
const MOUTH = [
  ['state_step', 'int64', 0, 1],
  ['state_upsample_1', 'float32', 0, 1, 128, 16],
  ['state_window_0', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_1', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_2', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_3', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_4', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_5', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_6', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_7', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_8', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_9', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_10', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_window_11', 'float32', 0, 2, 1, 50, 4, 32],
  ['state_conv_14', 'float32', 0, 1, 128, 2],
  ['state_convtr_15', 'float32', 0, 1, 128, 6],
  ['state_conv_16', 'float32', 0, 1, 128, 2],
  ['state_convtr_17', 'float32', 0, 1, 64, 5],
  ['state_conv_18', 'float32', 0, 1, 64, 2],
  ['state_convtr_19', 'float32', 0, 1, 32, 4],
  ['state_conv_20', 'float32', 0, 1, 32, 2],
  ['state_conv_21', 'float32', 0, 1, 32, 2],
] as [string, string, number, ...number[]][];
const mouthState = (): State =>
  Object.fromEntries(
    MOUTH.map(([name, type, fill, ...shape]) => {
      const n = shape.reduce((a, b) => a * b, 1);
      return [
        name,
        type === 'int64'
          ? new ort.Tensor('int64', new BigInt64Array(n).fill(BigInt(fill)), shape)
          : floats(new Float32Array(n).fill(fill), shape),
      ];
    }),
  );

function runtime() {
  (globalThis as any).ortPages = 4096; // 256 MB at most, it takes 95: all of it is set aside at once, and a phone has room for few of these, see ort.mjs
  ort.env.wasm.wasmPaths = { mjs, wasm: `${from('ort')}ort-wasm-simd-threaded.wasm` };
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
}
async function start() {
  runtime();
  const [bos, pieces, ...graphs] = await files(
    'bos_before_voice.npy',
    'tokenizer.model',
    'text_conditioner.onnx',
    'flow_lm_main_int8.onnx',
    'flow_lm_flow.onnx',
    'mimi_decoder.onnx',
  );
  const [words, main, flow, decoder] = [await open(graphs[0]), await open(graphs[1]), await open(graphs[2]), await open(graphs[3])];
  tell({ ready: true });
  return { bos: new Float32Array(bos.slice(128).buffer), pieces: readPieces(pieces), words, main, flow, decoder };
}
const open = (graph: Uint8Array) => ort.InferenceSession.create(graph, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
let engine: ReturnType<typeof start> | undefined;
const voices = new Map<string, State>();

/** What the ear makes of a recording, in pieces of three seconds that begin two seconds early: exactly the same as all at once (app/test/earparts.py), with far less memory. */
async function hear(sound: Float32Array) {
  runtime();
  const [graph] = await files(EAR),
    ear = await open(graph),
    n = Math.floor(sound.length / FRAME),
    heard = new Float32Array(n * WIDE);
  for (let at = 0; at < n; at += 37) {
    const from = Math.max(0, at - 25),
      x = sound.slice(from * FRAME, Math.min(n, at + 37) * FRAME);
    tell({ part: at / n }); // how much of it has been listened to
    heard.set(
      ((await ear.run({ audio: floats(x, [1, 1, x.length]) })).conditioning.data as Float32Array).subarray((at - from) * WIDE),
      at * WIDE,
    );
  }
  tell({ heard }, [heard.buffer]);
}
async function learn(name: string, heard: Float32Array) {
  const { bos, main } = await engine!;
  const all = new Float32Array(bos.length + heard.length),
    n = all.length / WIDE,
    state = room(n);
  all.set(bos);
  all.set(heard, bos.length);
  next(
    state,
    await main.run({ sequence: floats(new Float32Array(0), [1, 0, SMALL]), text_embeddings: floats(all, [1, n, WIDE]), ...state }),
  );
  voices.set(name, state);
  tell({ voice: name });
}

/** Sentences, joined while they are short enough for one breath of the model. */
export function parts(text: string, count: (t: string) => number, most: number) {
  const out: string[] = [];
  let now = '';
  for (const s of text
    .replace(/\s+/g, ' ')
    .trim()
    .match(/[^.!?]+[.!?]*["”']?\s*/g) ?? [])
    for (const bit of count(s) > most ? s.split(/(?<=[,;:])\s/) : [s]) {
      if (now && count(now + bit) > most) {
        out.push(now.trim());
        now = '';
      }
      now += (now && !/\s$/.test(now) ? ' ' : '') + bit;
    }
  if (now.trim()) out.push(now.trim());
  return out;
}

let job = 0;
const pause = () => new Promise(r => setTimeout(r));
async function say(text: string, voice: string, mine: number, more?: boolean) {
  if (job !== mine) return;
  const { pieces, words, main, flow, decoder } = await engine!,
    base = voices.get(voice);
  if (!base) throw new Error('voice');
  const none = floats(new Float32Array(0), [1, 0, SMALL]),
    quiet = floats(new Float32Array(0), [1, 0, WIDE]),
    known = Number((base.state_offset.data as BigInt64Array)[0]);
  let first = true;
  for (let line of parts(text, x => toPieces(pieces, x).length, 50)) {
    line = line[0].toUpperCase() + line.slice(1) + (/[\p{L}\p{N}]$/u.test(line) ? '.' : '');
    tell({ job: mine, text: line });
    const ids = toPieces(pieces, line),
      after = line.split(' ').length <= 4 ? 5 : 3,
      long = Math.ceil((ids.length / 3 + 2) * 12.5);
    const state = room(known + ids.length + long + 2, base),
      mouth = mouthState();
    const e = (await words.run({ token_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]) })).embeddings;
    next(state, await main.run({ sequence: none, text_embeddings: e, ...state }));
    let last = floats(new Float32Array(SMALL).fill(NaN), [1, 1, SMALL]),
      end = -1,
      wait: Float32Array[] = [];
    for (let step = 0; step < long; step++) {
      if (step % 4 === 3) await pause(); // a stop can come in
      if (job !== mine) return;
      const out = await main.run({ sequence: last, text_embeddings: quiet, ...state });
      if (end < 0 && step >= LEAST && (out.eos_logit.data[0] as number) > END) end = step;
      const noise = new Float32Array(SMALL);
      for (let i = 0; i < SMALL; i++) noise[i] = Math.sqrt(-2 * Math.log(1 - Math.random()) * HEAT) * Math.cos(2 * Math.PI * Math.random());
      const x = new Float32Array((await flow.run({ c: out.conditioning, x: floats(noise, [1, SMALL]) })).latent.data as Float32Array);
      wait.push(x);
      last = floats(x, [1, 1, SMALL]);
      next(state, out);
      const over = step === long - 1 || (end >= 0 && step >= end + after);
      if (over || wait.length >= (first ? 3 : 10)) {
        const z = new Float32Array(wait.length * SMALL);
        wait.forEach((w, i) => z.set(w, i * SMALL));
        const heard = await decoder.run({ latent: floats(z, [1, wait.length, SMALL]), ...mouth });
        next(mouth, heard);
        const sound = new Float32Array(heard.audio.data as Float32Array);
        tell({ job: mine, sound }, [sound.buffer]);
        wait = [];
        first = false;
      }
      if (over) break;
    }
    const gap = new Float32Array(24000 * 0.2);
    tell({ job: mine, sound: gap }, [gap.buffer]);
  }
  if (!more) tell({ job: mine, end: true });
}

let line: Promise<unknown> = Promise.resolve(); // one thing at a time
self.onmessage = ({ data }: MessageEvent<Ask>) => {
  if ('stop' in data) {
    job = 0;
    return;
  }
  if ('forget' in data) {
    voices.delete(data.forget);
    return;
  }
  if ('hear' in data) {
    hear(data.hear).catch(e => tell({ failed: String(e) }));
    return;
  }
  if ('say' in data) job = data.job;
  engine ??= start();
  engine.catch(() => {
    engine = undefined;
  }); // the next request tries again
  line = line
    .then(() => ('say' in data ? say(data.say, data.voice, data.job, data.more) : learn(data.voice, data.known)))
    .catch(error => {
      console.warn(error);
      tell({ failed: String(error), ...('say' in data && { job: data.job }) });
    });
};

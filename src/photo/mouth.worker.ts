// What the lips do at each moment of a voice: callable-lipsync (Callable, Apache-2.0), small enough for the processor alone.
// It has a thread of its own, so that neither the drawing nor the other networks wait for it. How it is used: photo/py/mouth.py.
import { told } from '../assets';
import { Engine } from 'callable-lipsync/engine';
import { file } from './files';
import { runtime } from './run';

const ready = (async () => {
  await told;
  const { meta, parts, lips, ring } = JSON.parse(new TextDecoder().decode(await file('mouth', () => {}))) as {
    meta: object;
    parts: Record<string, [number, number]>;
    lips: number[];
    ring: number[];
  };
  const all = await file('mouth_', () => {}),
    cut = async (name: string) => {
      if (name === 'meta.json') return new TextEncoder().encode(JSON.stringify(meta)).buffer as ArrayBuffer;
      const [at, n] = parts[name.replace('.onnx', '')];
      return all.slice(at, at + n).buffer as ArrayBuffer;
    };
  return { engine: await Engine.create(await runtime(2048), cut, { session: { executionProviders: ['wasm'] } }), lips, ring };
})();
ready.catch(() => {
  /* it is told below */
});

// The small motion network for the ready-made people: it has learnt from the big one, and runs here too.
let moves: Promise<any> | undefined;
const small = () =>
  (moves ??= (async () => {
    const ort = await runtime(2048);
    return { ort, s: await ort.InferenceSession.create(await file('moves', () => {}), { executionProviders: ['wasm'] }) };
  })());
type Want = { cond: Float32Array; kp: Float32Array };

let turn: Promise<unknown> = Promise.resolve();
/** `sound`: 16 kHz. Answers six measures for each of the `n` pictures from picture `skip` on; with `want` also 80 pictures of movement. */
onmessage = ({
  data: { id, sound, skip, n, want },
}: MessageEvent<{ id: number; sound: Float32Array; skip: number; n: number; want?: Want }>) => {
  turn = turn.then(async () => {
    try {
      const { engine, lips, ring } = await ready,
        out = new Float32Array(n * 6),
        heard = want && new Float32Array(110 * 107);
      engine.reset({});
      engine.push(sound);
      engine.push(new Float32Array(640 * 6)); // it hears 0.16 s ahead
      for (const { index, data } of await engine.step()) {
        if (heard && index >= 0 && index < 110) for (let j = 0; j < 106; j++) heard[index * 107 + j] = data[j];
        const i = index - skip;
        if (i < 0 || i >= n) continue;
        for (let k = 0; k < 5; k++) {
          let sum = lips[103 * 5 + k];
          for (let j = 0; j < 103; j++) sum += data[j < 100 ? j : j + 3] * lips[j * 5 + k];
          out[i * 6 + k] = sum;
        }
        let round = ring[103];
        for (let j = 0; j < 103; j++) round += data[j < 100 ? j : j + 3] * ring[j];
        out[i * 6 + 5] = round;
      }
      let motion: Float32Array | undefined;
      if (want && heard) {
        for (let i = 0; i < 110; i++) {
          let e = 0;
          for (let j = i * 640; j < i * 640 + 640; j++) e += (sound[j] ?? 0) ** 2;
          heard[i * 107 + 106] = Math.log(Math.sqrt(e / 640) + 1e-4);
        }
        const { ort, s } = await small();
        motion = (
          await s.run({
            heard: new ort.Tensor('float32', heard, [1, 110, 107]),
            cond: new ort.Tensor('float32', want.cond, [1, 80, 79]),
            kp: new ort.Tensor('float32', want.kp, [1, 265]),
          })
        ).motion.data as Float32Array;
      }
      postMessage({ id, out: { lips: out, motion } });
    } catch (e) {
      postMessage({ id, failed: String((e as Error)?.message ?? e) });
    }
  });
};

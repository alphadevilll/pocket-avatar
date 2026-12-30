// Cleans a recording on a thread of its own, which is ended afterwards: that gives the memory back. See clean.ts.
import { asset, runtime } from '../assets';
import * as ort from 'onnxruntime-web/wasm';
import mjs from '../ort/ort-wasm-simd-threaded.mjs?url';
import { clean, NETS, polish, type Nets } from './clean';
export type Clean = { share: number } | { clean: Float32Array } | { failed: string };
const tell = (t: Clean, move: Transferable[] = []) => postMessage(t, { transfer: move });
onmessage = async ({ data }: MessageEvent<Float32Array>) => {
  // 48 kHz mono
  try {
    (globalThis as any).ortPages = 4096; // 256 MB at most, see ort.mjs
    ort.env.wasm.wasmPaths = { mjs, wasm: `${runtime('ort')}ort-wasm-simd-threaded.wasm` };
    ort.env.wasm.numThreads = 1;
    let n = 0;
    const get = async (f: string) => {
      const r = await fetch(asset(`speech/clean/${f}`));
      if (!r.ok) throw new Error(`load ${f}`);
      const s = await ort.InferenceSession.create(new Uint8Array(await r.arrayBuffer()), {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      tell({ share: ++n * 0.15 });
      return s;
    };
    const nets = { floats: (x: Float32Array, d: number[]) => new ort.Tensor('float32', x, d) } as unknown as Nets;
    for (const k of ['enc', 'mask', 'deep'] as const) nets[k] = (await get(NETS[k])) as any;
    const y = polish(await clean(data, nets, part => tell({ share: 0.45 + 0.55 * part })));
    tell({ clean: y }, [y.buffer]);
  } catch (e) {
    tell({ failed: String(e) });
  }
};

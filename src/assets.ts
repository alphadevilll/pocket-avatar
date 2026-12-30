// Where the models, voices and characters come from. One address for all of them: Hugging Face, or a folder of your own
// (`npm run assets` fills one, `useAssets('/pocket-avatar/')` points to it). Threads are told the same address.
export const HUB = 'https://huggingface.co/darlow/pocket-avatar/resolve/main/';
const CDN = {
  pyodide: 'https://cdn.jsdelivr.net/pyodide/v0.29.0/full/',
  vision: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/',
  ort: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
};
const page = typeof document !== 'undefined';
let base = import.meta.env.VITE_ASSETS || HUB;

/** Loads everything from this folder instead of Hugging Face and jsDelivr. Call it before the first avatar is made. */
export function useAssets(folder: string) {
  base = new URL(folder.endsWith('/') ? folder : `${folder}/`, location.href).href;
}
export const asset = (path = '') => (page ? new URL(base + path, location.href).href : base + path);
/** Programs of others (Python, the face finder, what runs the networks): from jsDelivr, or from `photo/run/` in your folder. */
export const runtime = (of: keyof typeof CDN) => (base === HUB ? CDN[of] : asset('photo/run/'));

/** Starts a thread and tells it the address, before anything else. A thread may not come from another website, but it may import from one. */
export function crew(program: string) {
  const far = new URL(program, location.href).origin !== location.origin,
    at = far ? URL.createObjectURL(new Blob([`import ${JSON.stringify(program)};`], { type: 'text/javascript' })) : program;
  const worker = new Worker(at, { type: 'module' });
  worker.postMessage({ assets: asset() });
  return worker;
}
let known = () => {};
/** In a thread: settled once it knows the address. */
export const told = page
  ? Promise.resolve()
  : new Promise<void>(ok => {
      known = ok;
    });
if (!page)
  addEventListener('message', e => {
    const at = (e.data as { assets?: string } | undefined)?.assets;
    if (at) {
      base = at;
      known();
      e.stopImmediatePropagation();
    }
  });

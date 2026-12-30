// Cleans a recording: DeepFilterNet3 (Hendrik Schröter, MIT or Apache 2.0) takes away what is not speech, and a gentle
// desk after it gives the voice some body and presence. 48 kHz mono in and out. The preparation follows its libDF.
type Net = { run(feeds: Record<string, unknown>): Promise<Record<string, { data: Float32Array; dims: readonly number[] }>> };
export type Nets = { enc: Net; mask: Net; deep: Net; floats: (x: Float32Array, dims: number[]) => unknown };
export const NETS = { enc: 'enc.onnx', mask: 'erb_dec.onnx', deep: 'df_dec.onnx' } as const;
const N = 960,
  HOP = 480,
  H = 481,
  BANDS = 32,
  LOW = 96,
  AHEAD = 2,
  ORDER = 5,
  KEEP = 0.99;

/** Any length made of 2, 3 and 5: each half (third, fifth) by itself, then put together. */
function plan(n: number) {
  const cos = Float64Array.from({ length: n }, (_, i) => Math.cos((2 * Math.PI * i) / n)),
    sin = Float64Array.from({ length: n }, (_, i) => -Math.sin((2 * Math.PI * i) / n));
  const go = (
    re: Float64Array,
    im: Float64Array,
    from: number,
    step: number,
    n_: number,
    a: Float64Array,
    b: Float64Array,
    to: number,
    tmp: Float64Array,
  ) => {
    if (n_ === 1) {
      a[to] = re[from];
      b[to] = im[from];
      return;
    }
    const p = n_ % 5 === 0 ? 5 : n_ % 3 === 0 ? 3 : 2,
      m = n_ / p,
      w = n / n_;
    for (let k = 0; k < p; k++) go(re, im, from + k * step, step * p, m, a, b, to + k * m, tmp);
    for (let i = 0; i < m; i++) {
      for (let k = 0; k < p; k++) {
        const q = (i * k * w) % n,
          x = a[to + k * m + i],
          y = b[to + k * m + i];
        tmp[2 * k] = x * cos[q] - y * sin[q];
        tmp[2 * k + 1] = x * sin[q] + y * cos[q];
      }
      for (let j = 0; j < p; j++) {
        let x = 0,
          y = 0;
        for (let k = 0; k < p; k++) {
          const q = ((j * k) % p) * (n / p);
          x += tmp[2 * k] * cos[q] - tmp[2 * k + 1] * sin[q];
          y += tmp[2 * k] * sin[q] + tmp[2 * k + 1] * cos[q];
        }
        a[to + j * m + i] = x;
        b[to + j * m + i] = y;
      }
    }
  };
  const tmp = new Float64Array(10);
  return (re: Float64Array, im: Float64Array, a: Float64Array, b: Float64Array) => go(re, im, 0, 1, n, a, b, 0, tmp);
}
/** How many frequencies belong to each of the 32 bands. */
export function bands() {
  const to = (f: number) => 9.265 * Math.log1p(f / (24.7 * 9.265)),
    back = (e: number) => 24.7 * 9.265 * (Math.exp(e / 9.265) - 1),
    step = to(24000) / BANDS,
    out: number[] = [];
  for (let i = 1, last = 0, over = 0; i <= BANDS; i++) {
    const f = Math.round(back(i * step) / 50);
    let n = f - last - over;
    if (n < 2) {
      over = 2 - n;
      n = 2;
    } else over = 0;
    out.push(n);
    last = f;
  }
  out[BANDS - 1] += H - out.reduce((a, b) => a + b, 0);
  return out;
}

/** Takes away noise. `most`: by how many decibels at the most (a little of the room left sounds more natural than none). */
export async function clean(x: Float32Array, nets: Nets, far: (part: number) => void = () => {}, most = 40): Promise<Float32Array> {
  const T = Math.ceil(x.length / HOP) + 1,
    fft = plan(N),
    win = Float64Array.from({ length: N }, (_, i) => Math.sin((Math.PI / 2) * Math.sin((Math.PI * (i + 0.5)) / N) ** 2)),
    wide = bands();
  const re = new Float64Array(N),
    im = new Float64Array(N),
    a = new Float64Array(N),
    b = new Float64Array(N),
    X = new Float32Array(T * H * 2);
  const erb = new Float32Array(T * BANDS),
    low = new Float32Array(2 * T * LOW),
    mean = Float64Array.from({ length: BANDS }, (_, i) => -60 - (30 * i) / (BANDS - 1)),
    size = Float64Array.from({ length: LOW }, (_, i) => 0.001 - (0.0009 * i) / (LOW - 1));
  for (let t = 0; t < T; t++) {
    im.fill(0);
    for (let i = 0; i < N; i++) re[i] = (x[(t - 1) * HOP + i] ?? 0) * win[i];
    fft(re, im, a, b);
    for (let f = 0; f < H; f++) {
      X[(t * H + f) * 2] = a[f] / N;
      X[(t * H + f) * 2 + 1] = b[f] / N;
    }
    const at = t - AHEAD; // the nets look two steps ahead
    for (let k = 0, f = 0; k < BANDS; k++) {
      let e = 0;
      for (let j = 0; j < wide[k]; j++, f++) e += (a[f] * a[f] + b[f] * b[f]) / (N * N);
      const v = 10 * Math.log10(e / wide[k] + 1e-10);
      mean[k] = v * (1 - KEEP) + mean[k] * KEEP;
      if (at >= 0) erb[at * BANDS + k] = (v - mean[k]) / 40;
    }
    for (let f = 0; f < LOW; f++) {
      const u = a[f] / N,
        v = b[f] / N;
      size[f] = Math.hypot(u, v) * (1 - KEEP) + size[f] * KEEP;
      const s = Math.sqrt(size[f]);
      if (at >= 0) {
        low[at * LOW + f] = u / s;
        low[(T + at) * LOW + f] = v / s;
      }
    }
  }
  // The nets run over it in pieces of three seconds; each begins a second and a half early, so that they have heard what came before. All at once would take a phone's memory.
  const { floats } = nets,
    m = new Float32Array(T * BANDS),
    c = new Float32Array(T * LOW * ORDER * 2);
  for (let at = 0; at < T; at += 300) {
    const from = Math.max(0, at - 150),
      to = Math.min(T, at + 300),
      n = to - from,
      skip = at - from,
      two = new Float32Array(2 * n * LOW);
    two.set(low.subarray(from * LOW, to * LOW));
    two.set(low.subarray((T + from) * LOW, (T + to) * LOW), n * LOW);
    const e = await nets.enc.run({
      feat_erb: floats(erb.slice(from * BANDS, to * BANDS), [1, 1, n, BANDS]),
      feat_spec: floats(two, [1, 2, n, LOW]),
    });
    m.set((await nets.mask.run({ emb: e.emb, e3: e.e3, e2: e.e2, e1: e.e1, e0: e.e0 })).m.data.subarray(skip * BANDS), at * BANDS);
    c.set((await nets.deep.run({ emb: e.emb, c0: e.c0 })).coefs.data.subarray(skip * LOW * ORDER * 2), at * LOW * ORDER * 2);
    far(to / T);
  }
  const y = new Float32Array(T * HOP + HOP),
    left = 10 ** (-most / 20);
  for (let t = 0; t < T; t++) {
    re.fill(0);
    im.fill(0);
    for (let k = 0, f = 0; k < BANDS; k++)
      for (let j = 0; j < wide[k]; j++, f++) {
        const o = (t * H + f) * 2;
        let u = 0,
          v = 0;
        if (f < LOW)
          for (let n = 0; n < ORDER; n++) {
            const s = t + n - (ORDER - 1 - AHEAD);
            if (s < 0 || s >= T) continue;
            const p = (s * H + f) * 2,
              q = ((t * LOW + f) * ORDER + n) * 2;
            u += X[p] * c[q] - X[p + 1] * c[q + 1];
            v += X[p] * c[q + 1] + X[p + 1] * c[q];
          }
        else {
          const g = m[t * BANDS + k];
          u = X[o] * g;
          v = X[o + 1] * g;
        }
        re[f] = u * (1 - left) + X[o] * left;
        im[f] = v * (1 - left) + X[o + 1] * left;
        if (f && f < H - 1) {
          re[N - f] = re[f];
          im[N - f] = -im[f];
        }
      }
    for (let i = 0; i < N; i++) im[i] = -im[i]; // the way back is the way there with the sign turned
    fft(re, im, a, b);
    for (let i = 0; i < N; i++) {
      const at = (t - 1) * HOP + i;
      if (at >= 0 && at < y.length) y[at] += a[i] * win[i];
    }
  }
  return y.slice(0, x.length);
}

/** One filter of a sound desk (the usual cookbook ones). */
function filter(x: Float32Array, hz: number, kind: 'high' | 'low+' | 'bell' | 'high+', f: number, db = 0, q = 0.707) {
  const w = (2 * Math.PI * f) / hz,
    C = Math.cos(w),
    S = Math.sin(w) / (2 * q),
    A = 10 ** (db / 40),
    r = 2 * Math.sqrt(A) * S;
  const [b0, b1, b2, a0, a1, a2] =
    kind === 'high'
      ? [(1 + C) / 2, -1 - C, (1 + C) / 2, 1 + S, -2 * C, 1 - S]
      : kind === 'bell'
        ? [1 + S * A, -2 * C, 1 - S * A, 1 + S / A, -2 * C, 1 - S / A]
        : kind === 'low+'
          ? [
              A * (A + 1 - (A - 1) * C + r),
              2 * A * (A - 1 - (A + 1) * C),
              A * (A + 1 - (A - 1) * C - r),
              A + 1 + (A - 1) * C + r,
              -2 * (A - 1 + (A + 1) * C),
              A + 1 + (A - 1) * C - r,
            ]
          : [
              A * (A + 1 + (A - 1) * C + r),
              -2 * A * (A - 1 + (A + 1) * C),
              A * (A + 1 + (A - 1) * C - r),
              A + 1 - (A - 1) * C + r,
              2 * (A - 1 - (A + 1) * C),
              A + 1 - (A - 1) * C - r,
            ];
  for (let i = 0, x1 = 0, x2 = 0, y1 = 0, y2 = 0; i < x.length; i++) {
    const v = x[i],
      y = (b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
    x2 = x1;
    x1 = v;
    y2 = y1;
    y1 = x[i] = y;
  }
}
/** The narrator's desk: no rumble, some warmth, less box, more presence, and quiet and loud words closer together. */
export function polish(x: Float32Array, hz = 48000): Float32Array {
  const y = x.slice();
  filter(y, hz, 'high', 70);
  filter(y, hz, 'low+', 160, 1.5);
  filter(y, hz, 'bell', 350, -2, 1);
  filter(y, hz, 'bell', 4200, 2.5, 0.8);
  if (hz > 30000) filter(y, hz, 'high+', 9000, 2);
  let sum = 0,
    n = 0;
  for (const v of y)
    if (Math.abs(v) > 0.01) {
      sum += v * v;
      n++;
    }
  const level = Math.sqrt(sum / Math.max(1, n)) || 1,
    up = Math.exp(-1 / (0.005 * hz)),
    down = Math.exp(-1 / (0.12 * hz));
  let e = 0,
    top = 0;
  for (let i = 0; i < y.length; i++) {
    const v = y[i] * y[i];
    e = v > e ? v + (e - v) * up : v + (e - v) * down;
    const over = Math.sqrt(e) / level;
    if (over > 1) y[i] *= over ** -0.5;
    top = Math.max(top, Math.abs(y[i]));
  }
  return top ? y.map(v => (v * 0.8) / top) : y;
}

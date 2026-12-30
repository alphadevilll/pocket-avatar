// Where the answers of a conversation come from. A brain is any function that gives text for text; here are two ready ones.
export type Turn = { q: string; a: string };
/** said: what the visitor said; past: the last turns; stop: they began to speak again. Give lines as they come, the avatar speaks each at once. */
export type Brain = (said: string, past: Turn[], stop: AbortSignal) => AsyncIterable<string> | Promise<string> | string;

/** Your own small answer service, such as brain/worker.mjs: takes {name, said, past}, streams back plain text, one sentence per line. */
export const server = (url: string, name = 'Me'): Brain =>
  async function* (said, past, stop) {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ name, said, past: past.slice(-5) }),
      signal: stop,
    });
    if (!r.ok) throw new Error(`brain ${r.status}`);
    let rest = '';
    for await (const part of texts(r)) {
      const l = (rest + part).split('\n');
      rest = l.pop()!;
      for (const x of l) if (x.trim()) yield x.trim();
    }
    if (rest.trim()) yield rest.trim();
  };

const RULES = 'You are talking out loud with somebody. Answer in one to three short spoken sentences. No lists, no emoji, no markup.';
/** Anything that speaks the OpenAI chat format: Ollama, LM Studio, llama.cpp, vLLM, OpenRouter, OpenAI. A key given here can be read by every visitor: use it for local models, and brain/worker.mjs for the rest. */
export const openAI = ({ url, model, key, rules = RULES }: { url: string; model: string; key?: string; rules?: string }): Brain =>
  async function* (said, past, stop) {
    const messages = [
      { role: 'system', content: rules },
      ...past.slice(-6).flatMap(t => [
        { role: 'user', content: t.q },
        { role: 'assistant', content: t.a },
      ]),
      { role: 'user', content: said },
    ];
    const r = await fetch(`${url.replace(/\/$/, '')}/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...(key ? { authorization: `Bearer ${key}` } : {}) },
      body: JSON.stringify({ model, messages, stream: true, max_tokens: 200 }),
      signal: stop,
    });
    if (!r.ok) throw new Error(`brain ${r.status}`);
    let raw = '',
      text = '';
    for await (const part of texts(r)) {
      const l = (raw + part).split('\n');
      raw = l.pop()!;
      for (const x of l)
        if (x.startsWith('data: {'))
          text += (JSON.parse(x.slice(6)) as { choices?: { delta?: { content?: string } }[] }).choices?.[0]?.delta?.content ?? '';
      for (let m; (m = /^([\s\S]*?[.!?…]["”)]?)\s+/.exec(text)); text = text.slice(m[0].length)) if (m[1].trim()) yield m[1].trim();
    }
    if (text.trim()) yield text.trim();
  };

async function* texts(r: Response) {
  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
  for (let part; !(part = await reader.read()).done;) yield part.value;
}

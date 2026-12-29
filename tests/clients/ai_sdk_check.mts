// The Vercel AI SDK, from TypeScript, against `glyd serve` on a random model: text, streams, usage, a tool called and its result sent back, a typed object, embeddings, and the server's errors in its words;
// through @ai-sdk/openai-compatible (chat completions) and @ai-sdk/openai (the Responses API). frameworks_check.py says what the servers are; scripts/ci_serve_frameworks.sh runs both.
//
//     npm install ai @ai-sdk/openai-compatible @ai-sdk/openai zod     (in a folder that this file is copied to: Node finds the packages beside it)
//     node ai_sdk_check.mts URL KEY_FILE BUSY_URL EMBED_URL            (Node 22.18 or newer runs TypeScript as it is)
//
// Every check prints PASS or FAIL; the exit status is the number of failures.
import { readFileSync } from 'node:fs';
import { createOpenAI } from '@ai-sdk/openai';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { APICallError, embedMany, generateText, isStepCount, Output, streamText, tool } from 'ai';
import { z } from 'zod';

const [base, keyFile, busy, embed] = process.argv.slice(2);
if (!embed) {
  console.error('usage: node ai_sdk_check.mts URL KEY_FILE BUSY_URL EMBED_URL');
  process.exit(2);
}
const key = readFileSync(keyFile, 'utf8').trim();
const version = (p: string): string => JSON.parse(readFileSync(new URL(`./node_modules/${p}/package.json`, import.meta.url), 'utf8')).version;
console.log(['ai', '@ai-sdk/openai-compatible', '@ai-sdk/openai'].map((p) => `${p} ${version(p)}`).join(', ') + `, node ${process.versions.node}`);

// (bounded values and a budget far past a call's length, as tiny_check.py says)
const Weather = z.object({ city: z.enum(['Paris', 'Rome', 'Oslo']), days: z.union([z.literal(1), z.literal(2), z.literal(3)]) });
const SEED = 17;
const TOKENS = 1500;
const LIMITED = 'one-a-minute';
const prompt = 'What is the weather in Paris?';
const compatible = (url: string, apiKey: string) =>
  createOpenAICompatible({
    name: 'glyd',
    baseURL: `${url}/v1`,
    apiKey,
    includeUsage: true,
    supportsStructuredOutputs: true,
    transformRequestBody: (body) => ({ ...body, chat_template_kwargs: { enable_thinking: false } }),
  });
const chat = compatible(base, key)('glyd');
const responses = createOpenAI({ baseURL: `${base}/v1`, apiKey: key })('glyd');
// (the Responses API has no seed, and the SDK says so of each request: not here)
globalThis.AI_SDK_LOG_WARNINGS = false;
const sampled = { maxOutputTokens: TOKENS, temperature: 1, seed: SEED, maxRetries: 0 };

let failed = 0;
async function check(name: string, run: () => Promise<void>): Promise<void> {
  const t = Date.now();
  try {
    await run();
    console.log(`PASS ${name} (${((Date.now() - t) / 1000).toFixed(1)} s)`);
  } catch (e) {
    failed++;
    console.log(`FAIL ${name}`);
    console.log(e);
  }
}
function holds(ok: unknown, what: unknown): asserts ok {
  if (!ok) throw new Error(`does not hold: ${JSON.stringify(what)}`);
}

await check('ai_sdk_text_and_usage', async () => {
  const r = await generateText({ model: chat, prompt, maxOutputTokens: 24, maxRetries: 0 });
  holds(['stop', 'length'].includes(r.finishReason), r.finishReason);
  holds(r.usage.inputTokens! > 0 && r.usage.outputTokens! > 0 && r.usage.outputTokens! <= 24, r.usage);
});

await check('ai_sdk_stream_and_usage', async () => {
  const errors: unknown[] = [];
  const r = streamText({ model: chat, prompt, maxOutputTokens: 24, temperature: 0, maxRetries: 0, onError: (e) => void errors.push(e.error) });
  let text = '';
  for await (const piece of r.textStream) text += piece;
  const usage = await r.usage;
  holds(errors.length === 0 && ['stop', 'length'].includes(await r.finishReason) && usage.outputTokens! > 0, { errors, usage });
  const whole = await generateText({ model: chat, prompt, maxOutputTokens: 24, temperature: 0, maxRetries: 0 });
  holds(text === whole.text && usage.inputTokens === whole.usage.inputTokens && usage.outputTokens === whole.usage.outputTokens, { text, whole: whole.text, usage });
});

for (const [name, model, providerOptions] of [
  ['chat', chat, {}],
  // (`forceReasoning`: the SDK leaves the effort out for a model whose name it does not know)
  ['responses', responses, { openai: { reasoningEffort: 'none', forceReasoning: true, store: false } }],
] as const) {
  await check(`ai_sdk_a_tool_called_and_its_result_sent_back_${name}`, async () => {
    const calls: z.infer<typeof Weather>[] = [];
    const getWeather = tool({
      description: 'Get the weather',
      inputSchema: Weather,
      execute: async (input) => {
        calls.push(input);
        return '18 C';
      },
    });
    // (the first step's call is forced, the second step's reply is whatever the weights write)
    const r = await generateText({
      model,
      prompt,
      tools: { getWeather },
      ...sampled,
      providerOptions,
      stopWhen: isStepCount(2),
      prepareStep: ({ stepNumber }) => ({ toolChoice: stepNumber === 0 ? { type: 'tool', toolName: 'getWeather' } : 'none' }),
    });
    holds(r.steps.length === 2 && calls.length === 1, { steps: r.steps.length, calls });
    Weather.parse(calls[0]);
    holds(r.steps[0].toolResults[0].output === '18 C' && r.steps[1].usage.inputTokens! > r.steps[0].usage.inputTokens!, r.steps.map((s) => s.usage));
  });

  await check(`ai_sdk_a_typed_object_${name}`, async () => {
    const r = await generateText({ model, prompt, output: Output.object({ schema: Weather }), ...sampled, providerOptions });
    Weather.parse(r.output);
  });
}

await check('ai_sdk_embeddings', async () => {
  const r = await embedMany({ model: compatible(embed, 'none').embeddingModel('glyd'), values: ['a cat', 'a dog and a cat'], maxRetries: 0 });
  holds(r.embeddings.length === 2 && r.embeddings[0].length > 0 && r.usage.tokens > 0, r.usage);
});

async function refused(run: () => Promise<unknown>, status: number, words: string): Promise<void> {
  try {
    await run();
  } catch (e) {
    holds(APICallError.isInstance(e) && e.statusCode === status && e.message.includes(words), { status, words, got: String(e) });
    console.log(`     ${status}: ${String(e).slice(0, 160)}`);
    return;
  }
  throw new Error(`answered, where ${status} ${words} was due`);
}

const metric = async (): Promise<number> => Number(/^glyd_queue_depth\S* (\S+)$/m.exec(await (await fetch(`${busy}/metrics`)).text())![1]);
async function until(ok: () => Promise<boolean>, what: string): Promise<void> {
  for (let i = 0; i < 200; i++) {
    if (await ok()) return;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(what);
}

await check('ai_sdk_errors', async () => {
  const say = (url: string, k: string, text = 'Hi') => generateText({ model: compatible(url, k)('glyd'), prompt: text, maxOutputTokens: 8, maxRetries: 0 });
  await refused(() => say(base, 'wrong'), 401, 'Incorrect API key provided');
  await refused(() => say(base, key, 'word '.repeat(5000)), 400, 'maximum context length');
  // (a stream's error comes to `onError`, and its text ends)
  let seen: unknown;
  const s = streamText({ model: chat, prompt: 'word '.repeat(5000), maxOutputTokens: 8, maxRetries: 0, onError: (e) => void (seen = e.error) });
  await s.consumeStream();
  await refused(() => Promise.reject(seen), 400, 'maximum context length');

  // the busy server full: one reply runs, one waits (held.py's Busy)
  const post = (headers: Record<string, string>, body: object, signal?: AbortSignal) =>
    fetch(`${busy}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...headers },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Hi' }], ...body }),
      signal,
    });
  const held = new AbortController();
  const long = { max_tokens: 30000, ignore_eos: true, stream: true };
  const first = await post({}, long, held.signal);
  await first.body!.getReader().read();
  const second = post({}, long, held.signal).catch(() => undefined);
  await until(async () => (await metric()) >= 1, 'the second request does not wait');
  await refused(() => say(busy, 'none'), 503, 'The request queue is full');
  holds((await metric()) >= 1, 'the server was busy to the end');
  held.abort();
  await second;
  await until(async () => (await metric()) === 0, 'the server does not let go');

  // a key past its one request a minute (held.py's spend)
  for (let i = 0; i < 3; i++) {
    const r = await post({ Authorization: `Bearer ${LIMITED}` }, { max_tokens: 1 });
    await r.text();
    const left = Number(r.headers.get('retry-after') ?? 60);
    if (r.status === 200 || left > 20) break;
    await new Promise((go) => setTimeout(go, (left + 1) * 1000));
  }
  await refused(() => say(busy, LIMITED), 429, 'Rate limit reached for this API key');
});

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed);

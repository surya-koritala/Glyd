// The guide's fit calculator, built (scripts/build_fitcalc.sh), asked as the page's worker asks it (docs/guide/src/fit/worker.js), under Node.
//   node scripts/fitcalc_check.mjs GLYD_FIT.wasm MODELS.json [ANSWERS.json]
// Each offered release on rtx4080s, and the first on every preset: each answer is fit's (exit 0 with a glyd-plan/1 plan and its text, or 3 with
// run's refusal), not an error or a stopped planner. ANSWERS.json, the native answers the test `the_calculator_says_what_fit_says` writes
// (GLYD_FITCALC_WRITE=FILE; a build without `--cfg kernels12`), is asked again and each answer compared with the native one.
import fs from 'node:fs';

const [wasmFile, modelsFile, answersFile] = process.argv.slice(2);
if (!wasmFile || !modelsFile) {
  console.error('usage: node scripts/fitcalc_check.mjs GLYD_FIT.wasm MODELS.json [ANSWERS.json]');
  process.exit(2);
}
const module = new WebAssembly.Module(fs.readFileSync(wasmFile));

function ask(request) {
  const x = new WebAssembly.Instance(module, {}).exports;
  const bytes = new TextEncoder().encode(JSON.stringify(request));
  const at = x.glyd_alloc(bytes.length);
  new Uint8Array(x.memory.buffer, at, bytes.length).set(bytes);
  try {
    x.glyd_answer(at, bytes.length);
  } catch (trap) {
    if (!x.glyd_out_len()) throw trap;
  }
  return JSON.parse(new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.glyd_out(), x.glyd_out_len())));
}

// (numbers within a part in 10^9: the platform's libm and WebAssembly's may differ in a last bit)
function same(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a === b || Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b));
  if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((x, i) => same(x, b[i]));
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const ka = Object.keys(a);
    return ka.length === Object.keys(b).length && ka.every((k) => k in b && same(a[k], b[k]));
  }
  return a === b;
}

let bad = 0;
const lists = ask({ lists: true });
const models = JSON.parse(fs.readFileSync(modelsFile, 'utf8'));
if (!lists.machines || !lists.machines.length || !lists.levels || !models.length) {
  console.error(`no presets, levels or releases: ${JSON.stringify(lists).slice(0, 200)}; ${models.length} releases`);
  process.exit(1);
}
const cases = models.map((m) => [m, 'rtx4080s']).concat(lists.machines.filter((p) => p.name !== 'rtx4080s').map((p) => [models[0], p.name]));
for (const [m, machine] of cases) {
  const t0 = Date.now();
  let a;
  try {
    a = ask({ model: m.repo, record: m.record, machine });
  } catch (e) {
    a = { code: 1, error: `trap: ${e.message}` };
  }
  const ok = (a.code === 0 && a.json && a.json.schema === 'glyd-plan/1' && a.json.level && a.text) || (a.code === 3 && a.refusal && a.text !== undefined);
  if (!ok) bad++;
  const said = a.code === 0 ? `${a.json.level}, ${a.json.context} tokens` : a.refusal ? a.refusal.what : a.error;
  console.log(`${ok ? 'ok ' : 'BAD'} ${m.repo} on ${machine}: ${a.code} (${said}) ${Date.now() - t0} ms`);
}
if (answersFile) {
  for (const { request, answer } of JSON.parse(fs.readFileSync(answersFile, 'utf8'))) {
    const t0 = Date.now();
    const a = ask(request);
    const ok = same(a, answer);
    if (!ok) bad++;
    console.log(`${ok ? 'same' : 'DIFFERENT'} ${request.model} on ${JSON.stringify(request.machine)} ${JSON.stringify({ level: request.level, context: request.context, users: request.users })} ${Date.now() - t0} ms`);
    if (!ok) {
      for (const k of Object.keys(answer)) if (!same(a[k], answer[k])) console.log(`  ${k}: wasm ${String(JSON.stringify(a[k])).slice(0, 400)}\n  ${k}: native ${String(JSON.stringify(answer[k])).slice(0, 400)}`);
    }
  }
}
console.log(bad ? `${bad} answers wrong` : `${cases.length}${answersFile ? ' and the native ones' : ''} answered as fit answers`);
process.exit(bad ? 1 : 0);

// The fit calculator's worker (fit-calculator.md): the engine's planner built for WebAssembly (glyd_fit.wasm: scripts/build_fitcalc.sh, from
// glyd-engine/src/calculator.rs), asked off the page's thread. A message is {id, request}, the request as calculator.rs reads it; the reply is
// {id, answer} with its JSON, or {id, error}. Each request gets an instance of its own, so one that stops the planner leaves the next a fresh one.
let compiled = null;

self.onmessage = async (e) => {
  const { id, request } = e.data;
  try {
    compiled ??= fetch('glyd_fit.wasm')
      .then((r) => {
        if (!r.ok) throw new Error(`glyd_fit.wasm: ${r.status} ${r.statusText}`);
        return r.arrayBuffer();
      })
      .then((b) => WebAssembly.compile(b));
    const x = (await WebAssembly.instantiate(await compiled, {})).exports;
    const bytes = new TextEncoder().encode(JSON.stringify(request));
    const at = x.glyd_alloc(bytes.length);
    new Uint8Array(x.memory.buffer, at, bytes.length).set(bytes);
    try {
      x.glyd_answer(at, bytes.length);
    } catch (trap) {
      // (a panic: its message is the answer, where the planner's hook kept it before the trap)
      if (!x.glyd_out_len()) throw trap;
    }
    const text = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.glyd_out(), x.glyd_out_len()));
    self.postMessage({ id, answer: JSON.parse(text) });
  } catch (err) {
    compiled = null;
    self.postMessage({ id, error: String(err && err.message ? err.message : err) });
  }
};

// The fit calculator (fit-calculator.md): a form, and what the engine's planner answers of it, asked in worker.js. Nothing is planned here: the
// page shows `glyd fit`'s own JSON and text as glyd-engine/src/calculator.rs gives them. Without JavaScript, WebAssembly or the built planner, the
// page keeps its plain message.
(() => {
  const root = document.getElementById('fit-calculator');
  const script = document.currentScript;
  if (!root || !script || typeof WebAssembly !== 'object' || typeof Worker !== 'function') return;
  const base = new URL('.', script.src);
  const el = (tag, props = {}, ...kids) => {
    const n = Object.assign(document.createElement(tag), props);
    for (const k of kids) n.append(k);
    return n;
  };
  const gib = (b) => `${(b / 2 ** 30).toFixed(1)} GiB`;
  const num = (v) => (v === '' || v == null ? null : Number(v));

  let worker;
  let next = 0;
  const waiting = new Map();
  const ask = (request) =>
    new Promise((done) => {
      if (!worker) {
        worker = new Worker(new URL('worker.js', base));
        worker.onmessage = (e) => {
          const w = waiting.get(e.data.id);
          waiting.delete(e.data.id);
          if (w) w(e.data);
        };
        worker.onerror = (e) => {
          for (const w of waiting.values()) w({ error: e.message || 'the worker stopped' });
          waiting.clear();
          worker = null;
        };
      }
      const id = ++next;
      waiting.set(id, done);
      worker.postMessage({ id, request });
    });

  const field = (label, input, note) => el('label', { className: 'fit-field' }, el('span', { textContent: label }), input, note ? el('small', { textContent: note }) : '');

  function build(models, lists) {
    const release = el('select');
    const families = new Map();
    for (const m of models) {
      if (!families.has(m.family)) families.set(m.family, el('optgroup', { label: m.family }));
      families.get(m.family).append(el('option', { value: m.repo, textContent: `${m.repo} (${m.size})`, selected: m.default && families.size === 1 }));
    }
    for (const g of families.values()) release.append(g);
    release.append(el('optgroup', { label: 'Another release' }, el('option', { value: '', textContent: 'its config.json, pasted below' })));
    const ownName = el('input', { type: 'text', placeholder: 'ORG/NAME', spellcheck: false });
    const ownConfig = el('textarea', { rows: 6, placeholder: '{ "architectures": [...], "model_type": ..., ... }', spellcheck: false });
    const own = el('div', { className: 'fit-own' }, field('Name', ownName), field('config.json', ownConfig, 'Planned from the config alone: glyd fit also reads the files\' headers from the Hub, so its sizes can differ a little.'));

    const level = el('select', {}, el('option', { value: '', textContent: 'the first that loads (as fit picks)' }));
    for (const l of lists.levels) level.append(el('option', { value: l, textContent: l }));

    const preset = el('select');
    for (const m of lists.machines) {
      const g = m.gpus[0];
      const gpus = m.gpus.length > 1 ? `${m.gpus.length} x ` : '';
      preset.append(el('option', { value: m.name, textContent: `${m.name}: ${gpus}${g.name} ${g.total_gib} GiB, ${m.ram_free_gib} GiB free in the computer` }));
    }
    const gpus = el('input', { type: 'number', min: 1, max: 64, step: 1 });
    const gpuGib = el('input', { type: 'number', min: 1, step: 'any' });
    const ram = el('input', { type: 'number', min: 1, step: 'any' });
    const fill = () => {
      const m = lists.machines.find((x) => x.name === preset.value);
      gpus.value = m.gpus.length;
      gpuGib.value = m.gpus[0].total_gib;
      ram.value = m.ram_free_gib;
    };
    preset.value = 'rtx4080s';
    fill();
    preset.onchange = fill;

    const context = el('input', { type: 'number', min: 1, step: 1, placeholder: 'as fit picks' });
    const users = el('input', { type: 'number', min: 1, step: 1, placeholder: '1' });
    const go = el('button', { type: 'submit', textContent: 'Plan' });
    const status = el('p', { className: 'fit-status' });
    const out = el('div', { className: 'fit-out' });
    const form = el(
      'form',
      { className: 'fit-form' },
      field('Release', release),
      own,
      field('Level', level),
      field('Machine', preset),
      el('div', { className: 'fit-row' }, field('GPUs', gpus), field('GPU memory (GiB each)', gpuGib), field("Computer's free memory (GiB)", ram)),
      el('div', { className: 'fit-row' }, field('Context (tokens)', context), field('Users at once', users)),
      go,
    );
    const showOwn = () => (own.hidden = release.value !== '');
    release.onchange = showOwn;
    showOwn();

    form.onsubmit = async (e) => {
      e.preventDefault();
      const m = models.find((x) => x.repo === release.value);
      const request = {
        model: m ? m.repo : ownName.value.trim(),
        record: m ? m.record : { config: ownConfig.value },
        level: level.value || null,
        context: num(context.value),
        users: num(users.value),
        machine: { preset: preset.value, gpus: num(gpus.value), gpu_gib: num(gpuGib.value), ram_free_gib: num(ram.value) },
      };
      go.disabled = true;
      const t0 = performance.now();
      status.textContent = 'Planning (a large mixture of experts takes a while)...';
      const r = await ask(request);
      go.disabled = false;
      status.textContent = r.error ? `The planner could not answer: ${r.error}` : `Planned in ${((performance.now() - t0) / 1000).toFixed(1)} s.`;
      out.replaceChildren(...(r.answer ? show(r.answer) : []));
    };

    root.replaceChildren(form, status, out);
  }

  function show(a) {
    if (a.error) return [el('p', { textContent: a.error })];
    const parts = [];
    const j = a.json || {};
    const rows = [];
    const row = (k, v) => v != null && v !== '' && rows.push(el('tr', {}, el('td', { textContent: k }), el('td', { textContent: v })));
    if (j.level) {
      row('Level', j.level);
      row('Context', `${j.context} tokens`);
      row('Users at once', j.users);
      if (j.tokens_per_second != null) row('Decode, one user', `~${j.tokens_per_second} tokens/s (${j.tokens_per_second_p10}-${j.tokens_per_second_p90})`);
      else row('Decode, one user', j.prediction_basis);
      if (j.prefill_tokens_per_second != null) row('Prompts', `~${j.prefill_tokens_per_second} tokens/s`);
      if (j.gpu_total_bytes != null) row('GPU memory', `${gib(j.gpu_total_bytes)} of ${gib(j.free_bytes)} free: ${gib(j.weights_on_gpu_bytes)} of weights, ${gib(j.kv_bytes)} of cache (${j.kv_format})`);
      else row('Weights', gib(j.weights_bytes));
      const host = (j.host && j.host.levels || []).find((h) => h.level === j.level);
      if (host) row("Computer's memory", `${gib(host.experts_bytes)} of weights there, ${gib(host.left_bytes)} left of ${gib(j.host.ram_free_bytes)} free`);
    }
    for (const s of (j.degrade && j.degrade.steps) || []) row('A step it takes', `${s.what}${s.confirm ? ' (run asks first)' : ''}`);
    if (a.refusal) row(a.code === 3 ? 'run would refuse' : 'fit says', `${a.refusal.what}${a.refusal.fix ? `. ${a.refusal.fix}` : ''}`);
    if (rows.length) parts.push(el('table', {}, el('tbody', {}, ...rows)));
    if (a.run) {
      parts.push(el('p', {}, 'To run it at that level:'));
      parts.push(el('pre', {}, el('code', { textContent: a.run })));
    }
    parts.push(el('p', {}, 'The same plan on a computer with Glyd:'));
    parts.push(el('pre', {}, el('code', { textContent: a.command })));
    if (a.machine_file) {
      parts.push(el('p', {}, 'with this file as machine.json:'));
      parts.push(el('pre', {}, el('code', { textContent: JSON.stringify(a.machine_file, null, 2) })));
    }
    if (a.text) {
      parts.push(el('p', {}, 'What glyd fit prints:'));
      parts.push(el('pre', {}, el('code', { textContent: a.text })));
    }
    return parts;
  }

  Promise.all([fetch(new URL('models.json', base)).then((r) => (r.ok ? r.json() : [])), ask({ lists: true })])
    .then(([models, lists]) => {
      if (!lists.answer || !lists.answer.machines) throw new Error(lists.error || 'no presets');
      build(models, lists.answer);
    })
    .catch((e) => {
      const p = el('p', { className: 'fit-status', textContent: `The calculator did not load here (${e.message || e}).` });
      root.append(p);
    });
})();

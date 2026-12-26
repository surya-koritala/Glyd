//! `rangecheck MODEL[:level] --steps N` (docs/range-worker.md): the workers' steps of several sessions, `run_step`, held to the bits of each session's own passes. The model
//! cut at `--cuts` into worker processes that hold N sessions; N prompts of different lengths, each answered by itself first (`run_chunk`; on an NVIDIA GPU its tokens
//! and logits are the whole model's in one process, bit for bit), then all at once: every session past its prompt one row of a step, the prompts' chunks between the
//! steps, sessions joining late and sitting steps out, one drawn by a request's sampler, one cancelled on its way. What every stage hands on for every row, and every
//! token with its logit, is what the session's own passes gave, to the bit. In the same run: a session's own passes twice (the control: the same bits), and workers with
//! a planted mistake (two sessions' caches swapped in a step), which have to differ. `--plant swapped` puts the mistake in the first workers: the check then fails.
use super::*;

/// One pass of a session: every stage's reply to it (the boundary rows it handed on, as bytes), and on the last stage the token and its logit.
#[derive(Clone, PartialEq)]
struct Passed {
    at: usize,
    handed: Vec<Vec<u8>>,
    token: u32,
    logit: u32,
}

/// A session of the check: its prompt, and its passes past it (the prompt's last first).
struct Row {
    prompt: Vec<u32>,
    draw: Option<&'static Draw>,
    at: usize,
    passes: Vec<Passed>,
    /// The session's handle on each worker.
    on: Vec<String>,
}

impl Row {
    fn new(prompt: &[u32], draw: Option<&'static Draw>, on: Vec<String>) -> Row {
        Row { prompt: prompt.to_vec(), draw, at: 0, passes: Vec::new(), on }
    }
    fn prompted(&self) -> bool {
        self.at >= self.prompt.len()
    }
    /// The `sampling` of the reply that gives the answer's token `step`.
    fn sampling(&self, step: usize) -> Vec<(&'static str, Value)> {
        self.draw.map(|d| d.request(step)).unwrap_or_default()
    }
}

/// The token and the logit's bits of a last stage's answer.
fn token_of(v: &Value) -> Result<(u32, u32)> {
    let t = get_u64(v, "token").ok_or_else(|| Error(format!("no token in the last stage's reply: {}", json::to_compact(v))))? as u32;
    Ok((t, get_f32(v, "logit").unwrap_or(f32::NAN).to_bits()))
}

/// The session's next pass by itself, `run_chunk` on every worker in turn: a chunk of its prompt, else its last token.
fn alone(ws: &mut [Client], r: &mut Row, chunk: usize) -> Result<()> {
    let (tokens, last) = match r.prompted() {
        true => (vec![r.passes.last().map_or(0, |p| p.token)], true),
        false => {
            let ch = r.prompt[r.at..(r.at + chunk).min(r.prompt.len())].to_vec();
            let last = r.at + ch.len() == r.prompt.len();
            (ch, last)
        }
    };
    let decode = r.prompted();
    let n = ws.len();
    let (mut body, mut handed) = (Vec::new(), Vec::new());
    for (k, w) in ws.iter_mut().enumerate() {
        let mut pairs = vec![
            ("session", text(&r.on[k])),
            ("phase", text(if decode { "decode" } else { "prefill" })),
            ("position_start", num(r.at)),
            ("head", Value::Bool(last)),
        ];
        if k == 0 || w.tokens_in {
            pairs.push(("tokens", list(tokens.iter().map(|&t| num(t)))));
        }
        if k > 0 {
            pairs.push(("rows", num(tokens.len())));
        }
        if k + 1 == n {
            pairs.push(("logits", Value::Bool(false)));
            if last {
                pairs.extend(r.sampling(r.passes.len()));
            }
        }
        let got = w.call("run_chunk", pairs, std::mem::take(&mut body))?;
        if k + 1 < n {
            handed.push(got.body.clone());
            body = got.body;
        } else if last {
            let (token, logit) = token_of(&got.head)?;
            r.passes.push(Passed { at: r.at, handed: std::mem::take(&mut handed), token, logit });
        }
    }
    r.at += tokens.len();
    Ok(())
}

/// The next token of the sessions `who` (each past its prompt) in one step on every worker in turn; the passes the first worker ran it in.
fn together(ws: &mut [Client], rows: &mut [Row], who: &[usize]) -> Result<u64> {
    let n = ws.len();
    let mut body = Vec::new();
    let mut handed: Vec<Vec<Vec<u8>>> = vec![Vec::new(); who.len()];
    let mut passes = 0;
    for (k, w) in ws.iter_mut().enumerate() {
        let entries = who.iter().map(|&i| {
            let r = &rows[i];
            let mut e = vec![("session", text(&r.on[k])), ("position_start", num(r.at))];
            if k == 0 || w.tokens_in {
                e.push(("token", num(r.passes.last().map_or(0, |p| p.token))));
            }
            if k + 1 == n {
                e.extend(r.sampling(r.passes.len()));
            }
            obj(e)
        });
        let entries = list(entries.collect::<Vec<_>>());
        let got = w.call("run_step", vec![("rows", entries)], std::mem::take(&mut body))?;
        let answers = got.head.get("rows").and_then(Value::as_array).unwrap_or_default().to_vec();
        if answers.len() != who.len() {
            return err(format!("{}: {} answers to a step of {} rows", w.tag, answers.len(), who.len()));
        }
        if let Some(a) = answers.iter().find(|a| get_bool(a, "ok") != Some(true)) {
            return err(format!("{}: a step's row was refused: {}", w.tag, json::to_compact(a)));
        }
        if k == 0 {
            passes = get_u64(&got.head, "passes").unwrap_or(0);
        }
        if k + 1 < n {
            let each = got.body.len() / who.len();
            handed.iter_mut().zip(got.body.chunks(each.max(1))).for_each(|(h, b)| h.push(b.to_vec()));
            body = got.body;
        } else {
            for ((&i, a), h) in who.iter().zip(&answers).zip(handed.iter_mut()) {
                let (token, logit) = token_of(a)?;
                let r = &mut rows[i];
                r.passes.push(Passed { at: r.at, handed: std::mem::take(h), token, logit });
                r.at += 1;
            }
        }
    }
    Ok(passes)
}

/// The first pass of `got` that is not `want`'s, in words.
fn apart(want: &[Passed], got: &[Passed]) -> Option<String> {
    if want.len() != got.len() {
        return Some(format!("{} passes, where its own are {}", got.len(), want.len()));
    }
    let i = want.iter().zip(got).position(|(a, b)| a != b)?;
    let (a, b) = (&want[i], &got[i]);
    let stage = a.handed.iter().zip(&b.handed).position(|(x, y)| x != y);
    Some(match stage {
        Some(k) => {
            let n = a.handed[k].chunks(2).zip(b.handed[k].chunks(2)).filter(|(x, y)| x != y).count();
            format!("token {i}, at {}: {n} of {} values stage {k} handed on are not its own pass's", a.at, a.handed[k].len() / 2)
        }
        None => format!(
            "token {i}, at {}: {} (logit {}), where its own pass gave {} ({})",
            a.at,
            b.token,
            f32::from_bits(b.logit),
            a.token,
            f32::from_bits(a.logit)
        ),
    })
}

/// The workers of `bounds` ready with `sessions` sessions each; `planted`: with the mistake in their steps.
fn ready(exe: &Path, dir: &Path, bounds: &[(usize, usize)], o: &Opts, sessions: usize, ram: &[String], planted: bool) -> Result<Vec<Client>> {
    let mut ws = Vec::new();
    for (k, &b) in bounds.iter().enumerate() {
        ws.push(Client::spawn_with(exe, dir, b, o, 1, sessions, k, ram, if planted { &[("GLYD_ENGINE_STEP_FAULT", "swapped")] } else { &[] })?);
    }
    for w in &mut ws {
        let d = w.call("describe", vec![], vec![])?;
        w.tokens_in = d.head.get("boundary").and_then(|b| get_bool(b, "tokens")).unwrap_or(false);
        let p = w.call("prepare", vec![], vec![])?;
        w.instance = get_str(&p.head, "instance").unwrap_or("").to_string();
        w.call("commit", vec![("instance", text(&w.instance.clone()))], vec![])?;
        println!("{}: prepare: kv_bytes {}, engine_bytes {}", w.tag, get_u64(&p.head, "kv_bytes").unwrap_or(0), get_u64(&p.head, "engine_bytes").unwrap_or(0));
    }
    Ok(ws)
}

fn gone(ws: Vec<Client>) -> Result<()> {
    for mut w in ws {
        w.call("exit", vec![], vec![])?;
        let tag = w.tag.clone();
        let code = w.wait()?;
        if code != 0 {
            return err(format!("{tag}: exit status {code}"));
        }
    }
    Ok(())
}

/// What a run of all the sessions at once gave: each session's passes, the steps by their rows, the time in steps of every session, and the passes those took.
struct Ran {
    rows: Vec<Row>,
    sizes: Vec<usize>,
    full: (f64, usize),
    passes: Vec<u64>,
}

/// Every prompt's session begun and answered at once, `new` tokens each: a step of the sessions past their prompts, then a chunk of the next prompt, until all are done.
/// Session i begins after i steps; at every fifth step one sits out.
fn all_at_once(ws: &mut [Client], prompts: &[(Vec<u32>, Option<&'static Draw>)], chunk: usize, new: usize) -> Result<Ran> {
    let mut rows = Vec::new();
    for (p, d) in prompts {
        let on = begin_all(ws)?;
        rows.push(Row::new(p, *d, on));
    }
    let mut ran = Ran { rows, sizes: vec![0; prompts.len() + 1], full: (0.0, 0), passes: Vec::new() };
    let mut turn = 0usize;
    while ran.rows.iter().any(|r| r.passes.len() < new) {
        let mut who: Vec<usize> = (0..prompts.len()).filter(|&i| ran.rows[i].prompted() && ran.rows[i].passes.len() < new).collect();
        if who.len() > 2 && turn % 5 == 4 {
            who.remove(turn % who.len());
        }
        // (another order each time: a row's place in the step is not its session's)
        let by = turn % who.len().max(1);
        who.rotate_left(by);
        if !who.is_empty() {
            let t = Instant::now();
            let passes = together(ws, &mut ran.rows, &who)?;
            if who.len() == prompts.len() {
                ran.full = (ran.full.0 + t.elapsed().as_secs_f64() * 1e3, ran.full.1 + 1);
                ran.passes.push(passes);
            }
            ran.sizes[who.len()] += 1;
        }
        if let Some(i) = (0..prompts.len()).find(|&i| i <= turn && !ran.rows[i].prompted()) {
            alone(ws, &mut ran.rows[i], chunk)?;
        }
        turn += 1;
    }
    for r in &ran.rows {
        end_all(ws, &r.on)?;
    }
    Ok(ran)
}

/// What a step refuses, on the first worker: whole requests, and single entries beside one that runs.
fn refusals(ws: &mut [Client], prompt: &[u32], chunk: usize) -> Result<()> {
    let (mut a, mut b) = (Row::new(prompt, None, begin_all(ws)?), Row::new(prompt, None, begin_all(ws)?));
    while !a.prompted() {
        alone(ws, &mut a, chunk)?;
        alone(ws, &mut b, chunk)?;
    }
    let row = |r: &Row, at: usize| obj(vec![("session", text(&r.on[0])), ("position_start", num(at)), ("token", num(r.passes.last().map_or(0, |p| p.token)))]);
    let w = &mut ws[0];
    let many = (0..=MAX_SESSIONS).map(|_| row(&a, a.at)).collect::<Vec<_>>();
    for (rows, body, words) in [
        (vec![row(&a, a.at), row(&a, a.at)], vec![], "twice in one step"),
        (many, vec![], "a step has 1 to"),
        (vec![], vec![], "a step has 1 to"),
        (vec![row(&a, a.at)], vec![0u8; 2], "a body of 2 bytes"),
    ] {
        let r = w.call_raw("run_step", vec![("rows", list(rows))], body)?;
        let e = get_str(&r.head, "error").unwrap_or("");
        if get_bool(&r.head, "ok") != Some(false) || !e.contains(words) {
            return err(format!("a step that is to be refused ({words}): {}", json::to_compact(&r.head)));
        }
        println!("{}: refused: {e}", w.tag);
    }
    // (one entry at an old position, which leaves its session as it was, then one of a session that was cancelled: refused by itself, the other's row runs)
    for (at, words, over) in [(b.at - 1, "continues the sequence", false), (b.at, "cancelled", true)] {
        if over {
            w.call("cancel", vec![("session", text(&b.on[0]))], vec![])?;
        }
        let other = row(&b, at);
        let r = w.call("run_step", vec![("rows", list(vec![other, row(&a, a.at)]))], vec![])?;
        let v = r.head.get("rows").and_then(Value::as_array).unwrap_or_default().to_vec();
        let [no, yes] = &v[..] else { return err(format!("a step of two rows: {}", json::to_compact(&r.head))) };
        let e = get_str(no, "error").unwrap_or("");
        let refused = get_bool(no, "ok") == Some(false) && get_bool(no, "cancelled") == Some(over) && e.contains(words);
        if !refused || get_u64(yes, "position_end") != Some(a.at as u64 + 1) {
            return err(format!("a row that is to be refused by itself ({words}) beside another's: {}", json::to_compact(&r.head)));
        }
        println!("{}: a row refused by itself ({e}); the other's ran", w.tag);
        a.at += 1;
    }
    end_all(ws, &a.on)?;
    end_all(ws, &b.on)
}

/// `rangecheck --steps N`.
pub(super) fn check(a: &Args, n: usize) -> Result<()> {
    if !(2..=MAX_SESSIONS).contains(&n) {
        return err(format!("--steps {n}: 2 to {MAX_SESSIONS} sessions"));
    }
    if a.flag("plant").is_some_and(|p| p != "swapped") {
        return err("--plant: swapped (two sessions' caches in a step)");
    }
    let (dir, layout) = resolve(a.need(1, "MODEL[:level]")?)?;
    let np = a.num("prompt", 256usize)?.max(n);
    let chunk = a.num("chunk", METAL_CHUNK)?.max(1);
    let lengths: Vec<usize> = (0..n).map(|i| np - i * np / (2 * n)).collect();
    // (a chunk of a prompt between two steps: the first session is still answering when the last prompt is read, so there are steps of all the sessions)
    let new = a.num("new", 32usize)?.max(lengths.iter().map(|l| l.div_ceil(chunk)).sum::<usize>() * 5 / 4 + 8);
    let ctx = a.num("ctx", (np + new + 16).div_ceil(16) * 16)?;
    let model = Model::load(&dir, ctx, experts_ram(a)?.map(|r| r.0))?;
    let (nl, vocab) = (model.layers, model.desc.vocab);
    let bounds = stage_bounds(&cuts_of(a, nl)?, nl);
    let o = Opts { ctx, chunk, part: 0, graph: !a.has("no-graph"), device: a.num("device", 0i32)?, layout };
    // (each session's prompt of a length of its own, from another place of the same random tokens; the last is drawn by a request's sampler)
    let all = crate::report::random_prompt(np + 7 * n, vocab);
    let prompts: Vec<(Vec<u32>, Option<&'static Draw>)> =
        (0..n).map(|i| (all[7 * i..7 * i + lengths[i]].to_vec(), (i + 1 == n).then_some(&SAMPLED[0]))).collect();
    println!(
        "rangecheck, steps of {n} sessions: {} at {}, layers {bounds:?}, prompts of {:?} tokens, {new} tokens each, ctx {ctx}, passes of {} tokens",
        dir.display(),
        level_name(&dir, layout)?,
        prompts.iter().map(|p| p.0.len()).collect::<Vec<_>>(),
        o.chunk
    );
    // the whole model in this process, a prompt at a time (a Mac's rounds the boundary where its whole model does not: its sessions' own passes are the reference there)
    let mut whole = Vec::new();
    if !METAL {
        let mut r = Run::new(nl, model.eos.clone(), &[], &[o.device], &o, model.make.clone())?;
        for (p, _) in prompts.iter().filter(|p| p.1.is_none()) {
            let (toks, lg, _, _) = greedy(&mut r, p, new)?;
            let logits: Vec<u32> = toks.iter().zip(&lg).map(|(&t, l)| l[t as usize].to_bits()).collect();
            whole.push((toks, logits));
        }
    }
    let exe = match a.flag("worker-exe") {
        Some(p) => PathBuf::from(p),
        None => std::env::current_exe().map_err(|e| Error(format!("this program's path: {e}")))?,
    };
    let ram = ram_args(a);
    let mut failed = 0;
    let mut say = |ok: bool, line: String| {
        failed += usize::from(!ok);
        println!("{} {line}", if ok { "PASS" } else { "FAIL" });
    };

    // each session by itself, and the first again
    let mut ws = ready(&exe, &dir, &bounds, &o, n, &ram, a.flag("plant").is_some())?;
    let mut own: Vec<Vec<Passed>> = Vec::new();
    let mut by_itself = (0f64, 0usize);
    for (p, d) in prompts.iter().chain(&prompts[..1]) {
        let mut r = Row::new(p, *d, begin_all(&mut ws)?);
        while r.passes.len() < new {
            let (step, t) = (r.prompted(), Instant::now());
            alone(&mut ws, &mut r, o.chunk)?;
            if step {
                by_itself = (by_itself.0 + t.elapsed().as_secs_f64() * 1e3, by_itself.1 + 1);
            }
        }
        end_all(&mut ws, &r.on)?;
        own.push(r.passes);
    }
    let again = own.pop().expect("the first session a second time");
    say(
        again == own[0],
        format!("the control: a session's own {new} passes a second time: {}", apart(&own[0], &again).unwrap_or("the same bits at every stage".into())),
    );
    for (i, (toks, logits)) in whole.iter().enumerate() {
        let same = own[i].iter().map(|p| p.token).eq(toks.iter().copied()) && own[i].iter().map(|p| p.logit).eq(logits.iter().copied());
        say(
            same,
            format!(
                "session {i} by itself: {} of {new} tokens the whole model's in one process, each logit to the bit",
                own[i].iter().zip(toks).filter(|(p, t)| p.token == **t).count()
            ),
        );
    }

    // all at once
    let ran = all_at_once(&mut ws, &prompts, o.chunk, new)?;
    for (i, r) in ran.rows.iter().enumerate() {
        let d = apart(&own[i], &r.passes);
        say(
            d.is_none(),
            format!(
                "session {i} among {n}{}: {}",
                if r.draw.is_some() { ", drawn" } else { "" },
                d.unwrap_or(format!("{new} tokens, their logits and what every stage handed on: its own passes' bits"))
            ),
        );
    }
    let passes = ran.passes.iter().copied().max().unwrap_or(0);
    let most = ran.sizes.iter().rposition(|&x| x > 0).unwrap_or(0);
    // (a run whose steps never held every session would have proved less than it says)
    say(most == n, format!("steps by their rows {:?} (from none on): the largest {most} of {n}", ran.sizes));
    println!(
        "a step of {n} sessions: {:.2} ms in {passes} pass(es) a stage; a session's own pass {:.2} ms",
        ran.full.0 / ran.full.1.max(1) as f64,
        by_itself.0 / by_itself.1.max(1) as f64
    );
    refusals(&mut ws, &prompts[0].0, o.chunk)?;
    gone(ws)?;

    // the same with a mistake in the workers' steps: it has to show (a stage that runs its rows one at a time has no step to plant it in)
    if passes == 1 && !METAL {
        let mut ws = ready(&exe, &dir, &bounds, &o, n, &ram, true)?;
        let bad = all_at_once(&mut ws, &prompts, o.chunk, new)?;
        let off = bad.rows.iter().zip(&own).filter(|(r, w)| apart(w, &r.passes).is_some()).count();
        say(off > 0, format!("a planted mistake, two sessions' caches swapped in a step: {off} of {n} sessions are not their own passes'"));
        gone(ws)?;
    }
    if failed > 0 {
        return err(format!("{failed} of the checks failed"));
    }
    println!("all checks passed");
    Ok(())
}

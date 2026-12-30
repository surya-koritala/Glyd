//! `rangecheck MODEL[:level] --steps N` (docs/range-worker.md): the workers' steps of several sessions, `run_step`, held to the bits of each session's own passes. The
//! model cut at `--cuts` into worker processes that hold N sessions; N prompts of different lengths, each answered by itself first (`run_chunk`; on an NVIDIA GPU its
//! tokens and logits are the whole model's in one process, bit for bit), then all at once: every session past its prompt one row of a step, the prompts' chunks between
//! the steps, sessions joining late and sitting steps out, one drawn by a request's sampler, one cancelled on its way. What every stage hands on for every row, and every
//! token with its logit, is what the session's own passes gave, to the bit. Then each conversation's next turn (`begin_session`'s `from`): every other session goes on at
//! its end, the others from inside their answer, one from early in its prompt (where layers with a sliding window may hold no more what is read) and one that goes back
//! twice, all at once; on an NVIDIA GPU held to the whole model that went on in the same way. Then prompts that part from the one before near its end: that one was read
//! with a mark in it (`run_chunk`'s `mark`), the next has its tokens up to a few past the mark, and the session goes on from there (from the mark, where the model has
//! recurrent states), held to the whole model that read the same tokens. In the same run: a session's own passes and the whole model's turns twice (the control: the same
//! bits), and workers with a planted mistake (two sessions' caches swapped in a step; a conversation that goes on in another's place; one that goes on where its window
//! is given up; states copied at the mark a chunk too early, or a chunk too late), which have to differ. `--plant swapped`, `another`, `window`, `early` or `late` puts
//! the mistake in the first workers: the check then fails.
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
    /// The place of its prompt where a chunk ends and the session's states are copied aside (`run_chunk`'s `mark`); 0: none.
    mark: usize,
    /// The session's handle on each worker.
    on: Vec<String>,
}

impl Row {
    fn new(prompt: &[u32], draw: Option<&'static Draw>, on: Vec<String>) -> Row {
        Row { prompt: prompt.to_vec(), draw, at: 0, passes: Vec::new(), mark: 0, on }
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
            let to = (r.at + chunk).min(r.prompt.len());
            let ch = r.prompt[r.at..if r.at < r.mark { to.min(r.mark) } else { to }].to_vec();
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
            ("mark", Value::Bool(!decode && r.at + tokens.len() == r.mark)),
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

/// The workers of `bounds` ready with `sessions` sessions each; `planted`: with that mistake in them.
fn ready(exe: &Path, dir: &Path, bounds: &[(usize, usize)], o: &Opts, sessions: usize, ram: &[String], planted: Option<&str>) -> Result<Vec<Client>> {
    let fault: Vec<(&str, &str)> = planted.map(|p| ("GLYD_ENGINE_STEP_FAULT", p)).into_iter().collect();
    let mut ws = Vec::new();
    for (k, &b) in bounds.iter().enumerate() {
        ws.push(Client::spawn_with(exe, dir, b, o, 1, sessions, k, ram, &fault)?);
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
    Ok(ran)
}

/// A conversation's next turn: after how many of its tokens it goes on, and the tokens that follow. `before`: a turn that was read and left before this one, the same of it.
struct Next {
    before: Option<(usize, Vec<u32>)>,
    keep: usize,
    more: Vec<u32>,
}

/// The conversation whose next turn is asked for from a quarter of its prompt.
const EARLY: usize = 3;

/// The conversation that goes back twice: near its end first, then, after fewer new tokens than that took away, to where its window was given up before.
const TWICE: usize = 5;

/// The tokens of a next turn's answer.
const NEXT_NEW: usize = 8;

/// A next turn's answer: how many tokens the session held as it began, and its tokens with their logits' bits.
type Turned = (usize, Vec<(u32, u32)>);

/// `begin_session` in the place of `r`'s session on every worker, after its first `keep` tokens: the tokens the workers then hold. Where they do not all hold the same (a
/// stage of layers with a sliding window may hold none where one that reads the whole context holds all), the conversation begins anew on every one, as the daemons have it.
fn go_on(ws: &mut [Client], r: &mut Row, keep: usize) -> Result<usize> {
    let mut held = Vec::new();
    for (w, on) in ws.iter_mut().zip(&mut r.on) {
        let from = obj(vec![("session", text(on)), ("keep", num(keep))]);
        let got = w.call("begin_session", vec![("instance", text(&w.instance.clone())), ("from", from)], vec![])?;
        *on = get_str(&got.head, "session").unwrap_or("").to_string();
        held.push(get_u64(&got.head, "tokens").ok_or_else(|| Error("begin_session: no tokens in the reply".into()))? as usize);
    }
    if held.iter().any(|&h| h != held[0]) {
        end_all(ws, &r.on)?;
        r.on = begin_all(ws)?;
        return Ok(0);
    }
    Ok(held[0])
}

/// The next turn of every conversation: each goes on in its place, its new tokens read a chunk a session in turn, then all answer in steps of all of them.
fn next_turns(ws: &mut [Client], rows: &mut [Row], next: &[Next], chunk: usize) -> Result<Vec<Turned>> {
    let mut held = Vec::new();
    // (the tokens before the place it goes on from are read by nothing here; the ones past it are the turn's)
    let turn = |r: &mut Row, at: usize, more: &[u32]| {
        *r = Row { prompt: [&vec![0; at][..], more].concat(), at, ..Row::new(&[], None, std::mem::take(&mut r.on)) };
    };
    for (r, x) in rows.iter_mut().zip(next) {
        if let Some((keep, more)) = &x.before {
            let at = go_on(ws, r, *keep)?;
            turn(r, at, more);
            while !r.prompted() {
                alone(ws, r, chunk)?;
            }
        }
        let keep = if x.before.is_some() { x.keep.min(r.at) } else { x.keep };
        let at = go_on(ws, r, keep)?;
        turn(r, at, &x.more);
        held.push(at);
    }
    Ok(held.into_iter().zip(answered(ws, rows, chunk)?).collect())
}

/// Every row's prompt read from where it stands, a chunk a session in turn, then `NEXT_NEW` tokens of each in steps of all of them: the tokens with their logits' bits.
fn answered(ws: &mut [Client], rows: &mut [Row], chunk: usize) -> Result<Vec<Vec<(u32, u32)>>> {
    while rows.iter().any(|r| !r.prompted()) {
        for r in rows.iter_mut().filter(|r| !r.prompted()) {
            alone(ws, r, chunk)?;
        }
    }
    let all: Vec<usize> = (0..rows.len()).collect();
    for _ in 1..NEXT_NEW {
        together(ws, rows, &all)?;
    }
    Ok(rows.iter().map(|r| r.passes.iter().map(|p| (p.token, p.logit)).collect()).collect())
}

/// A prompt that parts from the one before: that one's states are kept after `mark` of its tokens, and this one has the first `keep` of them (more than `mark`, not
/// all) and goes on with `more`.
struct Parts {
    mark: usize,
    keep: usize,
    more: Vec<u32>,
}

/// The answers to a prompt that is read with a mark in it, and to the next one, which goes on in its place.
type Twice = (Vec<(u32, u32)>, Turned);

/// Every prompt read with its mark and answered, all at once, then the ones that part from them, all at once.
fn parted(ws: &mut [Client], prompts: &[&[u32]], parts: &[Parts], chunk: usize) -> Result<Vec<Twice>> {
    let mut rows = Vec::new();
    for (p, x) in prompts.iter().zip(parts) {
        rows.push(Row { mark: x.mark, ..Row::new(p, None, begin_all(ws)?) });
    }
    let first = answered(ws, &mut rows, chunk)?;
    let mut held = Vec::new();
    for ((r, x), p) in rows.iter_mut().zip(parts).zip(prompts) {
        let at = go_on(ws, r, x.keep)?;
        *r = Row { at, ..Row::new(&[&p[..x.keep], &x.more].concat(), None, std::mem::take(&mut r.on)) };
        held.push(at);
    }
    let then = answered(ws, &mut rows, chunk)?;
    for r in &rows {
        end_all(ws, &r.on)?;
    }
    Ok(first.into_iter().zip(held.into_iter().zip(then)).collect())
}

/// The whole model's next turn after `greedy` left it at the end of the conversation.
fn whole_next(r: &mut Run, x: &Next) -> Result<Turned> {
    let back = |r: &mut Run, keep: usize| {
        let held = match r {
            Run::One(e) => StageEngine::resume(e, keep)?,
            _ => return err("the whole model is on one GPU"),
        };
        if held == 0 {
            r.reset()?;
        }
        Ok(held)
    };
    let mut keep = x.keep;
    if let Some((first, more)) = &x.before {
        let n = back(r, *first)? + more.len();
        r.prefill(more)?;
        keep = keep.min(n);
    }
    let held = back(r, keep)?;
    Ok((held, whole_answer(r, &x.more)?))
}

/// The whole model's `NEXT_NEW` tokens after it has read `tokens` from where it stands, with their logits' bits.
fn whole_answer(r: &mut Run, tokens: &[u32]) -> Result<Vec<(u32, u32)>> {
    let mut s = r.prefill(tokens)?;
    let mut out = Vec::new();
    for i in 0..NEXT_NEW {
        if i > 0 {
            s = r.step(s.token)?;
        }
        out.push((s.token, r.logits()?[s.token as usize].to_bits()));
    }
    Ok(out)
}

/// The whole model on a prompt and the one that parts from it, both read in the workers' pieces: where it has recurrent states (`states`), the tokens before the
/// mark read anew by themselves (it keeps no copy of its own to go back to); else gone back to the place asked.
fn whole_parted(r: &mut Run, p: &[u32], x: &Parts, states: bool) -> Result<Twice> {
    r.reset()?;
    r.prefill(&p[..x.mark])?;
    let first = whole_answer(r, &p[x.mark..])?;
    let held = match r {
        Run::One(e) if !states => StageEngine::resume(e, x.keep)?,
        _ => 0,
    };
    if held == 0 {
        r.reset()?;
    }
    if states {
        r.prefill(&p[..x.mark])?;
    }
    let held = if states { x.mark } else { held };
    Ok((first, (held, whole_answer(r, &[&p[held..x.keep], &x.more].concat())?)))
}

/// What a next turn on the workers has other than the whole model's, in words.
fn turned_apart(want: &Turned, got: &Turned) -> Option<String> {
    if want.0 != got.0 {
        return Some(format!("it goes on after {} tokens, the whole model after {}", got.0, want.0));
    }
    let i = want.1.iter().zip(&got.1).position(|(a, b)| a != b)?;
    let ((a, x), (b, y)) = (want.1[i], got.1[i]);
    Some(format!("token {i}: {b} (logit {}), where the whole model gave {a} ({})", f32::from_bits(y), f32::from_bits(x)))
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
    // (a session to go on from: one that is not open, and more or fewer tokens than it holds; it is as it was after each)
    for (session, keep, words) in [("s0-0", 1, "session"), (a.on[0].as_str(), 0, "keep 0"), (a.on[0].as_str(), a.at + 1, "the session holds")] {
        let from = obj(vec![("session", text(session)), ("keep", num(keep))]);
        let r = w.call_raw("begin_session", vec![("instance", text(&w.instance.clone())), ("from", from)], vec![])?;
        let e = get_str(&r.head, "error").unwrap_or("");
        if get_bool(&r.head, "ok") != Some(false) || !e.contains(words) {
            return err(format!("a session that is not to go on ({words}): {}", json::to_compact(&r.head)));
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
    if a.flag("plant").is_some_and(|p| !["swapped", "another", "window", "early", "late"].contains(&p)) {
        return err(
            "--plant: swapped (two sessions' caches in a step), another (a conversation goes on in another's place), window (one goes on where its window is given up), early or late (states copied a chunk off their mark)",
        );
    }
    let (dir, layout) = resolve(a.need(1, "MODEL[:level]")?)?;
    let np = a.num("prompt", 256usize)?.max(n);
    let chunk = a.num("chunk", METAL_CHUNK)?.max(1);
    let lengths: Vec<usize> = (0..n).map(|i| np - i * np / (2 * n)).collect();
    // (a chunk of a prompt between two steps: the first session is still answering when the last prompt is read, so there are steps of all the sessions)
    let new = a.num("new", 32usize)?.max(lengths.iter().map(|l| l.div_ceil(chunk)).sum::<usize>() * 5 / 4 + 8);
    // (each conversation's next turn: at its end, or from inside its answer; the first's new tokens are more than a chunk)
    let more = |i: usize| if i == 0 { chunk + 5 } else { 3 + 2 * i };
    let ctx = a.num("ctx", (np + new + more(0) + NEXT_NEW + 16).div_ceil(16) * 16)?;
    let model = Model::load(&dir, ctx, experts_ram(a)?.map(|r| r.0))?;
    let (nl, vocab) = (model.layers, model.desc.vocab);
    let bounds = stage_bounds(&cuts_of(a, nl)?, nl);
    let o = Opts { ctx, chunk, part: 0, graph: !a.has("no-graph"), device: a.num("device", 0i32)?, layout };
    // (each session's prompt of a length of its own, from another place of the same random tokens; the last is drawn by a request's sampler)
    let all = crate::report::random_prompt(np + 7 * n + chunk + 5, vocab);
    let prompts: Vec<(Vec<u32>, Option<&'static Draw>)> =
        (0..n).map(|i| (all[7 * i..7 * i + lengths[i]].to_vec(), (i + 1 == n).then_some(&SAMPLED[0]))).collect();
    // (the one that goes back twice asks the second time for a place more than a pass and a block before the end it had first: a short window there is given up, whatever
    // the conversation has become since)
    let end = |i: usize| lengths[i] + new - 1;
    let few = |i: usize| all.iter().skip(i).take(5).copied().collect::<Vec<u32>>();
    let next: Vec<Next> = (0..n)
        .map(|i| {
            let (before, keep) = match i {
                EARLY => (None, lengths[i] / 4),
                TWICE if chunk >= 48 => (Some((end(i).saturating_sub(40).max(1), few(i))), end(i).saturating_sub(chunk + 16).max(1)),
                _ if i % 2 == 0 => (None, end(i)),
                _ => (None, lengths[i] + new / 2),
            };
            Next { before, keep, more: all.iter().rev().skip(i).take(more(i)).copied().collect() }
        })
        .collect();
    // (the prompts that part from these: a few tokens after the mark. Too short a prompt has no place for one)
    let parts: Vec<Parts> = (0..n)
        .map(|i| (lengths[i].saturating_sub(16) / 16 * 16, i))
        .map(|(mark, i)| Parts { mark, keep: mark + 5, more: next[i].more.clone() })
        .take_while(|x| x.mark > 0)
        .collect();
    let states = !model.desc.states.is_empty();
    let asked: Vec<&[u32]> = prompts.iter().map(|p| &p.0[..]).collect();
    println!(
        "rangecheck, steps of {n} sessions: {} at {}, layers {bounds:?}, prompts of {:?} tokens, {new} tokens each, ctx {ctx}, passes of {} tokens",
        dir.display(),
        level_name(&dir, layout)?,
        prompts.iter().map(|p| p.0.len()).collect::<Vec<_>>(),
        o.chunk
    );
    // the whole model in this process, a prompt at a time (a Mac's rounds the boundary where its whole model does not: its sessions' own passes are the reference there)
    let (mut whole, mut turns, mut chunks, mut twice) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if !METAL {
        let mut r = Run::new(nl, model.eos.clone(), &[], &[o.device], &o, model.make.clone())?;
        for ((p, _), x) in prompts.iter().zip(&next).filter(|(p, _)| p.1.is_none()) {
            let (toks, lg, _, _) = greedy(&mut r, p, new)?;
            let logits: Vec<u32> = toks.iter().zip(&lg).map(|(&t, l)| l[t as usize].to_bits()).collect();
            whole.push((toks, logits));
            turns.push(whole_next(&mut r, x)?);
        }
        // (the control of the next turns: the first conversation and its next turn a second time)
        greedy(&mut r, &prompts[0].0, new)?;
        turns.push(whole_next(&mut r, &next[0])?);
        // (the prompts that part from these, the first a second time: their control)
        for (p, x) in asked.iter().zip(&parts).chain(asked.iter().zip(&parts).take(1)) {
            twice.push(whole_parted(&mut r, p, x, states)?);
        }
        // (a prompt's rows take a prompt's kernels however few they are, not those of as many rows that decode: 17 to 64 rows are where a GPU may have others for the two)
        for rows in [24, 64].into_iter().filter(|&rows| rows <= o.chunk.min(np)) {
            let (toks, lg, _, _) = greedy(&mut r, &all[..rows], NEXT_NEW)?;
            chunks.push((rows, toks.iter().zip(&lg).map(|(&t, l)| (t, l[t as usize].to_bits())).collect::<Vec<_>>()));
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
    let mut ws = ready(&exe, &dir, &bounds, &o, n, &ram, a.flag("plant"))?;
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

    for (rows, want) in chunks {
        let mut r = Row::new(&all[..rows], None, begin_all(&mut ws)?);
        while r.passes.len() < want.len() {
            alone(&mut ws, &mut r, o.chunk)?;
        }
        end_all(&mut ws, &r.on)?;
        let got = r.passes.iter().map(|p| (p.token, p.logit)).collect();
        let d = turned_apart(&(0, want), &(0, got));
        say(
            d.is_none(),
            format!("a prompt of {rows} tokens in one chunk: {}", d.unwrap_or("its answer's tokens and logits the whole model's, to the bit".into())),
        );
    }

    // all at once
    let mut ran = all_at_once(&mut ws, &prompts, o.chunk, new)?;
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
    // each conversation's next turn, all at once
    let got = next_turns(&mut ws, &mut ran.rows, &next, o.chunk)?;
    if let Some(again) = turns.pop() {
        say(
            again == turns[0],
            format!("the control: the whole model's next turn a second time: {}", turned_apart(&turns[0], &again).unwrap_or("the same bits".into())),
        );
    }
    for (i, (want, got)) in turns.iter().zip(&got).enumerate() {
        let d = turned_apart(want, got);
        let to = format!("{NEXT_NEW} tokens and their logits the whole model's that went on so, to the bit");
        let twice = next[i].before.as_ref().map_or(String::new(), |b| format!(", and back to {} and {} more since", b.0, b.1.len()));
        say(d.is_none(), format!("conversation {i} goes on after {} of {} tokens{twice}: {}", got.0, end(i), d.unwrap_or(to)));
    }
    // (a run in which none went on would have proved nothing)
    let on = got.iter().zip(&next).filter(|(g, x)| g.0 == x.keep).count();
    say(on >= n.div_ceil(2), format!("{on} of {n} conversations went on where they were asked to, those at their end among them"));
    for r in &ran.rows {
        end_all(&mut ws, &r.on)?;
    }
    // the prompts that part from the ones before them, all at once
    if let Some(second) = twice.pop() {
        say(
            second == twice[0],
            format!(
                "the control: the whole model's answers to a prompt and to the one that parts from it a second time: {}",
                turned_apart(&twice[0].1, &second.1).unwrap_or("the same bits".into())
            ),
        );
        let got = parted(&mut ws, &asked[..parts.len()], &parts, o.chunk)?;
        for (i, (want, got)) in twice.iter().zip(&got).enumerate() {
            let d = turned_apart(&(0, want.0.clone()), &(0, got.0.clone())).map(|d| format!("its first answer: {d}")).or(turned_apart(&want.1, &got.1));
            let to = format!("{NEXT_NEW} tokens and their logits the whole model's that read the same, to the bit");
            say(d.is_none(), format!("prompt {i}'s next, which parts from it after token {}, goes on after {}: {}", parts[i].keep, got.1 .0, d.unwrap_or(to)));
        }
        // (the prompt's pass ends once more at the mark: whether that alone moves its answer)
        let cut = whole.iter().zip(&twice).filter(|((t, l), x)| t.iter().copied().zip(l.iter().copied()).take(NEXT_NEW).eq(x.0.iter().copied())).count();
        println!("a prompt read with a mark in it: {cut} of {} answers have the tokens and logits of the prompt read without", whole.len().min(twice.len()));
    }
    refusals(&mut ws, &prompts[0].0, o.chunk)?;
    gone(ws)?;

    // the same with a mistake in the workers' steps: it has to show (a stage that runs its rows one at a time has no step to plant it in)
    if passes == 1 && !METAL {
        let mut ws = ready(&exe, &dir, &bounds, &o, n, &ram, Some("swapped"))?;
        let bad = all_at_once(&mut ws, &prompts, o.chunk, new)?;
        let off = bad.rows.iter().zip(&own).filter(|(r, w)| apart(w, &r.passes).is_some()).count();
        say(off > 0, format!("a planted mistake, two sessions' caches swapped in a step: {off} of {n} sessions are not their own passes'"));
        gone(ws)?;
    }
    if !METAL {
        let mut ws = ready(&exe, &dir, &bounds, &o, n, &ram, Some("another"))?;
        let mut bad = all_at_once(&mut ws, &prompts, o.chunk, new)?;
        let got = next_turns(&mut ws, &mut bad.rows, &next, o.chunk)?;
        let off = turns.iter().zip(&got).filter(|(w, g)| turned_apart(w, g).is_some()).count();
        say(off > 0, format!("a planted mistake, conversations that go on in another's place: {off} of {} are not the whole model's", turns.len()));
        gone(ws)?;
    }
    // (where the whole model goes back within an answer and not to the early place: a window there is given up; one with recurrent states goes back to neither)
    if turns.get(EARLY).is_some_and(|t| t.0 == 0 && turns[1].0 > 0) && got[EARLY].0 == 0 {
        let mut ws = ready(&exe, &dir, &bounds, &o, n, &ram, Some("window"))?;
        let mut bad = all_at_once(&mut ws, &prompts, o.chunk, new)?;
        let got = next_turns(&mut ws, &mut bad.rows, &next, o.chunk)?;
        let d = turned_apart(&turns[EARLY], &got[EARLY]);
        say(d.is_some(), format!("a planted mistake, a conversation that goes on where its window is given up: {}", d.unwrap_or("not seen".into())));
        gone(ws)?;
    }
    // (a model without recurrent states has none to copy at the wrong place)
    for planted in ["early", "late"].into_iter().filter(|_| states && !twice.is_empty()) {
        let mut ws = ready(&exe, &dir, &bounds, &o, n, &ram, Some(planted))?;
        let got = parted(&mut ws, &asked[..parts.len()], &parts, o.chunk)?;
        let off = twice.iter().zip(&got).filter(|(w, g)| turned_apart(&w.1, &g.1).is_some()).count();
        say(
            off == twice.len(),
            format!(
                "a planted mistake, states copied a chunk too {planted}: {off} of {} prompts that part after it are not answered as the whole model does",
                twice.len()
            ),
        );
        gone(ws)?;
    }
    if failed > 0 {
        return err(format!("{failed} of the checks failed"));
    }
    println!("all checks passed");
    Ok(())
}

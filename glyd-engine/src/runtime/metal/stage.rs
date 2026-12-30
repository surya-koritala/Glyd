//! A range worker's stage on the Apple GPU (M5a, #200): `glyd-engine rangeworker` on a Mac holds its layers as a `MetalModel` cut to them (`model::Cut`)
//! and answers `glyd-range/1` with it. The boundary is one bf16 tensor, the residual [rows, hidden] with every add made; the last stage's head gives the
//! greedy token of each of its last rows (argmax of the f32 logits) and the logits as bf16 words where asked; where a chunk asks for sampling, glyd serve's
//! sampler draws the last row's token on the host from its f32 logits (`Sampler::sample`, the token a GPU's view of the row gives seed for seed). A stage
//! holds a slot a session (`--sessions`), each its own keys and values. Not on Metal yet, refused in words before a chunk runs: verify chunks and their
//! rewind.
use super::gpu::Gpu;
use super::model::{Cut, MetalModel, StageIn, StageOut, Weights, HEAD_ROWS};
use crate::dynamic::range::{StageEngine, StageRow};
use crate::dynamic::Slot;
use crate::ffi::{err, Error, Result};
use crate::runtime::config::ModelConfig;
use crate::weights::Layout;
use glyd_gpu::json::Value;
use std::path::Path;
use std::sync::Arc;

pub struct MetalStage {
    m: MetalModel,
    /// The session's slot the next chunk runs on (`select`).
    slot: usize,
    /// The last chunk's head: the logits of its last rows (the last stage's).
    head: Vec<Vec<f32>>,
}

impl MetalStage {
    /// Layers `st.layers` of the model in `dir` on the Apple GPU for `sessions` sessions of up to `ctx` tokens, passes of up to `chunk` tokens: a save's
    /// packs where `dir` is a save (glyd.json), else the release's own tensors (the lossless level, as `glyd run` holds it on Metal). A release packed at a
    /// lossy level as it loads is refused in words (save it at that level first).
    pub fn load(dir: &Path, layout: Option<Layout>, st: crate::dynamic::Stage, ctx: usize, chunk: usize, sessions: usize) -> Result<MetalStage> {
        let weights = match (dir.join("glyd.json").exists(), layout) {
            (true, _) => Weights::Saved,
            // (penguin's layouts are lossless: on the Apple GPU the release's own tensors, as stored; `glyd cluster` names penguin's layout)
            (false, None | Some(Layout::Tiered | Layout::Compact | Layout::Twelve)) => Weights::Release,
            (false, Some(l)) => {
                return err(format!(
                    "{}: packed at {} as it loads: the Metal backend runs a release's own tensors or a save's packs (save it at that level first)",
                    dir.display(),
                    l.name()
                ))
            }
        };
        let c = ModelConfig::load(dir)?;
        let gpu = Arc::new(Gpu::open()?);
        // (a development build's check of a lost device through the program: every pass waited for at most this many microseconds; never in a release)
        #[cfg(feature = "dev")]
        if let Some(us) = std::env::var("GLYD_METAL_PASS_DEADLINE_US").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            gpu.set_deadline(std::time::Duration::from_micros(us));
        }
        let (mut m, _) = MetalModel::load_cut(gpu, dir, &c, ctx, weights, Some(st.layers))?;
        if m.cut != (Cut { layers: st.layers, first: st.first, last: st.last }) {
            return err(format!("layers {}..{}: the Metal backend counts the model's layers otherwise ({:?})", st.layers.0, st.layers.1, m.cut));
        }
        // (a chunk longer than a pass of these layers at this context (`MetalModel::chunk_tokens`, sized under the GPU's deadline) runs as several
        // passes, `stage_rows`; the head's rows are one pass's)
        if chunk > super::model::CHUNK || m.chunk_tokens() < HEAD_ROWS.min(chunk) {
            return err(format!(
                "--chunk {chunk}: a chunk on this Apple GPU is at most {} tokens, and a pass of these layers at {ctx} positions is sized to {} (a shorter --ctx)",
                super::model::CHUNK,
                m.chunk_tokens()
            ));
        }
        m.set_users(sessions)?;
        // (each session's keys and values made at prepare, as the allocation says them: a session's share is `session_bytes`)
        m.make_all_caches()?;
        Ok(MetalStage { m, slot: 0, head: Vec::new() })
    }
}

impl StageEngine for MetalStage {
    fn boundary(&self) -> Vec<(Slot, usize)> {
        vec![(Slot::X, self.m.desc.hidden)]
    }

    fn describe(&self) -> String {
        let (a, b) = self.m.cut.layers;
        format!(
            "layers {a}..{b} on the {} (Metal): {} of weights, a pass of up to {} tokens",
            super::probe().map_or("Apple GPU".to_string(), |g| g.name),
            crate::ui::gib(self.m.weights_bytes() as u64),
            self.m.chunk_tokens()
        )
    }

    fn layer_costs(&self) -> (Vec<(usize, usize, usize)>, usize, usize, usize) {
        let (layers, embed, head) = self.m.layer_costs();
        (layers, embed, head, 0)
    }

    fn state_bytes(&self) -> usize {
        self.m.slot_bytes().1 as usize
    }

    fn allocated(&self) -> Vec<(&'static str, Value)> {
        let g = super::probe();
        let (weights, (kv, states)) = (self.m.weights_bytes() as u64, self.m.cache_bytes());
        // (the process's bytes on the GPU, Metal's count: the rest beyond the weights, the keys and values and the states is the scratch; the parts sum to the whole)
        let scratch = g.as_ref().map_or(0, |g| g.allocated).saturating_sub(weights + kv + states);
        let engine = weights + kv + states + scratch;
        // (the GPU's room as an NVIDIA member's is said: its memory in all the working set, free what a stage may take of the computer's available memory)
        let avail = crate::os::meminfo()
            .unwrap_or_default()
            .lines()
            .find_map(|l| l.strip_prefix("MemAvailable:")?.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            .map(|k| k * 1024);
        let n = |x: u64| Value::Number(x.to_string());
        let o = |v: Vec<(&str, Value)>| Value::Object(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        vec![
            ("weights_bytes", n(weights)),
            ("kv_bytes", n(kv)),
            ("state_bytes", n(states)),
            ("scratch_bytes", n(scratch)),
            ("engine_bytes", n(engine)),
            ("peak_bytes", n(engine)),
            (
                "device",
                o(vec![
                    ("backend", Value::from("metal")),
                    ("name", g.as_ref().map_or(Value::Null, |g| Value::from(g.name.as_str()))),
                    ("unified_memory", Value::Bool(g.as_ref().is_some_and(|g| g.unified))),
                    ("total_bytes", g.as_ref().map_or(Value::Null, |g| n(g.working_set))),
                    ("free_bytes", g.as_ref().zip(avail).map_or(Value::Null, |(g, a)| n(super::budget(g, a)))),
                ]),
            ),
        ]
    }

    fn select(&mut self, i: usize) -> Result<()> {
        match i < self.m.users() {
            true => {
                self.slot = i;
                Ok(())
            }
            false => err(format!("sequence {i} of {}", self.m.users())),
        }
    }

    fn reset(&mut self) -> Result<()> {
        self.head.clear();
        self.m.reset(self.slot)
    }

    fn session_bytes(&self) -> (u64, u64) {
        self.m.slot_bytes()
    }

    fn capacity(&self) -> usize {
        self.m.context()
    }

    fn verified(&self) -> Option<(usize, usize)> {
        None
    }

    fn rewind(&mut self, _keep: usize) -> Result<()> {
        err("keep_previous: no verify chunks on the Metal backend yet")
    }

    /// (every layer's keys and values are the whole context's, and no layer has a state: any place before the end is as good as the end)
    fn resume(&mut self, keep: usize) -> Result<usize> {
        self.head.clear();
        self.m.back_to(self.slot, keep)?;
        Ok(keep)
    }

    /// Nothing to copy: a Mac's stage has keys and values alone, and goes back to any place among them.
    fn mark(&mut self, _named: usize) -> Result<()> {
        Ok(())
    }

    fn verify_rows(&mut self, _tokens: &[u32], _at: usize, _io: &mut Vec<u16>, _head: usize) -> Result<()> {
        err("verify: not on the Metal backend yet")
    }

    fn stage_rows(&mut self, tokens: &[u32], at: usize, io: &mut Vec<u16>, head: usize) -> Result<()> {
        let d = self.m.desc.hidden;
        let t = if self.m.cut.first { tokens.len() } else { io.len() / d.max(1) };
        // (the last stage runs its head on at least its last row; `head` 0 asks for none, whose logits are then not kept)
        let h = head.clamp(1, HEAD_ROWS);
        // (passes of at most `chunk_tokens` tokens, the last of at least the head's rows: a pass is sized under the GPU's deadline at the context's end)
        let most = self.m.chunk_tokens().max(1);
        if h > most {
            return err(format!("the head's {h} rows, where a pass of these layers is {most} tokens"));
        }
        let mut cuts: Vec<usize> = (0..t).step_by(most).chain([t]).collect();
        if let [.., a, b] = cuts[..] {
            if b - a < h && b >= h {
                let n = cuts.len();
                cuts[n - 2] = b - h;
            }
        }
        cuts.dedup();
        self.head.clear();
        let mut rows: Vec<u16> = Vec::new();
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let input = match self.m.cut.first {
                true => StageIn::Tokens(&tokens[a..b]),
                false => StageIn::Rows(&io[a * d..b * d]),
            };
            match self.m.stage(self.slot, input, at + a, h.min(b - a)) {
                Ok(StageOut::Rows(r)) => rows.extend(r),
                Ok(StageOut::Logits(l)) if head > 0 && b == t => self.head = l,
                Ok(StageOut::Logits(_)) => {}
                Err(e) => {
                    // (a later pass refused after earlier ones ran: the slot put back where the chunk began, as the worker's session still is, so a retry
                    // at that position runs (#1311); a lost pass leaves the model unusable and the worker ends)
                    if a > 0 {
                        self.m.back_to(self.slot, at)?;
                    }
                    self.head.clear();
                    return Err(e);
                }
            }
        }
        if !self.m.cut.last {
            *io = rows;
        }
        Ok(())
    }

    fn step_most(&self) -> usize {
        self.m.users().min(self.m.chunk_tokens()).clamp(1, crate::dynamic::EXACT_ROWS)
    }

    fn stage_step(&mut self, rows: &[StageRow], io: &mut Vec<u16>) -> Result<()> {
        let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let at: Vec<(usize, usize)> = rows.iter().map(|r| (r.seq, r.at)).collect();
        self.head.clear();
        let input = if self.m.cut.first { StageIn::Tokens(&tokens) } else { StageIn::Rows(io) };
        match self.m.stage_step(&at, input)? {
            StageOut::Rows(r) => *io = r,
            StageOut::Logits(l) => self.head = l,
        }
        Ok(())
    }

    fn head_out(&self, rows: usize, whole: bool) -> Result<crate::dynamic::HeadOut> {
        if rows == 0 || rows > self.head.len() {
            return err(format!("the head's {rows} rows, where the last chunk's head ran on {}", self.head.len()));
        }
        let take = &self.head[self.head.len() - rows..];
        let picks = take
            .iter()
            .map(|l| {
                let s = crate::runtime::cpu::largest(l);
                (s.token, s.logit)
            })
            .collect();
        let w = if whole { take.iter().flatten().copied().collect() } else { Vec::new() };
        Ok((picks, w))
    }

    fn draw(&mut self, row: usize, sm: &mut crate::sampler::Sampler) -> Result<(u32, f32)> {
        let l = self.head.get(row).ok_or_else(|| Error(format!("row {row} of the head's {}", self.head.len())))?;
        // (the row read and drawn on the host by serve's sampler, as one GPU's scheduler draws where it reads a row: `sched::draw_row`)
        crate::sampler::DRAWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let t = sm.sample(l);
        let logit = l.get(t as usize).copied().ok_or_else(|| Error(format!("the sampler drew token {t} of a row of {}", l.len())))?;
        Ok((t, logit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::metal::model::tests::{config, tensors};
    use crate::runtime::reference::testing::rel;

    /// The worker's limits are the Metal backend's (range.rs cannot name this module off a Mac).
    #[test]
    fn the_workers_metal_limits_are_the_backends() {
        assert_eq!(crate::dynamic::range::METAL_CHUNK, super::super::model::CHUNK);
        assert_eq!(crate::dynamic::range::METAL_HEAD_ROWS, HEAD_ROWS);
    }

    /// A random Granite of three layers saved as a release in a folder of `name`'s own.
    fn release(name: &str) -> std::path::PathBuf {
        let cfg = config(false);
        let d = crate::runtime::describe::describe(&cfg).unwrap();
        let t = tensors(&d, 704);
        let dir = std::env::temp_dir().join(format!("glyd-metal-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let mut names: Vec<&String> = t.keys().collect();
        names.sort();
        let bytes: Vec<(String, Vec<u64>, Vec<u8>)> = names
            .iter()
            .map(|n| {
                let (shape, v) = &t[*n];
                (n.to_string(), shape.iter().map(|&x| x as u64).collect(), v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect())
            })
            .collect();
        let list: Vec<(&str, &str, Vec<u64>, &[u8])> = bytes.iter().map(|(n, s, b)| (n.as_str(), "BF16", s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &list).unwrap();
        dir
    }

    /// A random Granite saved as a release and cut in two worker stages (`MetalStage::load`): the first hands one bf16 boundary row a token of the
    /// hidden width; the last gives its head's greedy token of each of its last rows and their logits as bf16 words; sampling, verify and rewind are
    /// refused in words; a lossy level packed at load is refused.
    #[test]
    fn a_workers_stage_on_metal_hands_on_its_boundary_and_head() {
        let dir = release("worker");
        let st = |a, b| crate::dynamic::Stage { layers: (a, b), first: a == 0, last: b == 3 };
        let mut s0 = MetalStage::load(&dir, None, st(0, 1), 256, 16, 1).unwrap();
        let mut s1 = MetalStage::load(&dir, None, st(1, 3), 256, 16, 1).unwrap();
        let refused = MetalStage::load(&dir, Some(Layout::Int6), st(0, 1), 256, 16, 1).err().map(|e| e.msg).unwrap_or_default();
        let too_long = MetalStage::load(&dir, None, st(0, 1), 256, 1024, 1).err().map(|e| e.msg).unwrap_or_default();
        // (a chunk longer than a pass of the stage runs as several passes, the last of at least the head's rows: the boundary and the head's logits are
        // one pass's, but for the rounding of sums, which a product of eight tokens adds in another order than one of a few)
        let (mut a0, mut a1) = (MetalStage::load(&dir, None, st(0, 1), 256, 16, 1).unwrap(), MetalStage::load(&dir, None, st(1, 3), 256, 16, 1).unwrap());
        let (mut b0, mut b1) = (MetalStage::load(&dir, None, st(0, 1), 256, 16, 1).unwrap(), MetalStage::load(&dir, None, st(1, 3), 256, 16, 1).unwrap());
        b0.m.set_chunk(3);
        b1.m.set_chunk(4);
        let toks: Vec<u32> = (0..11).map(|i| (i * 37 + 5) % 512).collect();
        let (mut ia, mut ib) = (Vec::new(), Vec::new());
        a0.stage_rows(&toks, 0, &mut ia, 0).unwrap();
        b0.stage_rows(&toks, 0, &mut ib, 0).unwrap();
        let near = |a: &[u16], b: &[u16]| {
            let v = |x: &[u16]| x.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>();
            rel(&v(a), &v(b))
        };
        assert!(near(&ib, &ia) <= 5e-3, "the boundary in passes of 3 is off by {:.2e}", near(&ib, &ia));
        a1.stage_rows(&[], 0, &mut ia, 3).unwrap();
        b1.stage_rows(&[], 0, &mut ib, 3).unwrap();
        let all = |e: &MetalStage| e.head.iter().flatten().copied().collect::<Vec<f32>>();
        assert_eq!(b1.head.len(), 3, "the last pass of 3 rows at least");
        assert!(rel(&all(&b1), &all(&a1)) <= 1e-2, "the head in passes of 4 is off by {:.2e}", rel(&all(&b1), &all(&a1)));
        // (a later pass refused after the first ran, a token past the vocabulary in the second pass of 3: the slot is put back where the chunk began, so
        // the chunk at that position runs again, and gives what it gives on a stage that never saw the refused one (#1311))
        let (mut c0, mut d0) = (MetalStage::load(&dir, None, st(0, 1), 256, 16, 1).unwrap(), MetalStage::load(&dir, None, st(0, 1), 256, 16, 1).unwrap());
        c0.m.set_chunk(3);
        d0.m.set_chunk(3);
        let (mut ic, mut id) = (Vec::new(), Vec::new());
        let e = c0.stage_rows(&[1, 2, 3, 4, 600, 6], 0, &mut ic, 0).unwrap_err();
        assert!(e.msg.contains("600"), "{}", e.msg);
        assert_eq!(c0.m.held_at(0), 0, "the slot put back where the chunk began");
        c0.stage_rows(&[1, 2, 3, 4, 5, 6], 0, &mut ic, 0).unwrap();
        d0.stage_rows(&[1, 2, 3, 4, 5, 6], 0, &mut id, 0).unwrap();
        assert_eq!((c0.m.held_at(0), &ic), (6, &id), "the retry is the chunk as if the refused one never ran");
        // (and on: one more token each)
        a0.stage_rows(&[7], 11, &mut ia, 0).unwrap();
        b0.stage_rows(&[7], 11, &mut ib, 0).unwrap();
        a1.stage_rows(&[], 11, &mut ia, 1).unwrap();
        b1.stage_rows(&[], 11, &mut ib, 1).unwrap();
        assert!(rel(&all(&b1), &all(&a1)) <= 1e-2);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(refused.contains("save it at that level first"), "{refused}");
        assert!(too_long.contains("--chunk 1024"), "{too_long}");
        assert_eq!(s0.boundary(), vec![(Slot::X, 256)]);
        // (prepare's allocation holds every session's keys and values; a session's share is begin_session's)
        let kv = |e: &MetalStage| e.allocated().iter().find(|x| x.0 == "kv_bytes").map(|x| glyd_gpu::json::to_compact(&x.1)).unwrap_or_default();
        assert_eq!(kv(&s1), s1.session_bytes().0.to_string());
        assert!(s1.session_bytes().0 > 0);
        let mut io = Vec::new();
        s0.stage_rows(&[3, 4, 5, 6], 0, &mut io, 0).unwrap();
        assert_eq!(io.len(), 4 * 256);
        s1.stage_rows(&[], 0, &mut io, 3).unwrap();
        let (picks, w) = s1.head_out(3, true).unwrap();
        assert_eq!((picks.len(), w.len()), (3, 3 * 512));
        // (each pick the largest of its row's logits, which come as the floats they are)
        for (r, &(tok, logit)) in picks.iter().enumerate() {
            let row = &w[r * 512..(r + 1) * 512];
            assert_eq!(logit, row[tok as usize], "row {r}");
            assert!(row.iter().all(|&v| v <= row[tok as usize]), "row {r}");
        }
        assert!(s1.head_out(4, false).is_err());
        // (a draw is serve's sampler's on the row: greedy at temperature 0, else `Sampler::sample`'s token for the seed, and that token's logit)
        let row_of = |r: usize| -> Vec<f32> { w[r * 512..(r + 1) * 512].to_vec() };
        let greedy = crate::sampler::Params { temperature: 0.0, ..crate::sampler::Params::default() };
        let (t, l) = s1.draw(2, &mut crate::sampler::Sampler::new(greedy, &[])).unwrap();
        assert_eq!((t, l), picks[2]);
        let warm = crate::sampler::Params { temperature: 0.9, top_p: 0.95, seed: 7, ..crate::sampler::Params::default() };
        let mut drawn = Vec::new();
        for step in 0..6 {
            let mut sm = crate::sampler::Sampler::new(warm.clone(), &[]);
            sm.skip(step);
            let (t, l) = s1.draw(2, &mut sm).unwrap();
            let mut want = crate::sampler::Sampler::new(warm.clone(), &[]);
            want.skip(step);
            assert_eq!(t, want.sample(&s1.head[2]), "step {step}");
            assert_eq!(l.to_bits(), s1.head[2][t as usize].to_bits());
            assert_eq!(l, row_of(2)[t as usize]);
            drawn.push(t);
        }
        assert!(drawn.iter().any(|&t| t != picks[2].0), "a warm draw is not always the greedy token: {drawn:?}");
        assert!(s1.draw(3, &mut crate::sampler::Sampler::new(warm, &[])).is_err());
        assert!(s1.verify_rows(&[1], 4, &mut io, 1).unwrap_err().msg.contains("Metal backend"));
        assert!(s1.rewind(1).unwrap_err().msg.contains("Metal backend"));
        assert_eq!(s1.verified(), None);
        // (a new session: position 0 again)
        s0.reset().unwrap();
        s0.stage_rows(&[3], 0, &mut io, 0).unwrap();
        assert_eq!(io.len(), 256);
    }

    /// A step of three sessions' tokens on two worker stages (`stage_step`): each row's boundary and logits are, to the bit, those of its session's own pass
    /// of the token (`stage_rows`), whatever the rows' order in the step and the sessions' lengths; a row at a position its session is not at is refused.
    #[test]
    fn a_step_of_several_sessions_on_metal_is_each_ones_own_pass() {
        let dir = release("steps");
        let st = |a, b| crate::dynamic::Stage { layers: (a, b), first: a == 0, last: b == 3 };
        let load = |a, b| MetalStage::load(&dir, None, st(a, b), 256, 16, 3).unwrap();
        let (mut s0, mut s1) = (load(0, 1), load(1, 3));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((s0.step_most(), s1.step_most()), (3, 3));
        let prompts: Vec<Vec<u32>> = [5usize, 11, 2].iter().map(|&n| (0..n as u32).map(|i| (i * 37 + 5 * n as u32) % 512).collect()).collect();
        // (each session's prompt, a chunk by itself)
        let begin = |s0: &mut MetalStage, s1: &mut MetalStage| {
            for (i, p) in prompts.iter().enumerate() {
                let mut io = Vec::new();
                for s in [&mut *s0, &mut *s1] {
                    s.select(i).unwrap();
                    s.reset().unwrap();
                }
                s0.stage_rows(p, 0, &mut io, 0).unwrap();
                s1.stage_rows(&[], 0, &mut io, 1).unwrap();
            }
        };
        let bits = |l: &[f32]| l.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let token = |i: usize, step: usize| ((i * 91 + step * 17 + 3) % 512) as u32;
        let steps = 4;
        begin(&mut s0, &mut s1);
        let mut own = vec![Vec::new(); 3];
        for (i, p) in prompts.iter().enumerate() {
            s0.select(i).unwrap();
            s1.select(i).unwrap();
            for step in 0..steps {
                let mut io = Vec::new();
                s0.stage_rows(&[token(i, step)], p.len() + step, &mut io, 0).unwrap();
                let handed = io.clone();
                s1.stage_rows(&[], p.len() + step, &mut io, 1).unwrap();
                own[i].push((handed, bits(&s1.head[0])));
            }
        }
        begin(&mut s0, &mut s1);
        for step in 0..steps {
            let rows: Vec<StageRow> = (0..3).map(|j| (j + step) % 3).map(|i| StageRow { seq: i, token: token(i, step), at: prompts[i].len() + step }).collect();
            let mut io = Vec::new();
            s0.stage_step(&rows, &mut io).unwrap();
            let handed = io.clone();
            s1.stage_step(&rows, &mut io).unwrap();
            for (j, r) in rows.iter().enumerate() {
                let (want, logits) = &own[r.seq][step];
                assert!(handed[j * 256..(j + 1) * 256] == want[..], "step {step}: session {}'s boundary", r.seq);
                assert!(bits(&s1.head[j]) == *logits, "step {step}: session {}'s logits", r.seq);
            }
        }
        // (the same step again: every session is past it, and stays where it is)
        let rows: Vec<StageRow> = (0..3).map(|i| StageRow { seq: i, token: 1, at: prompts[i].len() + steps - 1 }).collect();
        assert!(s0.stage_step(&rows, &mut Vec::new()).unwrap_err().msg.contains("position"));
        assert_eq!((0..3).map(|i| s0.m.held_at(i)).collect::<Vec<_>>(), prompts.iter().map(|p| p.len() + steps).collect::<Vec<_>>());
    }
}

//! A range worker's stage on the Apple GPU (M5a, #200): `glyd-engine rangeworker` on a Mac holds its layers as a `MetalModel` cut to them (`model::Cut`)
//! and answers `glyd-range/1` with it. The boundary is one bf16 tensor, the residual [rows, hidden] with every add made; the last stage's head gives the
//! greedy token of each of its last rows (argmax of the f32 logits) and the logits as bf16 words where asked. Not on Metal yet, refused in words before a
//! chunk runs: sampling, verify chunks and their rewind.
use super::gpu::Gpu;
use super::model::{Cut, MetalModel, StageIn, StageOut, Weights, HEAD_ROWS};
use crate::dynamic::range::StageEngine;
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
            (false, None) => Weights::Release,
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
        if m.chunk_tokens() < chunk {
            return err(format!(
                "--chunk {chunk}: a pass of these layers on this Apple GPU is sized to {} tokens at {ctx} positions (a shorter --chunk or --ctx)",
                m.chunk_tokens()
            ));
        }
        m.set_users(sessions);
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
        (layers.into_iter().map(|(w, kv)| (w, kv, 0)).collect(), embed, head, 0)
    }

    fn state_bytes(&self) -> usize {
        0
    }

    fn allocated(&self) -> Vec<(&'static str, Value)> {
        let g = super::probe();
        let (weights, kv) = (self.m.weights_bytes() as u64, self.m.cache_bytes());
        // (the process's bytes on the GPU, Metal's count: the rest beyond the weights and the keys and values is the scratch; the parts sum to the whole)
        let scratch = g.as_ref().map_or(0, |g| g.allocated).saturating_sub(weights + kv);
        let engine = weights + kv + scratch;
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
            ("state_bytes", n(0)),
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
        (self.m.kv_bytes_per_slot(), 0)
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

    fn verify_rows(&mut self, _tokens: &[u32], _at: usize, _io: &mut Vec<u16>, _head: usize) -> Result<()> {
        err("verify: not on the Metal backend yet")
    }

    fn stage_rows(&mut self, tokens: &[u32], at: usize, io: &mut Vec<u16>, head: usize) -> Result<()> {
        let input = match self.m.cut.first {
            true => StageIn::Tokens(tokens),
            false => StageIn::Rows(io),
        };
        // (the last stage runs its head on at least its last row; `head` 0 asks for none, whose logits are then not kept)
        let out = self.m.stage(self.slot, input, at, head.clamp(1, HEAD_ROWS))?;
        self.head.clear();
        match out {
            StageOut::Rows(r) => *io = r,
            StageOut::Logits(l) if head > 0 => self.head = l,
            StageOut::Logits(_) => {}
        }
        Ok(())
    }

    fn head_out(&self, rows: usize, words: bool) -> Result<crate::dynamic::HeadOut> {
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
        let w = match words {
            true => take.iter().flatten().map(|&v| (crate::runtime::reference::bf16(v).to_bits() >> 16) as u16).collect(),
            false => Vec::new(),
        };
        Ok((picks, w))
    }

    fn draw(&mut self, _row: usize, _sm: &mut crate::sampler::Sampler) -> Result<(u32, f32)> {
        Err(Error("sampling: not on the Metal backend yet".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::metal::model::tests::{config, tensors};

    /// The worker's limits are the Metal backend's (range.rs cannot name this module off a Mac).
    #[test]
    fn the_workers_metal_limits_are_the_backends() {
        assert_eq!(crate::dynamic::range::METAL_CHUNK, super::super::model::CHUNK);
        assert_eq!(crate::dynamic::range::METAL_HEAD_ROWS, HEAD_ROWS);
    }

    /// A random Granite saved as a release and cut in two worker stages (`MetalStage::load`): the first hands one bf16 boundary row a token of the
    /// hidden width; the last gives its head's greedy token of each of its last rows and their logits as bf16 words; sampling, verify and rewind are
    /// refused in words; a lossy level packed at load is refused.
    #[test]
    fn a_workers_stage_on_metal_hands_on_its_boundary_and_head() {
        let cfg = config(false);
        let d = crate::runtime::describe::describe(&cfg).unwrap();
        let t = tensors(&d, 704);
        let dir = std::env::temp_dir().join(format!("glyd-metal-worker-{}", std::process::id()));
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
        let st = |a, b| crate::dynamic::Stage { layers: (a, b), first: a == 0, last: b == 3 };
        let mut s0 = MetalStage::load(&dir, None, st(0, 1), 256, 16, 1).unwrap();
        let mut s1 = MetalStage::load(&dir, None, st(1, 3), 256, 16, 1).unwrap();
        let refused = MetalStage::load(&dir, Some(Layout::Int6), st(0, 1), 256, 16, 1).err().map(|e| e.msg).unwrap_or_default();
        let too_long = MetalStage::load(&dir, None, st(0, 1), 256, 1024, 1).err().map(|e| e.msg).unwrap_or_default();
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
        // (each pick the largest of its row's logits, as the words give them to within their rounding)
        for (r, &(tok, logit)) in picks.iter().enumerate() {
            let row: Vec<f32> = w[r * 512..(r + 1) * 512].iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
            assert_eq!(crate::runtime::reference::bf16(logit), row[tok as usize], "row {r}");
            assert!(row.iter().all(|&v| v <= row[tok as usize]), "row {r}");
        }
        assert!(s1.head_out(4, false).is_err());
        let mut sm = crate::sampler::Sampler::new(crate::sampler::Params::default(), &[1]);
        assert!(s1.draw(0, &mut sm).unwrap_err().msg.contains("Metal backend"));
        assert!(s1.verify_rows(&[1], 4, &mut io, 1).unwrap_err().msg.contains("Metal backend"));
        assert!(s1.rewind(1).unwrap_err().msg.contains("Metal backend"));
        assert_eq!(s1.verified(), None);
        // (a new session: position 0 again)
        s0.reset().unwrap();
        s0.stage_rows(&[3], 0, &mut io, 0).unwrap();
        assert_eq!(io.len(), 256);
    }
}

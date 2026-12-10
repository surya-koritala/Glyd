//! An audio tower of causal convolutions (`kinds::AudioDesc`, Muse Spark's) on the CPU, written for clarity: the waveform's samples through each stage's
//! patch stage and blocks, then the norm, the projection and its norm, as the description says each. Its rounding points are a bf16 reader's,
//! `Rounding::Once`: each product and the convolution (the f64 sum, the bias in f32, one rounding); each RMS norm (the square mean in f32, the row times
//! its weight, one rounding); each activation; each residual sum. `Rounding::F32`: none of them (the tower in f32 on the same weights: its noise floor).
//!
//! The tower is a list of steps (`Step`), each rows in and rows out ([rows, width], row-major): a stage's patch stage, then each of its blocks, and
//! the last step the projection; a check holds each step of an engine to `step_at` on the engine's own input.

use super::{act, bf16, matvec};
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{AudioDesc, Rounding};

/// A step of the tower: stage `s`'s patch stage, block `j` of stage `s`, or the norm, the projection and its norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    Patch(usize),
    Block(usize, usize),
    Out,
}

struct Block {
    conv: Vec<f32>,
    conv_bias: Vec<f32>,
    norm: Vec<f32>,
    up: Vec<f32>,
    up_bias: Vec<f32>,
    down: Vec<f32>,
    down_bias: Vec<f32>,
}

struct Stage {
    patch: Vec<f32>,
    patch_bias: Vec<f32>,
    patch_norm: Vec<f32>,
    blocks: Vec<Block>,
}

/// The tower's weights by its description's roles.
pub struct RefAudio {
    pub a: AudioDesc,
    stages: Vec<Stage>,
    norm: Vec<f32>,
    proj: Vec<f32>,
    proj_bias: Vec<f32>,
    post_norm: Vec<f32>,
}

/// What `RefAudio::run` gives: the rows for the text ([tokens, out]) and the rows after each step but the last, in the steps' order.
pub struct AudioRows {
    pub out: Vec<f32>,
    pub after: Vec<Vec<f32>>,
}

impl RefAudio {
    /// The tower `a` whose tensors `roles` names (a stage's roles its own, then `b{j}.`'s of its blocks), read by `src`; each at the size the kind says.
    pub fn load(a: &AudioDesc, roles: &VisionRoles, src: &dyn Fn(&str) -> Option<(Vec<usize>, Vec<f32>)>) -> Result<RefAudio> {
        let get = |stage: Option<usize>, r: &str, size: usize| -> Result<Vec<f32>> {
            let n = roles.tensor(stage, r)?;
            let (s, x) = src(n).ok_or_else(|| Error(format!("the audio tower's {n}: not in the checkpoint")))?;
            if s.iter().product::<usize>() != size || x.len() != size {
                return err(format!("the audio tower's {n}: {s:?}, where {size} values are wanted"));
            }
            Ok(x)
        };
        let mut stages = Vec::with_capacity(a.stages.len());
        let mut before = 1;
        for (s, st) in a.stages.iter().enumerate() {
            let (w, i, at) = (st.width, st.inter, Some(s));
            let blocks = (0..st.depth)
                .map(|j| {
                    let b = |r: &str, size: usize| get(at, &format!("b{j}.{r}"), size);
                    Ok(Block {
                        conv: b("conv", w * st.kernel)?,
                        conv_bias: b("conv_bias", w)?,
                        norm: b("norm", w)?,
                        up: b("up", i * w)?,
                        up_bias: b("up_bias", i)?,
                        down: b("down", w * i)?,
                        down_bias: b("down_bias", w)?,
                    })
                })
                .collect::<Result<_>>()?;
            stages.push(Stage {
                patch: get(at, "patch", w * before * st.patch)?,
                patch_bias: get(at, "patch_bias", w)?,
                patch_norm: get(at, "patch_norm", w)?,
                blocks,
            });
            before = w;
        }
        Ok(RefAudio {
            a: a.clone(),
            stages,
            norm: get(None, "norm", before)?,
            proj: get(None, "proj", a.out * before)?,
            proj_bias: get(None, "proj_bias", a.out)?,
            post_norm: get(None, "post_norm", a.out)?,
        })
    }

    /// The tower's steps in order.
    pub fn steps(&self) -> Vec<Step> {
        let mut v = Vec::new();
        for (s, st) in self.a.stages.iter().enumerate() {
            v.push(Step::Patch(s));
            v.extend((0..st.depth).map(|j| Step::Block(s, j)));
        }
        v.push(Step::Out);
        v
    }

    /// The width of the rows a step leaves.
    pub fn width_after(&self, step: Step) -> usize {
        match step {
            Step::Patch(s) | Step::Block(s, _) => self.a.stages[s].width,
            Step::Out => self.a.out,
        }
    }

    /// The waveform `samples` (bf16 values, a whole number of tokens' samples) through the tower, rounded at `r`'s points.
    pub fn run(&self, samples: &[f32], r: Rounding) -> Result<AudioRows> {
        let per = self.a.samples_per_token();
        if samples.is_empty() || samples.len() % per != 0 {
            return err(format!("{} samples, where the tower takes whole tokens of {per}", samples.len()));
        }
        let (mut x, mut after) = (samples.to_vec(), Vec::new());
        for step in self.steps() {
            x = self.step_at(step, &x, r)?;
            if step != Step::Out {
                after.push(x.clone());
            }
        }
        Ok(AudioRows { out: x, after })
    }

    /// Step `step` on the rows `x` (the rows the step before it leaves; the waveform's samples for the first), rounded at `r`'s points.
    pub fn step_at(&self, step: Step, x: &[f32], r: Rounding) -> Result<Vec<f32>> {
        let rd = |v: f32| if r == Rounding::F32 { v } else { bf16(v) };
        let eps = self.a.eps;
        // an RMS norm with a weight, rounded once
        let rms = |row: &[f32], w: &[f32]| -> Vec<f32> {
            let rs = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps).sqrt();
            row.iter().zip(w).map(|(&v, &w)| rd(v * rs * w)).collect()
        };
        let lin = |w: &[f32], b: &[f32], row: &[f32]| -> Vec<f32> { matvec(w, row.len(), row).iter().zip(b).map(|(&y, &b)| rd(y + b)).collect() };
        match step {
            Step::Patch(s) => {
                let st = &self.stages[s];
                let cols = st.patch.len() / self.a.stages[s].width;
                if x.len() % cols != 0 {
                    return err(format!("{} values for rows of {cols}", x.len()));
                }
                Ok(x.chunks(cols).flat_map(|row| rms(&lin(&st.patch, &st.patch_bias, row), &st.patch_norm)).collect())
            }
            Step::Block(s, j) => {
                let (st, b) = (&self.a.stages[s], &self.stages[s].blocks[j]);
                let (w, k) = (st.width, st.kernel);
                if x.len() % w != 0 {
                    return err(format!("{} values for rows of {w}", x.len()));
                }
                let t = x.len() / w;
                let mut out = Vec::with_capacity(x.len());
                for i in 0..t {
                    // (each channel over its own last k rows, zeros before the start, then its bias)
                    let conv: Vec<f32> = (0..w)
                        .map(|c| {
                            let mut acc = 0f64;
                            for tap in 0..k {
                                if let Some(src) = (i + tap + 1).checked_sub(k) {
                                    acc += b.conv[c * k + tap] as f64 * x[src * w + c] as f64;
                                }
                            }
                            rd(acc as f32 + b.conv_bias[c])
                        })
                        .collect();
                    let up: Vec<f32> = lin(&b.up, &b.up_bias, &rms(&conv, &b.norm)).iter().map(|&u| rd(act(self.a.act, u))).collect();
                    let d = lin(&b.down, &b.down_bias, &up);
                    out.extend(d.iter().zip(&x[i * w..(i + 1) * w]).map(|(&d, &x)| rd(x + d)));
                }
                Ok(out)
            }
            Step::Out => {
                let w = self.norm.len();
                if x.len() % w != 0 {
                    return err(format!("{} values for rows of {w}", x.len()));
                }
                Ok(x.chunks(w).flat_map(|row| rms(&lin(&self.proj, &self.proj_bias, &rms(row, &self.norm)), &self.post_norm)).collect())
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::runtime::kinds::{Act, AudioStage};

    /// A tiny audio tower (two stages folding 4 and then 2 rows, widths 8 and 16, a block each, taps of 3) with weights drawn from `seed`.
    pub(crate) fn tiny_audio(seed: u64) -> RefAudio {
        use crate::runtime::names::{part, roles};
        let a = AudioDesc {
            stages: vec![AudioStage { patch: 4, width: 8, depth: 1, kernel: 3, inter: 16 }, AudioStage { patch: 2, width: 16, depth: 1, kernel: 3, inter: 32 }],
            eps: 1e-6,
            act: Act::Gelu,
            out: 24,
            rate: 24_000,
            audio_token: 9,
            place: "<a>",
            marks: ["<s>", "<e>"],
        };
        let own = roles(part::MUSE_AUDIO, "a", 0, |_| true);
        let blocks: Vec<Vec<(String, crate::runtime::describe::Source)>> = (0..2)
            .map(|s| {
                let mut r = roles(part::MUSE_AUDIO_STAGE, &format!("a.layers.{s}"), 0, |_| true);
                r.extend(roles(part::MUSE_AUDIO_BLOCK, &format!("a.layers.{s}.conv_blocks.0"), 0, |_| true).into_iter().map(|(x, y)| (format!("b0.{x}"), y)));
                r
            })
            .collect();
        let size = |n: &str| -> usize {
            let (w, i, before, p) = if n.contains("layers.0") { (8, 16, 1, 4) } else { (16, 32, 8, 2) };
            match () {
                _ if n.starts_with("a.proj.") || n.starts_with("a.post_proj_norm") => {
                    if n.ends_with("proj.weight") {
                        24 * 16
                    } else {
                        24
                    }
                }
                _ if n == "a.norm.weight" => 16,
                _ if n.ends_with("patch_embedder.proj.weight") => w * before * p,
                _ if n.ends_with("conv.weight") => w * 3,
                _ if n.ends_with("fc1.weight") || n.ends_with("fc2.weight") => w * i,
                _ if n.ends_with("fc1.bias") => i,
                _ => w,
            }
        };
        let mut st = seed;
        let mut u = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut w = std::collections::HashMap::new();
        for (_, src) in own.iter().chain(blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(n) = src else { unreachable!() };
            let norm = n.contains("norm") && n.ends_with("weight");
            let vals: Vec<f32> = (0..size(n)).map(|_| bf16(if norm { 1.0 + u() * 0.2 } else { u() * 0.6 })).collect();
            w.insert(n.clone(), vals);
        }
        RefAudio::load(&a, &VisionRoles { own, blocks }, &|n: &str| w.get(n).map(|x| (vec![x.len()], x.clone()))).unwrap()
    }

    /// A tiny audio tower: rounded at the bf16 reader's points it is within bf16's rounding of itself in f32; each step alone on its input is the
    /// tower's own; a token's rows are of its own samples and those before it alone (the convolutions are causal): later samples changed, the first
    /// tokens are as they were.
    #[test]
    fn a_tiny_audio_tower() {
        let t = tiny_audio(29);
        assert_eq!((t.a.samples_per_token(), t.a.tokens(17)), (8, 3));
        let mut s = 3u64;
        let wave: Vec<f32> = (0..8 * 6)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16((s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)
            })
            .collect();
        let a = t.run(&wave, Rounding::Once).unwrap();
        let f = t.run(&wave, Rounding::F32).unwrap();
        assert_eq!((a.out.len(), a.after.len()), (6 * 24, 4));
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let far = a.out.iter().zip(&f.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 3e-2 && far > 0.0, "{far}");
        let steps = t.steps();
        assert_eq!(steps, [Step::Patch(0), Step::Block(0, 0), Step::Patch(1), Step::Block(1, 0), Step::Out]);
        for k in 1..steps.len() - 1 {
            assert_eq!(t.step_at(steps[k], &a.after[k - 1], Rounding::Once).unwrap(), a.after[k], "{:?}", steps[k]);
        }
        assert_eq!(t.step_at(Step::Out, &a.after[3], Rounding::Once).unwrap(), a.out);
        let mut later = wave.clone();
        for v in &mut later[8 * 4..] {
            *v = -*v;
        }
        let b = t.run(&later, Rounding::Once).unwrap();
        assert_eq!(b.out[..4 * 24], a.out[..4 * 24]);
        assert_ne!(b.out[4 * 24..], a.out[4 * 24..]);
        assert!(t.run(&wave[..47], Rounding::Once).is_err());
    }
}

//! The executor's LoRA adapters (src/lora.rs, issue 179): an adapted product's update added at its output after the product (`lora_add`, kernels/lora.cu),
//! the adapter of each row of a pass read from `Lora::ids`, which the pass's first work writes (`lora_rows`, from `embed`): each row its sequence's
//! adapter (`ModelStep::adapter`, told as a sequence takes its slot), so that rows of several adapters run in one pass, each with its own update, and a row
//! of the base model is the base product's output as it was.
//!
//! Every pass of the engine begins with `embed` (a prompt's chunk, a decode step and its graph's replay, a batched pass of several sequences and its
//! graph's replay, a verification), and a graph captured with the adapters reads `ids` where it was captured: its rows' adapters are those of its replay.

use super::{Dyn, Op, Part, VERIFY_ROWS};
use crate::ffi::{err, Result};
use crate::kern35::Mat;
use crate::runtime::config::ModelConfig;
use std::path::Path;

/// Why exact replies are not served with adapters.
pub const EXACT_WITH_ADAPTERS: &str = "--exact-replies with --lora: exact replies are held by a check of the products' kernels on this GPU, which has not \
     been made for the adapters' kernels yet; serve the adapters without --exact-replies";

impl Dyn {
    /// The adapters `set` served on the model this engine loaded from `dir` (its config `m`), each placed on the products its modules land on
    /// (`lora::land`): the stacks of their updates on the GPU, `pool` of them there and in host memory (`lora::Pool`), the step graph captured again with
    /// them. A model whose layers are cut over GPUs, exact replies, and an adapter that does not land are refused in words; nothing is changed then.
    pub fn adapt(&mut self, dir: &Path, m: &ModelConfig, set: &[crate::lora::Adapter], pool: crate::lora::Pool) -> Result<()> {
        if set.is_empty() {
            return Ok(());
        }
        if super::rows::exact() {
            return err(EXACT_WITH_ADAPTERS);
        }
        if !(self.stage.first && self.stage.last) || super::tp::comm().is_some() {
            return err("--lora: adapters are served on a model whole on one GPU, not one whose layers are cut over GPUs or split across a group of them");
        }
        if self.big.d.blocks.is_some() {
            return err("--lora: adapters are not served on a text diffusion model");
        }
        if self.lora.is_some() {
            return err("--lora: the engine has its adapters already");
        }
        // (the shapes of the products' members: the description's own, from the config; else the checkpoint's headers)
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).ok();
        let described = crate::runtime::describe::describe_dir_of(dir, m).ok().map(|x| x.0.shapes);
        let dims = |n: &str| -> Option<Vec<usize>> {
            described
                .as_ref()
                .and_then(|s| s.get(n).cloned())
                .or_else(|| ck.as_ref().and_then(|c| c.get(n)).map(|(_, t)| t.shape.iter().map(|&d| d as usize).collect()))
        };
        let lo = crate::lora::Lora::new(&self.dev, &self.big.d, &dims, set, pool, self.chunk.max(VERIFY_ROWS))?;
        // (each adapted product whole on this GPU, its output the description's rows)
        for &(l, i) in lo.targets.keys() {
            let w = match self.big.d.layers[l][i] {
                Op::Linear { w, .. } | Op::LinearAt { w, .. } | Op::GateUpSilu { w, .. } => w,
                _ => return err(format!("layer {l}: an adapted operation that is not a product")),
            };
            let mat = &self.big.mats[w];
            if mat.rows() != mat.whole_rows() || mat.rows() != self.big.d.mats[w].rows {
                return err(format!(
                    "--lora: layer {l}'s product of {} has {} rows on this GPU of {}: adapters are served on a product whole",
                    self.big.d.mats[w].members.join(" + "),
                    mat.rows(),
                    self.big.d.mats[w].rows
                ));
            }
        }
        self.bytes += lo.bytes;
        self.lora = Some(lo);
        if self.graph.is_some() {
            self.capture_graph()?;
        }
        Ok(())
    }

    /// Whether op `at` (layer, operation) of part `p` takes an adapter's update: the big model's adapted products (a draft model's never).
    pub(super) fn adapted(&self, p: &Part, at: (usize, usize)) -> bool {
        std::ptr::eq(p, &self.big) && self.lora.as_ref().is_some_and(|lo| lo.targets.contains_key(&at))
    }

    /// After the product of op `at` (layer, operation) of part `p` by `w` of `n` rows (x its input, y its output): each row's adapter's update added to the
    /// rows of the output its modules are, where the op is adapted (`Lora::targets`).
    ///
    /// # Safety
    /// x and y the product's live input and output of `n` rows (rows of the matrix's columns and of its rows, as the product read and wrote them).
    pub(super) unsafe fn lora_add(&self, p: &Part, at: (usize, usize), w: &Mat, x: u64, n: usize, y: u64) -> Result<()> {
        if !std::ptr::eq(p, &self.big) {
            return Ok(());
        }
        let Some((lo, ts)) = self.lora.as_ref().and_then(|lo| lo.targets.get(&at).map(|t| (lo, t))) else { return Ok(()) };
        if n > lo.cap {
            return err(format!("a product of {n} rows, where the adapters' rows hold {}", lo.cap));
        }
        let (s, ys) = (self.dev.stream, w.rows() as i32);
        for t in ts {
            lo.kern.shrink(s, x, t.cols as i32, t.a.ptr, lo.ids.ptr, t.scale.ptr, lo.mid.ptr, n as u32, t.rank as u32, t.cols as i32)?;
            lo.kern.expand(s, lo.mid.ptr, t.b.ptr, lo.ids.ptr, t.scale.ptr, y, ys, t.col as i32, n as u32, t.rank as i32, t.rows as u32)?;
        }
        Ok(())
    }

    /// The adapters of a pass's `n` rows written where they are not what `ids` holds: each sequence's rows of a pass of several (`parts`) its slot's adapter's GPU slot,
    /// the rows past them (a graph's padding) none; a pass of one sequence's rows (no parts) the selected sequence's. The GPU is waited for before a copy
    /// that changes them (a pass before may still read them).
    pub(super) fn lora_rows(&self, n: usize) -> Result<()> {
        let Some(lo) = &self.lora else { return Ok(()) };
        if self.capturing.get() {
            return Ok(());
        }
        let mut ids = vec![-1i32; n];
        if self.parts.is_empty() {
            ids.fill(lo.gpu_id(self.seq));
        } else {
            for part in &self.parts {
                let k = lo.gpu_id(part.slot);
                for id in ids.iter_mut().take((part.row0 + part.rows).min(n)).skip(part.row0) {
                    *id = k;
                }
            }
        }
        if lo.differs(&ids) {
            self.dev.sync()?;
            lo.write_ids(&ids)?;
        }
        Ok(())
    }

    /// The adapters this engine serves (none: 0).
    pub fn adapters(&self) -> usize {
        self.lora.as_ref().map_or(0, |lo| lo.adapters)
    }

    /// The adapters copied into the GPU's slots since the engine began, and those read again from their directories (`lora::Pool`).
    pub fn adapter_loads(&self) -> (usize, usize) {
        self.lora.as_ref().map_or((0, 0), |lo| (lo.loads, lo.reads))
    }
}

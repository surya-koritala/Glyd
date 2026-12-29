//! Expert tiering for every mixture of experts on the dynamic route (R12, #232; docs/design/runtime.md §6): a layer's experts in the expert cache (src/offload.rs `ExpertStore`), places for the busiest of them on the GPU and
//! every one in the computer's memory, for the formats whose experts are each the same bytes (`moe::ExpertStack::pooled`: the block layouts, the FP4 layouts as DeepSeek-V4 and Kimi-K3 release them). `MoeLayer::with_cache`
//! runs the layer over the places; the Moe kind's block builds the stacks and the cache here for every family's loader (src/dynamic/experts.rs `held`: a block level's experts, `cached_stacks`; FP8 experts as released,
//! GLM-5.3-Flash's and GLM-5.3's, each packed on its own: `cached_f8`; a lossless bf16 stack in the tiered layout, Muse Spark's and the Qwen3.5 layout with experts', its one pack cut per expert: `cached_tiered`).
//! Hummingbird's two bit widths a layer are src/hbg_store.rs's.

use crate::f8::{F8Experts, F8Places};
use crate::ffi::{err, Result};
use crate::moe::{ExpertCache, ExpertStack, Joined};
use crate::moe_rows::{Down, DownHost};
use crate::offload::{pinned_copy, ExpertStore, HostHalf, PackIn, PinnedPack};
use std::rc::Rc;

/// A layer's experts (`up` and `down`, each every expert's pack end to end, as `Joined` makes them; the second matrices in a block layout or a row layout) in the expert cache `store` as its layer `layer`: `slots` places of
/// each matrix on the GPU (`ExpertStack::pooled`, `RowStack::pooled`), every expert's bytes in pinned memory, the host computing from them where `cpu` says how (else the misses are copied). Returns the two stacks (the
/// layer's `MoeWeights`) and the cache (`MoeLayer::with_cache`) for the GPU `ordinal`.
pub fn cached_stacks(
    up: &Joined,
    down: &DownHost,
    slots: usize,
    store: &Rc<ExpertStore>,
    layer: usize,
    ordinal: i32,
    cpu: Option<impl FnOnce() -> Result<HostHalf> + Send>,
) -> Result<(ExpertStack, Down, ExpertCache)> {
    if up.experts != down.experts() {
        return err(format!("{} experts of the first matrix and {} of the second", up.experts, down.experts()));
    }
    let slots = slots.clamp(1, up.experts);
    let (u, d) = (ExpertStack::pooled(up.tag, up.tiers, up.experts, slots, up.rows, up.cols)?, down.pooled(slots)?);
    let ((ud, us), (dd, ds)) = (([u.data_stride, u.scale_stride], u.buffers()), (d.places().1, d.places().0));
    for (bytes, stride, what) in [([&up.data[..], &up.scales[..]], ud, "first"), (down.bytes(), dd, "second")] {
        if bytes[0].len() as u64 != up.experts as u64 * stride[0] || bytes[1].len() as u64 != up.experts as u64 * stride[1] {
            return err(format!(
                "the {what} matrices' {} + {} bytes, where {} experts at the places' strides take {} + {}",
                bytes[0].len(),
                bytes[1].len(),
                up.experts,
                up.experts as u64 * stride[0],
                up.experts as u64 * stride[1]
            ));
        }
    }
    // (the host's half is laid out by threads of its own while this one waits for the driver's pinned memory, which it makes a page at a time)
    let (packs, cpu) = std::thread::scope(|sc| -> Result<_> {
        let half = cpu.map(|f| sc.spawn(f));
        let pin = |bytes: [&[u8]; 2], stride, dev| -> Result<PinnedPack> {
            Ok(PinnedPack { data: pinned_copy(bytes[0])?, scales: pinned_copy(bytes[1])?, stride, dev })
        };
        let packs = vec![pin([&up.data, &up.scales], ud, us)?, pin(down.bytes(), dd, ds)?];
        crate::start::lap(crate::start::PIN);
        let half = half.map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p))).transpose()?;
        crate::start::lap(crate::start::HOST_ROWS);
        Ok((packs, half))
    })?;
    store.add_layer_pinned(layer, up.experts, slots, packs, cpu)?;
    Ok((u, d, ExpertCache { store: store.clone(), layer, ordinal, places: slots }))
}

/// A layer's FP8 experts as released (`up` and `down`, `F8Places::pack`'s: each expert packed on its own) in the expert cache `store` as its layer `layer`: `slots` places of each matrix on the GPU (`F8Places::places`), every
/// expert's bytes in pinned memory, copied only (no host computes FP8 experts). Returns the layer's experts (`MoeLayer::new_f8`, over the places) and the cache (`MoeLayer::with_cache`) for the GPU `ordinal`.
pub fn cached_f8(up: &F8Places, down: &F8Places, slots: usize, store: &Rc<ExpertStore>, layer: usize, ordinal: i32) -> Result<(F8Experts, ExpertCache)> {
    if up.experts != down.experts {
        return err(format!("{} FP8 experts of the first matrix and {} of the second", up.experts, down.experts));
    }
    let slots = slots.clamp(1, up.experts);
    let (u, d) = (up.places(slots)?, down.places(slots)?);
    let ([a, b], [c, e]) = (up.packs(&u), down.packs(&d));
    store.add_layer(layer, up.experts, slots, &[a, b, c, e], None)?;
    Ok((F8Experts { up: u, down: d, experts: up.experts }, ExpertCache { store: store.clone(), layer, ordinal, places: slots }))
}

/// A stack of experts in the tiered layout (penguin's lossless bf16: Muse Spark's experts) for the expert cache: the stack's one pack (its tiers every expert's, as a product call takes one set) cut per expert. An expert's data is
/// its steps' (the same bytes a step); its blocks are the pack's bytes from 128 before the word its first block starts in to 256 after its last block (what the decode reads around them), padded with zeros to `stride`, so each
/// block keeps its word alignment, which the packer's flags depend on; its block entries are its steps' and the end, offsets from its own blocks' start, flags kept. glyd_gpu_mma_moe_placed multiplies places of such experts
/// (`ExpertStack::placed`).
pub struct TieredPlaces {
    pub tiers: [u32; 3],
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub steps: usize,
    pub stride: usize,
    pub data: Vec<u8>,
    pub blocks: Vec<u8>,
    pub entries: Vec<u8>,
}

impl TieredPlaces {
    /// The pack `p` of `experts` experts' matrices stacked ([experts rows, cols]) cut per expert (its steps' bytes kept as they are, not copied).
    pub fn of(p: glyd_gpu::pack::Tiered, experts: usize) -> Result<TieredPlaces> {
        use glyd_gpu::pack::block_start;
        if experts == 0 || !p.rows.is_multiple_of(experts) || !(p.rows / experts).is_multiple_of(64) || !p.cols.is_multiple_of(16) || p.tiers[0] >> 24 != 2 {
            return err(format!("a tiered pack of {} x {} (layout {}) as {experts} experts' places", p.rows, p.cols, p.tiers[0] >> 24));
        }
        let (rows, cols) = (p.rows / experts, p.cols);
        let steps = rows / 64 * (cols / 16);
        if p.data.len() != experts * steps * 1280 || p.block_base.len() != experts * steps + 1 {
            return err(format!(
                "a tiered pack of {} bytes of steps and {} block entries, for {experts} experts of {steps} steps",
                p.data.len(),
                p.block_base.len()
            ));
        }
        let mut spans = Vec::with_capacity(experts);
        for e in 0..experts {
            let (b0, b1) = (block_start(p.block_base[e * steps]), block_start(p.block_base[(e + 1) * steps]));
            let lo = (b0 & !3).checked_sub(128);
            match lo {
                Some(lo) if b0 <= b1 && b1 + 256 <= p.blocks.len() => spans.push((lo, b1 + 256)),
                _ => {
                    return err(format!(
                        "expert {e}'s blocks {b0}..{b1} of a pack's {} bytes: not 128 bytes after the start and 256 before the end",
                        p.blocks.len()
                    ))
                }
            }
        }
        let stride = spans.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0).next_multiple_of(128);
        let (mut blocks, mut entries) = (vec![0u8; experts * stride], Vec::with_capacity(experts * (steps + 1) * 4));
        for (e, &(lo, hi)) in spans.iter().enumerate() {
            blocks[e * stride..][..hi - lo].copy_from_slice(&p.blocks[lo..hi]);
            // (the last entry is the end alone: in the stack it is the next expert's first step's too, and its flag that step's)
            for (j, &v) in p.block_base[e * steps..=(e + 1) * steps].iter().enumerate() {
                let flag = if j < steps { v & i32::MIN } else { 0 };
                entries.extend(((block_start(v) - lo) as i32 | flag).to_le_bytes());
            }
        }
        Ok(TieredPlaces { tiers: p.tiers, experts, rows, cols, steps, stride, data: p.data, blocks, entries })
    }

    /// An expert's bytes of steps, of blocks, of block entries.
    pub fn strides(&self) -> [u64; 3] {
        [(self.steps * 1280) as u64, self.stride as u64, ((self.steps + 1) * 4) as u64]
    }

    /// Expert `e` as a pack of its own (its data, its blocks, its entries): what a place holds once the store has copied it in.
    pub fn expert(&self, e: usize) -> glyd_gpu::pack::Tiered {
        let [d, b, n] = self.strides().map(|x| x as usize);
        glyd_gpu::pack::Tiered {
            rows: self.rows,
            cols: self.cols,
            data: self.data[e * d..][..d].to_vec(),
            blocks: self.blocks[e * b..][..b].to_vec(),
            block_base: self.entries[e * n..][..n].chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            tiers: self.tiers,
        }
    }
}

/// A layer's experts in the tiered layout (`up` and `down`, `TieredPlaces::of`'s) in the expert cache `store` as its layer `layer`: `slots` places of each matrix on the GPU (`ExpertStack::placed`), every expert's bytes in
/// pinned memory, copied only (no host computes them). Returns the two stacks (the layer's `MoeWeights`) and the cache (`MoeLayer::with_cache`) for the GPU `ordinal`.
pub fn cached_tiered(
    up: &TieredPlaces,
    down: &TieredPlaces,
    slots: usize,
    store: &Rc<ExpertStore>,
    layer: usize,
    ordinal: i32,
) -> Result<(ExpertStack, ExpertStack, ExpertCache)> {
    if up.experts != down.experts {
        return err(format!("{} tiered experts of the first matrix and {} of the second", up.experts, down.experts));
    }
    let slots = slots.clamp(1, up.experts);
    let (u, d) = (
        ExpertStack::placed(up.tiers, up.experts, slots, up.rows, up.cols, up.stride as u64)?,
        ExpertStack::placed(down.tiers, down.experts, slots, down.rows, down.cols, down.stride as u64)?,
    );
    let entries = |s: &ExpertStack| match s.pack.words {
        crate::ffi::Words::Tiered { block_base, .. } => block_base,
        crate::ffi::Words::Twelve { .. } => 0,
    };
    let (su, sd) = (up.strides(), down.strides());
    store.add_layer(
        layer,
        up.experts,
        slots,
        &[
            PackIn { bytes: [&up.data, &up.blocks], stride: [su[0], su[1]], dev: u.buffers() },
            PackIn { bytes: [&down.data, &down.blocks], stride: [sd[0], sd[1]], dev: d.buffers() },
            PackIn { bytes: [&up.entries, &down.entries], stride: [su[2], sd[2]], dev: [entries(&u), entries(&d)] },
        ],
        None,
    )?;
    Ok((u, d, ExpertCache { store: store.clone(), layer, ordinal, places: slots }))
}

/// `glyd-engine tiercheck MODEL [--places N] [--tokens N] [--mode copy|cpu|auto] [--device-plan] [--against copy] [--layout i6|i5|i4] [--dense N] [--report] [--pairs | --join] [--held] [--split CUTS --devices GPUS]`: the model of the dynamic route (a release whose experts the cache takes, or a hummingbird
/// directory) on GPU 0 with every expert there, then with its experts in the expert cache (`--places` a layer, every expert in the computer's memory; `--mode` the misses', copy by default): the same prompt and decode
/// steps, and every position's logits compared; the positions that differ are named. `--split`: the cached run's layers in stages (`split::open_cached`, each stage its own
/// cache of `--places` a layer, on the GPUs `--devices` names, GPU 0 for each where none are), the residual handed over between them, against the one GPU's resident run.
///
/// In copy mode the layers' products run over the places with the kernels of the resident layer, and the logits are the same bits where the cache's calls are the resident pass's: a call computed in waves (DeepSeek-V4's
/// release experts, GLM-5.3-Flash's at a block level, Kimi-K3's), or a prompt of a few tokens (`--tokens 6`) for the caches that run a call of as many tokens as their places hold (GLM-5.3-Flash's FP8 experts, Muse
/// Spark's). A longer prompt through those two differs in its last bits: the library splits a product's K over blocks by the size of the call, and the sums are added in another order (on an RTX 4080, 2026-11-22, the
/// random models' largest differences: 0.031 and 0.051 of a logit). A hummingbird directory's cache is the resident layer's bits where every pair of a call has a place (`--places 15 --tokens 6` on the random
/// DeepSeek-V4: none differs); the pairs whose experts find none are the host's in copy mode too (`ExpertStore::run_groups_at`), and differ as `--mode cpu`'s do (up to 2.7 of a logit there, with 2 places).
/// `--report` prints such differences and does not refuse them; without it a difference in copy mode fails the check. With the host computing some pairs the largest difference is printed, and each
/// position's cosine of the two rows of logits about their means; where every pair the host computes is in the GPU's order (FP4 experts beside a GPU whose tensor cores'
/// sums the host replays, `cpu_fp4::gpu_order`) a difference fails the check in every mode, as in copy mode. `--against copy`: the reference is the cache in copy mode (the resident layer's bits), for a model larger than the GPU.
/// `--pairs`: each pair the host computes against the GPU's from the same inputs (`moe::PAIRS`); `--join`: each call through a host half as the store runs it against the same
/// call in copy mode from the same inputs, in the result's last places, and what made the first value apart (`moe::JOINS`). `--held`: what each load holds against the
/// planner's figures for it (`plan::sizing::held_plan`): the GPU's weights with every expert on it and with the experts in the cache, every expert's bytes in the cache,
/// each within 5% at a block level and at most the plan's at penguin (whose tiered packs the planner counts at a bound), and the cache's layers (a bank several layers read is
/// one layer of it, held once).
#[cfg(feature = "dev")]
pub fn check(a: &crate::args::Args) -> Result<()> {
    use crate::ffi::Error;
    let dir = std::path::Path::new(a.need(1, "MODEL")?);
    let places = a.num("places", 2usize)?;
    // (`--dense N`: the last N layers' dense matrices in the computer's memory too, src/dense_ram.rs)
    let dense = a.num("dense", 0usize)?;
    let report = a.has("report");
    let mode = match a.flag("mode") {
        Some(m) => crate::offload::Mode::parse(m).ok_or_else(|| Error(format!("--mode {m}: copy, cpu, split or auto")))?,
        None => crate::offload::Mode::Copy,
    };
    let vocab = crate::runtime::config::ModelConfig::load(dir)?.num("vocab_size").unwrap_or(1000).max(16);
    let n = a.num("tokens", 24usize)?.max(6);
    let tokens: Vec<u32> = (0..n).map(|i| ((i * 7919 + 13) % (vocab - 4) + 2) as u32).collect();
    // (`--device-plan`: the decode calls planned on the GPU, src/devplan.rs, and the decode step captured in a graph, which it must be)
    let device = a.has("device-plan");
    // (`--layout`: the level a family's loader packs at, GLM's experts at a block level among them)
    let o = crate::dynamic::Opts { ctx: n + 64, chunk: 256, part: 0, graph: device, device: 0, layout: a.layout()? };
    let (graphed, planned) = (std::cell::Cell::new(false), std::cell::Cell::new(0usize));
    // (whether every pair the cached run's host computes is the GPU's bits: `ExpertStore::host_is_gpu`; one GPU's run)
    let host_gpu = std::cell::Cell::new(false);
    // (`--held`: what each load holds, against the planner's figures for it: the GPU's weights of the resident run and of the cached one, and the cache's
    // layers and every expert's bytes there (`ExpertStore::held`), each within `HELD_WITHIN` of the plan's, a bank several layers read one layer once)
    let held = a.has("held");
    let (weights, stored) = ([std::cell::Cell::new(0usize), std::cell::Cell::new(0usize)], std::cell::Cell::new((0usize, 0u64)));
    // (`--split CUTS --devices GPUS`: the cached run in stages, each its own cache)
    let (cuts, devices) = crate::dynamic::split::split_args(a)?;
    if held && (dense > 0 || !cuts.is_empty()) {
        return err("--held: the model on one GPU, no layer's dense matrices in the computer's memory (no --dense, no --split)");
    }
    // (`--against copy`: the reference the same cache in copy mode with the host's plan, the resident layer's bits (above), for a model larger than the GPU)
    let against_copy = match a.flag("against") {
        None => false,
        Some("copy") => true,
        Some(x) => return err(format!("--against {x}: copy")),
    };
    // (the router's choices of the run's passes, an eager run's: each selection read back, `moe::ROUTES`, from the prompt on)
    let tap =
        |on: Option<Vec<crate::moe::Seen>>| crate::moe::ROUTES.lock().map(|mut r| std::mem::replace(&mut *r, on)).map_err(|_| Error("the routes' lock".into()));
    type Routes = Option<Vec<crate::moe::Seen>>;
    // (`--pairs`: in the cached run each layer's pairs computed by the host and by the GPU from the same inputs and compared, `moe::PAIRS`; a mode with a host half)
    let pairs = a.has("pairs");
    if pairs && mode == crate::offload::Mode::Copy {
        return err("--pairs: a mode whose layers have a host half (cpu, split or auto)");
    }
    // (`--join`: in the cached run each call through a host half as the store runs it against the same call in copy mode from the same inputs, `moe::JOINS`)
    let join = a.has("join");
    if join && (mode == crate::offload::Mode::Copy || pairs) {
        return err("--join: a mode whose layers have a host half (cpu, split or auto), and not with --pairs");
    }
    let run = |cached: bool| -> Result<(Vec<Vec<f32>>, Routes)> {
        let caching =
            |mode, device| crate::hbg_store::HbCaching { places, ram: None, offload: crate::offload::Offload { mode, device, ..Default::default() }, dense };
        let mut e = if cached {
            crate::dynamic::split::open_cached(dir, &o, &cuts, &devices, vec![caching(mode, device); devices.len()])?
        } else if against_copy {
            crate::dynamic::split::open_cached(dir, &o, &[], &[0], vec![caching(crate::offload::Mode::Copy, false)])?
        } else {
            crate::dynamic::split::open(dir, &o, &[], &[0])?
        };
        // (`--dense N`: the layers there said, and a run with none there is no check of them)
        if cached && dense > 0 {
            match &e {
                crate::dynamic::split::Run::One(d) => match d.dense_in_ram() {
                    Some((layers, slot, host)) => {
                        println!("  dense layers in the computer's memory: layers {layers:?}, {host} bytes there, a slot of {slot} bytes on the GPU")
                    }
                    None => return err(format!("--dense {dense}: no layer's matrices are in the computer's memory")),
                },
                _ => println!("  dense layers in the computer's memory: {dense} of each stage's last layers"),
            }
        }
        if cached {
            graphed.set(matches!(&e, crate::dynamic::split::Run::One(d) if d.has_graph()));
            if let crate::dynamic::split::Run::One(d) = &e {
                planned.set(d.stores().iter().map(|s| s.device_layers()).sum());
                host_gpu.set(d.stores().iter().all(|s| s.host_is_gpu()));
                stored.set(d.stores().iter().map(|s| s.held()).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1)));
            }
        }
        if let crate::dynamic::split::Run::One(d) = &e {
            weights[cached as usize].set(d.weights_bytes());
        }
        tap((!device).then(Vec::new))?;
        if cached && pairs {
            *crate::moe::PAIRS.lock().map_err(|_| Error("the pairs' lock".into()))? = Some(Default::default());
        }
        if cached && join {
            *crate::moe::JOINS.lock().map_err(|_| Error("the joins' lock".into()))? = Some(Default::default());
        }
        let passes = (|| -> Result<Vec<Vec<f32>>> {
            let mut out = Vec::new();
            e.prefill(&tokens[..n - 4])?;
            out.push(e.logits()?);
            for &t in &tokens[n - 4..] {
                e.step(t)?;
                out.push(e.logits()?);
            }
            Ok(out)
        })();
        let seen = tap(None)?;
        Ok((passes?, seen))
    };
    let ((resident, routes_r), (cached, routes_c)) = (run(false)?, run(true)?);
    // (each position's pass's tokens routed to other experts in some layer: the prompt's pass is the first selections' tokens, each decode step's one token; None: not compared)
    let passes = resident.len();
    // (each pass's tokens routed to other experts in some layer; at each such choice the reference's margin between the experts that changed places (the key of the one it chose
    // less the key of the one the cache's run chose, `moe::Seen::keys`) and how far that gap moved; and the most any expert's key moved where the choices stayed)
    let mut flips: Vec<(usize, usize, usize, f32, f32, f32)> = Vec::new();
    let mut moved_same = 0f32;
    let routing: Option<Vec<(usize, usize)>> = match (&routes_r, &routes_c) {
        (Some(a), Some(b)) if a.len() == b.len() && !a.is_empty() && a.len() % passes == 0 => {
            let per = a.len() / passes;
            Some(
                (0..passes)
                    .map(|i| {
                        let mut other = std::collections::BTreeSet::new();
                        let mut tokens = 0;
                        for j in i * per..(i + 1) * per {
                            let (x, y) = (&a[j], &b[j]);
                            let (k, e) = (x.k, x.keys.len() / (x.ids.len() / x.k).max(1));
                            tokens = x.ids.len() / k;
                            for tk in 0..tokens {
                                let (mut u, mut v) = (x.ids[tk * k..(tk + 1) * k].to_vec(), y.ids[tk * k..(tk + 1) * k].to_vec());
                                (u.sort_unstable(), v.sort_unstable());
                                let (kr, kc) = (&x.keys[tk * e..(tk + 1) * e], &y.keys[tk * e..(tk + 1) * e]);
                                let moved = kr.iter().zip(kc).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                                if u == v {
                                    moved_same = moved_same.max(moved);
                                    continue;
                                }
                                other.insert(tk);
                                // (the closest of the swaps: an expert the reference chose and the cache's run did not, against one the other way)
                                let (mut margin, mut shift) = (f32::INFINITY, 0f32);
                                for &p in u.iter().filter(|p| !v.contains(p)) {
                                    for &q in v.iter().filter(|q| !u.contains(q)) {
                                        let (p, q) = (p as usize, q as usize);
                                        let m = kr[p] - kr[q];
                                        if m.abs() < margin.abs() {
                                            (margin, shift) = (m, m - (kc[p] - kc[q]));
                                        }
                                    }
                                }
                                let spread = {
                                    let mean = kr.iter().sum::<f32>() / e as f32;
                                    (kr.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / e as f32).sqrt()
                                };
                                flips.push((i, j - i * per, tk, margin, shift, spread));
                            }
                        }
                        (other.len(), tokens)
                    })
                    .collect(),
            )
        }
        _ => None,
    };
    let (mut differ, mut worst, mut least_cos) = (0usize, 0f32, 1f64);
    for (i, (r, c)) in resident.iter().zip(&cached).enumerate() {
        let (mut d, mut w) = (0usize, 0f32);
        for (x, y) in r.iter().zip(c) {
            if x.to_bits() != y.to_bits() {
                d += 1;
                w = w.max((x - y).abs());
            }
        }
        // (the two rows' cosine about their means and the reference's spread: a difference of rounding leaves the cosine near 1, a product of another expert's or of no expert does not)
        let n = r.len().max(1) as f64;
        let (mr, mc) = (r.iter().map(|&x| x as f64).sum::<f64>() / n, c.iter().map(|&x| x as f64).sum::<f64>() / n);
        let (mut rc, mut rr, mut cc) = (0f64, 0f64, 0f64);
        for (&x, &y) in r.iter().zip(c) {
            let (x, y) = (x as f64 - mr, y as f64 - mc);
            (rc, rr, cc) = (rc + x * y, rr + x * x, cc + y * y);
        }
        let cos = if rr > 0.0 && cc > 0.0 { rc / (rr * cc).sqrt() } else { 1.0 };
        least_cos = least_cos.min(cos);
        if d > 0 {
            // (which pass it was: the prompt's last row, or a decode step's one row; a step of one token has few pairs, where the library splits a product's K over blocks)
            let route = match routing.as_ref().map(|r| r[i]) {
                Some((0, _)) => ", the routing the same".to_string(),
                Some((o, t)) => format!(", the routing differs at {o} of the pass's {t} tokens"),
                None => String::new(),
            };
            println!(
                "  position {i} ({}): {d} of {} logits differ, the largest by {w:e} (the reference's spread {:.3}; cosine {cos:.6}{route})",
                if i == 0 { "the prompt's" } else { "a decode step's" },
                r.len(),
                (rr / n).sqrt()
            );
        }
        (differ, worst) = (differ + d, worst.max(w));
    }
    let total: usize = resident.iter().map(Vec::len).sum();
    for (i, sel, tk, margin, shift, spread) in &flips {
        println!(
            "  a choice changed: pass {i}, selection {sel}, token {tk}: the reference's margin {margin:.3e}, the gap moved {shift:.3e} (the keys' spread {spread:.3e}, {:.2e} of it)",
            margin.abs() / spread.max(1e-30)
        );
    }
    if routing.is_some() {
        println!("  where the choices stayed, an expert's key moved {moved_same:.3e} at most");
    }
    match &routing {
        Some(r) => println!(
            "  the routing differs at {} of {passes} positions' passes ({} tokens in all)",
            r.iter().filter(|x| x.0 > 0).count(),
            r.iter().map(|x| x.0).sum::<usize>()
        ),
        None if !device => println!("  the routing not compared: the two runs' selections differ in number"),
        None => println!("  the routing not compared: the decode step is one graph, whose selections are not read back"),
    }
    println!(
        "{}: {} logits of {} positions, {} against the expert cache ({places} places a layer, {mode:?}{}{}): {differ} differ, the largest by {worst:e}, the least cosine {least_cos:.6}",
        dir.display(),
        total,
        resident.len(),
        if against_copy { "the cache in copy mode" } else { "resident" },
        if device { ", the decode calls planned on the GPU" } else { "" },
        if cuts.is_empty() { String::new() } else { format!(", in stages cut before {cuts:?} on GPUs {devices:?}") }
    );
    if pairs {
        let all = crate::moe::PAIRS.lock().map_err(|_| Error("the pairs' lock".into()))?.take().unwrap_or_default();
        if all.is_empty() {
            println!("  pairs: none compared (no layer's calls through the store with a host half)");
        }
        for (layer, p) in &all {
            println!(
                "  pairs of layer {layer}, the host's against the GPU's from the same inputs: {} pairs of {} calls, {} values; the most {} last places apart; {} values more than 1, {} more than 4, {} more than 16; the largest difference {:.2e} of the pair's largest value; {} pairs more than 16 apart somewhere{}",
                p.pairs,
                p.calls,
                p.values,
                p.most,
                p.over[0],
                p.over[1],
                p.over[2],
                p.worst,
                p.far,
                p.first.map_or(String::new(), |(c, t, j, e, u)| format!(", the first: call {c}, token {t}, choice {j}, expert {e}, {u} last places"))
            );
        }
    }
    if join {
        let all = crate::moe::JOINS.lock().map_err(|_| Error("the joins' lock".into()))?.take().unwrap_or_default();
        if all.is_empty() {
            println!("  joins: none compared (no layer's calls through the store with a host half)");
        }
        for (layer, j) in &all {
            println!(
                "  joins of layer {layer}, each call as run against copy mode from the same inputs: {} calls ({} with pairs of the host's, {} of them with pairs of the GPU's too; {} differ), {} rows ({} with a pair of the host's), {} values: {} apart, the most {} last places of the result; {} more than 1, {} more than 4, {} more than 16; the largest difference {:.2e} of its row's largest value; the engine's sum where the host computed pairs is the join worked out on the host for {} of {} values; the host's pairs' weighted rows against the GPU's: {} pairs, the most {} fp32 last places apart{}",
                j.calls,
                j.hosted,
                j.mixed,
                j.differ,
                j.rows,
                j.host_rows,
                j.values,
                j.apart,
                j.most,
                j.over[0],
                j.over[1],
                j.over[2],
                j.worst,
                j.model.0,
                j.model.1,
                j.pairs.0,
                j.pairs.1,
                j.first.as_ref().map_or(String::new(), |x| format!("; the first more than 1 apart: {x}"))
            );
        }
    }
    if device {
        // (the plan on the GPU takes layers whose host half is FP4 experts; another family's layers are the host's plan, said and not failed)
        if planned.get() == 0 {
            println!("  no layer's calls are planned on the GPU (its experts' host half is not FP4 experts): the host plans them");
        } else {
            println!(
                "  the decode calls planned on the GPU ({} layers): the decode step {} one graph",
                planned.get(),
                if graphed.get() { "is" } else { "is not" }
            );
        }
        if planned.get() > 0 && !graphed.get() {
            return err("--device-plan: the cached model's decode step was not captured in a graph");
        }
    }
    // (`--held`: each load against the planner's figures for it, at a block level the lossy route's (an expert's packs' bytes: within `HELD_WITHIN`);
    // at penguin the dynamic route's, whose tiered packs it counts at a bf16 matrix's share and a matrix with a side under 256 at its bf16 bytes,
    // both bounds: there what a load holds is at most the plan's)
    let mut off = Vec::new();
    if held {
        let layout = a.layout()?.filter(|l| !matches!(l, crate::weights::Layout::Tiered | crate::weights::Layout::Twelve));
        let p = crate::plan::sizing::held_plan(dir, layout, places)?;
        let pct = |got: u64, plan: u64| (got as f64 / plan.max(1) as f64 - 1.0) * 100.0;
        let bound = layout.is_none();
        let mut line = |what: &str, got: u64, plan: u64| {
            let apart = pct(got, plan);
            let ok = if bound { got <= plan } else { apart.abs() <= HELD_WITHIN * 100.0 };
            println!(
                "  {} {what}: {got} bytes held, the plan {plan} ({apart:+.2}%{})",
                if ok { "PASS" } else { "FAIL" },
                if bound { ", the plan's figure a bound" } else { "" }
            );
            if !ok {
                off.push(what.to_string());
            }
        };
        line("the GPU's weights, every expert on it", weights[0].get() as u64, p.resident);
        line(&format!("the GPU's weights, the experts in the expert cache at {places} places a layer"), weights[1].get() as u64, p.cached);
        let (layers, bytes) = stored.get();
        line("every expert's bytes in the expert cache", bytes, p.experts);
        let ok = layers == p.layers;
        println!(
            "  {} the expert cache's layers: {layers} held, the plan {} (a bank several layers read is one layer, its holder's)",
            if ok { "PASS" } else { "FAIL" },
            p.layers
        );
        if !ok {
            off.push("the expert cache's layers".into());
        }
    }
    // (copy mode with the plan on the GPU: a decode call whose experts the places cannot all take sends the rest to the host, which the plan on the host would take in waves)
    if mode == crate::offload::Mode::Copy && differ > 0 && !report && !device {
        return err(format!("{differ} logits differ in copy mode, where the products over the places are the resident layer's"));
    }
    // (a mode with a host half where every pair the host computes is in the GPU's order, `cpu_fp4::gpu_order`: copy mode's bits, whichever pairs the host took)
    if mode != crate::offload::Mode::Copy && host_gpu.get() {
        println!("  every pair the host computes is in the GPU's order (its tensor cores' sums replayed): the resident layer's bits are asked for");
        if differ > 0 && !report {
            return err(format!("{differ} logits differ in {mode:?} mode, where every pair the host computes is the GPU's bits"));
        }
    }
    if !off.is_empty() {
        return err(format!("--held: {} not as the plan counts them", off.join(", ")));
    }
    Ok(())
}

/// How far what a load holds may be from the planner's figure for it (`tiercheck --held`): 5%.
#[cfg(feature = "dev")]
const HELD_WITHIN: f64 = 0.05;

/// `glyd-engine storebench MODEL [--places N] [--rows 1,8,32] [--steps 8] [--warm 3] [--prompt 16] [--mode copy|cpu|split|auto] [--device-plan] [--plan] [--out FILE]` (development): batched decode through the expert cache on GPU 0
/// (the dynamic route's model, `--places` of a layer's experts on the GPU and every expert in the computer's memory, as `tiercheck` opens it): for each count of rows, that many sequences of `--prompt` tokens each,
/// `--warm` decode steps of all of them together, then `--steps` timed steps, each step's layer statistics (`ModelStep::expert_stats`). Prints a line for each count: the step's time, the experts asked for, found,
/// copied and computed by the host a step, the bytes read from the computer's memory for the misses against the distinct missed experts' bytes, and the rates the copies and the host ran at. `--out`: a JSON line
/// for each count (the rows, the mean step, an expert's bytes, each layer's statistics a step on average) for `ceiling --stats`.
#[cfg(feature = "dev")]
pub fn bench(a: &crate::args::Args) -> Result<()> {
    use crate::ffi::Error;
    use crate::offload::LayerStats;
    use crate::sched::{ModelStep, Row};
    let dir = std::path::Path::new(a.need(1, "MODEL")?);
    let places = a.num("places", 16usize)?;
    let rows_l: Vec<usize> = a
        .flag("rows")
        .unwrap_or("1,8,32")
        .split(',')
        .map(|x| x.trim().parse::<usize>().map_err(|_| Error(format!("--rows {x}: a number"))))
        .collect::<Result<_>>()?;
    let (steps, warm, plen) = (a.num("steps", 8usize)?.max(1), a.num("warm", 3usize)?, a.num("prompt", 16usize)?.max(1));
    let mode = a.flag("mode").map(|m| crate::offload::Mode::parse(m).ok_or_else(|| Error(format!("--mode {m}: copy, cpu, split or auto")))).transpose()?;
    let most = rows_l.iter().copied().max().unwrap_or(1);
    let vocab = crate::runtime::config::ModelConfig::load(dir)?.num("vocab_size").unwrap_or(1000).max(16);
    let o = crate::dynamic::Opts { ctx: plen + warm + steps + 64, chunk: plen.max(64), part: 0, graph: false, device: 0, layout: a.layout()? };
    // (`--device-plan`: the decode calls planned on the GPU, src/devplan.rs)
    let offload = crate::offload::Offload { mode: mode.unwrap_or(crate::offload::Mode::Auto), device: a.has("device-plan"), ..Default::default() };
    let caching = crate::hbg_store::HbCaching { places, ram: None, offload, dense: 0 };
    let crate::dynamic::split::Run::One(mut e) = crate::dynamic::split::open_cached(dir, &o, &[], &[0], vec![caching])? else {
        return err("the model on one GPU was asked for");
    };
    let stores = e.stores();
    if stores.is_empty() {
        return err(format!("{}: no layer's experts are in the expert cache ({places} places a layer)", dir.display()));
    }
    if let Some(m) = mode {
        stores.iter().for_each(|s| s.set_offload(crate::offload::Offload { mode: m, ..s.offload() }));
    }
    let eb = stores[0].expert_bytes();
    let mut out = String::new();
    let (k, step) = crate::conv::Gen::as_step(&mut e, most)?.ok_or_else(|| Error("no scheduler's step for this model".into()))?;
    // (the counts of rows the memory holds are run; the others are said and skipped)
    let (rows_l, beyond): (Vec<usize>, Vec<usize>) = rows_l.into_iter().partition(|&n| n <= k);
    if rows_l.is_empty() {
        return err(format!("{beyond:?} rows asked for, where the memory holds {k} sequences"));
    }
    println!(
        "{}: {places} places a layer, an expert {:.2} MB, mode {}{}, {steps} steps after {warm}, prompts of {plen} tokens",
        dir.display(),
        eb as f64 / 1e6,
        stores[0].offload().mode.name(),
        if stores.iter().any(|s| s.device_layers() > 0) { ", decode calls planned on the GPU" } else { "" }
    );
    for &n in &beyond {
        println!("  {n:>3} rows: skipped: the memory holds {k} sequences");
    }
    for &n in &rows_l {
        let pages: Vec<[i32; 1]> = (0..n).map(|r| [r as i32]).collect();
        let mut at: Vec<(u32, usize)> = Vec::with_capacity(n);
        for (r, p) in pages.iter().enumerate() {
            let prompt: Vec<u32> = (0..plen).map(|i| ((i * 7919 + r * 104_729 + n * 31) % (vocab - 4) + 2) as u32).collect();
            let s = step.prefill(p, 0, &prompt, true)?.ok_or_else(|| Error("a prompt's last chunk gave no sample".into()))?;
            at.push((s.token, plen));
        }
        let (mut ms, mut layers): (Vec<f64>, Vec<LayerStats>) = (Vec::new(), Vec::new());
        for i in 0..warm + steps {
            let rows: Vec<Row> = at.iter().zip(&pages).map(|(&(token, pos), p)| Row::new(token, pos, p)).collect();
            let t0 = std::time::Instant::now();
            let got = step.decode(&rows)?;
            let t = t0.elapsed().as_secs_f64() * 1e3;
            at.iter_mut().zip(&got).for_each(|(a, s)| *a = (s.token, a.1 + 1));
            if i >= warm {
                ms.push(t);
                let st = step.expert_stats();
                layers.resize(layers.len().max(st.len()), LayerStats::default());
                layers.iter_mut().zip(&st).for_each(|(a, b)| a.add(b));
            }
        }
        for p in &pages {
            step.release(p)?;
        }
        let t = LayerStats::sum(&layers);
        let per = |x: u64| x as f64 / steps as f64;
        // (`--plan`: the planner's step for these rows on this machine with these places, its router taken as uniform, as a random model's is)
        if a.has("plan") {
            let mean = ms.iter().sum::<f64>() / steps as f64;
            match planned_step(dir, places, n, (plen + warm + steps / 2) as f64) {
                Ok(p) => println!("  {n:>3} rows: the planner's step {p:8.2} ms against {mean:.2} measured ({:+.1}%)", 100.0 * (p / mean - 1.0)),
                Err(e) => println!("  {n:>3} rows: no planner's step: {e}"),
            }
        }
        let missed = t.missed_bytes;
        let mean = ms.iter().sum::<f64>() / steps as f64;
        ms.sort_by(f64::total_cmp);
        println!(
            "  {n:>3} rows: {mean:8.2} ms a step (median {:.2}); a step {:.1} experts asked for, {:.1} found ({:.1}%), {:.1} copied, {:.1} by the host ({:.1} pairs), {:.1} copied behind; read for the misses {:.1} MB, the distinct missed experts' {:.1} MB ({:+.2}%); copies {:.1} GB/s ({:.2} ms a step), the host {:.2} ms a step ({:.1} GB/s)",
            ms[steps / 2],
            per(t.reads),
            per(t.hits),
            100.0 * t.hits as f64 / t.reads.max(1) as f64,
            per(t.copies),
            per(t.host),
            per(t.host_pairs),
            per(t.ahead),
            per(t.miss_bytes()) / 1e6,
            per(missed) / 1e6,
            if missed > 0 { 100.0 * (t.miss_bytes() as f64 / missed as f64 - 1.0) } else { 0.0 },
            if t.copy_ms > 0.0 { t.copy_bytes as f64 / t.copy_ms / 1e6 } else { 0.0 },
            t.copy_ms / steps as f64,
            t.host_ms / steps as f64,
            if t.host_ms > 0.0 { t.host_bytes as f64 / t.host_ms / 1e6 } else { 0.0 }
        );
        // (each layer's totals over the timed steps: a share of calls, of those copied whole among them, is kept as it is)
        let all: Vec<String> = layers.iter().enumerate().map(|(l, s)| s.json(l)).collect();
        out += &format!("{{\"rows\":{n},\"steps\":{steps},\"totals\":true,\"step_ms\":{mean:.4},\"expert_bytes\":{eb},\"layers\":[{}]}}\n", all.join(","));
    }
    if let Some(f) = a.flag("out") {
        std::fs::write(f, out).map_err(|e| Error(format!("{f}: {e}")))?;
    }
    Ok(())
}

/// One run of `rows_check`'s calls for a count of rows: each sequence's rows of logits (its prompt's last, then each decode step's) and the token after each, its history of
/// the routers' choices up to each row where the run traced them, each prompt's and each decode step's layer statistics (`ModelStep::expert_stats`), and the decode steps'
/// graphs: steps of several rows replayed and run eager, one-row steps replayed, graphs captured in a step.
#[cfg(feature = "dev")]
struct RowsRun {
    logits: Vec<Vec<Vec<f32>>>,
    tokens: Vec<Vec<u32>>,
    hist: Vec<Vec<Option<crate::logits::Hist>>>,
    prompts: Vec<Vec<crate::offload::LayerStats>>,
    steps: Vec<Vec<crate::offload::LayerStats>>,
    graphs: [u64; 4],
}

/// `rows_check`'s calls on the engine `e` (a scheduler's step of `most` sequences) for `n` rows: n sequences of `plen` tokens (each its own, as `storebench` makes them),
/// each prompt run alone, then `steps` decode steps of the n rows together, from the expert cache's cold state (`ModelStep::cold`); with `traced`, the routers' choices
/// of every row kept (`ModelStep::trace_choices`: every pass eager).
#[cfg(feature = "dev")]
fn rows_run(e: &mut crate::dynamic::Dyn, n: usize, most: usize, (plen, steps, vocab): (usize, usize, usize), traced: bool) -> Result<RowsRun> {
    use crate::ffi::Error;
    use crate::sched::{ModelStep, Row};
    let before = [e.rows_replays.get(), e.rows_eager.get(), e.one_replays.get(), e.rows_late.get()];
    let mut run =
        RowsRun { logits: vec![Vec::new(); n], tokens: vec![Vec::new(); n], hist: vec![Vec::new(); n], prompts: Vec::new(), steps: Vec::new(), graphs: [0; 4] };
    {
        let (k, step) = crate::conv::Gen::as_step(e, most)?.ok_or_else(|| Error("no scheduler's step for this model".into()))?;
        if n > k {
            return err(format!("{n} rows asked for, where the memory holds {k} sequences"));
        }
        step.cold()?;
        step.trace_choices(traced);
        let pages: Vec<[i32; 1]> = (0..n).map(|r| [r as i32]).collect();
        // (room for a sequence's first `upto` tokens before each pass, as the scheduler asks for it: a pooled cache's blocks taken)
        let room = |step: &mut dyn ModelStep, r: usize, upto: usize| -> Result<()> {
            if step.grow(r as i32, upto)? {
                Ok(())
            } else {
                err(format!("no room for {upto} tokens in sequence {r}"))
            }
        };
        let r = (|| -> Result<()> {
            for (r, p) in pages.iter().enumerate() {
                let prompt: Vec<u32> = (0..plen).map(|i| ((i * 7919 + r * 104_729 + n * 31) % (vocab - 4) + 2) as u32).collect();
                room(step, r, plen)?;
                let s = step.prefill(p, 0, &prompt, true)?.ok_or_else(|| Error("a prompt's last chunk gave no sample".into()))?;
                run.logits[r].push(step.logits(0)?);
                run.tokens[r].push(s.token);
                run.prompts.push(step.expert_stats());
            }
            for i in 0..steps {
                (0..n).try_for_each(|r| room(step, r, plen + i + 1))?;
                let rows: Vec<Row> = (0..n).map(|r| Row::new(run.tokens[r][i], plen + i, &pages[r])).collect();
                let got = step.decode(&rows)?;
                for (r, s) in got.iter().enumerate() {
                    run.logits[r].push(step.logits(r)?);
                    run.tokens[r].push(s.token);
                }
                run.steps.push(step.expert_stats());
            }
            // (each row's history: the choices at every position up to it, its prompt's from the first token)
            if traced {
                for (r, h) in run.hist.iter_mut().enumerate() {
                    *h = (0..=steps).map(|j| Some((0..plen + j).map(|q| step.row_choices(r as i32, q).unwrap_or_default()).collect())).collect();
                }
            }
            Ok(())
        })();
        step.trace_choices(false);
        for p in &pages {
            step.release(p)?;
        }
        r?;
    }
    let now = [e.rows_replays.get(), e.rows_eager.get(), e.one_replays.get(), e.rows_late.get()];
    run.graphs = std::array::from_fn(|i| now[i] - before[i]);
    Ok(run)
}

/// `glyd-engine storecheck MODEL [--places N] [--rows 1,8,32] [--steps 6] [--prompt 16] [--modes copy,auto:device] [--against resident|copy] [--layout L] [--floor] [--pairs]` (development;
/// R12b, #327): batched decode of a model whose experts are in the expert cache on GPU 0 (`--places` of each layer's experts on the GPU, every one in the computer's
/// memory), against the same calls on a reference: the model with every expert on the GPU (`resident`, the default: a smaller cut of a model that does not fit), or the
/// cache in copy mode planned on the host (`copy`: the resident layer's bits, for a model larger than the GPU). For each mode (`MODE`, or `MODE:device`: the decode
/// calls planned on the GPU, src/devplan.rs) and each count of rows n (`rows_run`): n prompts run alone, then decode steps of the n rows together, from the cache's
/// cold state with its planner's times held (two runs of the same calls plan alike). A line for each, PASS or FAIL:
///   - the rows of logits against the reference's: bit for bit where the run's host computed no pair (its products all over the places: the resident layer's);
///     else on the run's own routers' choices at the kind's bound (`logits::Judge`), from a second run of the same calls with their choices traced (every pass
///     eager), whose rows must be the first run's to the bit;
///   - each decode step's statistics (`ModelStep::expert_stats`, a layer each: the step's output): the bytes read from the computer's memory for its misses (the
///     copies and the host's reads) against the distinct missed experts' bytes, within 2%: each missed expert read once a step (the copies made behind the calls
///     for later ones are said apart); the last step's layers printed;
///   - graphs: where the step of one row is a graph (every layer of the cache planned on the GPU), every decode step replays one (one row: its sequence's; n rows
///     up to the ladder's top: the graph of n rows), none runs eager and none is captured in a step; where the host plans a layer's calls the steps run eager,
///     and the line says why.
/// `--floor`: before the modes, the draw's own floor, PASS or FAIL for each count of rows: the reference again with every experts' product's sums split over K on the
/// GPU (GLYD_GPU_MOE_SLOTS: the library's step products add a sum's parts in order; the same arithmetic, its fp32 sums in another order, as the host's are), judged
/// against the reference on its own choices as a host mode's rows are, the rows with no choice apart at a tenth of the kind's bound, as every draw's noise floor is
/// held; and at least half of the rows judged so (a reordering of sums moves a choice only where the draw amplifies it: a draw whose rows mostly part at near ties
/// judges nothing). A draw past it judges no path that is not the GPU's bit for bit. `--modes none`: the floor alone.
/// `--pairs`: in each mode with a host half, a further run of the same calls with each pair the host computes against the GPU's from the same inputs (the same rows
/// of z, expert and weight: `moe::PAIRS`, the calls the host plans), each layer's and the worst pair's difference printed. Where every pair the host computes is in the
/// GPU's order (`cpu_fp4::gpu_order`), the rows and the replies are the reference's bits too, PASS or FAIL, and so are the pairs under `--pairs`.
/// DeepSeek-V4 with the release's simulated quantizations (its default) is held in three parts, as its logits case (`logits::dsv4_also`): every line above without
/// them; then the quantizing operations bit for bit (`dsv4_ref::qcheck_rows`); then each mode's rows with them against the reference with them, INFO lines.
/// At the end, the process's statistics as the server's /stats reports them (`offload::stats_field`).
#[cfg(feature = "dev")]
pub fn rows_check(a: &crate::args::Args) -> Result<()> {
    use crate::ffi::Error;
    use crate::logits::Routers;
    use crate::offload::{LayerStats, Mode, Offload};
    let dir = std::path::Path::new(a.need(1, "MODEL")?);
    let places = a.num("places", 16usize)?;
    let rows_l: Vec<usize> = a
        .flag("rows")
        .unwrap_or("1,8,32")
        .split(',')
        .map(|x| x.trim().parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error(format!("--rows {x}: a number of rows"))))
        .collect::<Result<_>>()?;
    let (steps, plen) = (a.num("steps", 6usize)?.max(1), a.num("prompt", 16usize)?.max(1));
    let modes: Vec<(Mode, bool)> = a
        .flag("modes")
        .unwrap_or("copy")
        .split(',')
        .filter(|m| m.trim() != "none")
        .map(|m| {
            let (name, device) = match m.trim().split_once(':') {
                None => (m.trim(), false),
                Some((x, "device")) => (x, true),
                Some(_) => return err(format!("--modes {m}: MODE or MODE:device")),
            };
            Mode::parse(name).map(|md| (md, device)).ok_or_else(|| Error(format!("--modes {m}: copy, cpu, split or auto")))
        })
        .collect::<Result<_>>()?;
    let against_copy = match a.flag("against") {
        None | Some("resident") => false,
        Some("copy") => true,
        Some(x) => return err(format!("--against {x}: resident or copy")),
    };
    let (floor, pairs) = (a.has("floor"), a.has("pairs"));
    let vocab = crate::runtime::config::ModelConfig::load(dir)?.num("vocab_size").unwrap_or(1000).max(16);
    let most = rows_l.iter().copied().max().unwrap_or(1);
    let o = crate::dynamic::Opts { ctx: (plen + steps + 64).next_multiple_of(256), chunk: plen.max(64), part: 0, graph: true, device: 0, layout: a.layout()? };
    let caching = |mode, device| crate::hbg_store::HbCaching { places, ram: None, offload: Offload { mode, device, ..Default::default() }, dense: 0 };
    let open = |c: Option<crate::hbg_store::HbCaching>| -> Result<crate::dynamic::Dyn> {
        let run = match c {
            Some(c) => crate::dynamic::split::open_cached(dir, &o, &[], &[0], vec![c])?,
            None => crate::dynamic::split::open(dir, &o, &[], &[0])?,
        };
        let crate::dynamic::split::Run::One(e) = run else { return err("the model on one GPU was asked for") };
        // (the planner's times held where they start: every run below begins from the cache's cold state and plans alike)
        e.stores().iter().for_each(|s| s.hold_costs());
        Ok(e)
    };
    let shape = (plen, steps, vocab);
    // (DeepSeek-V4 with the release's simulated quantizations, the product's default: held in three parts, as its logits case is (`logits::dsv4_also`, where
    // the reason is written): every judged line below without them; the quantizing operations bit for bit; the whole model with them, printed, never judged)
    let mut first = open(against_copy.then(|| caching(Mode::Copy, false)))?;
    let was = std::env::var("GLYD_V4_SIM").ok();
    let (parts, sim) = (first.simulates() == Some(true), first.sim());
    if parts {
        println!(
            "  DeepSeek-V4 with the release's simulated quantizations, held in three parts as its logits case is (logits::dsv4_also): 1. every line judged below runs without them (GLYD_V4_SIM=0, the reference too), at the kind's bound; 2. the operations that quantize, on the reference's own input, bit for bit (v4qcheck); 3. the whole model with them, each line printed as INFO, never a pass or fail: a rounding before a quantizer moves a value near a grid point's edge to the next one, so no path that is not the reference's bits before each quantizer is held to the kind's bound by it"
        );
        std::env::set_var("GLYD_V4_SIM", "0");
        drop(first);
        first = open(against_copy.then(|| caching(Mode::Copy, false)))?;
    }
    // (the reference's rows, traced: a host mode's rows are judged on each run's own choices; a traced pass runs eager, whose bits are the graphs')
    let (reference, routers) = {
        let mut e = first;
        println!(
            "{}: the reference {}, {} decode steps after prompts of {plen} tokens, {:?} rows",
            dir.display(),
            if against_copy {
                format!("the expert cache in copy mode planned on the host ({places} places a layer: the resident layer's bits)")
            } else {
                "every expert on the GPU".to_string()
            },
            steps,
            rows_l
        );
        let routers = match Routers::load(dir, &e) {
            Ok(r) => Some(r),
            Err(x) => {
                println!("  the routers could not be read ({}): a row past the kind's bound fails, its choices unjudged", x.msg);
                None
            }
        };
        if let Some(sim) = e.simulates() {
            println!("  the release's simulated quantizations {}", if sim { "on (GLYD_V4_SIM=0 turns them off)" } else { "off" });
        }
        let runs = rows_l.iter().map(|&n| rows_run(&mut e, n, most, shape, true)).collect::<Result<Vec<_>>>()?;
        (runs, routers)
    };
    let mut fails = Vec::new();
    if floor {
        // (the reference's products with each sum's K split over blocks: the library's parts, added in order, read this at each call; the engine's workspace sized for them)
        std::env::set_var("GLYD_GPU_MOE_SLOTS", "1073741824");
        let made = open(against_copy.then(|| caching(Mode::Copy, false)))
            .and_then(|mut e| rows_l.iter().map(|&n| rows_run(&mut e, n, most, shape, true)).collect::<Result<Vec<_>>>());
        std::env::remove_var("GLYD_GPU_MOE_SLOTS");
        let made = made.map_err(|x| x.context("--floor: the reference with its experts' sums split over K"))?;
        for ((&n, r), f) in rows_l.iter().zip(&reference).zip(&made) {
            let tag = format!("{n} rows, the draw's floor (the reference again, every experts' product's sums split over K on the GPU: the same arithmetic in another fp32 order)");
            let moved = r.logits.iter().flatten().zip(f.logits.iter().flatten()).any(|(x, y)| x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()));
            if !moved {
                println!("PASS {tag}: no bit moved (none of this model's experts' products is split: a K under 512, or a product the library never splits, FP8's), not measured");
                continue;
            }
            let floor_bound = (crate::logits::BESIDE_KL.0 / 10.0, crate::logits::BESIDE_KL.1 / 10.0);
            let (jd, parted) = judge_rows(r, f, steps, routers.as_ref(), floor_bound)?;
            let judged = jd.held + jd.reported + jd.failed;
            let ok = jd.ok() && 2 * jd.held >= judged;
            jd.print(&format!("{tag}: the rows against the reference's on the run's own choices ({judged} rows; {} judged with no choice apart)", jd.held), ok);
            for (q, j) in parted {
                println!("  sequence {q} parts from the reference at its row {j} (the rows after it run on other tokens: not compared)");
            }
            if !ok {
                println!("  (a draw past a tenth of the kind's bound against its own sums in another order, or whose rows mostly part at near ties, judges no path that is not the GPU's bit for bit)");
                fails.push(format!("{n} rows: the draw's floor"));
            }
        }
    }
    for &(mode, device) in &modes {
        let what = format!("{}{}", mode.name(), if device { ", the decode calls planned on the GPU" } else { "" });
        let mut e = open(Some(caching(mode, device)))?;
        let stores = e.stores();
        if stores.is_empty() {
            return err(format!("{}: no layer's experts are in the expert cache ({places} places a layer)", dir.display()));
        }
        // (the scheduler's step made first: its graphs of decode steps are captured there, and the ladder's top is known then)
        crate::conv::Gen::as_step(&mut e, most)?.ok_or_else(|| Error("no scheduler's step for this model".into()))?;
        let (planned, eb, graphed, top) =
            (stores.iter().map(|s| s.device_layers()).sum::<usize>(), stores[0].expert_bytes(), e.has_graph(), e.rows_graph_top());
        drop(stores);
        // (why a decode step of n rows runs eager where it does: the host plans the calls, or the description takes no graph of n rows)
        let eager_why = |n: usize| -> &'static str {
            if !graphed {
                "the host plans the calls, reading the router's choices there, a wait each call that no graph holds"
            } else if top < 2 {
                "the description takes no graph of several rows: its decode rows have no tables (no operation reads a ring), and a call of more than the plan's 8 rows is the host's"
            } else if n > top {
                "more rows than the ladder's top"
            } else {
                ""
            }
        };
        println!(
            "== {what}: {places} places a layer, an expert {:.2} MB; {}",
            eb as f64 / 1e6,
            if graphed {
                format!("the decode step of one row one graph ({planned} layers planned on the GPU); steps of 2 to {top} rows a graph of their rows")
            } else {
                format!("the decode steps eager ({planned} layers planned on the GPU): {}", eager_why(2))
            }
        );
        for (i, &n) in rows_l.iter().enumerate() {
            let got = rows_run(&mut e, n, most, shape, false)?;
            let r = &reference[i];
            let tag = format!("{n} rows, {what}");
            // (the rows against the reference's: bit for bit where the host computed no pair, else judged on the run's own choices)
            let hosted: u64 = got.prompts.iter().chain(&got.steps).flatten().map(|l| l.host_pairs).sum();
            let rows = |x: &RowsRun| x.logits.iter().flatten().map(|v| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>()).collect::<Vec<_>>();
            if hosted == 0 {
                let (mut differ, mut worst, mut values) = (0usize, 0f32, 0usize);
                for (x, y) in r.logits.iter().flatten().zip(got.logits.iter().flatten()) {
                    values += x.len();
                    for (p, q) in x.iter().zip(y) {
                        if p.to_bits() != q.to_bits() {
                            differ += 1;
                            worst = worst.max((p - q).abs());
                        }
                    }
                }
                let ok = differ == 0 && r.tokens == got.tokens;
                println!(
                    "{} {tag}: no pair computed by the host: {differ} of {values} logits differ from the reference's (the largest by {worst:e}), the tokens {}",
                    if ok { "PASS" } else { "FAIL" },
                    if r.tokens == got.tokens { "the same" } else { "differ" }
                );
                if !ok {
                    fails.push(format!("{tag}: logits"));
                }
            } else {
                let tr = rows_run(&mut e, n, most, shape, true)?;
                if rows(&tr) != rows(&got) || tr.tokens != got.tokens {
                    println!("FAIL {tag}: the run with its choices traced (eager) gave other rows than the run of the same calls");
                    fails.push(format!("{tag}: traced run"));
                }
                let (jd, parted) = judge_rows(r, &tr, steps, routers.as_ref(), crate::logits::BESIDE_KL)?;
                let ok = jd.ok();
                jd.print(
                    &format!(
                        "{tag}: {hosted} pairs computed by the host; the rows against the reference's on the run's own choices ({} rows)",
                        jd.held + jd.reported + jd.failed
                    ),
                    ok,
                );
                for (s, j) in parted {
                    println!("  sequence {s} parts from the reference at its row {j} (the rows after it run on other tokens: not compared)");
                }
                if !ok {
                    fails.push(format!("{tag}: the kind's bound"));
                }
                // (every pair the host computed in the GPU's order, `cpu_fp4::gpu_order`: the reference's bits and its replies, whatever pairs the host took)
                if e.stores().iter().all(|s| s.host_is_gpu()) {
                    let (mut differ, mut values) = (0usize, 0usize);
                    for (x, y) in r.logits.iter().flatten().zip(got.logits.iter().flatten()) {
                        values += x.len();
                        differ += x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                    }
                    let parts = r.tokens.iter().zip(&got.tokens).filter(|(a, b)| a != b).count();
                    let ok = differ == 0 && parts == 0;
                    println!(
                        "{} {tag}: every pair the host computed is in the GPU's order: {differ} of {values} logits differ from the reference's bits, {parts} of {n} replies differ",
                        if ok { "PASS" } else { "FAIL" }
                    );
                    if !ok {
                        fails.push(format!("{tag}: the GPU's order"));
                    }
                }
            }
            // (each decode step's bytes read for its misses against the distinct missed experts' bytes)
            let (mut over, mut most_off) = (0usize, 0f64);
            for st in &got.steps {
                let t = LayerStats::sum(st);
                let off = match (t.miss_bytes(), t.missed_bytes) {
                    (_, m) if m > 0 => t.miss_bytes() as f64 / m as f64 - 1.0,
                    (0, 0) => 0.0,
                    _ => f64::INFINITY,
                };
                over += (off.abs() > 0.02) as usize;
                most_off = if off.abs() > most_off.abs() { off } else { most_off };
            }
            let t = LayerStats::sum(got.steps.iter().flatten());
            let per = |x: u64| x as f64 / steps as f64;
            println!(
                "{} {tag}: a decode step read {:.1} MB from the computer's memory for its misses, the distinct missed experts' {:.1} MB ({:+.2}%; {over} of {steps} steps past 2%, the most {:+.2}%); a step {:.1} experts asked for, {:.1} found, {:.1} copied, {:.1} by the host ({:.1} pairs), {:.1} copied behind for later calls ({:.1} MB, apart)",
                if over == 0 { "PASS" } else { "FAIL" },
                per(t.miss_bytes()) / 1e6,
                per(t.missed_bytes) / 1e6,
                if t.missed_bytes > 0 { 100.0 * (t.miss_bytes() as f64 / t.missed_bytes as f64 - 1.0) } else { 0.0 },
                100.0 * most_off,
                per(t.reads),
                per(t.hits),
                per(t.copies),
                per(t.host),
                per(t.host_pairs),
                per(t.ahead),
                per(t.ahead_bytes) / 1e6
            );
            if over > 0 {
                fails.push(format!("{tag}: bytes"));
            }
            if let Some(last) = got.steps.last() {
                println!("  the last step's layers (the step's output): {}", last.iter().enumerate().map(|(l, s)| s.json(l)).collect::<Vec<_>>().join(" "));
            }
            // (graphs: where the step of one row is one, every decode step of one row replays its sequence's graph and every step of 2 to `top` rows the graph of its rows,
            // none eager; else no step replays one, and the line says why)
            let [replays, eager, ones, late] = got.graphs;
            let s = steps as u64;
            let ok = late == 0
                && match n {
                    1 => ones == if graphed { s } else { 0 },
                    n if graphed && n <= top => replays == s && eager == 0,
                    _ => replays == 0,
                };
            let why = if n == 1 && graphed || n > 1 && graphed && n <= top { "" } else { eager_why(n) };
            println!(
                "{} {tag}: decode steps replayed from a CUDA graph {}, run eager {} of {steps}; graphs captured in a step {late}{}",
                if ok { "PASS" } else { "FAIL" },
                if n == 1 { ones } else { replays },
                if n == 1 { s - ones } else { eager },
                if why.is_empty() { String::new() } else { format!(" (eager: {why})") }
            );
            if !ok {
                fails.push(format!("{tag}: graphs"));
            }
            if pairs && mode != Mode::Copy {
                pair_lines(&mut e, n, most, shape, &tag)?;
            }
        }
    }
    if parts {
        match was {
            Some(v) => std::env::set_var("GLYD_V4_SIM", v),
            None => std::env::remove_var("GLYD_V4_SIM"),
        }
        match crate::dsv4_ref::qcheck_rows(sim, 64) {
            Ok(()) => println!("PASS part 2: the operations that quantize as the release does, on the reference's own input: no element differs"),
            Err(x) => {
                println!("FAIL part 2: {}", x.msg);
                fails.push("part 2: the quantizing operations".into());
            }
        }
        let sims = if modes.is_empty() {
            Vec::new()
        } else {
            let mut r = open(against_copy.then(|| caching(Mode::Copy, false)))?;
            rows_l.iter().map(|&n| rows_run(&mut r, n, most, shape, true)).collect::<Result<Vec<_>>>()?
        };
        for &(mode, device) in &modes {
            let mut e = open(Some(caching(mode, device)))?;
            crate::conv::Gen::as_step(&mut e, most)?.ok_or_else(|| Error("no scheduler's step for this model".into()))?;
            for (i, &n) in rows_l.iter().enumerate() {
                let got = rows_run(&mut e, n, most, shape, true)?;
                let (jd, _) = judge_rows(&sims[i], &got, steps, routers.as_ref(), crate::logits::BESIDE_KL)?;
                jd.print_as(
                    "INFO",
                    &format!(
                        "part 3: {n} rows, {}{}, the whole model with the release's simulated quantizations against the reference with them, on the run's own choices",
                        mode.name(),
                        if device { ", the decode calls planned on the GPU" } else { "" }
                    ),
                );
            }
        }
    }
    // (the process's figures of the cache's layers since it started: the server's /stats field)
    let field = crate::offload::stats_field();
    println!(
        "/stats's experts field: {} layers, {} bytes of JSON; {}",
        crate::offload::process_totals().len(),
        field.len(),
        field.chars().take(400).collect::<String>()
    );
    if fails.is_empty() {
        println!("{}: every check passed", dir.display());
        Ok(())
    } else {
        err(format!("{}: {} failed: {}", dir.display(), fails.len(), fails.join("; ")))
    }
}

/// `glyd-engine floortrace MODEL [--tokens 16 | --sequence T,T,...] [--ops L] [--chunk N]` (development, #327): where a draw amplifies a reordering of its sums.
/// The model with every expert on GPU 0 runs a prompt twice, as made and with every experts' product's sums split over K (GLYD_GPU_MOE_SLOTS, as `storecheck
/// --floor`), each layer's residual traced; for each layer, the two runs' residuals' difference over the first run's (each position's, the first position's and the
/// most), and the rows whose router chose other experts there; `--ops L`: each operation of layer L the same way, slot by slot. `--chunk N`: the second run the
/// same prompt in passes of N rows instead (every product, attention and recurrence at other row counts: another order of a model with no experts' sums to
/// split). `--sequence`: the prompt is those tokens (a sequence `usercheck --ref` served).
#[cfg(feature = "dev")]
pub fn floor_trace(a: &crate::args::Args) -> Result<()> {
    let dir = std::path::Path::new(a.need(1, "MODEL")?);
    let ops = a.flag("ops").map(|x| x.parse::<usize>().map_err(|_| crate::ffi::Error(format!("--ops {x}: a layer")))).transpose()?;
    let vocab = crate::runtime::config::ModelConfig::load(dir)?.num("vocab_size").unwrap_or(1000).max(16);
    let tokens: Vec<u32> = match a.flag("sequence") {
        Some(t) => t.split(',').map(|x| x.trim().parse::<u32>().map_err(|_| crate::ffi::Error(format!("--sequence {x}: a token")))).collect::<Result<_>>()?,
        None => (0..a.num("tokens", 16usize)?.max(1)).map(|i| ((i * 7919 + 13) % (vocab - 4) + 2) as u32).collect(),
    };
    let n = tokens.len().max(1);
    let chunk =
        a.flag("chunk").map(|x| x.parse::<usize>().ok().filter(|&c| c > 0).ok_or_else(|| crate::ffi::Error(format!("--chunk {x}: rows")))).transpose()?;
    let o = crate::dynamic::Opts { ctx: n + 64, chunk: n.max(64), part: 0, graph: false, device: 0, layout: a.layout()? };
    type Traced = (Vec<Vec<u16>>, Vec<crate::dynamic::Routes>, Vec<(String, Vec<Vec<u16>>)>);
    let run = |split: bool| -> Result<Traced> {
        if split && chunk.is_none() {
            std::env::set_var("GLYD_GPU_MOE_SLOTS", "1073741824");
        }
        let o = crate::dynamic::Opts { chunk: chunk.filter(|_| split).unwrap_or(o.chunk), ..o };
        let r = (|| -> Result<Traced> {
            // (loaded as `usercheck --ref` loads it: by its description's loader on the dynamic route, else by its family's at penguin)
            let text = std::fs::read_to_string(dir.join("config.json")).map_err(|x| crate::ffi::Error(format!("{}: {x}", dir.display())))?;
            let mut e = match crate::dynamic::split::family(&text) {
                None => crate::logits::load_dyn(crate::logits::case_of_dir(dir)?, dir, &o, "penguin")?,
                Some(_) => match crate::dynamic::split::open(dir, &o, &[], &[0])? {
                    crate::dynamic::split::Run::One(e) => e,
                    _ => return err("the model on one GPU was asked for"),
                },
            };
            e.trace_layers(true);
            e.trace_routes(true);
            e.trace_ops(ops);
            e.prefill(&tokens)?;
            Ok((e.trace_layers(false), e.trace_routes(false), e.trace_ops(None)))
        })();
        std::env::remove_var("GLYD_GPU_MOE_SLOTS");
        r
    };
    let ((la, ra, oa), (lb, rb, ob)) = (run(false)?, run(true)?);
    // (a prompt in passes: each layer's trace a pass at a time, its passes' rows joined in order; and each layer's operations alike)
    let join =
        |v: Vec<Vec<u16>>, per: usize| -> Vec<Vec<u16>> { (0..per).map(|l| v.iter().skip(l).step_by(per.max(1)).flatten().copied().collect()).collect() };
    let lb = if lb.len() > la.len() { join(lb, la.len()) } else { lb };
    let ob: Vec<(String, Vec<Vec<u16>>)> = if ob.len() > oa.len() && !oa.is_empty() {
        (0..oa.len())
            .map(|i| {
                let parts: Vec<&(String, Vec<Vec<u16>>)> = ob.iter().skip(i).step_by(oa.len()).collect();
                (parts[0].0.clone(), (0..parts[0].1.len()).map(|sl| parts.iter().flat_map(|p| p.1[sl].iter().copied()).collect()).collect())
            })
            .collect()
    } else {
        ob
    };
    if chunk.is_some() && ra.len() != rb.len() {
        println!("  (the routers' choices are compared where both runs took the prompt in one pass: not here)");
    }
    let f = |h: u16| f32::from_bits((h as u32) << 16) as f64;
    // (each position's |a - b| / |a| over a row of `w` values, the first position's and the most)
    let rel = |x: &[u16], y: &[u16], w: usize| -> (f64, f64) {
        let per: Vec<f64> = x
            .chunks(w)
            .zip(y.chunks(w))
            .map(|(p, q)| {
                let (d, m) = p.iter().zip(q).fold((0f64, 0f64), |(d, m), (&u, &v)| (d + (f(u) - f(v)).powi(2), m + f(u).powi(2)));
                (d / m.max(1e-300)).sqrt()
            })
            .collect();
        (per.first().copied().unwrap_or(0.0), per.iter().copied().fold(0.0, f64::max))
    };
    println!(
        "{}: a prompt of {n} tokens, as made against {}: each layer's residual's difference (of the first run's)",
        dir.display(),
        chunk.map_or("its experts' sums split over K".to_string(), |c| format!("the same prompt in passes of {c} rows"))
    );
    for (l, (x, y)) in la.iter().zip(&lb).enumerate() {
        let w = x.len() / n;
        let (first, most) = rel(x, y, w);
        let flips: usize = ra
            .iter()
            .zip(&rb)
            .filter(|_| ra.len() == rb.len())
            .filter(|(p, _)| p.0 == l)
            .map(|(p, q)| {
                let k = p.1;
                (0..p.2.len() / k)
                    .filter(|&t| {
                        let (mut u, mut v) = (p.2[t * k..(t + 1) * k].to_vec(), q.2[t * k..(t + 1) * k].to_vec());
                        (u.sort_unstable(), v.sort_unstable());
                        u != v
                    })
                    .count()
            })
            .sum();
        println!("  layer {l:2}: position 0 {first:.3e}, the most {most:.3e}; rows routed apart here {flips}");
    }
    for ((name, x), (_, y)) in oa.iter().zip(&ob) {
        let cells: Vec<String> = x
            .iter()
            .zip(y)
            .zip(crate::dynamic::TRACED.iter())
            .filter(|((p, _), _)| !p.is_empty())
            .map(|((p, q), sl)| {
                let (first, most) = rel(p, q, p.len() / n);
                format!("{sl:?} {first:.2e}/{most:.2e}")
            })
            .collect();
        println!("  layer {} op {name}: {}", ops.unwrap_or(0), cells.join(", "));
    }
    Ok(())
}

/// `rows_check`'s judgment of a run's rows (`got`, its choices traced) against the reference's (`r`) on the run's own choices (`logits::Judge`, the rows with no choice
/// apart at `bound`): each sequence's rows
/// while its tokens are the reference's, and the row where they first differ; with each sequence that parts and the row where.
#[cfg(feature = "dev")]
fn judge_rows(
    r: &RowsRun,
    got: &RowsRun,
    steps: usize,
    routers: Option<&crate::logits::Routers>,
    bound: (f64, f64),
) -> Result<(crate::logits::Judge, Vec<(usize, usize)>)> {
    use crate::logits::{Judge, Judged};
    let (mut judged, mut parted) = (Vec::new(), Vec::new());
    for s in 0..r.logits.len() {
        for j in 0..=steps {
            judged.push(Judged { alone: &r.logits[s][j], beside: &got.logits[s][j], choices: (r.hist[s][j].clone(), got.hist[s][j].clone()) });
            if r.tokens[s][j] != got.tokens[s][j] {
                parted.push((s, j));
                break;
            }
        }
    }
    Ok((Judge::of_at(&judged, routers, bound)?, parted))
}

/// `rows_check --pairs`: the calls of `n` rows again on `e` (`rows_run`) with each pair the host computes compared with the GPU's from the same inputs (`moe::PAIRS`:
/// every call the host plans, each of its k choices alone in copy mode and in cpu mode with the layer's places emptied), each layer's figures and the worst pair's
/// printed (information: the rows' verdict is the judged run's). The run's own rows are not judged (the comparison's calls move the cache's places).
#[cfg(feature = "dev")]
fn pair_lines(e: &mut crate::dynamic::Dyn, n: usize, most: usize, shape: (usize, usize, usize), tag: &str) -> Result<()> {
    let lock = || crate::moe::PAIRS.lock().map_err(|_| crate::ffi::Error("the pairs' lock".into()));
    *lock()? = Some(Default::default());
    let r = rows_run(e, n, most, shape, false);
    let all = lock()?.take().unwrap_or_default();
    r?;
    if all.is_empty() {
        println!("  {tag}: pairs: none compared (no call of a layer with a host half planned on the host)");
        return Ok(());
    }
    let (mut pairs, mut values, mut most_u, mut over, mut far, mut worst) = (0usize, 0usize, 0u32, [0usize; 3], 0usize, (0f64, 0usize));
    for (&l, d) in &all {
        pairs += d.pairs;
        values += d.values;
        most_u = most_u.max(d.most);
        (0..3).for_each(|i| over[i] += d.over[i]);
        far += d.far;
        if d.worst > worst.0 {
            worst = (d.worst, l);
        }
        println!(
            "  {tag}: pairs of layer {l}, the host's against the GPU's from the same inputs: {} pairs of {} calls, {} values; the most {} last places apart (bf16, the pair's row); {} more than 1, {} more than 4, {} more than 16; the largest difference {:.2e} of the pair's largest value; {} pairs more than 16 apart somewhere{}",
            d.pairs,
            d.calls,
            d.values,
            d.most,
            d.over[0],
            d.over[1],
            d.over[2],
            d.worst,
            d.far,
            d.first.map_or(String::new(), |(c, t, j, x, u)| format!(", the first: call {c}, token {t}, choice {j}, expert {x}, {u} last places"))
        );
    }
    println!(
        "  {tag}: pairs, every layer: {pairs} pairs the host computed against the GPU's from the same inputs, {values} values; the most {most_u} last places apart; {} more than 1, {} more than 4, {} more than 16; the worst pair's largest difference {:.2e} of its largest value (layer {}); {far} pairs more than 16 apart somewhere",
        over[0], over[1], over[2], worst.0, worst.1
    );
    // (where every host half adds its products in the GPU's order, `cpu_fp4::gpu_order`, each pair is the GPU's to the bit: the host's decoding of the experts, its
    // activation and its sums all the GPU's)
    if e.stores().iter().all(|s| s.host_is_gpu()) {
        let ok = most_u == 0;
        println!(
            "{} {tag}: every pair the host computed is in the GPU's order (its tensor cores' sums replayed): {pairs} pairs, the most {most_u} last places apart",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            return err(format!("{tag}: pairs the host computed in the GPU's order are not the GPU's: the most {most_u} last places apart"));
        }
    }
    Ok(())
}

/// The planner's decode step for `rows` rows of the model at `dir` on this machine, `places` of each layer's experts on the GPU and every expert in the computer's memory (src/plan.rs `speed_routed`, the
/// router's choices taken as uniform: a random model's), in ms; or why the planner gives none (`serve`'s plan for the rows, its places made `places`).
#[cfg(feature = "dev")]
fn planned_step(dir: &std::path::Path, places: usize, rows: usize, positions: f64) -> std::result::Result<f64, String> {
    let words = ["serve".to_string(), dir.display().to_string(), "--users".into(), rows.to_string(), "--no-draft".into()];
    let f = crate::plan::planned(&crate::args::Args::from(words)).map_err(|r| r.what)?;
    // (the planner refusing every option: the reasons it gives)
    let c = f.plan.chosen.as_ref().ok_or_else(|| {
        let why: Vec<String> =
            f.plan.options.iter().filter_map(|o| o.why.as_ref().map(|w| format!("{}: {w}", o.level))).chain(f.plan.notes.iter().cloned()).collect();
        format!("the planner has no plan ({})", if why.is_empty() { "it gives no reason".to_string() } else { why.join("; ") })
    })?;
    let mut lp = c.load.clone().ok_or("no plan to load")?;
    let sp = lp.spread.as_mut().ok_or("the plan is not the dynamic route's")?;
    if sp.host_bytes == 0 {
        return Err("the plan holds every expert on the GPU".into());
    }
    sp.places.iter_mut().for_each(|p| *p = places);
    let main = (0..f.machine.devices.len()).min_by_key(|&i| (std::cmp::Reverse(f.machine.devices[i].free), i)).ok_or("no GPU")?;
    let s = crate::plan::speed_routed(&f.shape, &f.machine, main, &lp, positions, rows, 1.0);
    if s > 0.0 {
        Ok(1e3 / s)
    } else {
        Err("the planner's speed is 0".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stack of three experts in the tiered layout (weights with exponents enough to need every tier and literals, so the blocks' lengths differ) cut into places: each expert's place, read as a pack of its own with the
    /// offsets the GPU adds (blocks from the place's start), decodes to that expert's weights, holds where the decode reads, and keeps each block's word alignment (the packer's flag depends on it).
    #[test]
    fn a_tiered_experts_place_decodes_to_its_own_weights() {
        let (experts, rows, cols) = (3usize, 128usize, 64usize);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // (expert e's exponents spread by e: the third's blocks the longest)
        let w: Vec<u16> = (0..experts * rows * cols)
            .map(|i| {
                let (e, r) = (i / (rows * cols), next());
                let exp = 120 + (r % (4 + 6 * e as u64)) as u16;
                ((r >> 32) as u16 & 0x8000) | (exp << 7) | ((r >> 40) as u16 & 0x7F)
            })
            .collect();
        let p = glyd_gpu::pack::pack_tiered_checked(&w, experts * rows, cols).expect("a lossless pack");
        assert!(p.block_base[..experts * rows * cols / 1024].iter().any(|&v| v < 0), "some step takes the general decode (its flag)");
        let pl = TieredPlaces::of(p.clone(), experts).unwrap();
        assert_eq!(pl.strides(), [(pl.steps * 1280) as u64, pl.stride as u64, ((pl.steps + 1) * 4) as u64]);
        assert!(pl.stride.is_multiple_of(128) && pl.blocks.len() == experts * pl.stride);
        for e in 0..experts {
            let one = pl.expert(e);
            let mut out = vec![0u16; rows * cols];
            assert!(glyd_gpu::pack::unpack_tiered(&one, &mut out), "expert {e} decodes");
            assert_eq!(out, w[e * rows * cols..(e + 1) * rows * cols], "expert {e}'s weights");
            assert!(glyd_gpu::pack::tiered_blocks_hold(&one.data, &one.blocks, &one.block_base), "expert {e}'s place holds the decode's reads");
            for j in 0..=pl.steps {
                let (a, b) = (one.block_base[j], p.block_base[e * pl.steps + j]);
                assert_eq!(
                    (a < 0, glyd_gpu::pack::block_start(a) % 4),
                    (b < 0 && j < pl.steps, glyd_gpu::pack::block_start(b) % 4),
                    "expert {e} step {j}: flag and alignment"
                );
            }
        }
        // (a stack that is not whole experts' is refused)
        assert!(TieredPlaces::of(p, 5).is_err());
    }
}

//! The plan of a cluster of Macs (`glyd cluster`, #200): `fit MODEL --machine FILE` where every GPU of FILE is an Apple GPU. Each GPU is one stage on the
//! Metal backend (`rangeworker` on a Mac), sized as that backend holds the model: the weights as the files store them (a matrix stored bf16 as bf16; f16,
//! f32 and FP8 as f32, the backend's form of them; a save's packs as saved), every layer's keys and values in f32 for each session, and the process's
//! own (`host_own`), within what the GPU may take of the computer's memory: its free bytes in the machine file (the working-set limit at most) and the
//! computer's free memory less the margin kept for the system, the same memory, counted once. Every weight is resident: nothing is kept in the
//! computer's memory apart, experts included (a stage that does not hold its layers whole is refused). The layers are cut where a stage may begin
//! (`sizing::stage_starts`), each GPU's share in proportion to its room. Nothing here runs a kernel: the stage's own load checks again.
use super::{host_margin, host_own, FitReport, Machine, MarginFor, Vendor, SCHEMA};
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{Body, Mixer};
use crate::ui::{gib, Refusal};
use std::path::Path;

/// The most a GPU of a machine file may hold, in all or free: 1 TiB (as a cluster member's report is bounded).
pub const MAX_GPU_BYTES: u64 = 1 << 40;
/// The most a machine file's computer may have free: 64 TiB.
pub const MAX_RAM_BYTES: u64 = 64 << 40;
/// The longest context planned: positions are u32 on the Apple GPU.
pub const MAX_CONTEXT: usize = u32::MAX as usize;
/// The most sessions planned at once.
pub const MAX_USERS: usize = 1 << 16;

/// A machine file's numbers as a plan may take them: each GPU's total at most `MAX_GPU_BYTES` and its free at most its total; the computer's free memory at
/// most `MAX_RAM_BYTES` (a hand-written file may say anything; one `glyd cluster` writes is bounded so already).
pub fn bounded(m: &Machine) -> Result<(), String> {
    for (k, g) in m.devices.iter().enumerate() {
        if g.total > MAX_GPU_BYTES {
            return Err(format!("GPU {k} says {} in all, past the {} a GPU may have", gib(g.total), gib(MAX_GPU_BYTES)));
        }
        if g.free > g.total {
            return Err(format!("GPU {k} says {} free of {} in all", gib(g.free), gib(g.total)));
        }
    }
    if m.ram_free > MAX_RAM_BYTES {
        return Err(format!("the computer says {} of memory free, past the {} planned for", gib(m.ram_free), gib(MAX_RAM_BYTES)));
    }
    Ok(())
}

/// What the Metal backend holds of a model: each layer's weights' bytes and its keys' and values' bytes a token (f32), the embedding's bytes, and the
/// rest's (the head and the final norm) on the last stage; with a tied head the last stage holds the embedding as its head too.
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    pub layers: Vec<(u64, u64)>,
    pub embed: u64,
    pub rest: u64,
    pub tied: bool,
}

/// One Apple GPU's stage: its layers [a, b) and what it holds of the computer's memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub layers: (usize, usize),
    pub weights: u64,
    pub kv: u64,
    pub own: u64,
}

impl Stage {
    /// Its bytes in all (saturated: a sum past u64's range is more than any GPU has, never a small wrapped number).
    pub fn need(&self) -> u64 {
        self.weights.saturating_add(self.kv).saturating_add(self.own)
    }
}

/// A tensor's bytes as the Metal backend holds it: bf16 as stored, a float of another width as f32 (`seam::Mat` keeps a matrix bf16 only where every value
/// is bf16's), any other type (a save's codes and scales) as saved.
fn held_bytes(dtype: &str, shape: &[u64], stored: u64) -> u64 {
    let n = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).unwrap_or(u64::MAX);
    match dtype {
        "BF16" => n.saturating_mul(2),
        "F16" | "F32" | "F64" => n.saturating_mul(4),
        d if d.starts_with("F8") => n.saturating_mul(4),
        _ => stored,
    }
}

/// Where a layer's tensors are named: the prefix before the layer's number in the description's names ("model.layers."), from its first block's.
fn layer_prefix(d: &Described) -> Option<String> {
    d.blocks.iter().flatten().find_map(|(_, s)| {
        let Source::Tensor(name) = s else { return None };
        let at = name.find("layers.")? + "layers.".len();
        name[at..].starts_with(|c: char| c.is_ascii_digit()).then(|| name[..at].to_string())
    })
}

/// The layer a tensor of `name` is of, where it is named under `prefix`.
fn layer_of(name: &str, prefix: &str) -> Option<usize> {
    name.strip_prefix(prefix)?.split('.').next()?.parse().ok()
}

/// What the Metal backend holds of the model whose files are in `dir` and whose description is `d`, read from the files' headers (no weight is read).
pub fn held(dir: &Path, d: &Described) -> Result<Held, String> {
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| format!("{}: its weight files: {e}", dir.display()))?;
    // (each layer is one mixer block and what follows it: a layer's mixer is its first block)
    let nl = d.desc.blocks.iter().filter(|b| matches!(b.body, Body::Mixer(_))).count();
    if nl == 0 {
        return Err("the description has no layers".into());
    }
    let mut layers = vec![(0u64, 0u64); nl];
    let mut seen = 0usize;
    for b in &d.desc.blocks {
        if let Body::Mixer(m) = &b.body {
            if let Mixer::Attention(a) = m {
                layers[seen].1 += 4 * (a.kv_heads * (a.head_dim + a.v_head_dim)) as u64;
            }
            seen += 1;
        }
    }
    let prefix = layer_prefix(d).ok_or("the description names no layer's tensors")?;
    // (a role's tensor by its name, or a save's pack of it: `model.embed_tokens.weight` is packed as `model.embed_tokens.glyd_data` and its kin)
    let of = |name: &str, role: &str| name == role || name.strip_prefix(role.strip_suffix(".weight").unwrap_or(role)).is_some_and(|r| r.starts_with(".glyd_"));
    let (mut embed, mut rest, mut packed_embed) = (0u64, 0u64, false);
    for name in ck.names().map(str::to_string).collect::<Vec<_>>() {
        let Some((_, t)) = ck.get(&name) else { continue };
        let bytes = held_bytes(&t.dtype, &t.shape, t.bytes);
        match layer_of(&name, &prefix) {
            Some(l) if l < nl => layers[l].0 += bytes,
            // (draft layers past the model's, and towers named otherwise: no stage loads them)
            Some(_) => {}
            None if name == d.embed => embed += bytes,
            None if of(&name, &d.embed) => packed_embed = true,
            None if d.head.as_ref().is_some_and(|h| of(&name, h)) || of(&name, &d.final_norm) => rest += bytes,
            None => {}
        }
    }
    // (a save's packed embedding is decoded once as the model loads and held as bf16 rows, `MetalModel::load_cut`: the vocabulary's at least)
    if packed_embed {
        embed = 2 * (d.desc.vocab as u64) * (d.desc.hidden as u64);
    }
    if embed == 0 {
        return Err(format!("{}: no tensor {} (the embedding)", dir.display(), d.embed));
    }
    Ok(Held { layers, embed, rest, tied: d.head.is_none() })
}

/// The stages of `h` over GPUs of `room` bytes each (what a stage may hold, its process's own included), at `ctx` tokens for `users` sessions: one where
/// the GPU of the most room holds the whole model, else one a GPU, each GPU's share of the model's bytes in proportion to its room, cut only where a stage
/// may begin (`starts`, empty: anywhere). Each stage holds its layers' weights, their keys and values for every session, the embedding on the first, the head
/// and the final norm (and a tied head's embedding) on the last, and the process's own (`host_own` of its weights). Refused in words where a stage does not
/// fit its GPU.
/// Each GPU's room: its free bytes (the working set at most) and its own computer's free memory less the margin, the same memory counted once; each Mac of
/// a cluster its own (`Device::ram_free`), else the machine's (#1316: the least of the members' for all gave unequal Macs equal shares).
pub fn rooms(m: &Machine, margin: u64) -> Vec<u64> {
    m.devices.iter().map(|g| g.free.min(g.ram_free.unwrap_or(m.ram_free).saturating_sub(margin))).collect()
}

///
/// Where the GPUs read their memory at `rates` that differ, the layers are cut for the least time a token takes through all of them
/// (`sizing::plan_cuts_rated`'s rule, #200) where the stages so cut fit their GPUs; empty or equal rates leave the memory's share.
pub fn stages(h: &Held, room: &[u64], rates: &[f64], ctx: usize, users: usize, starts: &[bool]) -> Result<(Vec<usize>, Vec<Stage>), String> {
    let (n, nl) = (room.len(), h.layers.len());
    let per = (ctx as u64).saturating_mul(users.max(1) as u64);
    let stage = |a: usize, b: usize| {
        // (every sum saturates: a huge context or count of sessions is a stage that does not fit, never one that wraps to fitting)
        let mut w: u64 = h.layers[a..b].iter().fold(0u64, |s, x| s.saturating_add(x.0));
        if a == 0 {
            w = w.saturating_add(h.embed);
        }
        if b == nl {
            w = w.saturating_add(h.rest).saturating_add(if h.tied && a > 0 { h.embed } else { 0 });
        }
        let kv = h.layers[a..b].iter().fold(0u64, |s, x| s.saturating_add(x.1.saturating_mul(per)));
        Stage { layers: (a, b), weights: w, kv, own: host_own(w) }
    };
    if n == 0 {
        return Err("no GPU".into());
    }
    // (the GPU of the most room, the first of equals)
    let main = (0..n).max_by_key(|&k| (room[k], std::cmp::Reverse(k))).unwrap_or(0);
    let whole = stage(0, nl);
    // (a saturated need is past every GPU, whatever its room says)
    let fits = |s: &Stage, r: u64| s.need() < u64::MAX && s.need() <= r;
    if fits(&whole, room[main]) {
        return Ok((vec![main], vec![whole]));
    }
    if n > nl {
        return Err(format!("{n} GPUs for {nl} layers: a stage holds one layer at least"));
    }
    let may = |c: usize| starts.get(c).copied().unwrap_or(true);
    // (each layer's bytes as a stage holds them, the embedding with the first and the head with the last)
    let cost = |l: usize| h.layers[l].0.saturating_add(h.layers[l].1.saturating_mul(per));
    let total: u64 =
        (0..nl).fold(0u64, |s, l| s.saturating_add(cost(l))).saturating_add(h.embed).saturating_add(h.rest).saturating_add(if h.tied { h.embed } else { 0 });
    if let Some(classes) = super::sizing::rate_classes(rates).filter(|c| c.len() == n) {
        let mut per: Vec<u64> = (0..nl).map(cost).collect();
        per[0] = per[0].saturating_add(h.embed);
        per[nl - 1] = per[nl - 1].saturating_add(h.rest).saturating_add(if h.tied { h.embed } else { 0 });
        // (each process's own at most what the whole model's would be)
        let left: Vec<(i32, u64)> = room.iter().enumerate().map(|(k, r)| (k as i32, r.saturating_sub(whole.own))).collect();
        if let Some((cuts, _)) = super::sizing::by_time(&per, 0, &left, &classes, starts) {
            let bounds: Vec<usize> = std::iter::once(0).chain(cuts).chain([nl]).collect();
            let out: Vec<Stage> = bounds.windows(2).map(|w| stage(w[0], w[1])).collect();
            if out.iter().zip(room).all(|(s, r)| fits(s, *r)) {
                return Ok(((0..n).collect(), out));
            }
        }
    }
    let all: u128 = room.iter().map(|&r| r as u128).sum::<u128>().max(1);
    let mut cuts = Vec::new();
    let (mut at, mut sum, mut share) = (0usize, h.embed as u128, 0u128);
    for (k, &r) in room.iter().enumerate().take(n - 1) {
        share += r as u128;
        let target = total as u128 * share / all;
        // (the cut nearest this GPU's share of the bytes, leaving each GPU after it a layer)
        let (mut best, mut best_d, mut run) = (None, u128::MAX, sum);
        for c in at + 1..=nl - (n - 1 - k) {
            run += cost(c - 1) as u128;
            if may(c) && run.abs_diff(target) < best_d {
                (best, best_d) = (Some((c, run)), run.abs_diff(target));
            }
        }
        let (c, s) = best.ok_or_else(|| format!("no layer where stage {} may begin after layer {at}", k + 1))?;
        cuts.push(c);
        (at, sum) = (c, s);
    }
    let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain([nl]).collect();
    let out: Vec<Stage> = bounds.windows(2).map(|w| stage(w[0], w[1])).collect();
    if let Some((k, s)) = out.iter().enumerate().find(|(k, s)| !fits(s, room[*k])) {
        return Err(format!(
            "stage {k} (layers {}..{}) needs {} ({} of weights, {} of keys and values, {} the process's own), where its GPU has {}",
            s.layers.0,
            s.layers.1,
            gib(s.need()),
            gib(s.weights),
            gib(s.kv),
            gib(s.own),
            gib(room[k])
        ));
    }
    Ok(((0..n).collect(), out))
}

/// `fit MODEL --machine FILE` where FILE is a machine of Apple GPUs alone: the plan of a cluster of Macs (each GPU a Mac's, a stage each); None for any
/// other machine (a preset, NVIDIA's, a mix), which `planned` plans.
pub fn report(a: &crate::args::Args) -> Result<Option<FitReport>, Refusal> {
    let Some(file) = a.flag("machine") else { return Ok(None) };
    if Machine::preset(file).is_some() {
        return Ok(None);
    }
    let Some(m) = std::fs::read_to_string(file).ok().and_then(|t| Machine::from_json(&t).ok()) else { return Ok(None) };
    if m.devices.is_empty() || m.devices.iter().any(|d| d.vendor != Vendor::Apple || !d.unified) {
        return Ok(None);
    }
    let given = a.need(1, "MODEL").map_err(|e| Refusal::new(e.msg, "glyd-engine fit MODEL[:LEVEL] --machine FILE"))?;
    let (model, layout) = crate::levels::parse(given, a.has("lossy")).map_err(|e| Refusal::new(e.what, e.fix))?;
    let tagged = crate::levels::split_tag(given).1.is_some() || a.has("lossy");
    let name = crate::cli::short_name(model);
    let dir = Path::new(model);
    if !dir.join("config.json").exists() {
        return Err(Refusal::new(
            format!("{name}: a cluster of Macs is planned from the model's files, and {model} is not a model's directory here"),
            "Give the directory of the release, or of a save at a level (glyd-engine pack MODEL OUT --layout i6)",
        ));
    }
    // (a release runs as stored on the Apple GPU: penguin, the lossless level; a save at its own level)
    let level = match super::pack_level(model).filter(|_| dir.join("glyd.json").exists()) {
        Some(l) => crate::levels::name_of(l),
        None => "penguin",
    };
    let asked = tagged.then(|| layout.map_or("penguin", crate::levels::name_of));
    if let Some(asked) = asked.filter(|&l| l != level) {
        let fix = match level {
            "penguin" => {
                format!("Save it at {asked} first and give the cluster the save: glyd-engine pack {model} OUT --layout {}", layout.map_or("i6", |l| l.name()))
            }
            _ => format!("This save is at {level}: name {level}, or none"),
        };
        let held = match level {
            "penguin" => "this is a release: its own weights, penguin".to_string(),
            l => format!("this is a save at {l}"),
        };
        return Err(Refusal::unsupported(
            format!("{name}:{asked} on Apple GPUs: the Metal backend runs a release's own weights (penguin) or a save's packs at the save's level ({held})"),
            fix,
        ));
    }
    let config = crate::runtime::config::ModelConfig::load(dir)?;
    // (what the Metal backend runs: only a Mac's build knows; the stage refuses at start elsewhere)
    #[cfg(target_os = "macos")]
    crate::runtime::metal::runs(&config).map_err(|e| Refusal::unsupported(format!("{name} on Apple GPUs: {}", e.msg), "Run it on NVIDIA machines"))?;
    let d = crate::runtime::describe::describe_config(&config).map_err(|e| Refusal::unsupported(format!("{name}: {}", e.msg), ""))?;
    let held = held(dir, &d).map_err(|e| Refusal::unsupported(format!("{name}: {e}"), ""))?;
    let ctx: usize = a.num("context", crate::runtime::cpu::CPU_CTX)?;
    let users: usize = a.num("users", 1usize)?;
    if ctx == 0 || users == 0 {
        return Err(Refusal::new("--context and --users: 1 or more", "--context 4096 --users 1"));
    }
    // (a position is a u32 on the Apple GPU; sessions past what any machine holds are refused here, not summed)
    if ctx > MAX_CONTEXT || users > MAX_USERS {
        return Err(Refusal::new(
            format!("--context {ctx} --users {users}: the Metal backend takes a context of at most {MAX_CONTEXT} tokens and at most {MAX_USERS} sessions"),
            "--context 4096 --users 1",
        ));
    }
    bounded(&m).map_err(|why| {
        Refusal::new(format!("{file}: {why}"), "Give each GPU's total_gib (at most 1024) and free_gib (at most its total), and ram_free_gib up to 65536")
    })?;
    let _margin = MarginFor::machine(&m, a)?;
    let margin = host_margin();
    let room = rooms(&m, margin);
    let starts = super::sizing::stage_starts(&config, held.layers.len());
    let n = m.devices.len();
    let (devices, st) = match stages(&held, &room, &m.devices.iter().map(|d| d.rate_known()).collect::<Vec<_>>(), ctx, users, &starts) {
        Ok(x) => x,
        Err(why) => {
            let r = Refusal::unsupported(
                format!("{name} does not fit these {n} Apple GPUs at {level} with {ctx} tokens of context for {users} session(s): {why}"),
                "Less context (--context), fewer sessions, more Macs, or a save at a smaller level (glyd-engine pack MODEL OUT --layout i4)",
            );
            let json = serde_json::json!({"schema": SCHEMA, "model": given, "backend": "metal", "plan": null, "notes": [r.what.clone()]});
            return Ok(Some(FitReport { json, text: String::new(), refusal: Some(r) }));
        }
    };
    let cuts: Vec<usize> = st.iter().skip(1).map(|s| s.layers.0).collect();
    let nl = held.layers.len();
    let parts: Vec<serde_json::Value> = st
        .iter()
        .zip(&devices)
        .map(|(s, &g)| {
            let whole = st.len() == 1;
            serde_json::json!({
                "gpu": g, "name": m.devices[g].name, "free_bytes": m.devices[g].free, "holds": if whole { "whole" } else { "stages" },
                "layers": if whole { Vec::new() } else { vec![[s.layers.0, s.layers.1]] }, "embedding": s.layers.0 == 0, "head": s.layers.1 == nl,
                "bytes": s.need(), "weights_bytes": s.weights, "kv_bytes": s.kv, "own_bytes": s.own,
            })
        })
        .collect();
    let json = serde_json::json!({
        "schema": SCHEMA, "model": given, "level": level, "backend": "metal", "context": ctx, "users": users,
        "weights_bytes": st.iter().map(|s| s.weights).sum::<u64>(), "kv_bytes": st.iter().map(|s| s.kv).sum::<u64>(), "kv_format": "f32",
        "margin_bytes": margin, "experts": null,
        "spread": {
            "cuts": cuts, "devices": devices, "across": false, "coded": false, "twelve": false, "places": [], "experts_per_layer": 0,
            "host_bytes": 0, "host_per_stage": vec![0; st.len()],
        },
        "placement_gpus": {"peer": false, "devices": parts},
    });
    let mut text = format!(
        "{name} at {level} on the Metal backend of {} Apple GPU(s) (unified memory: each holds its stage in the computer's memory, within the GPU's \
         working-set limit), {ctx} tokens of context for {users} session(s); keys and values in f32:\n",
        st.len()
    );
    for (s, &g) in st.iter().zip(&devices) {
        text += &format!(
            "  GPU {g} {}: layers {}..{}, {} of weights, {} of keys and values, {} the process's own: {} of {} it may take\n",
            m.devices[g].name,
            s.layers.0,
            s.layers.1,
            gib(s.weights),
            gib(s.kv),
            gib(s.own),
            gib(s.need()),
            gib(room[g])
        );
    }
    text += &format!("  {} kept for each computer's system (--host-margin GIB sets it)\n", gib(margin));
    Ok(Some(FitReport { json, text, refusal: None }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn model(layers: usize, w: u64, kv: u64) -> Held {
        Held { layers: vec![(w, kv); layers], embed: 4 * w, rest: 4 * w, tied: false }
    }

    /// A model the GPU of most room holds whole is one stage there; one that it does not is cut one stage a GPU, each GPU's share in proportion to its
    /// room, the embedding with the first and the head with the last; a stage that does not fit is refused with its numbers; a cut only where a stage may
    /// begin; a tied head's embedding counted on the last stage too.
    #[test]
    fn apple_gpus_take_stages_by_their_room() {
        let h = model(40, 100 << 20, 4 << 10);
        // (3.9 GiB of layers, 0.8 GiB of embedding and head; 4 KiB of keys and values a token a layer)
        let whole = stages(&h, &[8 * GIB, 20 * GIB], &[], 4096, 1, &[]).unwrap();
        assert_eq!((whole.0, whole.1.len()), (vec![1], 1));
        let (devices, st) = stages(&h, &[4 * GIB, 4 * GIB], &[], 4096, 1, &[]).unwrap();
        assert_eq!(devices, vec![0, 1]);
        assert_eq!((st[0].layers.0, st[1].layers.1, st[0].layers.1), (0, 40, st[1].layers.0));
        assert!((19..=21).contains(&st[0].layers.1), "{st:?}");
        assert!(st.iter().all(|s| s.need() <= 4 * GIB && s.own >= GIB), "{st:?}");
        assert_eq!(st[0].weights, (st[0].layers.1 as u64) * (100 << 20) + (400 << 20));
        assert_eq!(st[1].kv, (st[1].layers.1 - st[1].layers.0) as u64 * (4 << 10) * 4096);
        // (twice the room on the second: about twice the layers there)
        let (_, st) = stages(&h, &[3 * GIB, 6 * GIB], &[], 4096, 1, &[]).unwrap();
        assert!((10..=16).contains(&st[0].layers.1), "{st:?}");
        // (a Mac that reads its memory at twice the other's rate: as many layers as its room takes, first or last, #200; equal rates: the rooms' share)
        let six = [6 * GIB, 6 * GIB];
        let of = |rates: &[f64]| stages(&h, &six, rates, 4096, 1, &[]).unwrap().1[0].layers.1;
        assert!(of(&[240e9, 120e9]) >= 30 && of(&[120e9, 240e9]) <= 10, "{} {}", of(&[240e9, 120e9]), of(&[120e9, 240e9]));
        assert_eq!(of(&[120e9, 120e9]), of(&[]));
        assert!(stages(&h, &six, &[240e9, 120e9], 4096, 1, &[]).unwrap().1.iter().all(|s| s.need() <= 6 * GIB));
        // (two sessions: twice the keys and values)
        let (_, two) = stages(&h, &[5 * GIB, 5 * GIB], &[], 4096, 2, &[]).unwrap();
        assert_eq!(two[1].kv, 2 * ((two[1].layers.1 - two[1].layers.0) as u64 * (4 << 10) * 4096));
        let e = stages(&h, &[GIB, GIB], &[], 4096, 1, &[]).unwrap_err();
        assert!(e.contains("needs") && e.contains("where its GPU has 1.0 GiB"), "{e}");
        // (a stage may begin only at even layers)
        let starts: Vec<bool> = (0..=40).map(|c| c % 2 == 0).collect();
        let (_, st) = stages(&h, &[4 * GIB, 4 * GIB, 4 * GIB], &[], 4096, 1, &starts).unwrap();
        assert!(st.iter().all(|s| s.layers.0 % 2 == 0), "{st:?}");
        let tied = Held { tied: true, ..h.clone() };
        let (_, t) = stages(&tied, &[5 * GIB, 5 * GIB], &[], 4096, 1, &[]).unwrap();
        assert_eq!(t[1].weights, (t[1].layers.1 - t[1].layers.0) as u64 * (100 << 20) + (800 << 20));
        assert!(stages(&h, &[GIB; 41], &[], 16, 1, &[]).unwrap_err().contains("41 GPUs for 40 layers"));
    }

    /// A context or count of sessions so large that the plan's sums pass u64 is a stage that does not fit, refused in words: never a panic (a debug build)
    /// nor a sum wrapped to a small number that fits (a release one).
    #[test]
    fn huge_contexts_and_sessions_saturate_to_no_fit() {
        let h = model(40, 100 << 20, 4 << 10);
        for (ctx, users) in [(1usize << 62, 1usize), (4096, 1 << 40), (usize::MAX, usize::MAX)] {
            let e = stages(&h, &[4 * GIB, 4 * GIB], &[], ctx, users, &[]).unwrap_err();
            assert!(e.contains("needs"), "{ctx} {users}: {e}");
        }
        let big = Held { layers: vec![(u64::MAX / 2, u64::MAX / 2); 4], embed: u64::MAX, rest: u64::MAX, tied: true };
        assert!(stages(&big, &[u64::MAX, u64::MAX], &[], 2, 2, &[]).unwrap_err().contains("needs"));
        let s = Stage { layers: (0, 1), weights: u64::MAX, kv: 5, own: 7 };
        assert_eq!(s.need(), u64::MAX);
    }

    /// A hand-written machine file that says a GPU has more free than in all, a GPU past 1 TiB, or 1e30 GiB of the computer's memory free is refused in
    /// words; one within the bounds is taken.
    #[test]
    fn a_machine_file_past_any_machine_is_refused() {
        let file = |total: f64, free: f64, ram: f64| {
            let g = serde_json::json!({"name": "Apple M4", "vendor": "apple", "total_gib": total, "free_gib": free, "unified": true});
            Machine::from_json(&serde_json::json!({"name": "c", "ram_free_gib": ram, "gpus": [g]}).to_string()).unwrap()
        };
        assert!(bounded(&file(17.76, 12.0, 20.0)).is_ok());
        assert!(bounded(&file(1024.0, 1024.0, 65536.0)).is_ok());
        let e = bounded(&file(17.76, 1000.0, 20.0)).unwrap_err();
        assert!(e.contains("free of"), "{e}");
        for (total, free, ram) in [(1e30, 1.0, 20.0), (1025.0, 1.0, 20.0), (1e300, 1e300, 20.0)] {
            assert!(bounded(&file(total, free, ram)).unwrap_err().contains("past the"), "{total} {free}");
        }
        assert!(bounded(&file(17.76, 12.0, 1e30)).unwrap_err().contains("memory free"));
    }

    /// A tensor as the Metal backend holds it: bf16 as stored, f16 and f32 as f32, a save's codes as saved.
    #[test]
    fn a_tensor_is_held_as_the_metal_backend_keeps_it() {
        assert_eq!(held_bytes("BF16", &[4, 8], 64), 64);
        assert_eq!(held_bytes("F16", &[4, 8], 64), 128);
        assert_eq!(held_bytes("F32", &[4, 8], 128), 128);
        assert_eq!(held_bytes("U8", &[4, 3], 12), 12);
        assert_eq!(held_bytes("BF16", &[u64::MAX, 2], 0), u64::MAX);
    }

    /// The plan of a cluster of two Macs, from a random Granite release's files and a machine file of two Apple GPUs (`fit --machine FILE --json`): the
    /// stages the cluster reads (`spread`, `placement_gpus`), each within its GPU's room, the level the release's (penguin); a lossy level of a release is
    /// refused (save it first); a machine file with an NVIDIA GPU among them is planned by the other path.
    #[cfg(feature = "dev")]
    #[test]
    fn fit_plans_a_machine_of_apple_gpus_as_metal_stages() {
        let root = std::env::temp_dir().join(format!("glyd-metal-cluster-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("granite");
        crate::logits::granite_random(&model).unwrap();
        let machine = |free_gib: f64, vendor: &str| {
            let g = serde_json::json!({"name": "Apple M4", "vendor": vendor, "cc": [0, 0], "total_gib": 17.76, "free_gib": free_gib, "unified": vendor == "apple", "cublas": false});
            let f = root.join(format!("m-{free_gib}-{vendor}.json"));
            std::fs::write(&f, serde_json::json!({"name": "c", "peer": false, "ram_free_gib": 2.0 * free_gib + 6.5, "gpus": [g.clone(), g]}).to_string())
                .unwrap();
            f
        };
        let fit = |m: &Path, tag: &str, ctx: &str| {
            let words = vec!["fit".to_string(), format!("{}{tag}", model.display()), "--machine".into(), m.display().to_string(), "--json".into()];
            report(&crate::args::Args::from(words.into_iter().chain(["--context", ctx, "--users", "2"].map(String::from))))
        };
        // (the random Granite: 4 layers of 4.5 MiB, 4 MiB of embedding and 4 MiB of head; at 16,384 positions and two sessions 64 MiB of keys and values
        // a layer, and 1 GiB the process's own a stage: 1.28 GiB whole, 1.14 GiB a stage of two layers, with 1.2 GiB a GPU)
        let r = fit(&machine(1.2, "apple"), "", "16384").unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert!(r.refusal.is_none(), "{:?}", r.refusal.map(|x| x.what));
        let j = &r.json;
        assert_eq!((j["level"].as_str(), j["backend"].as_str(), j["kv_format"].as_str()), (Some("penguin"), Some("metal"), Some("f32")), "{j}");
        assert_eq!(j["spread"]["devices"], serde_json::json!([0, 1]), "{j}");
        let cut = j["spread"]["cuts"][0].as_u64().unwrap();
        assert!((1..4).contains(&cut), "{j}");
        let d = &j["placement_gpus"]["devices"];
        assert_eq!((d[0]["layers"].clone(), d[1]["layers"].clone()), (serde_json::json!([[0, cut]]), serde_json::json!([[cut, 4]])), "{j}");
        let room = (1.2 * GIB as f64) as u64;
        assert!(d.as_array().unwrap().iter().all(|x| x["bytes"].as_u64().is_some_and(|b| b > 0 && b <= room)), "{j}");
        assert!(r.text.contains("on the Metal backend of 2 Apple GPU(s)"), "{}", r.text);
    }

    /// #1316: two Macs of unequal memory (17.8 and 21.1 GiB free, as on #1310), each its own computer's free memory in the machine file the cluster
    /// writes: each GPU's room is its own computer's less the margin, and the stages follow the rooms (`stages`, by share of room); with the machine's one
    /// free memory for both (the smaller's, as before), the rooms were the same.
    #[test]
    fn macs_of_unequal_memory_get_rooms_of_their_own() {
        let g = |ram: Option<f64>| {
            let mut g = serde_json::json!({"name": "Apple M4", "vendor": "apple", "cc": [0, 0], "total_gib": 32.0, "free_gib": 24.0, "unified": true});
            if let Some(r) = ram {
                g["ram_free_gib"] = r.into();
            }
            g
        };
        let machine = |a: Option<f64>, b: Option<f64>| {
            Machine::from_json(&serde_json::json!({"name": "c", "peer": false, "ram_free_gib": 17.8, "gpus": [g(a), g(b)]}).to_string()).unwrap()
        };
        let margin = 6 * GIB;
        let gib = |x: f64| (x * GIB as f64) as u64;
        assert_eq!(rooms(&machine(Some(17.8), Some(21.1)), margin), vec![gib(17.8) - margin, gib(21.1) - margin]);
        assert_eq!(rooms(&machine(None, None), margin), vec![gib(17.8) - margin; 2]);
        // (the room is the GPU's free bytes where those are fewer)
        assert_eq!(rooms(&machine(Some(64.0), None), margin)[0], gib(24.0));
        // (the machine file says it back as read)
        let m = machine(Some(17.8), Some(21.1));
        assert_eq!(Machine::from_json(&m.json().to_string()).unwrap().devices[1].ram_free, Some(gib(21.1)));
    }

    #[cfg(feature = "dev")]
    #[test]
    fn fit_refuses_a_releases_lossy_level_on_apple_gpus_and_leaves_other_machines() {
        let root = std::env::temp_dir().join(format!("glyd-metal-cluster-l-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("granite");
        crate::logits::granite_random(&model).unwrap();
        let file = |vendor: &str| {
            let g = serde_json::json!({"name": "G", "vendor": vendor, "cc": [0, 0], "total_gib": 17.76, "free_gib": 8.0, "unified": vendor == "apple"});
            let f = root.join(format!("{vendor}.json"));
            std::fs::write(&f, serde_json::json!({"name": "c", "peer": false, "ram_free_gib": 20.0, "gpus": [g.clone(), g]}).to_string()).unwrap();
            f
        };
        let words = |tag: &str, m: &Path| {
            crate::args::Args::from(["fit".to_string(), format!("{}{tag}", model.display()), "--machine".into(), m.display().to_string()])
        };
        let lossy = report(&words(":kestrel", &file("apple"))).err().map(|r| (r.what, r.fix));
        let nvidia = report(&words("", &file("nvidia"))).unwrap().is_none();
        let _ = std::fs::remove_dir_all(&root);
        let (what, fix) = lossy.unwrap();
        assert!(what.contains("kestrel on Apple GPUs") && fix.contains("--layout i6"), "{what} / {fix}");
        assert!(nvidia);
    }
}

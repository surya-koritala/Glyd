//! What the Metal backend runs of a description, layer kind by layer kind: `lacks` names every kind of a model it has no kernels for yet, `runs_all` is the
//! loader's and the planner's question. It reads descriptions alone, so every system's build answers it: a plan for a Mac made elsewhere, and the test
//! that holds the record of every recorded release (tests/fixtures/metal_families.txt) to what this file says.
use crate::ffi::{err, Result};
use crate::runtime::describe::Described;
use crate::runtime::kinds::{
    Act, Attn, Between, Body, Collapse, Ffn, GateFrom, IndexForm, Looped, Mixer, Mla, Moe, NormKind, NormWeight, PassCache, Residual, Rope, RopeScaling,
};

/// The most experts a layer's router scores, and the most a token takes (`gpu::Pass::moe_route`: a lane holds a row's scores).
pub const MOE_EXPERTS: usize = 1024;
pub const MOE_TOPK: usize = 32;

/// The kinds of a description the backend does not run yet, each once, with the first block that has it (None: the model's own, outside its blocks).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lacks(pub Vec<(Option<usize>, &'static str)>);

impl Lacks {
    fn put(&mut self, block: Option<usize>, what: &'static str) {
        if !self.0.iter().any(|x| x.1 == what) {
            self.0.push((block, what));
        }
    }

    /// The kinds' names, in the order they were met.
    pub fn names(&self) -> Vec<&'static str> {
        self.0.iter().map(|x| x.1).collect()
    }
}

/// Every layer kind of `d` the Metal backend has no kernels for yet. A draft head and a tower are left unread: the text model runs alone.
pub fn lacks(d: &Described) -> Lacks {
    let mut out = Lacks::default();
    let m = &d.desc;
    let e = &m.embed;
    for (is, what) in [
        (e.norm.is_some(), "a norm of the embedding"),
        (e.per_layer.is_some(), "inputs a layer made at the embedding"),
        (e.ngram.is_some(), "n-gram tables averaged with the embedding"),
    ] {
        if is {
            out.put(None, what);
        }
    }
    if m.final_norm.kind == NormKind::GatedRms {
        out.put(None, "a final norm with a gate");
    }
    match m.head.collapse {
        Collapse::None => {}
        Collapse::DepthMix | Collapse::NormedMix => out.put(None, "a mix over the depth's sums"),
        _ => out.put(None, "residual streams"),
    }
    for (i, b) in m.blocks.iter().enumerate() {
        let at = Some(i);
        match &b.residual {
            Residual::Add | Residual::AddScaled(_) | Residual::AddThenScale | Residual::Mixed { .. } | Residual::Gated(_) | Residual::Lerp { .. } => {}
            Residual::Streams(_) | Residual::GatedStreams(_) => out.put(at, "residual streams"),
            Residual::DepthMix(_) => out.put(at, "a mix over the depth's sums"),
            Residual::Parallel => out.put(at, "attention and feed-forward side by side"),
        }
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => attention(a).into_iter().for_each(|w| out.put(at, w)),
            Body::Mixer(Mixer::Linear(_) | Mixer::Mamba2(_) | Mixer::ShortConv(_)) => {}
            Body::Mixer(Mixer::Mla(a)) => latent(a).into_iter().for_each(|w| out.put(at, w)),
            Body::Mixer(Mixer::Compressed(_)) => out.put(at, "compressed attention"),
            Body::Ffn(Ffn::Mlp(_)) => {}
            Body::Ffn(Ffn::Moe(m)) => moe(m).into_iter().for_each(|w| out.put(at, w)),
            Body::Ngram(_) => out.put(at, "an n-gram memory"),
            Body::PerLayer(_) => out.put(at, "inputs a layer made at the embedding"),
        }
    }
    if let Some(l) = &d.looped {
        match (l.between, l.cache) {
            (_, PassCache::Last) => out.put(None, "looped depth over the last pass's keys"),
            (Between::AsIs | Between::FinalNorm, PassCache::Own) => {}
            (Between::FinalNormPlusEntry | Between::Messages { .. }, _) => out.put(None, "looped depth that starts again from its entry"),
        }
    }
    out
}

/// Whether the Metal backend runs the model `d`, or every kind of it that it does not, in words.
pub fn runs_all(d: &Described) -> Result<()> {
    if let Some(l) = &d.looped {
        l.held_by(d.desc.blocks.len())?;
        if l.cache == PassCache::Last {
            return err(Looped::LAST_CACHE_NOT_RUN);
        }
    }
    let l = lacks(d);
    match l.0.first() {
        None => Ok(()),
        Some((at, _)) => {
            let first = at.map_or(String::new(), |b| format!(" (first at block {b})"));
            err(format!("the Metal backend does not run {} yet{first}", l.names().join(", nor ")))
        }
    }
}

fn rotary(r: &Rope, head: usize) -> Option<&'static str> {
    match r.scaling {
        RopeScaling::DynamicNtk { .. } | RopeScaling::LongRope { .. } => Some("a rotary whose angles move with the sequence's length"),
        _ if r.dim > head || r.dim % 2 != 0 => Some("a rotary wider than its head"),
        _ => None,
    }
}

fn attention(a: &Attn) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    let mut put = |is: bool, what: &'static str| {
        if is {
            out.push(what)
        }
    };
    put(a.gate.is_some_and(|g| g.from == GateFrom::Latent), "an output gate made of a query latent");
    put(a.softcap.is_some(), "attention scores through a soft cap");
    put(a.q_pos_scale.is_some() || a.log_scale.is_some(), "queries scaled by their position");
    put(a.v_res, "values that read the embedding");
    put(a.q_chan.is_some() || a.gate_scale.is_some() || a.o_norm.is_some(), "the normalized attention");
    put(a.rel.is_some(), "relative-position logits");
    put(a.conv.is_some() || a.kv_dyn, "convolutions of the keys and values");
    put(a.clip.is_some(), "queries and keys clipped to a length");
    put(a.token_sinks, "a sink of each token's own");
    put(a.kv_in, "keys and values of inputs of their own");
    put(a.prompt_kept, "a window that keeps the prompt");
    put(a.two_sided, "a window on both sides");
    if let Some(x) = &a.indexer {
        put(
            true,
            match x.form {
                IndexForm::Mean { .. } => "an indexer of pools of keys",
                IndexForm::Max { .. } => "an indexer of blocks by their best key",
                IndexForm::Regions { .. } => "an indexer of closed regions",
                IndexForm::Dash(_) => "an indexer by the entmax of its blocks",
                IndexForm::Gated { .. } | IndexForm::Grouped { .. } => "an indexer of an attention's keys",
            },
        );
    }
    if let Some(what) = a.rope.as_ref().and_then(|r| rotary(r, a.head_dim)) {
        put(true, what);
    }
    let wide = |a: usize, b: usize| a.checked_mul(b).is_none_or(|n| n > 1 << 24);
    let d = a.head_dim.max(a.v_head_dim);
    put(
        a.heads == 0 || a.kv_heads == 0 || a.head_dim == 0 || a.v_head_dim == 0 || a.heads % a.kv_heads != 0 || a.v_head_dim > 256 || wide(a.heads, d),
        "heads of another shape than the kernels' (whole groups, values of at most 256)",
    );
    out
}

fn latent(a: &Mla) -> Vec<&'static str> {
    let mut out = vec!["latent attention"];
    if a.indexer.is_some() {
        out.push("an indexer of a latent attention's tokens");
    }
    out
}

fn moe(m: &Moe) -> Vec<&'static str> {
    let r = &m.router;
    let mut out: Vec<&'static str> = Vec::new();
    for (is, what) in [
        (r.hash, "experts chosen by a table"),
        (m.experts_from.is_some(), "experts several layers read"),
        (m.input_of.is_some(), "experts that read an earlier block's input"),
        (m.sink != 0, "experts every token takes"),
        (m.out_norm.is_some_and(|n| n.kind != NormKind::Rms || n.weight != NormWeight::Plain), "another norm of each expert's output than RMS times a weight"),
        (m.experts > MOE_EXPERTS || r.top_k > MOE_TOPK || r.top_k == 0 || r.top_k > m.experts, "more experts than a router's kernel takes (1,024, 32 a token)"),
    ] {
        if is {
            out.push(what);
        }
    }
    // (an expert's MLP is its products and its activation alone)
    let x = &m.expert;
    if x.bias || x.scales.is_some() || x.norm.is_some() || x.out_scale || x.conv.is_some() || x.act == Act::Xielu {
        out.push("experts with biases, scales or norms inside");
    }
    out
}

#[cfg(all(test, feature = "dev"))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fmt::Write;

    /// Every recorded release (`addfamily::fixture_configs`) under its family of the README: what of it the Metal backend lacks. The record
    /// tests/fixtures/metal_families.txt says so line by line, so that a family the Mac's GPU runs never falls back to the processor unseen, and a kind that is
    /// built is seen to open what it opens. GLYD_BLESS_METAL=1 writes it anew.
    #[test]
    fn the_families_the_mac_runs_are_the_recorded_ones() {
        let engine = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let readme = std::fs::read_to_string(engine.join("../README.md")).expect("README.md");
        let configs = crate::addfamily::fixture_configs(engine).expect("the fixtures' configs");
        let families = crate::addfamily::readme_families(&readme);
        assert!(families.len() >= 40, "{families:?}");
        let (mut text, mut kinds) = (String::new(), BTreeMap::<&'static str, Vec<&str>>::new());
        for f in &families {
            let of: Vec<_> = configs.iter().filter(|(_, c)| crate::addfamily::is_of(f, c)).collect();
            assert!(!of.is_empty(), "{f}: no recorded release");
            for (name, c) in of {
                let said = match crate::runtime::describe::describe(c) {
                    Ok(d) => {
                        let l = lacks(&d);
                        assert_eq!(l.0.is_empty(), runs_all(&d).is_ok(), "{name}");
                        for k in l.names() {
                            let v = kinds.entry(k).or_default();
                            if v.last() != Some(&f.as_str()) {
                                v.push(f);
                            }
                        }
                        if l.0.is_empty() {
                            "runs".to_string()
                        } else {
                            format!("lacks {}", l.names().join("; "))
                        }
                    }
                    Err(e) => format!("not described: {}", e.msg),
                };
                let name = name.trim_start_matches("headers/").trim_end_matches(".json");
                writeln!(text, "{f} | {name} | {said}").expect("a line");
            }
        }
        writeln!(text, "\n# A kind the Mac's GPU lacks, and the README's families with a release of it").expect("a line");
        let mut by: Vec<_> = kinds.into_iter().collect();
        by.sort_by_key(|(k, v)| (std::cmp::Reverse(v.len()), *k));
        for (k, v) in by {
            writeln!(text, "{} | {k} | {}", v.len(), v.join(", ")).expect("a line");
        }
        let path = engine.join("tests/fixtures/metal_families.txt");
        if std::env::var_os("GLYD_BLESS_METAL").is_some() {
            std::fs::write(&path, &text).expect("the record");
        }
        let want = std::fs::read_to_string(&path).unwrap_or_default();
        if text != want {
            println!("{text}");
        }
        for (a, b) in text.lines().zip(want.lines()) {
            assert_eq!(a, b, "tests/fixtures/metal_families.txt (GLYD_BLESS_METAL=1 writes it anew)");
        }
        assert_eq!(text.lines().count(), want.lines().count(), "tests/fixtures/metal_families.txt (GLYD_BLESS_METAL=1 writes it anew)");
    }

    /// The small random model of every case of the logits checks (`logits::cases`), which hold the layer kinds of every family: what of each the backend
    /// lacks, printed (`--nocapture`).
    #[test]
    #[ignore = "prints a table: makes every small model, a minute or two"]
    fn what_the_small_models_ask() {
        for c in crate::logits::cases() {
            let crate::logits::Weights::Random(make) = c.weights else { continue };
            let dir = std::env::temp_dir().join(format!("glyd-metal-takes-{}-{}", c.id, std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let said = make(&dir).and_then(|()| crate::runtime::describe::describe_dir(&dir)).map(|(d, _)| lacks(&d).names().join("; "));
            let _ = std::fs::remove_dir_all(&dir);
            println!(
                "CASE {} | {} | {}",
                c.id,
                c.family,
                said.map_or_else(|e| format!("not described: {}", e.msg), |s| if s.is_empty() { "runs".into() } else { s })
            );
        }
    }
}

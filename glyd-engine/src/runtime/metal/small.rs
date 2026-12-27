//! The small models the Metal backend is held to the CPU reference on: every family's small config of the fixtures (tests/fixtures/*_tiny_*.json) and those
//! that are no file, the widest cut down further. The kinds a model has are its description's, so a kind that is built opens the models that need it here too.
use serde_json::{json, Value};

/// A Nemotron-H of 256: Mamba-2, attention and mixtures of experts beside a shared one, on a latent space of `latent` values (0: none).
fn nemotron(latent: usize) -> Value {
    json!({
        "architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "hidden_size": 256, "num_hidden_layers": 4, "hybrid_override_pattern": "M*ME",
        "vocab_size": 4096, "layer_norm_epsilon": 1e-5, "max_position_embeddings": 8192, "mamba_num_heads": 8, "mamba_head_dim": 64, "n_groups": 4,
        "ssm_state_size": 32, "conv_kernel": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "n_routed_experts": 8,
        "num_experts_per_tok": 3, "moe_intermediate_size": 128, "moe_shared_expert_intermediate_size": 256,
        "moe_latent_size": if latent > 0 { json!(latent) } else { Value::Null }, "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1,
        "topk_group": 1, "n_shared_experts": 1, "mlp_hidden_act": "relu2", "tie_word_embeddings": false, "eos_token_id": 2
    })
}

/// `c`'s text model cut to 256 wide where it is wider than 512: its heads' own widths as they are, their numbers fewer in the same ratios.
fn narrow(c: &mut Value) {
    let t: &mut Value = if c.get("text_config").is_some_and(Value::is_object) { &mut c["text_config"] } else { &mut *c };
    let Some(d) = t["hidden_size"].as_u64().filter(|&d| d > 512) else { return };
    let mut put = |k: &str, v: u64| {
        if t.get(k).is_some_and(Value::is_u64) {
            t[k] = v.into();
        }
    };
    [("hidden_size", 256), ("intermediate_size", 512), ("num_experts", 8), ("num_experts_per_tok", 3)].iter().for_each(|&(k, v)| put(k, v));
    for (q, k) in [("num_attention_heads", "num_key_value_heads"), ("linear_num_value_heads", "linear_num_key_heads")] {
        if let (Some(many), Some(few)) = (t[q].as_u64(), t[k].as_u64()) {
            (t[q], t[k]) = ((many / few.max(1)).max(2).into(), if many == few { 2 } else { 1 }.into());
        }
    }
    for tower in ["vision_config", "audio_config"] {
        if let Some(v) = c.get_mut(tower).filter(|v| v.get("out_hidden_size").and_then(Value::as_u64) == Some(d)) {
            v["out_hidden_size"] = 256.into();
        }
    }
}

/// An indexer that keeps more tokens than a check's sequences have chooses nothing: at most twelve kept.
fn choosy(c: &mut Value) {
    let t: &mut Value = if c.get("text_config").is_some_and(Value::is_object) { &mut c["text_config"] } else { &mut *c };
    if t["index_topk"].as_u64().is_some_and(|k| k > 12) {
        t["index_topk"] = 12.into();
    }
}

/// Every small model by its name, its config.
pub fn configs() -> Vec<(String, Value)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let parse = |t: &str| serde_json::from_str::<Value>(t).expect("a fixture");
    let mut out: Vec<(String, Value)> = Vec::new();
    for f in std::fs::read_dir(&dir).expect("the fixtures").map(|f| f.expect("a file").path()) {
        let name = f.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
        let Some(id) = name.strip_suffix("_tiny_manifest.json").or(name.strip_suffix("_tiny_config.json")) else { continue };
        let v = parse(&std::fs::read_to_string(&f).expect("a fixture"));
        let c = match v.get("config") {
            Some(Value::String(t)) => parse(t),
            Some(c) if v.get("tensors").is_some() => c.clone(),
            _ => v,
        };
        out.push((id.to_string(), c));
    }
    out.extend([("nemotron".to_string(), nemotron(0)), ("nemotron_latent".to_string(), nemotron(64))]);
    out.push(("gemma4".to_string(), parse(crate::logits::GEMMA4_RANDOM_CONFIG)));
    out.push(("muse".to_string(), parse(crate::muse_ref::RANDOM_CONFIG)));
    // (Muse Spark's is written by its own reference's generator, `release`, at the widths it draws)
    out.iter_mut().filter(|(n, _)| n != "muse").for_each(|(_, c)| {
        narrow(c);
        choosy(c);
    });
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The small models the backend runs whole (`takes::runs_all`).
pub fn taken() -> Vec<(String, Value)> {
    let runs = |c: &Value| crate::runtime::describe::describe(c).is_ok_and(|d| super::takes::runs_all(&d).is_ok());
    configs().into_iter().filter(|(_, c)| runs(c)).collect()
}

/// A new folder for the small model `name`.
#[cfg(target_os = "macos")]
fn folder(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("glyd-metal-small-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// The small model `config` written as a release into a new folder of `name`'s own, its tensors drawn by the logits cases' rules.
pub fn release(name: &str, config: &Value) -> std::path::PathBuf {
    if name == "muse" {
        let dir = folder(name);
        crate::muse_ref::random(&dir).expect("a small model");
        return dir;
    }
    let d = crate::runtime::describe::describe(config).expect("a description");
    let scales = d.desc.final_norm.weight == crate::runtime::kinds::NormWeight::Plain;
    let dir = folder(name);
    crate::logits::small::drawn(&config.to_string(), &dir, 0x2026_1227_0000_0001, 1.0, scales, name).expect("a small model");
    dir
}

/// The small models that run whose penguin the packer writes as a save too, a dense one and one of experts: any other family's penguin is its release's own
/// files, packed as they load.
pub const SAVED_AT_PENGUIN: &[&str] = &["dense", "mellum"];

/// Every matrix but the experts' that a level's save of a small model packs is one that a role of its description asks for by the name the save gives it
/// (`weights::member_of`, `weights::saved_member`): a pack under another name would leave its role without a weight.
#[test]
fn a_saves_packs_are_found_by_their_names() {
    let (mut held, mut marked, mut wrong) = (0, 0, Vec::new());
    for (name, c) in taken() {
        let d = crate::runtime::describe::describe(&c).expect("a description");
        let layers = c.get("text_config").unwrap_or(&c).get("num_hidden_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
        let groups = crate::pack::walk(&d, layers, &|n: &str| d.shapes.get(n).cloned(), false, &|_, _| false);
        let groups = groups.unwrap_or_else(|e| panic!("{name}: no plan of a save: {}", e.msg));
        let mut asked: std::collections::BTreeSet<String> = d.head.iter().chain([&d.embed]).cloned().collect();
        for (_, s) in d.blocks.iter().flatten() {
            asked.extend(crate::weights::member_of(s).map(|n| n.into_owned()));
            if let crate::runtime::describe::Source::Rows(v) = s {
                asked.extend(v.iter().cloned());
            }
        }
        for (p, own) in groups.iter().flat_map(|g| &g.packs) {
            if matches!(own, crate::pack::Own::Rest(_)) {
                for (n, _) in &p.parts {
                    // (as the packer writes it: `glyd_gpu::save`, a member's module and `.weight`)
                    let written = format!("{}.weight", crate::qwen35::Pack35::saved(n));
                    held += 1;
                    marked += n.ends_with(']') as usize;
                    if !asked.contains(crate::weights::saved_member(&written)) {
                        wrong.push(format!("{name}: {written}"));
                    }
                }
            }
        }
    }
    println!("NAMES {held} matrices of the packs of saves, {marked} of them stored turned or in halves");
    assert!(held >= 100 && marked > 0 && wrong.is_empty(), "{held} held, {marked} marked, {} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The packer makes a lossless save of those models, the experts of one of them a pack each, and refuses the others in words (none of them unseen: a family
/// whose save it begins to write is named here).
#[test]
fn the_small_models_saved_at_penguin_are_named() {
    let (mut saved, mut experts) = (Vec::new(), 0);
    for (name, c) in taken() {
        let dir = release(&name, &c);
        let save = dir.join("mma");
        match crate::pack::run_with(&dir.to_string_lossy(), &save, 2, crate::weights::Layout::Tiered, true) {
            Ok(()) => {
                let of: Value = serde_json::from_str(&std::fs::read_to_string(save.join("glyd.json")).expect("glyd.json")).expect("a manifest");
                let packs = of["packs"].as_object().expect("packs");
                let routed = packs.keys().filter(|k| k.contains(".experts.")).count();
                println!("SAVED {name} | {} packs, {routed} of routed experts", packs.len());
                experts += routed;
                saved.push(name.clone());
            }
            Err(e) => println!("SAVED {name} | no: {}", e.msg),
        }
        std::fs::remove_dir_all(&dir).expect("the small model's folder");
    }
    for want in SAVED_AT_PENGUIN {
        assert!(saved.iter().any(|n| n == want), "{want}: no save at penguin; those made: {saved:?}");
    }
    assert!(experts > 0, "no save has a pack of a routed expert: {saved:?}");
}

/// Every small config is described, and those that run are the ones the record's kinds leave (`takes::tests`): no model that ran stops running unseen. Every
/// kind the backend says it runs (`takes::RUNS`) is one of a small model that runs: with none its check would hold nothing.
#[test]
fn the_small_models_that_run_are_named() {
    let (mut lines, mut with) = (Vec::new(), vec![0usize; super::takes::RUNS.len()]);
    for (name, c) in configs() {
        let d = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        let (kinds, lacks) = (super::takes::kinds(&d).names(), super::takes::lacks(&d).names());
        println!("SMALL {name} | {} | {}", if lacks.is_empty() { "runs".into() } else { format!("lacks {}", lacks.join("; ")) }, kinds.join("; "));
        if lacks.is_empty() {
            lines.push(name);
            with.iter_mut().zip(super::takes::RUNS).filter(|(_, k)| kinds.contains(k)).for_each(|(n, _)| *n += 1);
        }
    }
    super::takes::RUNS.iter().zip(&with).for_each(|(k, n)| println!("KIND {k} | {n} small models"));
    for want in ["dense", "granite_moe", "lfm3", "nemotron", "nemotron_latent", "qwen35", "qwen35_wide", "qwen35moe"] {
        assert!(lines.iter().any(|n| n == want), "{want}: does not run");
    }
    let none: Vec<_> = super::takes::RUNS.iter().zip(&with).filter(|(_, n)| **n == 0).map(|(k, _)| k).collect();
    assert!(none.is_empty(), "kinds no small model that runs has: {none:?}");
}

/// What a save of each small model at a level packs together (`pack::walk`) is what `glyd verify` takes as a pack's own (`save::own_tensors`): a family whose
/// merged matrices have names of their own would be saved and then refused.
#[test]
fn a_small_models_merged_packs_are_ones_verify_knows() {
    let (mut held, mut wrong) = (0, Vec::new());
    for (name, c) in configs() {
        let d = crate::runtime::describe::describe(&c).unwrap();
        let layers = c.get("text_config").unwrap_or(&c).get("num_hidden_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
        let groups = match crate::pack::walk(&d, layers, &|n: &str| d.shapes.get(n).cloned(), false, &|_, _| false) {
            Ok(g) => g,
            Err(e) => {
                println!("MERGED {name} | no save: {}", e.msg);
                continue;
            }
        };
        for (p, own) in groups.iter().flat_map(|g| &g.packs) {
            let tensors: Vec<&str> = p.parts.iter().map(|(n, _)| n.as_str()).collect();
            if tensors.len() > 1 && matches!(own, crate::pack::Own::Rest(_)) {
                held += 1;
                if !glyd_gpu::save::own_tensors(&p.key, &tensors) {
                    wrong.push(format!("{name}: {} of {tensors:?}", p.key));
                }
            }
        }
    }
    println!("MERGED {held} packs of several matrices");
    assert!(held >= 50 && wrong.is_empty(), "{held} held, {} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

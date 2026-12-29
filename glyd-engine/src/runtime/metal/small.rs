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
    if let Some(k) = t["index_topk"].as_u64().filter(|&k| k > 12) {
        // (ERNIE's latent layers read a window beside their indexer's choice, which has to be the larger)
        let window = if t["model_type"] == "ernie5_5_moe" { t["sliding_window"].as_u64().unwrap_or(0) } else { 0 };
        t["index_topk"] = k.min(12.max(window + 1)).into();
    }
    // (Step's keeps regions of positions, 255 of them in its fixture: three)
    if let Some(s) = t.get_mut("sparse_config").filter(|s| s["topk"].as_u64().is_some_and(|k| k > 3)) {
        s["topk"] = 3.into();
    }
}

/// The limit of the small GLM's gated MLPs: its fixture's own, 10, is past every number the random model makes, so that a model without it gave the same.
const LIMIT: f64 = 2.0;

/// What a fixture's config says that a small random model of it cannot be, or that leaves one of its kinds with nothing to show.
fn drawable(name: &str, c: &mut Value) {
    match name {
        // (the config its own generator writes, `written`: matrices of bf16, not the release's FP8)
        // (matrices of bf16, not the release's FP8: its description gives no shapes to the block scales)
        "deepseek_v41" => {
            c.as_object_mut().expect("a config").remove("quantization_config");
        }
        "glm5_next" => {
            *c = serde_json::from_str(include_str!("../../../tests/fixtures/glm5_next_toy_config.json")).expect("a fixture");
            c.as_object_mut().expect("a config").remove("quantization_config");
            c["text_config"]["swiglu_limit"] = LIMIT.into();
        }
        // (the last layer reads layer 6's latents, before which there are others of the same shape: `families::without` has it read those)
        "mistral" => {
            c["no_rope_layers"][7] = 1.into();
            c["kv_source_layers"][7] = 6.into();
        }
        _ => {}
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
        // (the towers a fixture has at the release's size, gigabytes of them that no text reads, are the small ones of the images' logits)
        let c = match id {
            "step5" => {
                let mut c = c;
                crate::logits::step5_tower(&mut c);
                c
            }
            "unlimited_ocr" => crate::logits::unlimited_vl_config(false),
            "unlimited_ocr_2" => crate::logits::unlimited_vl_config(true),
            _ => c,
        };
        out.push((id.to_string(), c));
    }
    out.extend([("nemotron".to_string(), nemotron(0)), ("nemotron_latent".to_string(), nemotron(64))]);
    out.push(("gemma4".to_string(), parse(crate::logits::GEMMA4_RANDOM_CONFIG)));
    // (DeepSeek-V4's: pools that overlap, an indexer with products of its own, experts by a table; written by its own reference's generator in the release's
    // formats, `written`)
    let mut v4 = parse(crate::dsv4_ref::SMALL_CONFIG);
    v4["swiglu_limit"] = LIMIT.into();
    out.push(("deepseek_v4".to_string(), v4));
    out.push(("muse".to_string(), parse(crate::muse_ref::RANDOM_CONFIG)));
    // (Muse Spark's is written by its own reference's generator, `release`, at the widths it draws, and so is DeepSeek-V4's)
    out.iter_mut().filter(|(n, _)| n != "muse" && n != "deepseek_v4").for_each(|(n, c)| {
        narrow(c);
        choosy(c);
        drawable(n, c);
    });
    // (Intern's once more with more experts than a plain router's kernel takes, each a small one)
    let mut many = out.iter().find(|(n, _)| n == "intern").expect("a fixture").1.clone();
    (many["text_config"]["num_experts"], many["text_config"]["moe_intermediate_size"]) = (1088.into(), 64.into());
    out.push(("intern_many".to_string(), many));
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The small models the backend runs whole (`takes::runs_all`).
pub fn taken() -> Vec<(String, Value)> {
    let runs = |c: &Value| crate::runtime::describe::describe(c).is_ok_and(|d| super::takes::runs_all(&d).is_ok());
    configs().into_iter().filter(|(_, c)| runs(c)).collect()
}

/// Whether the engine runs the family of the small model `config` at the lossy levels, on any GPU: the packer makes no save of the others.
pub fn lossy(config: &crate::runtime::config::ModelConfig) -> bool {
    crate::support::check_in(config, "m", "m", "kestrel").is_ok()
}

fn parsed(config: &Value) -> crate::runtime::config::ModelConfig {
    crate::runtime::config::ModelConfig::parse(&config.to_string()).expect("a small model's config")
}

/// A new folder for the small model `name`.
fn folder(name: &str) -> std::path::PathBuf {
    // (a number of its own: the tests of one program run side by side, and each removes its folder)
    static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let nth = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("glyd-metal-small-{name}-{}-{nth}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// The small model `config` written as a release into a new folder of `name`'s own, its tensors drawn by the logits cases' rules.
pub fn release(name: &str, config: &Value) -> std::path::PathBuf {
    written(name, config).expect("a small model")
}

fn written(name: &str, config: &Value) -> crate::ffi::Result<std::path::PathBuf> {
    if name == "muse" {
        let dir = folder(name);
        crate::muse_ref::random(&dir)?;
        return Ok(dir);
    }
    if name == "glm5_next" {
        let dir = folder(name);
        crate::glm::random(&dir, false, None)?;
        let (at, io) = (dir.join("config.json"), |e: std::io::Error| crate::ffi::Error(e.to_string()));
        let mut c: Value = serde_json::from_str(&std::fs::read_to_string(&at).map_err(io)?).map_err(|e| crate::ffi::Error(e.to_string()))?;
        c["text_config"]["swiglu_limit"] = LIMIT.into();
        std::fs::write(&at, c.to_string()).map_err(io)?;
        return Ok(dir);
    }
    if name == "deepseek_v4" {
        let dir = folder(name);
        crate::dsv4_ref::random(&dir, None)?;
        std::fs::write(dir.join("config.json"), config.to_string()).map_err(|e| crate::ffi::Error(e.to_string()))?;
        return Ok(dir);
    }
    let d = crate::runtime::describe::describe(config)?;
    let scales = d.desc.final_norm.weight == crate::runtime::kinds::NormWeight::Plain;
    let dir = folder(name);
    match crate::logits::small::drawn(&config.to_string(), &dir, 0x2026_1227_0000_0001, 1.0, scales, name) {
        Ok(()) => {
            // (a compressed vocabulary that no tensor holds: each token's id)
            let t = config.get("text_config").unwrap_or(config);
            if let (Some(size), Some(vocab)) = (t["engram_compressed_vocab_size"].as_u64(), t["vocab_size"].as_u64()) {
                let ids: Vec<u64> = (0..vocab).map(|t| (t.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % size).collect();
                std::fs::write(dir.join("engram_token_map.json"), serde_json::to_string(&ids).expect("numbers"))
                    .map_err(|e| crate::ffi::Error(e.to_string()))?;
            }
            Ok(dir)
        }
        Err(e) => {
            // (half a model left behind takes the room of those after it)
            let _ = std::fs::remove_dir_all(&dir);
            Err(e)
        }
    }
}

/// Wrong kernels the checks have to see: the small model that has the kind, what is wrong, a kernel's words and what stands in their place.
pub const PLANTS: &[(&str, &str, &str, &str)] = &[
    ("qwen35", "the delta rule adds what the state gives", "* (v - a), o = 0.0f;", "* (v + a), o = 0.0f;"),
    ("qwen35", "the state's decay", "-a * softplus_of(x));", "-a * softplus_of(-x));"),
    ("qwen35", "a convolution's state between two passes", "0.0f : from[(ulong)c * h + h + t - back]);", "0.0f : 0.0f);"),
    ("qwen35", "an L2 norm over the mean", ": 1.0f / sqrt((p.kind == 1 ? s : s / float(p.D))", ": 1.0f / sqrt((s / float(p.D))"),
    ("qwen35", "a gate added", "v = p.with == 1 ? v * u : v + u;", "v += u;"),
    ("nemotron", "the scan's state not decayed", "float e = s[n] * da + fed * B[n];", "float e = s[n] + fed * B[n];"),
    ("nemotron", "the scan's state between two passes", "s[n] = p.fresh != 0 ? 0.0f : s0[n];", "s[n] = 0.0f;"),
    ("nemotron", "a part of a row from its start", "* p.stride + p.at + i % p.wide]", "* p.stride + i % p.wide]"),
    ("lfm3", "what a convolution leaves for the next pass", "to[(ulong)c * h + i] = p.T + i >= h ?", "to[(ulong)c * h + i] = p.T + i > h ?"),
    ("ergo", "every expert's output by the first one's weight", "row[i] * r * w[(ulong)e * D + i]", "row[i] * r * w[i]"),
    ("ling", "a group of experts too many", "if (before >= p.keep) r[i]", "if (before > p.keep) r[i]"),
    ("ling", "every head's matrix the first one's", "((ulong)h * p.rows + p.at) * p.K", "((ulong)p.at) * p.K"),
    ("gemma4", "the values before a larger score at their old weight", "mixed[k] *= before;", "mixed[k] *= 1.0f;"),
    ("unlimited_ocr", "a window that forgets the prompt", "|| at - j < p.W || j < p.prompt);", "|| at - j < p.W);"),
    ("beam", "a query's factor by its position upside down", "f = exp(p.b * log1p_of(", "f = exp(-p.b * log1p_of("),
    ("north", "a LayerNorm that leaves the mean in", "mean += p.mode == 3 ? from[i] * (1.0f + own[i]) : from[i];", "mean += 0.0f;"),
    ("hy4", "what a stream takes of a block's output without its factor", "p.most * sigmoid_of(", "sigmoid_of("),
    ("hy4", "every stream read at the first one's weight", "weights[s], rows[", "weights[0], rows["),
    ("glm5_next", "the streams mixed the other way round", "weights[p.comb + j * p.S + k]", "weights[p.comb + k * p.S + j]"),
    ("inkling2", "a sum of the depth scored without its norm", "dots * r[s / 32] * p.by", "dots * p.by"),
    ("inkling2", "every key at no distance", "table[(ulong)i * p.extent + far]", "table[(ulong)i * p.extent]"),
    ("inkling2", "every token at the first one's sink", "sinks[p.sink == 1 ? (ulong)h : (ulong)t * p.H + h]", "sinks[h]"),
    ("qwen4x", "an n-gram's gate without its root", "sqrt(max(fabs(x), 1e-6f)) * (x < 0.0f ? -1.0f : 1.0f)", "x"),
    ("qwen4x", "a pool without its first key", "for (uint t = 0; t < p.block; t++) a += keys[", "for (uint t = 1; t < p.block; t++) a += keys["),
    ("axk2", "a head's score under nothing counted", "a += max(z, 0.0f) *", "a += z *"),
    ("step5", "a region by its first token's key", "a = fma(e, keys[from + (ulong)t * p.D + i], a);", "a = fma(e, keys[from + i], a);"),
    ("step5", "an index key's LayerNorm that leaves the mean in", "mean += p.mode == 3 ? from[i] * (1.0f + own[i]) : from[i];", "mean += 0.0f;"),
    ("minimax", "a block by its last key and not its best", "a = max(a, z);", "a = z;"),
    ("dots3", "the last of the best left out", "&& before < level)", "&& before + 1 < level)"),
    ("dots3", "one token's index key for a whole pass", "x[(ulong)g.x * W + i];", "x[i];"),
    ("inkling", "the experts every token takes left out of the weights' sum", "sum += every[k] = sigmoid_of(z[E + k]);", "every[k] = sigmoid_of(z[E + k]);"),
    ("intern_many", "an expert past the first thousand taken twice", "taken[best / 1024] |=", "taken[0] |="),
    (
        "deepseek_v4",
        "a pool without the one before it",
        "for (uint part = j == 0 ? 1 : 0; part < 2; part++) {\n                ulong",
        "for (uint part = 1; part < 2; part++) {\n                ulong",
    ),
    ("deepseek_v4", "every token's experts the table's first", "table[(ulong)min(token[g.x], p.table - 1) * p.topk + k]", "table[k]"),
    (
        "deepseek_v4",
        "a closed pool read by its window's first key",
        "z = fma(query[d], key[d], z);\n        }\n        z *= p.scale;",
        "z = fma(query[d], float(keys[d]), z);\n        }\n        z *= p.scale;",
    ),
    ("deepseek_v41", "the pools another layer left to choose in not told", "if (b[j / p.each] <= LOWEST) s[j] = LOWEST;", ""),
    ("deepseek_v41", "a pool's key by its first token's", "keys[from + (ulong)(p.block - 1) * p.D + i]", "keys[from + i]"),
];

/// Each fault's words are in the kernels once, so that what is planted is that fault alone, and its small model is one the backend runs.
#[test]
fn a_planted_faults_words_are_in_the_kernels_once() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/runtime/metal");
    let files = std::fs::read_dir(&dir).expect("the kernels").map(|f| f.expect("a file").path());
    let kernels: Vec<String> = files.filter(|f| f.extension().is_some_and(|e| e == "metal")).map(|f| std::fs::read_to_string(f).expect("a file")).collect();
    assert!(kernels.len() >= 7, "{} files of kernels", kernels.len());
    let taken = taken();
    for (name, what, from, to) in PLANTS {
        assert_eq!(kernels.iter().map(|k| k.matches(from).count()).sum::<usize>(), 1, "{name}, {what}: the words to change");
        assert!(from != to && taken.iter().any(|(n, _)| n == name), "{name}, {what}");
    }
    println!("PLANTS {} in {} files of kernels", PLANTS.len(), kernels.len());
}

/// The words the packer refuses a save at penguin in, of the models whose penguin is not a save: their release's own files, packed as they load.
const NO_PENGUIN_SAVE: [&str; 2] = ["its penguin is the release's own files", "a save of experts stacked in one tensor a layer"];

/// The release in `dir` saved at penguin into `save`, true; or refused in one of the words above, false. Any other refusal is a fault.
pub fn saved_at_penguin(name: &str, dir: &std::path::Path, save: &std::path::Path) -> bool {
    match crate::pack::run_with(&dir.to_string_lossy(), save, 2, crate::weights::Layout::Tiered, true) {
        Ok(()) => true,
        Err(e) => {
            assert!(NO_PENGUIN_SAVE.iter().any(|w| e.msg.contains(w)), "{name}: no save at penguin: {}", e.msg);
            println!("SAVED {name} | no: {}", e.msg);
            false
        }
    }
}

/// Every matrix but the experts' that a level's save of a small model packs is one that a role of its description asks for by the name the save gives it
/// (`weights::member_of`, `weights::saved_member`): a pack under another name would leave its role without a weight.
#[test]
fn a_saves_packs_are_found_by_their_names() {
    let (mut held, mut marked, mut wrong) = (0, 0, Vec::new());
    for (name, c) in taken().into_iter().filter(|(_, c)| lossy(&parsed(c))) {
        let d = crate::runtime::describe::describe(&c).expect("a description");
        let groups = crate::pack::walk(&d, d.desc.blocks.len(), &|n: &str| d.shapes.get(n).cloned(), false, &|_, _| false);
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

/// The packer makes a lossless save of a small model, those with routed experts a tensor each among them, or says that the model's penguin is its release's
/// own files.
#[test]
fn the_small_models_are_saved_at_penguin_or_refused_in_known_words() {
    let (mut saved, mut experts, mut refused) = (Vec::new(), Vec::new(), 0);
    for (name, c) in taken() {
        let dir = release(&name, &c);
        let save = dir.join("mma");
        if saved_at_penguin(&name, &dir, &save) {
            let of: Value = serde_json::from_str(&std::fs::read_to_string(save.join("glyd.json")).expect("glyd.json")).expect("a manifest");
            let packs = of["packs"].as_object().expect("packs");
            let routed = packs.keys().filter(|k| k.contains(".experts.")).count();
            println!("SAVED {name} | {} packs, {routed} of routed experts", packs.len());
            if routed > 0 {
                experts.push(name.clone());
            }
            saved.push(name);
        } else {
            refused += 1;
        }
        std::fs::remove_dir_all(&dir).expect("the small model's folder");
    }
    println!("SAVED at penguin: {}, {} of them with routed experts; {refused} read as released", saved.len(), experts.len());
    assert!(saved.len() >= 15 && experts.len() >= 3, "{saved:?}; with routed experts {experts:?}");
}

/// Every save the packer makes of a small model, of each family, at penguin and at one of the lossy levels in turn (their packs have the same names), is one that
/// `glyd verify` takes (`glyd_gpu::save::verify`): the names of each pack its own, every matrix decoded to the release's or the level's own bytes; and one that the
/// processor runs (`CpuModel::load_saved`): every tensor of its description found in it. What the packer writes no save of is said, and never one of a model the
/// backend runs whose family has the lossy levels; a model that is not drawn is one whose description leaves a shape open.
#[test]
fn every_save_of_the_small_models_verifies_and_runs_on_the_processor() {
    let began = std::time::Instant::now();
    let (mut wrong, mut unsaved, mut unread) = (Vec::new(), Vec::new(), Vec::new());
    let on_the_processor = |save: &std::path::Path| -> crate::ffi::Result<()> {
        let mut m = crate::runtime::cpu::CpuModel::load_saved(save, &crate::runtime::config::ModelConfig::load(save)?, 64, 4)?;
        let logits = crate::sched::ModelStep::prefill(&mut m, &[0], 0, &[5, 6, 7], true)?.map(|s| s.logit);
        if logits.is_some_and(f32::is_finite) {
            Ok(())
        } else {
            crate::ffi::err(format!("the largest logit {logits:?}"))
        }
    };
    let runs: Vec<String> = taken().into_iter().map(|(n, _)| n).collect();
    let mut made = std::collections::BTreeMap::<&str, Vec<String>>::new();
    let lossy = [crate::weights::Layout::Int6, crate::weights::Layout::Int5, crate::weights::Layout::Int4];
    for ((name, c), lossy) in configs().into_iter().zip(lossy.into_iter().cycle()) {
        let dir = match written(&name, &c) {
            Ok(dir) => dir,
            Err(e) if e.msg.starts_with("the description has no shape for") => {
                println!("VERIFY {name} | not drawn: {}", e.msg);
                continue;
            }
            Err(e) => panic!("{name}: {}", e.msg),
        };
        for level in [crate::weights::Layout::Tiered, lossy] {
            let save = dir.join(level.name());
            match crate::pack::run_with(&dir.to_string_lossy(), &save, 4, level, true) {
                Ok(()) => match glyd_gpu::save::verify(&save, 4, &glyd_gpu::save::Decoder::Cpu) {
                    Ok(v) => {
                        println!("VERIFY {name} at {} | {} tensors in packs, {} as they are", level.name(), v.packed, v.hashed);
                        made.entry(level.name()).or_default().push(name.clone());
                        if let Err(e) = on_the_processor(&save) {
                            unread.push(format!("{name} at {}: {}", level.name(), e.msg));
                        }
                    }
                    Err(e) => wrong.push(format!("{name} at {}: {e}", level.name())),
                },
                Err(e) => {
                    println!("VERIFY {name} at {} | no save: {}", level.name(), e.msg);
                    let wanted = level != crate::weights::Layout::Tiered && runs.contains(&name) && self::lossy(&parsed(&c));
                    unsaved.extend(wanted.then(|| format!("{name} at {}", level.name())));
                }
            }
            let _ = std::fs::remove_dir_all(&save);
        }
        std::fs::remove_dir_all(&dir).expect("the small model's folder");
    }
    made.iter().for_each(|(l, n)| println!("VERIFIED at {l}: the saves of {} small models", n.len()));
    println!("{} saves refused by verify, {} that the processor does not run, in {} s", wrong.len(), unread.len(), began.elapsed().as_secs());
    assert!(wrong.is_empty(), "{} saves refused:\n{}", wrong.len(), wrong.join("\n"));
    assert!(unread.is_empty(), "{} saves the processor does not run:\n{}", unread.len(), unread.join("\n"));
    assert!(unsaved.is_empty() && !runs.is_empty(), "models that run and were not saved: {unsaved:?}");
    assert!(made.values().map(Vec::len).sum::<usize>() >= 60 && made.len() == 4, "{made:?}");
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

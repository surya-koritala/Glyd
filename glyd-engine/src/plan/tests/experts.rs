//! Experts: their bits at each level, where the cache keeps them (GPU, the computer's memory, the disk), packs and the host's share.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// The planner and the command line name no family outside the lines listed here (the owner's rule: one operation per layer kind, nothing outside the
/// descriptions and the support table branches on a family), so the residue cannot grow back: in src/plan.rs and src/cli.rs, besides their tests (an item
/// after `#[cfg(test)]`, and the tests' module), a line naming a family's row (`Family::`), its typed config (`ConfigG4`, ...), its module (`crate::gemma4::`,
/// `dynamic::nemotron::`, ...), its plan's engine (`Kind::Gemma4`, ...), its architecture or model type in words (`ForCausalLM`, `.contains("nemotron`,
/// ...) fails here unless it is listed, each with the reason it stays.
/// The experts of a row whose loader packs them itself (`ExpertCache::Packed`, Kimi-K3's) are planned from the Moe kind's shape in the description and the
/// row's layouts (`packed_experts`): on Kimi-K3's and Kimi-K3.1-Pro's released headers, every layer cut over GPUs and every layer across 8, the source is
/// the one its family's own reader made (`kimi::ConfigKimi`, the loader's `dynamic::kimi::expert_bytes`, the experts' tensors by their names), to the byte;
/// a release whose experts are not stored with their scales, which that loader does not read, is refused in words.
#[test]
fn a_loaders_own_packs_are_planned_from_the_description() {
    use sizing::CacheOf;
    let tags = match crate::support::row(crate::support::Family::Kimi).route.expert_cache {
        crate::support::ExpertCache::Packed(t) => t,
        other => panic!("{other:?}"),
    };
    // (the family's own reader's source, as the planner made it before)
    let by_family = |table: &crate::sizes::Table, m: &ModelConfig, nl: usize, twelve: bool, across: usize| -> CacheOf {
        let c = crate::kimi::ConfigKimi::of(m, "config.json", None).unwrap();
        let bf16 = if twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
        let expert = crate::dynamic::kimi::expert_bytes(&c).unwrap();
        let e = &c.experts;
        let all = (c.moe.iter().filter(|&&m| m).count() * e.experts) as u64 * expert;
        let of = |dense, base, ram, place| CacheOf {
            dense,
            base,
            ram,
            own: Vec::new(),
            moe: c.moe.clone(),
            place,
            experts: e.experts,
            top_k: e.top_k,
            all,
            disk: false,
            across: across.max(1),
            starts: if across > 1 { Vec::new() } else { sizing::stage_starts(m, nl) },
            apart: Vec::new(),
        };
        if across > 1 {
            let n = across as u64;
            let mut held = 0u64;
            for t in &table.rows {
                if t.name.contains(".block_sparse_moe.experts.")
                    || matches!(crate::sizes::classify(&t.name, c.layers), crate::sizes::Part::Vision | crate::sizes::Part::Mtp)
                {
                    continue;
                }
                let matrix = t.shape.len() == 2 && t.shape.iter().all(|&d| d >= 256);
                let b = if t.dtype == "BF16" && matrix { t.bytes * bf16 / 100 } else { t.bytes };
                let sliced = matrix && !t.name.contains("embed_tokens") && t.shape[0] % (64 * n) == 0 && t.bytes >= 16 << 20;
                held += if sliced { b / n } else { b };
            }
            return of(vec![0; c.moe.len()], held, Vec::new(), expert / n);
        }
        let (dense, base) =
            crate::dynamic::split::layer_bytes_table(table, nl, crate::dynamic::split::CODED_PCT, bf16, &|n| !n.contains(".block_sparse_moe.experts."));
        let ram = crate::dynamic::split::ram_bytes_table(table, nl, "Kimi-K3", crate::dynamic::split::CODED_PCT, bf16);
        of(dense, base, ram, expert)
    };
    for release in ["Kimi-K3", "Kimi-K3.1-Pro"] {
        let (text, table) = recorded_release(release);
        let m = mc(&text);
        let nl = m.num("num_hidden_layers").unwrap();
        for (twelve, across) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
            let got = sizing::packed_experts(&table, &m, nl, twelve, across, tags).unwrap_or_else(|r| panic!("{release}: {}", r.what));
            let want = by_family(&table, &m, nl, twelve, across);
            assert_eq!(format!("{got:?}"), format!("{want:?}"), "{release}, 12-bit {twelve}, across {across}");
        }
    }
    // (experts not stored with their scales: the release's config without its quantization)
    let (text, table) = recorded_release("Kimi-K3");
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["text_config"].as_object_mut().unwrap().remove("quantization_config");
    let m = mc(&v.to_string());
    let r = sizing::packed_experts(&table, &m, 93, false, 1, tags).unwrap_err();
    assert!(r.what.contains("packs experts released quantized, each matrix with its scales"), "{}", r.what);
}

/// The lossy route's levels are planned by one rule (`sizing::lossy_plan_inner`, what the description says: `sizing::level_of`), Gemma 4's too: a refusal
/// gives one user's context (the users share the pools of one context: `Needs::fewer`) and, where the model has recurrent states, every user's states, which
/// the engine holds for each user beside the pools (`Needs::kv_shared`, #1076), and then says the users; and a model with no experts to keep in the
/// computer's memory is refused `--expert-cache` and `--host-memory` in words. Gemma 4's own planner, before, said "for each of 4 users" of one user's
/// figure, and ignored both flags.
#[test]
fn a_lossy_levels_refusal_counts_every_users_states_and_its_flags_are_held_to_its_experts() {
    let c = mc(&fixture("gemma4_12b_config.json"));
    let plan = |w: &[&str]| {
        sizing::lossy_plan_with(&args(w), "g", crate::weights::Layout::Tiered, &c, None, 15 << 30, "NVIDIA GeForce RTX 4080 SUPER", None, Some(64 << 30))
    };
    let (one, four) = (plan(&["serve", "g", "--users", "1", "--no-draft"]).unwrap_err(), plan(&["serve", "g", "--users", "4"]).unwrap_err());
    assert!(one.what.starts_with("g at the penguin level takes about ") && four.what == one.what, "{one} / {four}");
    for flag in ["--expert-cache", "--host-memory"] {
        let r = plan(&["serve", "g", flag, "8"]).unwrap_err();
        assert!(r.code == 1 && r.what == format!("{flag}: g has no experts to keep in the computer's memory"), "{flag}: {r}");
    }
    // (the Qwen3.5 layout's, its Gated DeltaNet layers' states every user's: the four users' figure more than one's by three users' states, said as
    // theirs; the flags refused)
    let q = mc(&json::to_compact(json::parse(&fixture("qwen35_configs.json")).unwrap().get("Qwen/Qwen3.8-27B").unwrap()));
    // (on 2 GiB free: on 8 GiB it loads now, its last layers' matrices in the computer's memory, #636)
    let qp = |w: &[&str]| sizing::lossy_plan_with(&args(w), "q", crate::weights::Layout::Int4, &q, None, 2 << 30, "NVIDIA L4", None, Some(64 << 30));
    let (q1, q4) = (qp(&["serve", "q", "--users", "1"]).unwrap_err().what, qp(&["serve", "q", "--users", "4"]).unwrap_err().what);
    assert!(q1.starts_with("q at the wren level takes about ") && q1.contains(" of GPU memory at 4096 tokens of context"), "{q1}");
    assert!(q4.starts_with("q at the wren level takes about ") && q4.contains(" of GPU memory for 4 users at 4096 tokens of context"), "{q4}");
    let gib_of = |w: &str| w.split("takes about ").nth(1).and_then(|t| t.split(" GiB").next()).and_then(|x| x.parse::<f64>().ok()).unwrap();
    let state = sizing::level_of(&args(&["serve", "q"]), "q", "q", crate::weights::Layout::Int4, &q, None, None, Some(4096)).unwrap().state;
    assert!(state > 0 && gib_of(&q4) > gib_of(&q1), "{q1} / {q4}");
    assert_eq!(qp(&["serve", "q", "--expert-cache", "8"]).unwrap_err().code, 1);
}

/// The one rule's last step before it refuses is every description's with experts (#232): the Qwen3.5 layout with experts at a lossy level its GPU does not
/// hold whole keeps its experts in the computer's memory at the level's block layout and a cache of them on the GPU, as the Nemotron-H layout does. Every
/// user's keys, values and states first, the engine's work next, the places what is left; refused, with the memory it needs, where the computer's memory
/// does not hold the experts; `--expert-cache GIB` asks for a cache of that much. (Before, these levels planned no cache: refused, and the flags too.)
#[test]
fn the_qwen35_layout_with_experts_keeps_its_experts_in_memory_at_a_lossy_level() {
    let q = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let c = mc(&json::to_compact(q.get("Qwen/Qwen3.5-35B-A3B").unwrap()));
    let plan = |w: &[&str], free: u64, host: u64| {
        sizing::lossy_plan_with(&args(w), "q", crate::weights::Layout::Int4, &c, None, free << 30, "NVIDIA GeForce RTX 4080 SUPER", None, Some(host << 30))
    };
    assert!(plan(&["run", "q"], 40, 56).unwrap().experts.is_none(), "a GPU that holds it whole keeps every expert on it");
    let p = plan(&["run", "q"], 15, 56).unwrap();
    let e = p.experts.expect("its experts in the computer's memory, a cache of them on the GPU");
    let src =
        sizing::MoeShape::of(&crate::runtime::describe::describe_config(&c).unwrap(), &c).unwrap().cache_of(&c, crate::weights::Layout::Int4, 0, &[]).unwrap();
    assert_eq!((e.layers, e.experts, e.expert_bytes, e.host_bytes()), (40, 256, src.place, src.all), "{e:?}");
    assert!(e.slots >= 2 * 8 && e.slots < 256 && !e.in_place && p.gpu_total() <= 15 << 30, "{e:?} {}", p.text());
    // (the block layout's expert: its gate and up rows joined, then its down, codes and scales)
    let ((ud, us), (dd, ds)) =
        (crate::moe::expert_strides(glyd_gpu::pack::INT4_TAG, 1024, 2048).unwrap(), crate::moe::expert_strides(glyd_gpu::pack::INT4_TAG, 2048, 512).unwrap());
    assert_eq!(src.place, ud + us + dd + ds);
    // (served to 8 at 4,096 tokens: their keys, values and states first, the places fewer)
    let s8 = plan(&["serve", "q", "--users", "8", "--context", "4096"], 15, 56).unwrap();
    assert!(s8.users == 8 && s8.experts.unwrap().slots <= e.slots && s8.gpu_total() <= 15 << 30, "{}", s8.text());
    let r = plan(&["run", "q"], 15, 8).unwrap_err();
    assert!(r.what.contains("of the computer's memory (") && r.what.contains(") besides at least") && r.what.contains("this computer has 8.0 GiB free"), "{r}");
    let asked = plan(&["run", "q", "--expert-cache", "2"], 40, 56).unwrap().experts.unwrap();
    assert_eq!(asked.slots, ((2u64 << 30) / (40 * src.place)) as usize);
}

/// A release's bf16 experts in the expert cache are held in the lossless tiered layout (src/dynamic/experts.rs): their places and the computer's memory
/// they take are counted at a bf16 matrix's share as held (`split::TIERED_PCT`, an upper bound), not at the release's bytes. Qwen3.8-2.4T-A95B's
/// 4,416 GiB of bf16 experts are about 3,180 GiB held. (Before: 4,416 GiB, more than is held.)
#[test]
fn a_releases_bf16_experts_are_counted_as_the_cache_holds_them() {
    let (config, table) = recorded_release("Qwen3.8-2.4T-A95B");
    let c = mc(&config);
    let nl = c.num("num_hidden_layers").unwrap();
    let src = sizing::release_experts(&table, &c, nl, false).unwrap();
    let (released, _) = crate::dynamic::split::layer_bytes_table(&table, nl, 100, 100, &|n| n.contains(".experts."));
    let released: u64 = released.iter().sum();
    assert_eq!(released, 4416 << 30);
    assert!(
        src.all <= released * crate::dynamic::split::TIERED_PCT / 100 && src.all + (1 << 30) > released * crate::dynamic::split::TIERED_PCT / 100,
        "{}",
        src.all
    );
    assert_eq!(src.place, src.all / (src.layers() * src.experts) as u64);
}

/// The routed experts' bits as released apart from the rest's (Kimi-K3's MXFP4 in its text config's compressed-tensors, DeepSeek-V4's
/// `expert_dtype`), Kimi-K3's and Muse Spark's names for the experts' width and Kimi-K3's for the choices a token; and hummingbird offered
/// where its expert bits are below the release's, with every other part as at penguin, and not where the experts are already at its bits.
#[test]
fn experts_have_their_own_release_bits_and_hummingbird_applies_below_them() {
    let kimi = r#"{"architectures": ["KimiK3ForConditionalGeneration"], "text_config": {"model_type": "kimi_linear", "hidden_size": 7168, "num_hidden_layers": 4,
            "num_attention_heads": 96, "vocab_size": 163840, "num_experts": 896, "num_experts_per_token": 16, "moe_intermediate_size": 3072, "routed_expert_hidden_size": 3584,
            "first_k_dense_replace": 1, "intermediate_size": 33792, "quantization_config": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}}}"#;
    let k = Shape::from_config(kimi).unwrap();
    assert_eq!((k.topk, k.expert_width, k.release_bits, k.expert_bits_released()), (16, 3584, 16.0, 4.25));
    assert!((k.routed - 3.0 * 896.0 * 3.0 * 3072.0 * 3584.0).abs() < 1.0, "{}", k.routed);
    let dsv4 = r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "hidden_size": 4096, "num_hidden_layers": 4, "num_attention_heads": 64,
            "n_routed_experts": 256, "num_experts_per_tok": 6, "moe_intermediate_size": 2048, "expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}}"#;
    let d = Shape::from_config(dsv4).unwrap();
    assert_eq!((d.release_bits, d.expert_bits_released(), d.expert_width), (8.0, 4.25, 4096));
    // (V4.1 names the experts' dtype in its quantization_config: the same bits)
    let dsv41 = dsv4.replace(
        r#""expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}"#,
        r#""quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"}"#,
    );
    assert_ne!(dsv41, dsv4);
    assert_eq!(Shape::from_config(&dsv41).unwrap().expert_bits_released(), 4.25);
    let glm = r#"{"model_type": "glm5_next_text", "hidden_size": 4096, "num_hidden_layers": 4, "num_attention_heads": 64, "n_routed_experts": 288,
            "num_experts_per_tok": 8, "moe_intermediate_size": 2048, "quantization_config": {"quant_method": "fp8"}}"#;
    let g = Shape::from_config(glm).unwrap();
    assert_eq!((g.release_bits, g.expert_bits_released()), (8.0, 8.0));
    // the release's bytes: each part at its bits
    assert!((k.release_bytes() - ((k.embed + k.head + k.dense) * 2.0 + k.routed * 4.25 / 8.0)).abs() < 1.0);
    // hummingbird's expert bits by width: 2.99 at 1,024, 2.92 at 3,584 and 4,096
    assert!((hummingbird_expert_bits(1024) - (0.4 * 3.625 + 0.6 * 2.5625)).abs() < 1e-9);
    assert!((2.91..2.93).contains(&hummingbird_expert_bits(4096)) && (2.91..2.93).contains(&hummingbird_expert_bits(3584)));
    let h100 = Machine::preset("h100").unwrap();
    let dev = &h100.devices[0];
    for (s, rest) in [(&k, 12.04), (&d, 8.0), (&g, 8.0)] {
        let (b, e) = level_bits("hummingbird", s, dev, false).unwrap();
        assert_eq!(b, rest);
        assert!((e - hummingbird_expert_bits(s.expert_width)).abs() < 1e-12);
        assert_eq!(level_bits("penguin", s, dev, false).unwrap().1, s.expert_bits_released().min(12.04));
    }
    // the uniform levels are not offered where they would raise the experts' bits (MXFP4 at 4.25 against kestrel's 6.5)
    assert!(level_bits("kestrel", &k, dev, false).is_none() && level_bits("wren", &d, dev, false).is_none());
    // experts released at hummingbird's bits or fewer: nothing to gain
    let low = Shape { expert_release_bits: 2.5, ..d.clone() };
    assert!(level_bits("hummingbird", &low, dev, false).is_none());
    // the one-GPU route's hummingbird (its row's: the Nemotron-H family's): experts on a latent of 1,024 (a power of two from 128 to 1,024, the kernels') take it,
    // experts on a width of 2,688 (no latent) do not; the same shape on the dynamic route's is the described families' rule
    let nh = Shape { arch: "NemotronHForCausalLM".into(), expert_width: 1024, release_bits: 16.0, expert_release_bits: 0.0, ..d.clone() };
    assert!(crate::support::row(crate::support::Family::NemotronH).hummingbird_one_gpu());
    assert_eq!(level_bits("hummingbird", &nh, dev, true), Some((6.0, 2.9)));
    assert!(level_bits("hummingbird", &Shape { expert_width: 2688, ..nh.clone() }, dev, true).is_none());
    assert_ne!(level_bits("hummingbird", &nh, dev, false), Some((6.0, 2.9)));
}

/// A described family at hummingbird on a consumer GPU (GLM-5.3-Flash's shape, 288 experts of 4,096 x 2,048 on 45 layers): its experts in RAM with a cache of the busiest on the GPU where the computer's memory holds
/// them, the rest on the disk where it does not (the disk's share named), refused where the memory holds less than a token's experts in every layer; the cache's floor a token's experts, not a twentieth of them.
#[test]
fn hummingbird_puts_a_described_familys_experts_in_ram_and_on_the_disk() {
    let glm = r#"{"model_type": "glm5_next_text", "hidden_size": 4096, "num_hidden_layers": 45, "num_attention_heads": 64, "n_routed_experts": 288, "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048, "first_k_dense_replace": 3, "vocab_size": 154880, "quantization_config": {"quant_method": "fp8"}}"#;
    let sh = Shape::from_config(glm).unwrap();
    let fam = crate::support::row(crate::support::Family::Glm);
    let ask = Ask { level: Some("hummingbird"), family: Some(fam), ..Default::default() };
    let mut m = Machine::preset("rtx4080s").unwrap();
    let experts = sh.routed * hummingbird_expert_bits(sh.expert_width) / 8.0;
    // memory for all of them: experts in RAM, nothing on the disk
    m.ram_free = (experts * 1.3) as u64 + (8 << 30);
    let p = plan(&sh, &m, ask);
    let c = chosen(&p);
    assert!(matches!(c.placement, Some(Placement::ExpertsInRam { disk: 0, .. })) && c.level == "hummingbird", "{p:?}");
    // half of them: the rest on the disk, and slower
    m.ram_free = (experts * 0.5) as u64;
    let q = plan(&sh, &m, ask);
    let Some(Placement::ExpertsInRam { disk, .. }) = chosen(&q).placement else { panic!("{q:?}") };
    assert!(disk > 0 && (disk as f64) < experts * 0.6 && chosen(&q).tok_s < c.tok_s, "{q:?}");
    assert!(text("GLM-5.3-Flash", &sh, &m, &q).contains("on the disk"));
    // less than a token's experts in every layer: refused
    m.ram_free = (sh.routed_active() * hummingbird_expert_bits(sh.expert_width) / 8.0 * 0.5) as u64 + (4 << 30);
    assert!(plan(&sh, &m, ask).chosen.is_none());
    // the penguin level of the same family keeps its experts on the GPUs (its row has no RAM there)
    m.ram_free = 512 << 30;
    let pg = plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() });
    assert!(!pg.options.iter().any(|o| matches!(o.placement, Some(Placement::ExpertsInRam { .. }))), "{pg:?}");
}

/// R12: DeepSeek-V4 at penguin keeps its FP4 experts in RAM with a cache of the busiest on the GPU where the GPU does not hold them all and the computer's memory does; with less memory than its experts it is refused at
/// penguin (the disk tier is the hummingbird level's) and runs at hummingbird with the rest on the disk.
#[test]
fn deepseek_v4_keeps_its_fp4_experts_in_ram_at_penguin() {
    let v4 = r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "hidden_size": 4096, "num_hidden_layers": 43, "num_attention_heads": 64,
            "n_routed_experts": 256, "num_experts_per_tok": 6, "moe_intermediate_size": 2048, "vocab_size": 129280, "expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}}"#;
    let sh = Shape::from_config(v4).unwrap();
    let fam = crate::support::row(crate::support::Family::DeepSeekV4);
    let mut m = Machine::preset("rtx4090").unwrap();
    m.ram_free = 256 << 30;
    let p = plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() });
    assert!(matches!(chosen(&p).placement, Some(Placement::ExpertsInRam { disk: 0, .. })), "{p:?}");
    m.ram_free = 96 << 30;
    assert!(plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() }).chosen.is_none());
    let hb = plan(&sh, &m, Ask { level: Some("hummingbird"), family: Some(fam), ..Default::default() });
    assert!(matches!(chosen(&hb).placement, Some(Placement::ExpertsInRam { disk, .. }) if disk > 0), "{hb:?}");
}

/// #577: the plan counts what each load mode leaves in the computer's memory: the host tier's pinned experts and dense layers are pinned by the driver in every
/// mode and are not counted as locked, the mapped tables are locked under lock alone (`locked_bytes` is what `lock` locks, `pinned_bytes` what the driver pins:
/// two numbers, as /v1/glyd/info's `load` has them; `fit --json` put the pinned bytes in `locked_bytes` before); the GPU's weights stay in the page cache
/// unless they are read past it (direct, and auto where the plan has a host tier).
#[test]
fn the_plan_counts_locked_bytes_and_the_page_cache_by_load_mode() {
    use crate::load_mode::{choose, Mode};
    let mut p = one_gpu_plan(Kind::Dynamic, "penguin");
    p.weights = 100 << 30;
    p.spread = Some(Spread {
        cuts: vec![],
        devices: vec![0],
        across: false,
        nccl: false,
        wide: None,
        coded: false,
        twelve: false,
        places: vec![8],
        experts_per_layer: 64,
        host_bytes: 60 << 30,
        host_per_stage: vec![60 << 30],
        gpu_bytes: 40 << 30,
        dense: 2,
        dense_bytes: 4 << 30,
        stage_bytes: Vec::new(),
    });
    p.tables = 6 << 30;
    assert_eq!(p.host_tier(), 70 << 30);
    // (#569: where --kv-host-memory asks for the host tier of KV pages, `fit` counts it after these 70 GiB: 8 GiB of 128 free, the 70 and the tier held in all;
    // of 80 free, what the weights leave less the margin, 4 GiB)
    assert_eq!(kv_host_of(8 << 30, 128 << 30, Some(&p)), (8 << 30, 78 << 30));
    assert_eq!(kv_host_of(8 << 30, 80 << 30, Some(&p)), (4 << 30, 74 << 30));
    let at = |m| {
        let l = p.host_load(choose(m, p.host_tier()));
        (l.pinned >> 30, l.locked >> 30, l.page_cache >> 30)
    };
    // (the GPU's weights as read: 100 GiB less the 70 of the host tier)
    assert_eq!(at(Mode::Mmap), (64, 0, 36));
    assert_eq!(at(Mode::Lock), (64, 6, 30));
    assert_eq!(at(Mode::Direct), (64, 0, 6));
    assert_eq!(at(Mode::Stream), (64, 0, 6), "a stream reads no file here");
    assert_eq!(at(Mode::Auto), at(Mode::Direct), "auto reads past the cache where the plan has a host tier");
    // a model wholly on the GPU: auto keeps the page cache (a reload reads from memory), and nothing is locked
    let mut gpu = one_gpu_plan(Kind::Qwen3, "linnet");
    gpu.weights = 8 << 30;
    let l = gpu.host_load(choose(Mode::Auto, gpu.host_tier()));
    assert_eq!((l.pinned, l.locked, l.page_cache, l.choice.uncached), (0, 0, 8 << 30, false));
    assert!(l.text().contains("read through the page cache") && l.text().contains("8.0 GiB left in the page cache"), "{}", l.text());
    assert_eq!(l.json(None)["page_cache_bytes"].as_u64(), Some(8 << 30));
    // (`fit --json`'s two numbers are the two things, as /v1/glyd/info's are: the pinned bytes are no part of what `lock` locks, in any mode)
    for m in Mode::ALL {
        let j = p.host_load(choose(m, p.host_tier())).json(None);
        let (pinned, locked, lockable) = (j["pinned_bytes"].as_u64().unwrap(), j["locked_bytes"].as_u64().unwrap(), j["lockable_bytes"].as_u64().unwrap());
        assert_eq!((pinned, lockable, locked), (64 << 30, 6 << 30, if m == Mode::Lock { lockable } else { 0 }), "{m:?}");
    }
    let words = p.host_load(choose(Mode::Auto, p.host_tier())).text();
    assert!(words.contains("64.0 GiB pinned by the driver, 0 KiB locked by the load mode"), "{words}");
}

/// The hummingbird level's bits a weight are the recipe's shares of the two row layouts' bits, not a number of one model's experts.
#[test]
fn hummingbirds_bits_are_the_recipes_shares() {
    use crate::weights::Layout;
    let three = crate::moe_hb::HB40_THREE_BIT_PERCENT as f64 / 100.0;
    let mean = three * sizing::bits(Layout::Cb3Row) + (1.0 - three) * sizing::bits(Layout::Cb2Row);
    assert!((sizing::bits(Layout::Hummingbird) - mean).abs() <= 0.005, "{mean}");
    assert_eq!(sizing::bits(Layout::Hummingbird), 2.99);
}

/// The Qwen3.5 layout with experts at its largest release (Qwen3.8-2.4T-A95B, 92 layers of 512 experts in bf16): no machine of the presets holds it at
/// any level, and each says so with the numbers: at penguin its experts in the computer's memory take more than any has, at the lossy levels the one
/// GPU's memory it takes. The tensors are its description's, at their shapes (no index of the release's is in the fixtures).
#[test]
fn the_largest_qwen35_layout_with_experts_is_refused_with_its_numbers() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let text = json::to_compact(q35.get("Qwen/Qwen3.8-2.4T-A95B").unwrap());
    let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
    let rows: Vec<crate::sizes::Row> = d
        .names()
        .into_iter()
        .map(|n| {
            let shape: Vec<u64> = d.shapes[&n].iter().map(|&x| x as u64).collect();
            crate::sizes::Row { bytes: shape.iter().product::<u64>() * 2, name: n, dtype: "BF16".into(), shape }
        })
        .collect();
    let table = crate::sizes::Table { rows };
    let all = table.rows.iter().map(|r| r.bytes).sum::<u64>();
    assert!(all > 4_000 << 30, "{} GiB", all >> 30);
    let dir = model_dir("q35-2t", "Qwen3.8-2.4T-A95B", &text);
    for preset in ["a100-80g", "8xh100", "dgx-spark"] {
        let m = Machine::preset(preset).unwrap();
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        let r = sizing::size_dynamic(&args(&["run", "q"]), "Qwen3.8-2.4T-A95B", &table, None, &mc(&text), "Qwen3.5", &devs, Some(m.ram_free), &|_| false)
            .unwrap_err();
        assert!(r.what.contains("keeps the experts its GPUs do not hold in the computer's memory: they take"), "{preset}: {}", r.what);
        for level in ["kestrel", "linnet", "wren"] {
            let layout = crate::levels::layout_of(level).unwrap();
            let model = dir.to_str().unwrap();
            let r =
                sizing::lossy_plan_with(&args(&["run", model]), model, layout, &mc(&text), None, devs[0].free, &devs[0].name, None, devs[0].host).unwrap_err();
            assert!(r.what.contains(&format!("at the {level} level takes about")) && r.what.contains("GiB of GPU memory"), "{preset} {level}: {}", r.what);
        }
    }
}

/// Layers of experts planned a layer by their own numbers (`places_plan_own`, `CacheOf::own`) are the plan they had where the layers are all alike:
/// with every layer's own count and bytes the model's one count and one size, the cuts, the GPUs, the places and the bytes are `places_plan_at`'s and
/// `expert_cache_with`'s of the model sized by one set, on one GPU and several, with dense layers in the computer's memory and without, and a plan's
/// GPU and host bytes are the same numbers (Nemotron 3 Super's config at each block level). Where the layers differ, the places are the most whose
/// bytes, each layer's own and no more than the layer has experts, the GPU's room holds: one more place does not fit.
#[test]
fn layers_of_experts_all_alike_are_planned_as_before() {
    use crate::weights::Layout;
    let (dense, moe) = (vec![10u64; 8], (0..8).map(|l| l > 0).collect::<Vec<_>>());
    let alike: Vec<(usize, u64)> = moe.iter().map(|&m| if m { (64, 2) } else { (0, 0) }).collect();
    let ram = vec![6u64; 8];
    let rooms: [&[(i32, u64)]; 7] =
        [&[(0, 100)], &[(0, 100), (1, 100)], &[(0, 70), (1, 60), (2, 90)], &[(0, 50), (1, 50)], &[(0, 10_000)], &[(0, 97)], &[(0, 12), (1, 300)]];
    for room in rooms {
        for least in [1, 4, 9] {
            for may in [vec![], vec![true, false, true, true, false, false, true, false]] {
                let own = sizing::places_plan_own(&dense, 4, &moe, room, 2, 64, least, &may, &alike);
                assert_eq!(own, sizing::places_plan_at(&dense, 4, &moe, room, 2, 64, least, &may), "{room:?}, at least {least}");
                let own = sizing::places_plan_dense_own(&dense, 4, &moe, room, 2, 64, least, &ram, &may, &alike);
                assert_eq!(own, sizing::places_plan_dense(&dense, 4, &moe, room, 2, 64, least, &ram, &may), "{room:?}, at least {least}");
            }
        }
    }
    // (layers that differ: of 3 experts of 2 bytes and of 64 of 5, on one GPU)
    let own = [(0, 0), (3, 2), (64, 5), (3, 2), (64, 5), (64, 2), (3, 5), (64, 5)];
    let held = |p: u64| (1..8).map(|l| p.min(own[l].0 as u64) * own[l].1).sum::<u64>();
    let (cuts, _, places) = sizing::places_plan_own(&dense, 4, &moe, &[(0, 400)], 5, 64, 4, &[], &own).unwrap();
    let p = places[0] as u64;
    assert!(cuts.is_empty() && 84 + held(p) <= 400 && 84 + held(p + 1) > 400 && p > 4, "{p} places");
    // (the three layers of 3 experts hold them all; by the largest expert's bytes and the most experts for every layer, fewer places would fit)
    assert_eq!((p, held(p)), (17, 6 + 6 + 15 + 3 * 17 * 5 + 17 * 2));
    let (_, _, by_most) = sizing::places_plan_at(&dense, 4, &moe, &[(0, 400)], 5, 64, 4, &[]).unwrap();
    assert!(by_most[0] < places[0], "{by_most:?}");
    // (a real model whose layers are alike, each layer given its own numbers: the same cache and the same plan's bytes)
    let c = mc(&fixture("nemotron_h_config.json"));
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    let x = sizing::MoeShape::of(&d, &c).unwrap();
    assert!(!x.differ());
    for layout in [Layout::Int6, Layout::Int5, Layout::Int4] {
        let one = x.cache_of(&c, layout, 80 << 30, &[]).unwrap();
        assert!(one.own.is_empty());
        let each = sizing::CacheOf { own: one.moe.iter().map(|&m| if m { (one.experts, one.place) } else { (0, 0) }).collect(), ..one.clone() };
        for free in [16u64, 24, 48, 80] {
            let ask = sizing::CacheAsk { least: Some(one.top_k), ram_least: None, host_memory: None };
            let (a, b) =
                (sizing::expert_cache_with(&one, ask, &[(0, free << 30)], &[], None), sizing::expert_cache_with(&each, ask, &[(0, free << 30)], &[], None));
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "{layout:?}, {free} GiB");
            if let (Ok(a), Ok(_)) = (a, b) {
                let (p, q) = (one.plan(a.places[0], false, a.ram), each.plan(a.places[0], false, a.ram));
                assert_eq!((p.own, q.own), (None, Some((p.host_bytes(), p.gpu_bytes()))), "{layout:?}, {free} GiB");
                assert_eq!((p.host_bytes(), p.gpu_bytes(), one.token_bytes()), (q.host_bytes(), q.gpu_bytes(), each.token_bytes()));
            }
        }
    }
}

/// Nemotron 3.5 Bolt's release (its recorded header: 88 layers, 40 of experts, 240 to 496 a layer, 1,536 to 2,560 wide, 9 a token) is sized a layer by
/// its own experts at each block level: each layer's count the header's count of its experts and a place of it the level's codes and scales of the
/// two matrices the header lists for an expert of that layer, every expert's bytes their sum, the level's weights those and the rest of the model,
/// and the bytes it is packed from the header's bytes of the text model's tensors. On a GPU that does not hold a level, the cache's places are a number a
/// layer, its bytes each layer's own (no more places than the layer has experts), inside what the GPU has free, and every expert is in the
/// computer's memory: the plans `fit` gives a 16 GB and a 24 GB card at linnet and wren. The hummingbird level is refused in words.
#[test]
fn nemotron_bolt_is_sized_a_layer_by_its_own_experts() {
    use crate::weights::Layout;
    let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
    let (text, header) = recorded_release(name);
    let c = mc(&text);
    let x = sizing::MoeShape::of(&crate::runtime::describe::describe_config(&c).unwrap(), &c).unwrap();
    assert!(x.differ());
    let a = args(&["run", "nvidia/B"]);
    let ups = |l: usize| {
        let p = format!("language_model.backbone.layers.{l}.mixer.experts.");
        header.rows.iter().filter(|r| r.name.starts_with(&p) && r.name.ends_with(".up_proj.weight")).collect::<Vec<_>>()
    };
    let read: u64 = header.rows.iter().filter(|r| r.name.starts_with("language_model.")).map(|r| r.bytes).sum();
    let mut sources = Vec::new();
    for (layout, tag) in [(Layout::Int6, glyd_gpu::pack::INT6_TAG), (Layout::Int5, glyd_gpu::pack::INT5_TAG), (Layout::Int4, glyd_gpu::pack::INT4_TAG)] {
        let lv = sizing::level_of(&a, "nvidia/B", name, layout, &c, None, None, None).unwrap();
        let src = lv.experts.clone().unwrap().unwrap();
        let (mut all, mut largest) = (0, 0);
        for l in 0..88 {
            let want = match ups(l).first() {
                Some(r) => {
                    let (inter, w) = (r.shape[0] as usize, r.shape[1] as usize);
                    let (u, d) = (crate::moe::expert_strides(tag, inter, w).unwrap(), crate::moe::expert_strides(tag, w, inter).unwrap());
                    (ups(l).len(), u.0 + u.1 + d.0 + d.1)
                }
                None => (0, 0),
            };
            assert_eq!((src.own[l], src.moe[l]), (want, want.0 > 0), "layer {l} at {layout:?}");
            (all, largest) = (all + want.0 as u64 * want.1, largest.max(want.1));
        }
        assert_eq!((src.all, src.place, src.experts, src.top_k, src.layers()), (all, largest, 496, 9, 40), "{layout:?}");
        assert_eq!(lv.weights, src.base + src.dense.iter().sum::<u64>() + src.all, "{layout:?}");
        assert_eq!(src.places_bytes(0..88, 496), src.all, "{layout:?}: places for the most experts hold every expert");
        assert_eq!(src.places_bytes(0..88, 9), src.token_bytes(), "{layout:?}");
        // (as released: the header's bytes of the tensors the text model reads)
        assert_eq!((lv.bf16, read), (148_085_469_184, 148_085_469_184), "{layout:?}");
        sources.push((layout, src));
    }
    // (the shape `fit` prints: 74.0 billion parameters, and a token reads each layer's own 9 of its own experts, 1.69 billion of the routed ones)
    let sh = Shape::from_config(&text).unwrap().with_table(&header);
    assert_eq!((sh.layers, sh.moe_layers, sh.experts, sh.topk, sh.routed), (88, 40, 496, 9, 66_144_174_080.0));
    assert!(
        (sh.routed_active() - 1_693_974_528.0).abs() < 1.0 && (sh.params() / 1e9 - 74.04).abs() < 0.01 && (sh.active() / 1e9 - 9.59).abs() < 0.01,
        "{sh:?}"
    );
    let alike = Shape::from_config(&fixture("nemotron_h_config.json")).unwrap();
    assert_eq!((alike.routed_read, alike.routed_share, alike.routed_active()), (0.0, 0.0, alike.routed * 22.0 / 512.0));
    let no = sizing::level_of(&a, "nvidia/B", name, Layout::Hummingbird, &c, None, None, None).map(|_| ()).unwrap_err();
    assert!(no.what.contains("at the hummingbird level, whose packs and places hold one count and one width for every layer"), "{}", no.what);
    // (a card that does not hold the level: places a layer, each layer's own bytes; the room of its RADIO tower for an image of the most pixels kept beside them)
    for (layout, src) in sources.iter().filter(|s| s.0 != Layout::Int6) {
        let mut before = 0;
        for (free, slots) in [(15.2f64, [56, 60]), (23.0, [121, 139])] {
            let p = sizing::lossy_plan_with(&a, "nvidia/B", *layout, &c, None, (free * (1u64 << 30) as f64) as u64, "NVIDIA RTX 4090", None, Some(56 << 30))
                .unwrap();
            let k = p.experts.expect("a cache");
            assert_eq!(k.slots, slots[(*layout == Layout::Int4) as usize], "{layout:?}, {free} GiB free");
            assert_eq!((k.layers, k.experts, k.expert_bytes, k.ram), (40, 496, src.place, src.all), "{layout:?}");
            assert_eq!((k.host_bytes(), k.gpu_bytes()), (src.all, src.places_bytes(0..88, k.slots)), "{layout:?}");
            assert!(k.gpu_bytes() < (k.layers * k.slots) as u64 * k.expert_bytes && k.gpu_bytes() > before, "{layout:?}: each layer's own bytes");
            assert!(p.weights - k.host_bytes() + k.gpu_bytes() < (free * (1u64 << 30) as f64) as u64, "{layout:?}: inside what is free");
            before = k.gpu_bytes();
        }
        let short = sizing::lossy_plan_with(&a, "nvidia/B", *layout, &c, None, 23 << 30, "NVIDIA RTX 4090", None, Some(30 << 30)).unwrap_err();
        assert!(short.what.contains("of the computer's memory"), "{}", short.what);
    }
}

/// Nemotron 3.5 Bolt's release as downloaded packs: its config.json exactly as the Hub serves it (the recorded header's: its layers listed in
/// `layers_block_type` and `block_configs`, 88 entries each, and no `num_hidden_layers`) and its tensors' names, types and shapes give the packer a
/// plan at each lossy level its row has (kestrel, linnet, wren), over the 88 layers the planner counts, a pack for each matrix of each of its
/// 13,824 experts; and the same config with either list alone counts the same. v0.36.0's packer asked the config for `num_hidden_layers` by name
/// and stopped (`config.json: no num_hidden_layers`) where `fit` had planned the level.
#[test]
fn nemotron_bolt_as_downloaded_has_a_pack_plan_at_each_level() {
    use crate::weights::Layout;
    let (text, header) = recorded_release("NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16");
    assert_eq!(text.trim(), fixture("nemotron_bolt_config.json").trim(), "the header's config is the release's file");
    let raw: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(raw.get("num_hidden_layers").is_none() && raw["llm_config"].get("num_hidden_layers").is_none(), "the release does not count its layers");
    let dir = model_dir("bolt-pack", "bolt", &text);
    let mut tensors = String::from("{\"tensors\": {");
    for (i, r) in header.rows.iter().enumerate() {
        tensors += &format!("{}\"{}\": [\"{}\", {:?}]", if i == 0 { "" } else { ", " }, r.name, r.dtype, r.shape);
    }
    header_only_checkpoint(&dir, &(tensors + "}}"));
    let c = crate::runtime::config::ModelConfig::load(&dir).unwrap();
    assert_eq!((c.layers(), c.num("num_hidden_layers")), (Some(88), None));
    let experts = header.rows.iter().filter(|r| r.name.ends_with(".up_proj.weight") && r.name.contains(".mixer.experts.")).count();
    assert_eq!(experts, 13_824);
    let a = args(&["run", "nvidia/B"]);
    for layout in [Layout::Int6, Layout::Int5, Layout::Int4] {
        let plan = crate::pack::level_plan(&dir, layout, Some(&c), None).unwrap_or_else(|e| panic!("{layout:?}: {}", e.msg)).expect("a planned save");
        let v: serde_json::Value = serde_json::from_str(&plan).unwrap();
        let puts = v["puts"].as_array().unwrap();
        let of = |m: &str| puts.iter().filter(|p| p.to_string().contains(".mixer.experts.") && p.to_string().contains(m)).count();
        assert!(of("up_proj") >= experts && of("down_proj") >= experts, "{layout:?}: {} and {} of {experts}", of("up_proj"), of("down_proj"));
        for l in [0, 87] {
            assert!(plan.contains(&format!("language_model.backbone.layers.{l}.")), "{layout:?}: layer {l}");
        }
        // (and the planner sizes the level over the same count)
        let lv = sizing::level_of(&a, "nvidia/B", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", layout, &c, None, None, None).unwrap();
        assert_eq!(lv.experts.unwrap().unwrap().own.len(), 88, "{layout:?}");
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    // (either list alone gives the count; neither, none)
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let types = v["llm_config"].as_object_mut().unwrap().remove("layers_block_type").unwrap();
    assert_eq!(mc(&v.to_string()).layers(), Some(88), "block_configs alone");
    let llm = v["llm_config"].as_object_mut().unwrap();
    llm.remove("block_configs");
    assert_eq!(mc(&v.to_string()).layers(), None);
    v["llm_config"]["layers_block_type"] = types;
    assert_eq!(mc(&v.to_string()).layers(), Some(88), "layers_block_type alone");
    // (the small random model CI packs and loads has the release's shape: no count either)
    #[cfg(feature = "dev")]
    {
        let puzzle = mc(crate::kcheck_nh::PUZZLE);
        assert_eq!((puzzle.layers(), puzzle.num("num_hidden_layers")), (Some(6), None));
    }
}

/// A level that is named is that level or a refusal: Nemotron 3.5 Bolt's release (its recorded header), `serve MODEL:LEVEL --users 1 --ctx 4096
/// --no-draft` on a 16 GB card (15.2 GiB free) with 57, 49, 46 and 30 GiB of the computer's memory free. v0.36.0 took a lower level with `--yes`
/// (kestrel and linnet began packing wren with 46 GiB free, penguin linnet with 49). Named: with 57 GiB each of kestrel, linnet and wren is its own
/// level, its one step the experts in the computer's memory, which asks first at all three (they are copied in as they are read: the planner's
/// cost of that step is the computing host's); with 46 GiB kestrel and linnet have no plan and the ladder tells wren, the first that loads; penguin
/// names kestrel with 57 GiB and linnet with 49; with 30 GiB no level loads and none is told. With no level named, the same answers make the lower
/// level a step that asks first.
#[test]
fn a_named_level_of_the_bolt_release_is_that_level_or_a_refusal() {
    let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
    let (text, table) = recorded_release(name);
    let dir = model_dir("bolt-named", name, &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let model = dir.to_str().unwrap();
    let c = mc(&text);
    let a = args(&["serve", model, "--users", "1", "--ctx", "4096", "--no-draft"]);
    let fam = crate::support::row(crate::support::family_in(&c, name).unwrap());
    let sh = shape_of(model, &c).unwrap();
    let on = |gib: u64, asked: &'static str, named: bool| {
        let m = Machine { ram_free: gib << 30, ..Machine::preset("rtx4080s").unwrap() };
        let (_, target, devs, reach) = sizing_inputs(&a, &m, false).unwrap();
        let size = |l: &'static str, ctx: usize| sizing::size(&a.with(&["context", "ctx"], ctx.to_string()), model, &c, l, &devs, &target, &*reach, 1);
        ladder(&sh, &m, fam, model, asked, named, 4096, &size)
    };
    for (gib, level) in [(60, "kestrel"), (57, "linnet"), (57, "wren")] {
        let l = on(gib, level, true);
        let p = l.plan.as_ref().unwrap_or_else(|| panic!("{level} with {gib} GiB: {:?}", l.refusal));
        assert_eq!((p.level, p.context, l.lower), (level, 4096, None));
        assert_eq!(l.steps.iter().map(|s| (s.kind, s.confirm)).collect::<Vec<_>>(), vec![(StepKind::ExpertsInRam, true)], "{level}: {}", l.text());
        assert!(p.experts.as_ref().is_some_and(|k| k.copies(Some(gib << 30))), "{level}: copied, not computed");
    }
    for (gib, level, lower) in [
        (46, "kestrel", Some("wren")),
        (46, "linnet", Some("wren")),
        (57, "kestrel", Some("linnet")),
        (60, "penguin", Some("kestrel")),
        (49, "penguin", Some("wren")),
    ] {
        let l = on(gib, level, true);
        assert!(l.plan.is_none() && l.steps.is_empty() && !l.needs_confirmation(), "{level} with {gib} GiB: {l:?}");
        assert_eq!(l.lower.map(|x| x.0), lower, "{level} with {gib} GiB");
        let (r, report) = (l.refusal.as_ref().expect("the level's own refusal"), l.report());
        assert!(report.contains(&r.what) && report.contains(NAMED_HOLDS) && report.contains(&format!("name {} to run it", lower.unwrap())), "{report}");
    }
    let l = on(46, "wren", true);
    assert_eq!(l.plan.as_ref().map(|p| p.level), Some("wren"));
    for level in ["kestrel", "linnet", "wren"] {
        let l = on(30, level, true);
        assert!(l.plan.is_none() && l.lower.is_none() && l.refusal.as_ref().is_some_and(|r| r.what.contains("of the computer's memory")), "{level}: {l:?}");
    }
    // (no level named: a lower level is a step, asked about first)
    let l = on(46, "kestrel", false);
    assert_eq!(l.plan.as_ref().map(|p| p.level), Some("wren"));
    assert!(l.steps.iter().any(|s| s.kind == StepKind::LowerLevel && s.confirm) && l.needs_confirmation(), "{}", l.text());
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The pace that a load is held to (`pace_of`, the gate's) is the one that `fit` says of the same plan, which `glyd code` read before it: Nemotron 3.5 Lightning's
/// release (its recorded header) on the 16 GB preset, and none on the 8 GB one, whose experts are copied as they are read.
#[test]
fn the_pace_of_a_plan_is_what_fit_says_of_it() {
    let name = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16";
    let (config, table) = recorded_release(name);
    let dir = model_dir("lightning-pace", name, &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    for (machine, known) in [("rtx4080s", true), ("rtx4060-laptop", false)] {
        let model = format!("{}:wren", dir.to_str().unwrap());
        let words = ["fit", &model, "--users", "2", "--context", "32768", "--machine", machine, "--json"];
        let (f, said) = (planned(&args(&words)).unwrap(), fit_report(&args(&words)).unwrap().json);
        let ladder = f.ladder.as_ref().expect("a ladder");
        let pace = pace_of(ladder.plan.as_ref().expect("a plan"), &f.shape, &f.machine, 0, &f.model, false);
        assert_eq!(pace.map(|p| (p * 10.0).round() / 10.0), said["tokens_per_second"].as_f64(), "{machine}");
        assert_eq!((pace.is_some(), ladder.for_an_agent(pace)), (known, known), "{machine}: {}", ladder.text());
        assert!(ladder.needs_confirmation(), "{machine}: {}", ladder.text());
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// `fit` says the policy the server takes for the experts the GPU does not hold, by the server's own decision (`CachePlan::copies`), and gives no
/// speed where they are copied. Nemotron 3.5 Bolt's release (its recorded header) on the 16 GB preset, 56 GiB of memory free: at linnet and wren the
/// memory holds the experts (42.4 and 34.7 GiB) and not the CPU's copies besides, the server copies every miss, and `fit` says so: the placement's
/// words, a range for the share of reads the cache serves, "no estimate" for the speed with the reason, null in the JSON; v0.36.0 said "the CPU
/// computes the rest" and ~55 and ~60 tokens a second where 21 to 40 were measured. A model whose host half fits (Nemotron 3 Super's fixture on
/// the same preset) keeps its words and its speed: there the CPU computes.
#[test]
fn fit_says_copied_where_the_server_copies_and_gives_no_speed_for_it() {
    let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
    let (config, table) = recorded_release(name);
    let dir = model_dir("bolt-copied", name, &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let model = dir.to_str().unwrap();
    for level in ["linnet", "wren"] {
        let f = planned(&args(&["fit", &format!("{model}:{level}"), "--users", "1", "--ctx", "4096", "--no-draft", "--machine", "rtx4080s"])).unwrap();
        let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{level}: {:?}", f.refusal));
        let k = c.load.as_ref().and_then(|l| l.experts.as_ref()).expect("a cache");
        // (the server's decision at the load, on this machine's memory)
        assert!(k.copies(Some(f.machine.ram_free)) && !k.host_half_fits(Some(f.machine.ram_free), HOST_MARGIN), "{level}");
        assert!(matches!(c.placement, Some(Placement::ExpertsInRam { copied: true, .. })), "{level}: {:?}", c.placement);
        assert_eq!(c.unmodelled, Some(COPIED_UNMODELLED), "{level}");
        let t = text(&f.model, &f.shape, &f.machine, &f.plan);
        assert!(t.contains("the rest copied to the GPU as they are read") && !t.contains("the CPU computes the rest"), "{t}");
        assert!(
            t.contains("no speed estimate") && t.contains("speeds: no estimate: the experts the GPU does not hold are copied") && !t.contains("tokens/s"),
            "{t}"
        );
        // (the share of reads the cache serves: the measured range, which holds the 56% the record measured at 54 and 56 places and is under the
        // one figure v0.36.0 gave)
        let Some(Placement::ExpertsInRam { hit, .. }) = c.placement else { unreachable!() };
        let (lo, hi) = (hit.powf(HIT_MEASURED.0 / HIT_EXPONENT), hit.powf(HIT_MEASURED.1 / HIT_EXPONENT));
        assert!(lo < hi && hi < hit && t.contains(&format!("(about {:.0}% to {:.0}% of expert reads)", lo * 100.0, hi * 100.0)), "{lo} {hi} {hit}: {t}");
        let j: serde_json::Value = serde_json::from_str(&c.json(&f.model, &f.machine)).unwrap();
        assert!(j["tokens_per_second"].is_null() && j["prediction_basis"].as_str().is_some_and(|b| b.starts_with("no estimate: ")), "{j}");
        // (the ladder's step: asked first, its cost not said)
        let l = f.ladder.as_ref().expect("a ladder");
        let st = l.steps.iter().find(|s| s.kind == StepKind::ExpertsInRam).expect("the step");
        assert!(st.unpriced && st.confirm && l.text().contains("slower, by how much is not estimated until it has run here"), "{}", l.text());
        assert!(l.json()["steps"].as_array().unwrap().iter().any(|s| s["kind"] == "experts_in_ram" && s["cost_percent"].is_null()));
    }
    // (what counts as a run of such a plan: a reply kept by its watch, marked; not the made-up prompt a build before this one timed after the
    // load and kept unmarked, 63.5 tokens a second on the record's machine where the prompts made 24 to 40; and its replies are not the GPU's)
    let root = std::env::temp_dir().join(format!("glyd-plan-copied-observed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let tagged = format!("{model}:wren");
    let f = planned(&args(&["fit", &tagged, "--users", "1", "--ctx", "4096", "--no-draft", "--machine", "rtx4080s"])).unwrap();
    let lp = f.plan.chosen.as_ref().unwrap().load.clone().unwrap();
    remember_in(&root, &tagged, &lp, lp.weights, 0);
    let w = watch_of(&root, &tagged, &lp, f.shape.clone(), f.machine.clone()).unwrap();
    assert!(w.copied && w.unmodelled);
    let predicted = speed_at(&f.shape, &f.machine, 0, &lp, 512.0 + 16.5);
    keep(&Watch { copied: false, ..watch_of(&root, &tagged, &lp, f.shape.clone(), f.machine.clone()).unwrap() }, 512, 0.5, 33, 32.0 / (predicted * 1.05));
    assert_eq!(observed_for(&root, &tagged, "wren", &lp.gpu, true), None, "the unmarked reply is no run of a plan that copies");
    assert!(observed_for(&root, &tagged, "wren", &lp.gpu, false).is_some());
    keep(&w, 1730, 1.7, 64, 63.0 / (predicted * 0.55));
    let (band, n) = observed_for(&root, &tagged, "wren", &lp.gpu, true).expect("the marked reply");
    assert!(n == 1 && band[1] > 0.5 && band[1] < 0.6, "{band:?}");
    assert_eq!(observed_on(&root, &lp.gpu).0, None, "not among the GPU's runs");
    let _ = std::fs::remove_dir_all(&root);
    // (56.1%, 56.5% and 57.9% of the reads were found at 54, 56 and 59 places of 496: inside the range `fit` gives for them, and under the one
    // figure it gave)
    for (places, measured) in [(54.0f64, 0.561), (56.0, 0.565), (59.0, 0.579)] {
        let f = places / 496.0;
        assert!(f.powf(HIT_MEASURED.0) < measured && measured < f.powf(HIT_MEASURED.1) && f.powf(HIT_EXPONENT) > measured + 0.03, "{places}");
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    // (the CPU computes where the memory holds its copies too)
    let nh = model_dir("nh-computed", "Nemotron-H", &fixture("nemotron_h_config.json"));
    let f = planned(&args(&["fit", &format!("{}:linnet", nh.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
    if let Some(c) = f.plan.chosen.as_ref().filter(|c| matches!(c.placement, Some(Placement::ExpertsInRam { .. }))) {
        let k = c.load.as_ref().and_then(|l| l.experts.as_ref()).expect("a cache");
        let copied = k.copies(Some(f.machine.ram_free));
        assert!(matches!(c.placement, Some(Placement::ExpertsInRam { copied: x, .. }) if x == copied));
        assert_eq!(c.unmodelled.is_some(), copied);
        assert_eq!(text(&f.model, &f.shape, &f.machine, &f.plan).contains("the CPU computes the rest"), !copied);
    }
    let _ = std::fs::remove_dir_all(nh.parent().unwrap());
}

/// The computer's memory a plan needs free is the experts it keeps there, the server's own besides them (`host_own`, a measured allowance) and the
/// margin kept for the system (`margin_of`: 6 GiB, a tenth of the memory in all where that is more, or `--host-margin`); `fit` prints what each
/// level leaves. Nemotron 3.5 Bolt's release (its recorded header) on the record's machine, 60.9 GiB of memory in all (63,906,604 kB) beside a 16 GB
/// card, `--users 1 --ctx 4096 --no-draft`: with the 56.9 GiB the idle machine had free, wren and linnet load and leave 19.5 and 11.4 GiB, and
/// kestrel, which v0.36.0 planned as loading with 0.7 GiB to spare over a margin its own server spent, is refused in words that name its three
/// parts and the flag; with 46 GiB free (two other containers) linnet is refused the same way and wren loads. A 128 GiB machine keeps 12.8 GiB
/// and loads kestrel. `--host-margin 2` loads kestrel on the record's machine and `--host-margin 12` refuses linnet there; a word that is no
/// number is refused. The allowance covers what the record's servers held at their peaks beyond their experts.
#[test]
fn the_host_need_is_the_experts_the_servers_own_and_the_margin() {
    let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
    let (config, table) = recorded_release(name);
    let dir = model_dir("bolt-margin", name, &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let model = dir.to_str().unwrap();
    let machine = |free: f64, total: f64| {
        let file = dir.join(format!("machine-{free}-{total}.json"));
        let gpu = r#"{"name": "NVIDIA GeForce RTX 4080 SUPER", "cc": [8, 9], "total_gib": 16, "free_gib": 15.0, "driver": 13000}"#;
        std::fs::write(
            &file,
            format!(r#"{{"name": "pc", "ram_free_gib": {free}, "ram_total_gib": {total}, "cores": 32, "ram_bandwidth": 70, "gpus": [{gpu}]}}"#),
        )
        .unwrap();
        file.to_str().unwrap().to_string()
    };
    let fit = |level: &str, m: &str, more: &[&str]| {
        let tagged = format!("{model}:{level}");
        let mut words = vec!["fit", tagged.as_str(), "--users", "1", "--ctx", "4096", "--no-draft", "--machine", m];
        words.extend(more);
        planned(&args(&words))
    };
    let total = 63_906_604.0 * 1024.0 / GIB;
    let (idle, busy) = (machine(56.9, total), machine(46.0, total));
    // (the margin: a tenth of 60.9 GiB, over the 6 GiB; a tenth of 128; the 6 GiB on one of 32 and where the machine does not say; a quarter of a smaller one; what is asked)
    assert_eq!([7u64, 8, 16, 24].map(|gib| margin_of(Some(gib << 30), None)), [7 << 28, 2 << 30, 4 << 30, HOST_MARGIN]);
    assert_eq!(margin_of(Some(63_906_604 * 1024), None), (63_906_604.0 * 1024.0 * 0.1) as u64);
    assert_eq!((margin_of(Some(128 << 30), None), margin_of(Some(32 << 30), None), margin_of(None, None)), ((128u64 << 30) / 10, HOST_MARGIN, HOST_MARGIN));
    // (and at most 16 GiB by the machine's size, 4 GiB the server's own: a 2 TiB machine, 1,794 GiB of experts; what is asked is over either)
    assert_eq!((margin_of(Some(2048 << 30), None), host_own(1794 << 30), margin_of(Some(2048 << 30), Some(64 << 30))), (16 << 30, 4 << 30, 64 << 30));
    assert_eq!((host_own(40 << 30), host_own(60 << 30), host_holds(64 << 30), host_holds(22 << 30)), (3 << 30, 4 << 30, 60 << 30, 20 << 30));
    assert_eq!((margin_of(Some(128 << 30), Some(20 << 30)), margin_of(Some(16 << 30), Some(0))), (20 << 30, 0));
    // (the allowance: over what the record's servers held at their peaks beyond their experts, 38,102 MiB at wren and 46,510 MiB at linnet)
    for (level, peak_mib, left) in [("wren", 38_102u64, "19.5 GiB"), ("linnet", 46_510, "11.4 GiB")] {
        let f = fit(level, &idle, &[]).unwrap();
        let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{level}: {:?}", f.refusal));
        let held = c.load.as_ref().unwrap().ram_bytes();
        let over = (peak_mib << 20) - held;
        assert!(host_own(held) >= over && host_own(held) < over + (1 << 29), "{level}: {} MiB allowed, {} MiB held", host_own(held) >> 20, over >> 20);
        assert_eq!(f.margin, margin_of(Some(f.machine.ram_total), None));
        let t = host_text(&f.plan, &f.machine, f.margin);
        assert!(
            t.starts_with(
                "The computer's memory (60.9 GiB in all, 56.9 GiB free; 6.1 GiB kept for the system and other programs: --host-margin GIB sets it):\n"
            ),
            "{t}"
        );
        assert!(t.contains(&format!("  {level:<12} ")) && t.contains(&format!("the server's own: {left} left of 56.9 GiB free, ")), "{t}");
        assert!(c.load.as_ref().unwrap().text().contains("more there for the server's own)"), "{}", c.load.as_ref().unwrap().text());
        let (h, own, l) = host_left(c, &f.machine, f.margin).unwrap();
        assert!(h == held && own == host_own(held) && l >= f.margin && l == f.machine.ram_free - held - own);
    }
    // (kestrel: 50.1 GiB of experts, 3.5 GiB the server's own and 6.1 GiB kept: 59.6 GiB, where 56.9 are free)
    let refused = |f: Planned, level: &str| {
        assert!(f.plan.chosen.is_none() && host_text(&f.plan, &f.machine, f.margin).is_empty(), "{level} loads: {:?}", f.plan.chosen);
        let why = f.plan.options.iter().find(|o| o.level == level).and_then(|o| o.why.clone()).expect("why not");
        assert!(
            why.contains(" of experts, ")
                && why.contains(" the server's own besides them and ")
                && why.contains(" kept for the system, which --host-margin GIB sets)"),
            "{why}"
        );
        why
    };
    let why = refused(fit("kestrel", &idle, &[]).unwrap(), "kestrel");
    assert!(
        why.contains("it needs 59.6 GiB of the computer's memory (50.1 GiB of experts, 3.5 GiB the server's own besides them and 6.1 GiB kept")
            && why.contains("this computer has 56.9 GiB free"),
        "{why}"
    );
    let why = refused(fit("linnet", &busy, &[]).unwrap(), "linnet");
    assert!(why.contains(" of the computer's memory (42.4 GiB of experts, 3.1 GiB the server's own") && why.contains("has 46.0 GiB free"), "{why}");
    assert!(fit("wren", &busy, &[]).unwrap().plan.chosen.is_some());
    // (128 GiB in all, 120 free: 12.8 GiB kept, and kestrel loads)
    let f = fit("kestrel", &machine(120.0, 128.0), &[]).unwrap();
    assert!(f.plan.chosen.is_some() && f.margin == (128u64 << 30) / 10);
    assert!(host_text(&f.plan, &f.machine, f.margin).contains("(128.0 GiB in all, 120.0 GiB free; 12.8 GiB kept for the system"));
    // (the flag: 2 GiB kept loads kestrel on the record's machine; 12 GiB kept refuses linnet; and it is the thread's own while the plan is made)
    let f = fit("kestrel", &idle, &["--host-margin", "2"]).unwrap();
    assert!(f.plan.chosen.is_some() && f.margin == 2 << 30 && host_margin() == HOST_MARGIN);
    let why = refused(fit("linnet", &idle, &["--host-margin", "12"]).unwrap(), "linnet");
    assert!(why.contains("(42.4 GiB of experts") && why.contains("12.0 GiB kept for the system"), "{why}");
    let e = fit("linnet", &idle, &["--host-margin", "lots"]).map(|_| ()).unwrap_err();
    assert!(e.what.contains("--host-margin lots: not a number of GiB") && e.fix.contains("--host-margin 12"), "{e}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Flint's release (RecursiveSI/flint, 2026-10-21; its recorded config) at the hummingbird level of the described layers' row (#429, src/hb_pack.rs): its
/// routed experts at the recipe's share of three bits (hb40), about 2.9 bits a weight, every other matrix lossless, sized before its directory is made.
/// Named on an L4 (24 GB, 14 GiB of RAM free) it loads whole on the GPU, where no block level loads; on an RTX 4080 SUPER (16 GB) its experts are in the
/// expert cache, places of them on the GPU and the rest in the computer's memory; with no level named the planner does not take it, and lists it. A
/// model with experts the hummingbird block does not take (experts every token takes beside the routed ones: Inkling's) is refused at it in words.
#[test]
fn a_release_of_experts_of_the_described_layers_at_hummingbird_is_sized_by_the_recipe() {
    use crate::weights::Layout;
    let (text, _) = recorded_release("flint");
    let dir = model_dir("hb-flint", "flint", &text);
    let model = dir.to_str().unwrap();
    let level = |l: Layout| sizing::level_of(&args(&["run", model]), model, "flint", l, &mc(&text), None, None, Some(LOSSY_CTX));
    let (hb, penguin, wren) = (level(Layout::Hummingbird).unwrap(), level(Layout::Tiered).unwrap(), level(Layout::Int4).unwrap());
    let c = hb.experts.as_ref().unwrap().as_ref().unwrap();
    // (47 layers of 256 experts of 3 x 2,048 x 512, the first two layers' MLPs dense)
    let weights = 47.0 * 256.0 * 3.0 * 2048.0 * 512.0;
    assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|m| **m).count(), c.disk), (256, 6, 47, true));
    let bits = c.all as f64 * 8.0 / weights;
    assert!((2.85..3.1).contains(&bits) && c.place == c.all / (47 * 256), "{bits} bits a weight, a place of {}", c.place);
    // (every matrix but the routed experts as penguin holds it)
    let rest = |lv: &sizing::LevelOf| {
        let layers = lv.layers.as_ref().unwrap();
        lv.weights - layers.whole.iter().zip(&layers.dense).map(|(w, d)| w - d).sum::<u64>()
    };
    assert_eq!(rest(&hb), rest(&penguin));
    assert!(hb.weights < wren.weights && hb.weights == rest(&hb) + c.all, "{} {}", hb.weights, wren.weights);
    let fit = |m: &str, machine: &str| planned(&args(&["fit", m, "--machine", machine])).unwrap();
    let named = format!("{model}:hummingbird");
    let l4 = fit(&named, "l4");
    let ch = l4.plan.chosen.as_ref().unwrap_or_else(|| panic!("{:?}", l4.refusal));
    let lp = ch.load.as_ref().unwrap();
    assert!(lp.level == "hummingbird" && matches!(ch.placement, Some(Placement::Gpu(0))) && lp.experts.is_none(), "{:?} {lp:?}", ch.placement);
    let r = fit(&named, "rtx4080s");
    let ch = r.plan.chosen.as_ref().unwrap_or_else(|| panic!("{:?}", r.refusal));
    let lp = ch.load.as_ref().unwrap();
    let k = lp.experts.as_ref().unwrap();
    assert!(lp.level == "hummingbird" && matches!(ch.placement, Some(Placement::ExpertsInRam { .. })), "{:?}", ch.placement);
    assert!(k.slots < 256 && k.layers == 47 && k.expert_bytes == c.place, "{k:?}");
    // (with no level named: none of its levels on the L4 but hummingbird, which the planner lists and does not take of its own accord)
    let none = fit(model, "l4");
    assert!(none.plan.chosen.is_none() && none.plan.options.iter().any(|o| o.level == "hummingbird" && o.load.is_some()), "{:?}", none.plan);
    // (experts every token takes beside the routed ones: refused at the level, in words)
    let ink = json::parse(&fixture("inkling_tiny_manifest.json")).unwrap();
    let ink = ink.get("config").and_then(Value::as_str).unwrap().to_string();
    let e = sizing::level_of(&args(&["run", "i"]), "i", "inkling", Layout::Hummingbird, &mc(&ink), None, None, Some(LOSSY_CTX)).err().unwrap();
    assert!(e.what.contains("experts every token takes"), "{e:?}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The GPUs of several computers (a cluster's machines): each computer's memory holds the experts of its own GPU's layers, never the sum, and every machine
/// holds a layer. Every cut of random cases against the rule's: it finds one where there is one, and none has more places a layer at its tightest stage.
#[test]
fn each_machine_holds_the_experts_of_its_own_layers() {
    let mut seed = 7u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let (mut planned, mut refused) = (0, 0);
    for _ in 0..600 {
        let (nl, gpus, experts) = (3 + next(5) as usize, 2 + next(2) as usize, 4 + next(5) as usize);
        let dense: Vec<u64> = (0..nl).map(|_| 5 + next(10)).collect();
        let moe: Vec<bool> = (0..nl).map(|l| l > 0 || next(2) == 0).collect();
        let (base, expert) = (next(12), 1 + next(4));
        let room: Vec<(i32, u64)> = (0..gpus).map(|g| (g as i32, 20 + next(70))).collect();
        let caps: Vec<u64> = (0..gpus).map(|_| next(120)).collect();
        let each: Vec<u64> = moe.iter().map(|&m| if m { experts as u64 * expert } else { 0 }).collect();
        // (the most places a layer the cut holds in every stage, one at least)
        let fewest = |cuts: &[usize]| -> Option<u64> {
            let bounds = [&[0], cuts, &[nl]].concat();
            (1..=experts as u64)
                .take_while(|&p| {
                    bounds.windows(2).enumerate().all(|(k, w)| {
                        let held: u64 = (w[0]..w[1]).map(|l| dense[l] + if moe[l] { p * expert } else { 0 }).sum::<u64>()
                            + if k == 0 { base / 2 } else { 0 }
                            + if k + 1 == gpus { base - base / 2 } else { 0 };
                        held <= room[k].1 && each[w[0]..w[1]].iter().sum::<u64>() <= caps[k]
                    })
                })
                .last()
        };
        let cuts = (1..gpus).fold(vec![vec![]], |all: Vec<Vec<usize>>, _| {
            all.iter().flat_map(|c| (c.last().map_or(1, |l| l + 1)..nl).map(|x| [&c[..], &[x]].concat())).collect()
        });
        let best = cuts.iter().filter_map(|c| fewest(c)).max();
        let got = sizing::places_plan_apart(&dense, base, &moe, &room, expert, experts, 1, &[], &[], &caps, &each);
        assert_eq!(got.as_ref().and_then(|g| fewest(&g.0)), best, "{got:?}: {dense:?} {moe:?} {room:?} {caps:?}");
        let Some((cuts, devices, places)) = got else {
            refused += 1;
            continue;
        };
        planned += 1;
        assert_eq!(devices, (0..gpus as i32).collect::<Vec<_>>());
        // (each stage's places fill its own GPU: one more a layer does not fit, or every expert has one)
        for (k, w) in [&[0], &cuts[..], &[nl]].concat().windows(2).enumerate() {
            let with = moe[w[0]..w[1]].iter().filter(|&&m| m).count() as u64;
            let held = |p: usize| {
                dense[w[0]..w[1]].iter().sum::<u64>()
                    + with * p as u64 * expert
                    + if k == 0 { base / 2 } else { 0 }
                    + if k + 1 == gpus { base - base / 2 } else { 0 }
            };
            assert!(held(places[k]) <= room[k].1 && (places[k] == experts || held(places[k] + 1) > room[k].1), "{places:?}");
        }
    }
    assert!(planned > 150 && refused > 150, "{planned} {refused}");
    // (a machine of little memory takes the fewer layers; memories that hold the experts in the sum but not each its own are refused)
    let (dense, moe, each) = ([10u64; 8], [true; 8], [100u64; 8]);
    let cut =
        |caps: [u64; 2], starts: &[bool]| sizing::places_plan_apart(&dense, 4, &moe, &[(0, 200), (1, 200)], 2, 50, 4, starts, &[], &caps, &each).map(|p| p.0);
    assert_eq!(cut([200, 900], &[]), Some(vec![2]));
    assert_eq!(cut([250, 550], &[]), None);
    // (a stage begins only where one may)
    let may: Vec<bool> = (0..8).map(|l| l % 3 == 0).collect();
    assert_eq!(cut([500, 900], &may), Some(vec![3]));
}

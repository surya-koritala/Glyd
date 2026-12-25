//! A dense model larger than the GPU: its last layers in the computer's memory, and at hummingbird.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// A dense model larger than its GPU's memory (#636): Qwen3.8-27B, from its released tensors' headers. On a 16 GB card no level loads whole, and it
/// runs at wren with its last layers' matrices in the computer's memory (the level that keeps the fewest bytes there), the rest on the GPU: the
/// placement says so, the plan counts the layers' bytes and the server's own in the computer's memory, the ladder's step asks first. A level that
/// is named is held, with more layers there. On a 24 GB card, which holds a level whole, nothing changes; a computer with too little memory for
/// the layers is refused in words with the figures.
#[test]
fn a_dense_model_larger_than_the_gpu_keeps_its_last_layers_in_the_computers_memory() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("dense-in-ram", "Qwen3.8-27B", &json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap()));
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
    let model = dir.to_str().unwrap();
    let fit = |model: &str, machine: &str| planned(&args(&["fit", model, "--machine", machine])).unwrap();
    // no level named, a 16 GB card: wren, its last layers in the computer's memory
    let f = fit(model, "rtx4080s");
    assert!(f.refusal.is_none(), "{:?}", f.refusal);
    let c = f.plan.chosen.as_ref().expect("it loads");
    let Some(Placement::DenseInRam { gpu: 0, layers, bytes }) = c.placement else { panic!("{:?}", c.placement) };
    let lp = c.load.as_ref().unwrap();
    let sp = lp.spread.as_ref().unwrap();
    assert_eq!((lp.level, lp.users, lp.experts.is_none(), lp.kind), ("wren", 1, true, Kind::Qwen35));
    // (the one-GPU rule's context for what the GPU then holds: what its room gives, not below the least)
    assert_eq!((lp.context, lp.kv, lp.gpu_total()), (7139, 621_805_568, 16_320_829_211));
    assert_eq!((sp.dense, sp.dense_bytes, sp.host_bytes, sp.cuts.len(), sp.devices.clone()), (layers, bytes, 0, 0, vec![0]));
    assert!(sp.dense_only() && lp.gpu_total() <= lp.free && lp.weights_on_gpu() < lp.weights, "{lp:?}");
    // (the split it chooses and the bytes it counts: the last 9 of 64 layers; the GPU holds the rest and a slot of the largest of them)
    assert_eq!((layers, bytes, lp.weights_on_gpu(), lp.weights), (9, 1_932_676_281, 13_551_539_995, 15_267_495_280));
    assert_eq!(lp.host_tier(), bytes);
    assert_eq!(host_left(c, &f.machine, f.margin), Some((bytes, host_own(bytes), f.machine.ram_free - bytes - host_own(bytes))));
    assert!(host_text(&f.plan, &f.machine, f.margin).contains("of dense layers and"), "{}", host_text(&f.plan, &f.machine, f.margin));
    let v: serde_json::Value = serde_json::from_str(&lp.json("Qwen3.8-27B")).unwrap();
    assert_eq!((v["spread"]["dense_layers"].as_u64(), v["spread"]["dense_bytes"].as_u64()), (Some(layers as u64), Some(bytes)));
    // (every level above it would load the same way with more bytes there: the fewest are taken)
    let held = |o: &Candidate| match o.placement {
        Some(Placement::DenseInRam { bytes, .. }) => Some(bytes),
        _ => None,
    };
    assert!(f.plan.options.iter().filter_map(held).all(|b| b >= bytes) && f.plan.options.iter().filter_map(held).count() >= 2, "{:?}", f.plan.options);
    // the ladder: a shorter context, then the layers in the computer's memory, which asks first
    let lad = f.ladder.as_ref().expect("a ladder");
    assert_eq!(lad.steps.iter().map(|s| (s.kind, s.confirm)).collect::<Vec<_>>(), vec![(StepKind::ShorterContext, false), (StepKind::DenseInRam, true)]);
    assert!(lad.needs_confirmation() && lad.plan.as_ref() == Some(lp), "{lad:?}");
    let said = lad.report();
    assert!(
        said.contains(&format!("dense layers in the computer's memory: the last {layers} layers' matrices")) && said.contains("asks first (--yes takes it)"),
        "{said}"
    );
    // a level that is named is held: kestrel, more of it in the computer's memory
    let k = fit(&format!("{model}:kestrel"), "rtx4080s");
    let kc = k.plan.chosen.as_ref().expect("kestrel loads");
    assert_eq!((kc.level, kc.placement.clone()), ("kestrel", Some(Placement::DenseInRam { gpu: 0, layers: 28, bytes: 8_687_386_561 })));
    // a server's: its pools hold every user's states beside one user's context, and it keeps `DENSE_SERVED_KEEP` more free, so more layers there than
    // for a run's one sequence
    let s = planned(&args(&["fit", model, "--machine", "rtx4080s", "--users", "4"])).unwrap();
    let sl = s.plan.chosen.as_ref().and_then(|c| c.load.as_ref()).expect("served, it loads");
    let ss = sl.spread.as_ref().unwrap();
    assert!(sl.users == 4 && ss.dense_only() && ss.dense > layers && sl.gpu_total() <= sl.free, "{sl:?}");
    assert_eq!((ss.dense, ss.dense_bytes, sl.context, sl.kv), (18, 3_871_290_123, 4096, 2_014_758_915));
    assert!(sl.reserve + sl.guesses >= reserve_of(sl.free) + (512 << 20), "{sl:?}");
    // a card that holds a level whole: as before, nothing in the computer's memory
    let g = fit(model, "rtx4090");
    let gc = g.plan.chosen.as_ref().unwrap();
    assert!(matches!(gc.placement, Some(Placement::Gpu(0))) && gc.load.as_ref().is_some_and(|p| p.spread.is_none()), "{:?}", gc.placement);
    assert!(g.ladder.as_ref().is_some_and(|l| !l.steps.iter().any(|s| s.kind == StepKind::DenseInRam)));
    // a computer whose memory does not hold the layers beside the server's own and the margin: refused, with the figures
    let small = dir.parent().unwrap().join("small.json");
    let gpu = r#"{"name": "NVIDIA GeForce RTX 4080 SUPER", "cc": [8, 9], "total_gib": 16, "free_gib": 15.2}"#;
    std::fs::write(&small, format!(r#"{{"name": "small", "gpus": [{gpu}], "ram_free_gib": 7, "ram_total_gib": 8}}"#)).unwrap();
    let r = fit(&format!("{model}:wren"), small.to_str().unwrap()).refusal.expect("refused");
    assert_eq!(
        r.what,
        "Qwen3.8-27B at the wren level takes about 16.6 GiB of GPU memory at 4096 tokens of context, and the NVIDIA GeForce RTX 4080 SUPER has 15.2 GiB \
             free; with its last 9 layers' matrices in the computer's memory it needs 8.9 GiB of the computer's memory (1.8 GiB of them, 1.1 GiB the \
             server's own besides them and 6.0 GiB kept for the system, which --host-margin GIB sets), and this computer has 7.0 GiB free"
    );
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Granite 4.2 30B's config as released (ibm-granite/granite-4.2-30b, 2026-08-07): a dense model of the described layers, 64 layers of 4,096, 29.3B
/// weights, about 16.6 GB at wren.
const GRANITE_42_30B: &str = r#"{"architectures": ["GraniteForCausalLM"], "attention_bias": false, "attention_multiplier": 0.0078125, "bos_token_id": 100283,
        "embedding_multiplier": 1.0, "eos_token_id": 100257, "hidden_act": "silu", "hidden_size": 4096, "intermediate_size": 32768, "logits_scaling": 1.0,
        "max_position_embeddings": 131072, "mlp_bias": false, "model_type": "granite", "num_attention_heads": 32, "num_hidden_layers": 64,
        "num_key_value_heads": 8, "pad_token_id": 100257, "residual_multiplier": 1.0, "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 50000000,
        "rope_type": "default"}, "rope_scaling": null, "rope_theta": 50000000, "tie_word_embeddings": false, "vocab_size": 100352, "torch_dtype": "bfloat16"}"#;

/// The commands `fit` ends with load the plan they are given for. A server keeps more beside each user's sequence than a run (Qwen3.8-27B's recurrent
/// states, twice, and the pool of their copies), so that on a 24 GB card with 20 GiB free linnet at the context a run just holds was printed as `glyd serve`'s,
/// which then put layers in the computer's memory (the gate on Windows, an A10G). The run's own command is `glyd run`; the server's is a server's own plan.
#[test]
fn the_server_command_fit_prints_is_of_a_servers_plan() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("fit-serves-its-plan", "Qwen3.8-27B", &json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap()));
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
    let file = dir.join("a10g.json");
    let gpu = r#"{"name": "NVIDIA A10G", "cc": [8, 6], "total_gib": 22.5, "free_gib": 20.0}"#;
    std::fs::write(&file, format!(r#"{{"name": "a10g", "gpus": [{gpu}], "ram_free_gib": 24, "ram_total_gib": 32}}"#)).unwrap();
    let (model, machine) = (dir.to_str().unwrap(), file.to_str().unwrap());
    let fit = |more: &[&str]| fit_report(&args(&[&["fit", model, "--machine", machine], more].concat())).unwrap_or_else(|r| panic!("{}", r.what));
    let command = |r: &FitReport, what: &str| r.json["launch"][what].as_str().map(str::to_string);
    let (run, server) = (fit(&[]), fit(&["--users", "1"]));
    assert_eq!((run.json["level"].as_str(), server.json["level"].as_str()), (Some("linnet"), Some("wren")), "{}", run.text);
    let ctx = run.json["context"].as_u64().unwrap();
    assert_eq!(command(&run, "run"), Some(format!("glyd run {model}:linnet --context {ctx}")));
    assert_eq!((command(&run, "serve"), command(&run, "helm")), (command(&server, "serve"), command(&server, "helm")));
    assert!(command(&run, "serve").unwrap().contains(":wren --context "), "{}", run.text);
    assert!(run.text.contains("  on this computer: glyd run ") && run.text.contains("  as a server, which keeps more for each user"), "{}", run.text);
    // (a release on this computer at a level `glyd pack` saves: what the save takes on the disk, its weights' bytes)
    let (pack, weights) = (&run.json["pack"], run.json["weights_bytes"].as_u64().unwrap());
    assert_eq!((pack["level"].as_str(), pack["shared_bytes"].as_u64()), (Some("linnet"), Some(0)), "{}", run.text);
    assert!(pack["disk_bytes"].as_u64().unwrap().abs_diff(weights) * 50 <= weights, "{pack} where the weights are {weights} bytes");
    assert!(run.text.contains("note: a pack of it at linnet (glyd pack "), "{}", run.text);
    // (a server's plan has the server's command alone, as before)
    assert!(command(&server, "run").is_none() && server.text.contains("  on this computer: glyd serve "), "{}", server.text);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A model's name or path stands in a printed command as it is, a Windows path and the short names in it too, and in quotes where a shell would read it
/// otherwise.
#[test]
fn a_command_quotes_a_model_only_where_a_shell_would_read_it_otherwise() {
    for word in ["google/gemma-4-12B-it:kestrel", r"C:\Users\RUNNER~1\models\Qwen3.5-9B:penguin"] {
        assert_eq!(shell_word(word), word);
    }
    for (word, quoted) in [("~/models/a:wren", "'~/models/a:wren'"), ("my models/a:wren", "'my models/a:wren'"), ("it's:wren", r"'it'\''s:wren'")] {
        assert_eq!(shell_word(word), quoted);
    }
}

/// A machine of one 12 GB card (an RTX 4070's), described: the presets have none.
fn twelve_gb(dir: &std::path::Path, ram_free_gib: u32) -> String {
    let file = dir.join(format!("rtx4070-{ram_free_gib}.json"));
    let gpu = r#"{"name": "NVIDIA GeForce RTX 4070", "cc": [8, 9], "total_gib": 12, "free_gib": 11.4}"#;
    std::fs::write(&file, format!(r#"{{"name": "rtx4070", "gpus": [{gpu}], "ram_free_gib": {ram_free_gib}, "ram_total_gib": 32}}"#)).unwrap();
    file.to_str().unwrap().to_string()
}

/// The step that keeps a dense model's last layers' matrices in the computer's memory (#636), for the dense families besides the Qwen3.5 layout: the
/// plain dense kind (`dense_plan`, each layer's matrices `dense_layer_ram`) and the described layers (`lossy_plan_inner`, `LayerBytes::ram`), on the 8,
/// 12 and 16 GB cards. Where no level loads whole, the level that keeps the fewest bytes there is taken (wren), the placement says so, the ladder's step
/// asks first, a named level is held with more layers there (penguin's lossless packs too), and a card that holds a level whole is as before. A computer
/// whose memory does not hold the layers is refused with the figures.
#[test]
fn the_dense_families_keep_their_last_layers_in_the_computers_memory_on_8_12_and_16_gb() {
    let base = std::env::temp_dir().join(format!("glyd-plan-dense-all-{}", std::process::id()));
    let (plain, granite) = (model_dir("dense-all", "dense-64l", &with_rope(DENSE_64L)), model_dir("dense-all", "granite-4.2-30b", GRANITE_42_30B));
    let (plain, granite) = (plain.to_str().unwrap(), granite.to_str().unwrap());
    let fit = |model: &str, machine: &str| planned(&args(&["fit", model, "--machine", machine])).unwrap();
    let held = |c: &Candidate| match c.placement {
        Some(Placement::DenseInRam { layers, bytes, .. }) => Some((layers, bytes)),
        _ => None,
    };
    let twelve = twelve_gb(&base, 28);
    // (each model on each card where no level loads whole: wren, its last layers in the computer's memory, the fewest bytes there of any level's)
    let mut seen = Vec::new();
    for (model, family) in [(plain, "plain dense"), (granite, "described layers")] {
        for machine in ["rtx4060-laptop", twelve.as_str(), "rtx4080s"] {
            let f = fit(model, machine);
            let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{model} on {machine}: {:?}", f.refusal));
            let (layers, bytes) = held(c).unwrap_or_else(|| panic!("{model} on {machine}: {:?}", c.placement));
            let lp = c.load.as_ref().unwrap();
            let sp = lp.spread.as_ref().unwrap();
            assert_eq!((lp.level, lp.kind, lp.family, lp.users, lp.experts.is_none()), ("wren", Kind::Qwen3, family, 1, true), "{model} on {machine}");
            assert!(sp.dense_only() && (sp.dense, sp.dense_bytes) == (layers, bytes) && sp.devices == [0], "{model} on {machine}: {sp:?}");
            assert!(lp.gpu_total() <= lp.free && lp.weights_on_gpu() < lp.weights && lp.host_tier() == bytes, "{model} on {machine}: {lp:?}");
            assert!(f.plan.options.iter().filter_map(held).all(|(_, b)| b >= bytes), "{model} on {machine}: {:?}", f.plan.options);
            let lad = f.ladder.as_ref().expect("a ladder");
            assert!(lad.steps.iter().any(|s| s.kind == StepKind::DenseInRam && s.confirm) && lad.needs_confirmation(), "{model} on {machine}: {lad:?}");
            seen.push((layers, bytes, lp.context));
        }
    }
    // (the 32B plain dense model, 18.6 GB at wren, then Granite 4.2 30B, 16.6 GB: the fewer layers there the larger the card, each card's context what
    // its room holds once they are)
    let want = [
        (51, 14_080_927_314, 4608),
        (36, 9_939_478_104, 4608),
        (21, 5_798_028_894, 4352),
        (48, 12_084_125_232, 4831),
        (32, 8_056_083_488, 5030),
        (15, 3_776_289_135, 4269),
    ];
    assert_eq!(seen, want, "the layers there, their bytes and the context on 8, 12 and 16 GB");
    // a named level is held, more of it there: penguin's lossless packs on a 16 GB card
    for model in [plain, granite] {
        let p = fit(&format!("{model}:penguin"), "rtx4080s");
        let c = p.plan.chosen.as_ref().unwrap_or_else(|| panic!("{model}:penguin {:?}", p.refusal));
        let lp = c.load.as_ref().unwrap();
        assert!(lp.level == "penguin" && held(c).is_some_and(|(l, _)| l > seen[2].0), "{model}:penguin {:?}", c.placement);
    }
    // a card that holds a level whole: as before, nothing in the computer's memory
    for model in [plain, granite] {
        let g = fit(model, "rtx4090");
        let gc = g.plan.chosen.as_ref().unwrap();
        assert!(matches!(gc.placement, Some(Placement::Gpu(0))) && gc.load.as_ref().is_some_and(|p| p.spread.is_none()), "{model}: {:?}", gc.placement);
    }
    // a computer whose memory does not hold the layers: refused, with the figures
    let small = twelve_gb(&base, 8);
    let r = fit(&format!("{granite}:wren"), &small).refusal.expect("refused");
    assert!(r.what.contains("layers' matrices in the computer's memory it needs") && r.what.ends_with("and this computer has 8.0 GiB free"), "{r}");
    // looped depth (Nanbeige4.2's layers run twice over the same matrices) keeps every layer on the GPU: refused, and says why
    let (text, _) = recorded_release("Nanbeige4.2-3B");
    let r = sizing::lossy_plan_with(
        &args(&["run", "m"]),
        "m",
        crate::weights::Layout::Tiered,
        &mc(&text),
        None,
        4 << 30,
        "NVIDIA GeForce RTX 4060",
        None,
        Some(64 << 30),
    )
    .unwrap_err();
    assert!(r.what.starts_with("m at the penguin level takes about ") && r.what.ends_with(crate::runtime::kinds::Looped::RAM_NOT_RUN), "{r}");
    let _ = std::fs::remove_dir_all(&base);
}

/// Granite 4.2 30B at the hummingbird level (#636, src/hb_dense.rs): its products at the recipe's share of three bits and the embedding and head at
/// kestrel, sized before its directory is made. Named on a 16 GB card it loads on the GPU whole, nothing in the computer's memory; with no level named the
/// planner keeps wren with its last layers in the computer's memory and lists hummingbird; where the computer's memory does not hold those layers the
/// ladder does not step down to hummingbird either: the planner never takes the dense level of its own accord, only where it is named. The described
/// layers' row is the dense hummingbird's, Nemotron-H's the one-GPU route's export.
#[test]
fn a_dense_model_at_hummingbird_is_sized_by_the_recipe_and_loads_whole_on_a_16_gb_card() {
    use crate::hb_dense::recipe_bytes;
    let (layers, dense) = (crate::support::row(crate::support::Family::Layers), crate::support::row(crate::support::Family::NemotronH));
    assert!(layers.hummingbird_dense() && !layers.hummingbird_one_gpu() && dense.hummingbird_one_gpu() && !dense.hummingbird_dense());
    let granite = model_dir("hbd", "granite-4.2-30b", GRANITE_42_30B);
    let granite = granite.to_str().unwrap();
    let f = planned(&args(&["fit", &format!("{granite}:hummingbird"), "--machine", "rtx4080s"])).unwrap();
    let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{:?}", f.refusal));
    let lp = c.load.as_ref().unwrap();
    assert!(lp.level == "hummingbird" && matches!(c.placement, Some(Placement::Gpu(0))) && lp.spread.is_none(), "{:?} {lp:?}", c.placement);
    // (a layer: q, k and v of 4,096, o, gate and up, down of 32,768; the embedding and the head of 100,352 x 4,096 at 6.5 bits)
    let layer = recipe_bytes(6144, 4096) + recipe_bytes(4096, 4096) + recipe_bytes(65536, 4096) + recipe_bytes(4096, 32768);
    let want = (64 * layer) as f64 + 2.0 * 100352.0 * 4096.0 * 6.5 / 8.0;
    assert!((lp.weights as f64 - want).abs() < 0.01 * want, "{} against {want}", lp.weights);
    let g = planned(&args(&["fit", granite, "--machine", "rtx4080s"])).unwrap();
    assert_eq!(g.plan.chosen.as_ref().and_then(|c| c.load.as_ref()).map(|l| l.level), Some("wren"));
    assert!(g.plan.options.iter().any(|o| o.level == "hummingbird"), "{:?}", g.plan.options);
    // (a computer whose memory does not hold wren's layers: no step down to hummingbird, which a run takes where it names it alone; named, it loads)
    let base = std::env::temp_dir().join(format!("glyd-plan-hbd-{}", std::process::id()));
    std::fs::create_dir_all(&base).unwrap();
    let small = base.join("rtx4080s-small-ram.json");
    let gpu = r#"{"name": "NVIDIA GeForce RTX 4080 SUPER", "cc": [8, 9], "total_gib": 16, "free_gib": 15.0}"#;
    std::fs::write(&small, format!(r#"{{"name": "rtx4080s-small-ram", "gpus": [{gpu}], "ram_free_gib": 3, "ram_total_gib": 8}}"#)).unwrap();
    let s = planned(&args(&["fit", granite, "--machine", small.to_str().unwrap()])).unwrap();
    let lad = s.ladder.as_ref().expect("a ladder");
    assert!(lad.plan.is_none() && lad.lower.is_none() && !lad.steps.iter().any(|st| st.kind == StepKind::LowerLevel), "{lad:?}");
    assert!(s.plan.chosen.is_none() && s.plan.options.iter().any(|o| o.level == "hummingbird" && o.load.is_some()), "{:?}", s.plan);
    let n = planned(&args(&["fit", &format!("{granite}:hummingbird"), "--machine", small.to_str().unwrap()])).unwrap();
    assert_eq!(n.plan.chosen.as_ref().and_then(|c| c.load.as_ref()).map(|l| l.level), Some("hummingbird"), "{:?}", n.refusal);
    let _ = std::fs::remove_dir_all(&base);
}

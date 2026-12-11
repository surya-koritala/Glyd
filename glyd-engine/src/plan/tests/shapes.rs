//! A model's shape: configurations refused, the shapes from headers and checkpoints, the bytes the loaders and the packer count.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// A config.json that says a number of layers no model has was an allocation of that many entries (a panic, or the process killed for its memory), and is an error.
#[test]
fn a_config_with_a_billion_layers_is_an_error() {
    let c = |layers: &str| DENSE_64L.replace("\"num_hidden_layers\": 64", &format!("\"num_hidden_layers\": {layers}"));
    for layers in ["1000000000", "4000000000000000000", "277777777777777777777777777777777777777777777777777"] {
        assert!(Shape::from_config(&c(layers)).unwrap_err().contains("num_hidden_layers"), "{layers}");
    }
    assert_eq!(Shape::from_config(&c("10000")).unwrap().layers, 10_000);
}

/// A width no model has is an error naming it (the 12-bit pages' sizes are products of the heads and their widths: one of 1e19 overflowed them).
#[test]
fn a_config_with_a_width_no_model_has_is_an_error() {
    for (key, was) in [("hidden_size", "5120"), ("num_attention_heads", "64")] {
        let c = DENSE_64L.replace(&format!("\"{key}\": {was}"), &format!("\"{key}\": 11111111111110308024"));
        assert_ne!(c, DENSE_64L, "{key}");
        assert!(Shape::from_config(&c).unwrap_err().contains(key), "{key}");
    }
    let json = r#"{"architectures": ["Qwen3ForCausalLM"], "hidden_size": 1048576, "num_hidden_layers": 27, "num_attention_heads": 16}"#;
    if let Ok(shape) = Shape::from_config(json) {
        let _ = plan(&shape, &Machine::preset("dgx-spark").unwrap(), Ask::default());
    }
}

/// Every family's parser refuses a layer count no model has (each layer is an entry of a list the parser makes: a billion of them was an allocation that took the machine's memory, or a loop of minutes), and a Qwen4x
/// config whose `full_attention_interval` is 0 (a remainder by it) is read as an interval of 1, as Qwen3.5's is.
#[test]
fn every_family_refuses_a_billion_layers() {
    fn with_layers(v: &mut json::Value, layers: u64) {
        if let json::Value::Object(o) = v {
            o.retain(|(k, _)| k != "layer_types" && k != "hybrid_override_pattern");
            for (k, x) in o.iter_mut() {
                if k == "num_hidden_layers" {
                    *x = json::Value::from(layers);
                } else {
                    with_layers(x, layers);
                }
            }
        }
    }
    let big = |text: &str| {
        let mut v = json::parse(text).unwrap();
        with_layers(&mut v, 1_000_000_000);
        json::to_compact(&v)
    };
    let start = std::time::Instant::now();
    let qx = big(&fixture("qwen4x_config.json"));
    assert!(crate::qwen4x::ConfigQx::parse(&qx, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
    let glm = big(&fixture("glm5_next_tiny_config.json"));
    assert!(crate::glm::ConfigGlm::parse(&glm, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
    let q35 = big(&json::to_compact(json::parse(&fixture("qwen35_configs.json")).unwrap().get("Qwen/Qwen3.5-9B").unwrap()));
    assert!(crate::qwen35::Config35::parse(&q35, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
    let dense = r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":1024,"num_hidden_layers":1000000000,"num_attention_heads":16,"num_key_value_heads":8,"intermediate_size":3072,"vocab_size":151936,"rms_norm_eps":1e-06,"rope_theta":1000000.0,"max_position_embeddings":40960}"#;
    assert!(crate::weights::Config::parse(dense, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
    assert!(start.elapsed() < std::time::Duration::from_secs(10), "{:?}", start.elapsed());
    // an interval of 0 in a Qwen4x config without layer_types
    let mut v = json::parse(&fixture("qwen4x_config.json")).unwrap();
    fn no_types(v: &mut json::Value) {
        if let json::Value::Object(o) = v {
            o.retain(|(k, _)| k != "layer_types");
            if let Some(t) = o.iter_mut().find(|(k, _)| k == "text_config") {
                no_types(&mut t.1);
                if let json::Value::Object(t) = &mut t.1 {
                    t.retain(|(k, _)| k != "full_attention_interval");
                    t.push(("full_attention_interval".to_string(), json::Value::from(0u64)));
                }
            }
        }
    }
    no_types(&mut v);
    let _ = crate::qwen4x::ConfigQx::parse(&json::to_compact(&v), "c", None);
}

#[test]
fn the_shapes_add_up_to_the_models_sizes() {
    // (sizes as the releases give them: the parameter count in the name, or the bf16 matrices gpu/README.md measured)
    let within = |got: f64, want: f64, tol: f64| assert!((got / want - 1.0).abs() < tol, "{got:.3e} vs {want:.3e}");
    within(Shape::from_config(DENSE_64L).unwrap().params(), 32.8e9, 0.04);
    within(qwen35("Qwen/Qwen3.5-9B").params(), 9.0e9, 0.12);
    within(qwen35("Qwen/Qwen3.8-27B").params(), 26.9e9, 0.12);
    let g = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
    within(g.params(), 12.0e9, 0.15);
    assert!(g.kv_sliding > 0.0 && g.window == 1024 && g.kv_full > 0.0);
    let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
    assert!(qx.is_moe() && qx.experts == 512 && qx.topk == 10 && qx.mtp && qx.state > 0.0);
    // (a mixture of experts' active weights: the rest, and its routed experts' top-k share)
    within(qx.routed_active(), qx.routed * qx.topk as f64 / qx.experts as f64, 1e-9);
    // scaled to an index's total, every part keeps its share
    let s = Shape::from_config(DENSE_64L).unwrap();
    let t = s.clone().scaled_to(2.0 * s.params() * 1.1);
    within(t.params(), s.params() * 1.1, 1e-9);
}

/// The bytes of a directory's weight files (the safetensors shards, as the engine reads them onto the GPU).
#[cfg(feature = "dev")]
fn shard_bytes(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "safetensors")).map(|e| e.metadata().unwrap().len()).sum()
}

/// The plan's weights against what the loader makes of a model: a tiny Qwen3 and a tiny Qwen3.5-family model (random weights, the shapes of the real
/// ones: src/logits.rs) packed on the CPU at each layout the paths run, and the bytes the packed directory holds. The plan sizes a lossy level from the
/// config alone before anything is downloaded (within 3%: a pack's tail words and the small tensors) and from the directory's own bytes once it is packed.
#[cfg(feature = "dev")] // (the random models are a development build's: src/logits.rs)
#[test]
fn the_plan_weighs_what_the_packer_writes() {
    use crate::weights::Layout;
    let root = std::env::temp_dir().join(format!("glyd-plan-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (q3, q35) = (root.join("dense"), root.join("qwen35"));
    crate::logits::dense_random(&q3).unwrap();
    crate::logits::qwen35_random(&q35).unwrap();
    let near = |got: u64, want: u64, what: &str| assert!((got as f64 / want as f64 - 1.0).abs() < 0.03, "{what}: planned {got}, written {want}");
    // Qwen3 dense, lossless
    let cfg = crate::weights::Config::load(&q3).unwrap();
    let out = root.join("qwen3-packed");
    crate::pack::run_with(q3.to_str().unwrap(), &out, 2, Layout::Tiered, true).unwrap();
    // (the lossless layouts' bytes depend on the values: the plan takes 10.8 bits a weight as the real ones come to, and these random ones are smaller)
    let (planned, written) = (sizing::weights(&cfg, Layout::Tiered), shard_bytes(&out));
    assert!(written as f64 <= planned as f64 * 1.03 && written as f64 >= planned as f64 * 0.8, "Qwen3 tiered: planned {planned}, written {written}");
    // Qwen3.5-family, each lossy level
    let text = std::fs::read_to_string(q35.join("config.json")).unwrap();
    let a = args(&["run", q35.to_str().unwrap()]);
    for layout in [Layout::Int5, Layout::Int4] {
        let out = root.join(format!("qwen35-{}", layout.name()));
        crate::pack::run_with(q35.to_str().unwrap(), &out, 2, layout, true).unwrap();
        let written = shard_bytes(&out);
        let ask = |packed: Option<&std::path::Path>| {
            sizing::lossy_plan_with(&a, q35.to_str().unwrap(), layout, &mc(&text), None, 24 << 30, "NVIDIA RTX 4090", packed, None).unwrap()
        };
        near(ask(None).weights, written, &format!("Qwen3.5-family {}", layout.name()));
        let packed = ask(Some(&out));
        near(packed.weights, written, &format!("Qwen3.5-family {} from its directory", layout.name()));
        assert!(packed.gpu_total() <= packed.free);
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// The tables read by rows (an n-gram block's: DeepSeek-V4.1's Engram tables, Qwen3.8-Flash-Next's n-gram tables) are not parameters a token reads: `fit`'s
/// line counts them apart from the active ones, every other model's figure as it was (GLM-5.3, no such tables).
#[test]
fn tables_read_by_rows_are_not_active_parameters() {
    let line = |name: &str, preset: &str, text: &str, table: &crate::sizes::Table| -> (Shape, String) {
        let dir = model_dir("tables-active", name, text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", preset])).unwrap();
        let t = super::text(name, &f.shape, &f.machine, &f.plan);
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("{}", t.lines().next().unwrap());
        (f.shape, t.lines().next().unwrap().to_string())
    };
    let (text, table) = recorded_release("DeepSeek-V4.1-Flash-1017");
    let (sh, l) = line("DeepSeek-V4.1-Flash-1017", "8xh100", &text, &table);
    // (its two Engram tables in FP8, a byte a parameter; their block scales carried)
    assert_eq!(sh.tables, (98_305_579_008u64 + 98_308_270_592) as f64);
    assert!((sh.active() - (sh.params() - sh.routed + sh.routed_active() - sh.tables)).abs() < 1.0);
    let want = format!("({:.1}B of them tables a token reads a few rows of), {:.1}B active", sh.tables / 1e9, sh.active() / 1e9);
    assert!(l.contains(&format!("MoE, {:.1}B parameters {want}", sh.params() / 1e9)) && !l.contains("227.7B active"), "{l}");
    let (sh, l) = line("GLM-5.3", "8xh100", &fixture("glm_moe_dsa_config.json"), &glm53_table());
    assert!(sh.tables == 0.0 && !l.contains("tables"), "{l}");
    assert!(l.contains(&format!("{:.1}B active", (sh.params() - sh.routed + sh.routed_active()) / 1e9)), "{l}");
    // (Qwen3.8-Flash-Next's n-gram tables: the same kind, the same count)
    let qx = fixture("qwen4x_config.json");
    let names = crate::dynamic::tables::ngram_names(&mc(&qx));
    assert!(!names.is_empty() && names.iter().all(|n| n.contains("ngram")), "{names:?}");
    let (dir, ..) = qx_release("tables-active-qx");
    let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "l4"])).unwrap();
    let l = super::text("Qwen3.8-Flash-Next", &f.shape, &f.machine, &f.plan).lines().next().unwrap().to_string();
    eprintln!("{l}");
    assert!(f.shape.tables > 0.0 && l.contains(&format!("{:.1}B active", f.shape.active() / 1e9)), "{l}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// #680: `fit` refuses what `run` refuses, in the same words. A model of the dynamic route whose description its loaders do not lower (the tiny DeepSeek-V4,
/// GLM-5.3 and GLM-5.3-Flash of transformers' fixtures: heads, latents and widths the kernels do not take) is refused by the plan `run` loads
/// (`size_dynamic`, which `cli::dynamic_plan` asks) in the lowering's own words, and `fit` gives that refusal on every machine, where it sized such a model
/// by its config's estimate before; with no headers to be had (a directory of its config alone), the same refusal, where the estimate stood.
#[test]
fn fit_refuses_a_description_the_loaders_do_not_lower() {
    for (fixture, family) in [("dsv4_model", "DeepSeek-V4"), ("glm53_model", "GLM-5.3"), ("glm53flash_model", "GLM-5.3-Flash")] {
        let dir = std::env::temp_dir().join(format!("glyd-plan-680-{fixture}-{}", std::process::id()));
        crate::hb_pack::tests::release(&dir, fixture);
        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        assert_eq!(mc(&text).family().map(|f| crate::support::row(f).name), Some(family), "{fixture}");
        let lowering = crate::dynamic::split::lowered_of(&mc(&text), 4096).map(|_| ()).unwrap_err().msg;
        let model = dir.to_str().unwrap();
        let want = format!("{}: {lowering}", crate::levels::short_name(model));
        // (the plan `run` loads)
        let table = crate::sizes::Table::from_dir(&dir).unwrap();
        let m = Machine::preset("h100").unwrap();
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        let run = sizing::size_dynamic(
            &args(&["run", model]),
            &crate::levels::short_name(model),
            &table,
            Some(&dir),
            &mc(&text),
            family,
            &devs,
            Some(m.ram_free),
            &|_| false,
        );
        assert_eq!(run.map(|_| ()).unwrap_err().what, want, "{fixture}");
        // (`fit`, on every preset, with the files' headers and with none)
        let said = |model: &str, machine: &str| match planned(&args(&["fit", model, "--machine", machine])) {
            Ok(f) => f.refusal.map(|r| r.what).ok_or(format!("planned: {:?}", f.plan.chosen.map(|c| c.level))),
            Err(r) => Ok(r.what),
        };
        let bare = dir.with_extension("config-alone");
        std::fs::create_dir_all(&bare).unwrap();
        std::fs::write(bare.join("config.json"), &text).unwrap();
        assert!(crate::sizes::Table::find(bare.to_str().unwrap()).is_none(), "{fixture}: no headers");
        let bare_want = format!("{}: {lowering}", crate::levels::short_name(bare.to_str().unwrap()));
        for machine in ["rtx4080s", "rtx4090", "a100-80g", "h100", "8xh100"] {
            assert_eq!(said(model, machine), Ok(want.clone()), "{fixture} {machine}");
            assert_eq!(said(bare.to_str().unwrap(), machine), Ok(bare_want.clone()), "{fixture} {machine}, its config alone");
        }
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&bare).unwrap();
    }
}

/// P2b: a model's parameters counted from its tensors' headers are the checkpoint's (every weight of the parts a plan counts: the vision tower is left out, the
/// multi-token-prediction head is counted only where the model drafts with it), where config.json's estimate is not: for the recent families whose headers the
/// fixtures hold as tensor lists (GLM-5.3-Flash, Qwen3.5 at 0.8B and 9B) within 1%; the recorded headers of Kimi-K3, DeepSeek-V4-Flash and the others, whose
/// packed experts count by their bytes, are src/sizes.rs's `recorded_headers_are_the_hubs_file_sizes`.
#[test]
fn a_shape_from_the_headers_is_the_checkpoints() {
    use crate::sizes::{classify, Part};
    let glm = json::parse(&fixture("glm5_next_tensors.json")).unwrap();
    let q35 = json::parse(&fixture("qwen35_tensors.json")).unwrap();
    let q35c = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let mut cases = vec![("GLM-5.3-Flash", fixture("glm5_next_config.json"), table_of(glm.get("tensors").unwrap()))];
    for m in ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-9B"] {
        cases.push((m, json::to_compact(q35c.get(m).unwrap()), table_of(q35.get(m).unwrap())));
    }
    for (name, config, table) in &cases {
        let base = Shape::from_config(config).unwrap();
        let sh = base.clone().with_table(table);
        let counted: f64 = table
            .rows
            .iter()
            .filter(|r| match classify(&r.name, sh.layers) {
                Part::Vision => false,
                Part::Mtp => sh.mtp,
                _ => true,
            })
            .map(|r| r.params().unwrap_or(0) as f64)
            .sum();
        assert!((sh.params() / counted - 1.0).abs() < 0.01, "{name}: {:.4e} parameters from the headers, {:.4e} in the checkpoint", sh.params(), counted);
        // (a vision tower in the checkpoint is not in the shape: the Qwen3.5 releases have one)
        if name.starts_with("Qwen/Qwen3.5") {
            let all: f64 = table.rows.iter().map(|r| r.params().unwrap_or(0) as f64).sum();
            assert!(table.rows.iter().any(|r| classify(&r.name, sh.layers) == Part::Vision) && sh.params() < all, "{name}");
        }
        // (an MoE keeps its experts apart: the routed share is the table's)
        assert_eq!(sh.is_moe(), base.is_moe(), "{name}");
        if sh.is_moe() {
            let routed: f64 = table.rows.iter().filter(|r| classify(&r.name, sh.layers) == Part::RoutedExperts).map(|r| r.params().unwrap_or(0) as f64).sum();
            assert!((sh.routed - routed).abs() <= 1e-9 * routed.max(1.0), "{name}: {:.4e} routed from the headers, {routed:.4e} in the checkpoint", sh.routed);
        }
    }
    // (a table with none of the parts changes nothing)
    let base = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
    assert_eq!(base.clone().with_table(&crate::sizes::Table::default()).params(), base.params());
}

/// P2b: a model of the dynamic route is planned before its files are here, from its shards' headers by ranges, and the plan is the one its files give once they
/// are: GLM-5.3-Flash's tensors (names, types and shapes of the real header, every large dimension cut by 64 so that the shards are megabytes) on a Hub in
/// miniature, against the same shards in a directory, on each machine that holds them.
#[test]
fn a_model_is_planned_from_the_hubs_headers_as_from_its_files() {
    let tensors = json::parse(&fixture("glm5_next_tensors.json")).unwrap();
    let rows: Vec<(String, String, Vec<u64>)> = tensors
        .get("tensors")
        .and_then(Value::as_object)
        .unwrap()
        .iter()
        .map(|(n, t)| {
            let (d, sh) = (t.as_array().unwrap()[0].as_str().unwrap().to_string(), t.as_array().unwrap()[1].as_u64s().unwrap());
            (n.clone(), d, sh.into_iter().map(|x| if x >= 256 { x / 64 } else { x }).collect())
        })
        .collect();
    let refs: Vec<(&str, &str, &[u64])> = rows.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())).collect();
    let file = crate::sizes::tests::safetensors(&refs);
    let config = fixture("glm5_next_config.json");
    let (_m, hub, hub_dir) =
        crate::hub::tests::mock_with(vec![("config.json".into(), config.clone().into_bytes()), ("model.safetensors".into(), file.clone())]);
    let remote = hub.list("org/model", "main").unwrap();
    let root = std::env::temp_dir().join(format!("glyd-plan-hub-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let remote_table = crate::sizes::Table::from_hub_in(&root, &hub, &remote).unwrap();
    let dir = model_dir("hubplan", "GLM-5.3-Flash", &config);
    std::fs::write(dir.join("model.safetensors"), &file).unwrap();
    let local_table = crate::sizes::Table::from_dir(&dir).unwrap();
    assert_eq!(remote_table, local_table, "the headers by ranges are the files' headers");
    let mut planned_on = 0;
    for preset in ["rtx4080s", "2x3090", "8xh100"] {
        let m = Machine::preset(preset).unwrap();
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        let plan = |t: &crate::sizes::Table| {
            sizing::size_dynamic(&args(&["run", "GLM-5.3-Flash"]), "GLM-5.3-Flash", t, None, &mc(&config), "GLM-5.3-Flash", &devs, Some(m.ram_free), &|_| false)
        };
        match (plan(&remote_table), plan(&local_table)) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a, b, "{preset}");
                planned_on += 1;
            }
            (Err(a), Err(b)) => assert_eq!((a.what, a.fix), (b.what, b.fix), "{preset}"),
            _ => panic!("{preset}: a plan from the headers and one from the files disagree"),
        }
    }
    assert!(planned_on >= 2, "{planned_on}");
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&hub_dir);
}

//! A release planned from its files' headers alone: its levels, its context and the words of a refusal.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// `fit` of a release of the dynamic route by its recorded header (its files' table beside its config, as a planning directory holds it): on each of
/// `machines`, the plan chosen (its level, its experts' layers, experts a layer, places a layer and bytes in the computer's memory where they are
/// there, its cuts and GPUs) or the refusal's words.
#[allow(clippy::type_complexity)]
fn release_plans(name: &str, machines: &[&str]) -> Vec<(String, Result<(&'static str, Option<(usize, usize, usize, u64)>, Vec<usize>, Vec<i32>), String>)> {
    let (text, table) = recorded_release(name);
    let dir = model_dir(&format!("released-{name}"), name, &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let out = machines
        .iter()
        .map(|m| {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{name} on {m}: {e:?}")).plan;
            assert_eq!(plan.options.iter().map(|o| o.level).collect::<Vec<_>>(), ["penguin"], "{name} on {m}: the row's one level");
            let got = match plan.chosen.as_ref().and_then(|c| c.load.as_ref()) {
                Some(p) => {
                    let sp = p.spread.as_ref().unwrap_or_else(|| panic!("{name} on {m}: the dynamic route's plan spreads the model"));
                    assert_eq!(sp.host_per_stage.iter().sum::<u64>(), sp.host_bytes, "{name} on {m}");
                    Ok((p.level, p.experts.as_ref().map(|x| (x.layers, x.experts, x.slots, x.ram)), sp.cuts.clone(), sp.devices.clone()))
                }
                None => Err(plan.options[0].why.clone().unwrap_or_default()),
            };
            (m.to_string(), got)
        })
        .collect();
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    out
}

/// Mistral Large as released, by its recorded header: its products FP8 with fp32 scales a block of 128 under Mistral's name (`X.qscale_weight`), which
/// its loader reads by the description's scales and holds as released; its vision encoder and its drafter (`mtp_dspark.`) not the model's. 1,060.5 GB
/// of files (3.4 GB of them the tower, 4.2 GB the drafter), 2,098.7 GB of bf16. `fit` plans its penguin on the dynamic route: on a machine of H100s with
/// 1,800 GiB of memory its layers cut over two GPUs (at layer 35), its 71 layers of 128 experts (958.7 GiB) in the computer's memory, places of them on
/// the GPUs; an A100 or an H100 of 80 GB with 200 GiB of memory, and the cards of 16 and 24 GB, hold none: the experts take 958.7 GiB.
#[test]
fn a_mistral_large_release_is_planned_from_its_header() {
    use crate::sizes::Part;
    let (text, table) = recorded_release("Mistral-Large-4-1T-A52B");
    assert_eq!(crate::support::family(&text, "m").unwrap(), crate::support::Family::MistralLarge);
    let parts = table.by_part(72);
    assert_eq!((table.total_bytes(), parts[&Part::Vision], parts[&Part::Mtp]), (1_060_548_427_328, 3_408_437_248, 4_199_938_048));
    let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
    assert_eq!((text_bf16(&d), d.desc.mtp.len()), (2_098_714_731_072, 0));
    let plans = release_plans("Mistral-Large-4-1T-A52B", &["8xh100", "h100", "a100-80g", "rtx4090", "rtx4080s"]);
    assert_eq!(plans[0].1, Ok(("penguin", Some((71, 128, 17, 1_029_432_803_328)), vec![35], vec![0, 1])), "{plans:?}");
    for (m, p) in &plans[1..] {
        assert!(p.as_ref().is_err_and(|w| w.contains("they take 958.7 GiB")), "{m}: {p:?}");
    }
}

/// Ling as released, by its recorded header: its products FP8 with fp32 scales a block of 128 (`X.weight_scale_inv`), held as released; its vision
/// tower and projector the model's too, its draft layer (the layer past its 42, which the release runs without) not. 129.3 GB of files (0.9 GB of them the
/// tower, 3.1 GB the draft layer), 248.8 GB of bf16; on the GPUs its FP8 matrices take layout H's packs, 9 bits a value on an HBM GPU, so the model
/// holds more than its files' bytes there (140.9 GB on eight H100s). `fit` plans its penguin on the dynamic route: on a machine of H100s its layers
/// cut over seven of them, every expert on the GPUs; on one A100 or H100 of 80 GB with 200 GiB of memory, its 40 layers of 512 experts (112.5 GiB) in
/// the computer's memory with 331 places a layer on the GPU (332 with no room for its vision tower's weights and work); the cards of 16 and
/// 24 GB with 56 GiB of memory hold none.
#[test]
fn a_ling_release_is_planned_from_its_header() {
    use crate::sizes::Part;
    let (text, table) = recorded_release("Ling-3.2-air");
    assert_eq!(crate::support::family(&text, "l").unwrap(), crate::support::Family::Ling);
    let parts = table.by_part(42);
    assert_eq!((table.total_bytes(), parts[&Part::Vision], parts[&Part::Mtp]), (129_263_339_472, 868_497_888, 3_087_373_440));
    let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
    assert_eq!((text_bf16(&d), d.desc.mtp.len(), d.mtp_layers), (248_828_423_104, 1, 1));
    let plans = release_plans("Ling-3.2-air", &["8xh100", "h100", "a100-80g", "rtx4090", "rtx4080s"]);
    assert_eq!(plans[0].1, Ok(("penguin", None, vec![7, 13, 19, 25, 31, 37], vec![0, 1, 2, 3, 4, 5, 6])), "{plans:?}");
    for (m, p) in &plans[1..3] {
        assert_eq!(p, &Ok(("penguin", Some((40, 512, 331, 120_825_446_400)), vec![], vec![0])), "{m}");
    }
    for (m, p) in &plans[3..] {
        assert!(p.as_ref().is_err_and(|w| w.contains("they take 112.5 GiB")), "{m}: {p:?}");
    }
}

/// Ling-3.2-air after its repository gained the wrapper's YaRN extension (2026-12-07; its second recorded header, `Ling-3.2-air-yarn`, beside the first):
/// the same files, so the same plan on every machine as the first header's; and the model's positions stay the text model's 262,144, which the
/// wrapper's 1,048,576 beside its YaRN is not (no reader of the text model applies it), so `fit` takes 262,144 tokens of context and refuses more in
/// those words. The release was refused here ("rope_scaling not understood") from the day of that change.
#[test]
fn a_ling_release_with_the_wrappers_yarn_is_planned_as_before_and_keeps_its_positions() {
    // (the first header's plans, as `a_ling_release_is_planned_from_its_header` holds them)
    let plans = release_plans("Ling-3.2-air-yarn", &["8xh100", "h100", "a100-80g", "rtx4090", "rtx4080s"]);
    assert_eq!(plans[0].1, Ok(("penguin", None, vec![7, 13, 19, 25, 31, 37], vec![0, 1, 2, 3, 4, 5, 6])), "{plans:?}");
    for (m, p) in &plans[1..3] {
        assert_eq!(p, &Ok(("penguin", Some((40, 512, 331, 120_825_446_400)), vec![], vec![0])), "{m}");
    }
    for (m, p) in &plans[3..] {
        assert!(p.as_ref().is_err_and(|w| w.contains("they take 112.5 GiB")), "{m}: {p:?}");
    }
    let (text, table) = recorded_release("Ling-3.2-air-yarn");
    let dir = model_dir("released-ling-yarn", "Ling-3.2-air-yarn", &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let model = dir.to_str().unwrap();
    assert_eq!(mc(&text).shared.max_position_embeddings, Some(262_144), "the text model's positions, not the wrapper's 1,048,576");
    let ask = |context: &str| planned(&args(&["fit", model, "--machine", "8xh100", "--context", context])).map(|f| f.plan.options[0].why.clone());
    let more = ask("500000").err().unwrap_or_else(|| panic!("500,000 tokens of context were taken")).what;
    assert!(more.contains("takes at most 262144 tokens of context here, and 500000 were asked for"), "{more}");
    assert!(ask("262144").is_ok_and(|why| why.is_none()), "the text model's own 262,144 are taken");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Intern-S2-Mobius as released, by its recorded header: bf16 but its head (fp32), its routers and routed experts in four banks of 2,560 beside its 40
/// layers, its vision tower and its draft layer left by name. 73.0 GB of files (0.9 GB of them the tower, 1.7 GB the draft layer), 69.3 GB of bf16 in
/// the text model, each bank counted once: 32.2 billion routed parameters (not the 322 of 40 layers of their own), of which a token reads 1.0 billion
/// (8 of a bank's 2,560 in each of the 40 layers). A bank and every layer that reads it are one stage, so no layer but the first begins one; the expert
/// cache holds each bank once, as one layer of it, its first reader's (layers 0 to 3): 4 layers of 2,560 experts, 43.2 GiB at penguin, not the 40
/// layers of their own a token reads from. `fit` plans its penguin on one GPU that holds it whole, 64.7 GiB of weights (its stacked experts counted at
/// their bf16 bytes): an H100 (one of a machine of eight), an A100 of 80 GB, a DGX Spark; elsewhere with its banks in the expert cache, places a bank on
/// the GPU: 2,341 on an A6000, 931 on two RTX 3090s (one GPU's, the banks not cut over them), 919 on an RTX 4090, 457 on an RTX 4080 SUPER (2,159, 819,
/// 807 and 368 before the route's work was the executor's measured one, #1081); an L4's
/// machine of 14 GiB of memory free is refused with the cache's numbers. Its lossy levels are saves of each bank's experts a pack an expert: kestrel
/// 28.3 GB of weights, linnet 24.0, wren 19.7, every expert on one GPU where it holds them, else in the expert cache, each bank once (its packs' bytes
/// four times 2,560): kestrel and linnet in the cache on two RTX 3090s, an RTX 4090 and an RTX 4080 SUPER, wren too on the RTX 4080 SUPER, which then
/// chooses penguin; an A6000 chooses kestrel, two RTX 3090s, an RTX 4090 and an L4 wren whole on the GPU.
#[test]
fn an_interns2_mobius_release_is_planned_from_its_header() {
    use crate::sizes::Part;
    let name = "Intern-S2-Mobius";
    let (text, table) = recorded_release(name);
    assert_eq!(crate::support::family(&text, "s").unwrap(), crate::support::Family::Qwen35);
    let parts = table.by_part(40);
    let c = mc(&text);
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    assert_eq!((table.total_bytes(), parts[&Part::Vision], parts[&Part::Mtp]), (72_958_512_864, 893_142_496, 1_689_281_536));
    assert_eq!((text_bf16(&d), d.mtp_layers), (69_346_387_200, 1));
    // (a bank's experts once: four banks of 2,560 experts of 2 x 512 x 2,048 and 2,048 x 512 values, 64.4 GB of the 69.3)
    let routed: u64 = 4 * 2560 * (1024 * 2048 + 2048 * 512);
    let banks: u64 =
        d.shapes.iter().filter(|(n, _)| n.contains(".meta_mlp.") && n.contains(".experts.")).map(|(_, s)| s.iter().product::<usize>() as u64 * 2).sum();
    assert_eq!(banks, routed * 2);
    assert_eq!(parts[&Part::RoutedExperts], banks, "the banks' experts are routed experts, beside the layers");
    // (the shape: the banks' routed parameters once, from the config and from the table alike; a token reads 8 of 2,560 in each of 40 layers)
    let sh = Shape::from_model(&c).unwrap();
    assert_eq!((sh.banks, sh.moe_layers, sh.routed), (4, 40, routed as f64));
    assert_eq!((sh.clone().with_table(&table).routed, sh.routed_active()), (routed as f64, 40.0 * 8.0 * 3.0 * 2048.0 * 512.0));
    // (a bank and its readers in one stage: no layer but the first begins one)
    assert_eq!(sizing::stage_starts(&c, 40), std::iter::once(true).chain(std::iter::repeat_n(false, 39)).collect::<Vec<_>>());
    // (the expert cache's sizes: each bank's experts once, in its holder's layer, a place an expert's tiered bytes)
    let src = sizing::release_experts(&table, &c, 40, false).unwrap();
    let tiered = |values: u64| values * 2 * crate::dynamic::split::TIERED_PCT / 100;
    assert_eq!((src.layers(), src.experts, src.all), (4, 2560, 4 * (tiered(2560 * 1024 * 2048) + tiered(2560 * 2048 * 512))));
    assert!(src.moe[..4].iter().all(|&m| m) && !src.moe[4..].contains(&true));
    assert_eq!(src.place, 3 * 2048 * 512 * 2 * crate::dynamic::split::TIERED_PCT / 100);
    let dir = model_dir(&format!("released-{name}"), name, &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    // (each machine's plans: penguin whole on one GPU (0), with its banks in the expert cache at these places a bank on one GPU, or refused (None);
    // kestrel, linnet and wren the same; the level chosen)
    let whole = || (Some(0), [Some(0); 3], "penguin");
    for (m, (penguin_at, lossy_at, chosen)) in [
        ("8xh100", whole()),
        ("h100", whole()),
        ("a100-80g", whole()),
        ("dgx-spark", whole()),
        ("a6000", (Some(2332), [Some(0); 3], "kestrel")),
        ("2x3090", (Some(922), [Some(1927), Some(2312), Some(0)], "wren")),
        ("rtx4090", (Some(910), [Some(1906), Some(2288), Some(0)], "wren")),
        ("rtx4080s", (Some(448), [Some(1087), Some(1319), Some(1656)], "penguin")),
        ("l4", (None, [None, None, Some(0)], "wren")),
    ] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{m}: {e:?}")).plan;
        assert_eq!(plan.options.iter().map(|o| o.level).collect::<Vec<_>>(), ["penguin", "kestrel", "linnet", "wren"], "{m}");
        // (its lossy levels: saves of each bank's experts a pack an expert, planned on one GPU that holds them, every expert on it, else in the expert
        // cache, each bank one layer of it, its every expert's packs once (four layers of 2,560): each where the room is, else refused with the
        // GPU's and the computer's numbers)
        for (i, (o, at)) in plan.options[1..].iter().zip(lossy_at).enumerate() {
            let want = [28_332_948_522u64, 24_002_067_498, 19_671_186_474][i];
            match (&o.load, at) {
                (Some(p), Some(0)) => assert!(p.weights == want && p.spread.is_none() && p.experts.is_none(), "{m} {}: {p:?}", o.level),
                (Some(p), Some(n)) => {
                    let k = p.experts.unwrap_or_else(|| panic!("{m} {}: {p:?}", o.level));
                    assert_eq!((p.weights, k.layers, k.experts, k.slots, k.ram), (want, 4, 2560, n, 4 * 2560 * k.expert_bytes), "{m} {}", o.level);
                }
                (None, None) => {
                    let why = o.why.as_deref().unwrap_or_default();
                    assert!(why.contains("GiB of GPU memory") && why.contains("this computer has 14.0 GiB free"), "{m} {}: {why}", o.level)
                }
                (p, _) => panic!("{m} {}: {p:?}, {:?}", o.level, o.why),
            }
        }
        // (penguin: the release's experts on one GPU, or each bank in the expert cache once, 43.2 GiB of them in the computer's memory, the places a
        // bank's on the one GPU of every layer, which no split cuts)
        let penguin = &plan.options[0];
        match (&penguin.load, penguin_at) {
            (Some(p), Some(n)) => {
                let sp = p.spread.as_ref().unwrap();
                assert_eq!((sp.cuts.len(), sp.devices.len()), (0, 1), "{m}");
                match n {
                    0 => assert_eq!((p.weights, p.experts.is_none(), sp.host_bytes), (69_522_086_440, true, 0), "{m}"),
                    _ => assert_eq!((p.experts.is_some(), sp.places.clone(), sp.experts_per_layer, sp.host_bytes), (true, vec![n], 2560, src.all), "{m}"),
                }
            }
            (None, None) => {
                let why = penguin.why.as_deref().unwrap_or_default();
                assert!(why.contains("in the computer's memory: they take 43.2 GiB, and 14.0 GiB is free"), "{m}: {why}");
            }
            (p, _) => panic!("{m}: {p:?}, {:?}", penguin.why),
        }
        assert_eq!(plan.chosen.as_ref().filter(|c| c.load.is_some()).map(|c| c.level), Some(chosen), "{m}");
    }
    // (a split asked for is refused by the bank's words: its readers are in every layer after the first)
    let split = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100", "--split", "20", "--devices", "0,1"]));
    let why = split.map(|p| format!("{:?}", p.plan.options[0].why)).unwrap_or_else(|e| e.what);
    assert!(why.contains(crate::runtime::kinds::Moe::BANK_APART_NOT_RUN), "{why}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// AliceAI as released, by its recorded header: bf16, each layer's 512 experts stacked in two tensors, its draft layer (`mtp.`) left by name. 162.6 GB
/// of files (3.3 GB of them the draft layer), 159.3 GB of bf16 in the text model. `fit` plans its penguin (the row's one level) on the dynamic route:
/// on a machine of H100s its 48 layers cut over seven of them, every expert on the GPUs; on one A100 or H100 of 80 GB with 200 GiB of memory, its 48
/// layers of 512 experts (103.7 GiB) in the computer's memory with 333 places a layer on the GPU (311 before #1081); on an A6000, 188 places a layer; on two RTX 3090s
/// its layers cut at layer 24 with 171 places a layer; an RTX 4090, an RTX 4080 SUPER and an L4 hold none: the experts take 103.7 GiB.
#[test]
fn an_alice_ai_release_is_planned_from_its_header() {
    use crate::sizes::Part;
    let (text, table) = recorded_release("AliceAI-Foundation-80B-A3B-Base");
    assert_eq!(crate::support::family(&text, "a").unwrap(), crate::support::Family::Ling);
    let parts = table.by_part(48);
    let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
    assert_eq!((table.total_bytes(), parts[&Part::Mtp]), (162_572_866_816, 3_300_943_872));
    assert_eq!((text_bf16(&d), d.desc.mtp.len(), d.mtp_layers), (159_271_914_752, 0, 1));
    let plans = release_plans("AliceAI-Foundation-80B-A3B-Base", &["8xh100", "h100", "a100-80g", "a6000", "2x3090", "rtx4090", "rtx4080s", "l4"]);
    assert_eq!(plans[0].1, Ok(("penguin", None, vec![6, 13, 20, 27, 34, 41], vec![0, 1, 2, 3, 4, 5, 6])), "{plans:?}");
    for (m, p) in &plans[1..3] {
        assert_eq!(p, &Ok(("penguin", Some((48, 512, 333, 120_602_681_616)), vec![], vec![0])), "{m}");
    }
    // (an A6000 or two 3090s with 120 GiB of memory free held the 103.7 GiB of experts with 6 GiB kept; the server's own (6.2 GiB) and a tenth
    // of the machine's memory (13.7 GiB) are now counted, and 123.6 GiB are needed: refused with the parts and the flag)
    for (m, p) in &plans[3..5] {
        let why = p.as_ref().unwrap_err();
        assert!(why.contains("they take 103.7 GiB, and 120.0 GiB is free, where it needs ") && why.contains("--host-margin GIB sets"), "{m}: {why}");
    }
    for (m, p) in &plans[5..] {
        assert!(p.as_ref().is_err_and(|w| w.contains("they take 103.7 GiB")), "{m}: {p:?}");
    }
}

/// Inkling 2 as released (Inkling-2-Small-MXFP8, its recorded header): the Ling row's (penguin on the dynamic route by its description). Its small model's
/// config lowers by its own lowering, the planner's: 4 layers, a ring each, its 14 states (a sliding layer's keys and values side by side, a full
/// layer's apart, each output's and each feed-forward's convolution). The release's experts are FP8 in stacks of interleaved gate and up rows with a
/// byte's scale a run of 32, which the loader decodes to bf16 an expert at a time: sized as bf16 stacks are, their scales on no GPU. `fit` plans its
/// penguin on a machine of H100s, its 48 layers cut over eight of them, 258 places of its 384 experts a layer on the GPUs beside its tower's room (seven
/// and 214 before the route's work was the executor's measured one, #1081), and 36 more in all on the GPUs of the later stages, which keep no room for the tower; one H100 and an RTX 4080
/// SUPER hold too few of the experts in the computer's memory.
#[test]
fn an_inkling2_release_is_planned_from_its_header() {
    let (text, _) = recorded_release("Inkling-2-Small-MXFP8");
    assert_eq!(crate::support::family(&text, "i").unwrap(), crate::support::Family::Ling);
    let small: serde_json::Value = serde_json::from_str(&fixture("inkling2_tiny_manifest.json")).unwrap();
    let low = crate::dynamic::split::lowered_of(&mc(small["config"].as_str().unwrap()), 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((low.layers.len(), low.rings.len(), low.states.len()), (4, 4, 14));
    let (_, table) = recorded_release("Inkling-2-Small-MXFP8");
    crate::dynamic::split::lowered_of(&mc(&text), 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    // (its experts' FP8 stacks decoded to bf16 an expert at a time: sized as a bf16 stack's, their scales on no GPU)
    let decoded = sizing::decoded_stacks(&table);
    assert_eq!(decoded.len(), 2 * 48);
    let dir = model_dir("released-inkling2", "Inkling-2-Small-MXFP8", &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    for m in ["8xh100", "h100", "rtx4080s"] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{m}: {e:?}")).plan;
        assert_eq!(plan.options.len(), 1, "{m}: {plan:?}");
        let p = &plan.options[0];
        match m {
            "8xh100" => {
                let l = p.load.as_ref().unwrap_or_else(|| panic!("{m}: {:?}", p.why));
                let (sp, x) = (l.spread.as_ref().unwrap(), l.experts.unwrap());
                assert_eq!((l.weights, &sp.cuts[..], sp.devices.len(), x.slots, x.experts), (1_573_721_736_051, &[6, 12, 18, 24, 30, 36, 42][..], 8, 258, 384));
            }
            _ => {
                let held = if m == "h100" { "they take 852.9 GiB, and 200.0 GiB is free" } else { "they take 787.3 GiB, and 56.0 GiB is free" };
                assert!(p.load.is_none() && p.why.as_deref().is_some_and(|w| w.contains(held)), "{m}: {:?}", p.why);
            }
        }
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A.X-K2 as released, by its recorded header: its products FP8 with fp32 scales a block of 128 (`X.weight_scale_inv`), held as released; the gated
/// norms' two products, the indexer's head weights, the routers, the embedding and the head bf16. 694.4 GB of files, 1,383.4 GB of bf16; no draft
/// layer and no tower. `fit` plans its penguin (the row's one level) on the dynamic route: on a machine of H100s with 1,800 GiB of memory its 61
/// layers cut over the eight GPUs, its 60 layers of 256 experts (630.2 GiB) in the computer's memory with 228 places a layer on the GPUs (214 before
/// #1081); one A100 or
/// H100 of 80 GB with 200 GiB of memory, an A6000, two RTX 3090s and the cards of 16 and 24 GB hold none: the experts take 630.2 GiB.
#[test]
fn an_axk2_release_is_planned_from_its_header() {
    let (text, table) = recorded_release("A.X-K2");
    assert_eq!(crate::support::family(&text, "a").unwrap(), crate::support::Family::GlmDsa);
    let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
    assert_eq!((table.total_bytes(), text_bf16(&d), d.desc.mtp.len(), d.mtp_layers), (694_374_210_752, 1_383_380_462_080, 0, 0));
    let plans = release_plans("A.X-K2", &["8xh100", "h100", "a100-80g", "a6000", "2x3090", "rtx4090", "rtx4080s", "l4"]);
    let cuts = vec![8, 16, 24, 32, 40, 48, 56];
    assert_eq!(plans[0].1, Ok(("penguin", Some((60, 256, 228, 676_622_499_840)), cuts, (0..8).collect())), "{plans:?}");
    for (m, p) in &plans[1..] {
        assert!(p.as_ref().is_err_and(|w| w.contains("they take 630.2 GiB")), "{m}: {p:?}");
    }
}

/// dots3.note as released (dots3-note-prev, its recorded header: bf16, its choice biases fp32), by its text model: the files hold 576.9 GB, of which its
/// audio encoder and its draft layer (`model.layers.46.`, `model.mtp.`), 4.0 GB, are left by name, its vision encoder is 13.7 GB, and its text model is
/// 559.1 GB of bf16. Its keys and
/// values a token are its description's: 13 indexed layers' latents of 512 + 64 and their indexers' keys of 128 (with their gates' room), 33 sliding
/// layers' latents of 1,024 + 64. `fit` plans its penguin (the row's one level) on the dynamic route: on a machine of eight H100s its 46 layers cut
/// over the eight GPUs, every expert on them; one H100 or A100 of 80 GB and an RTX 4090 hold none of it: the experts the GPU does not hold take more of
/// the computer's memory than it has free (an H100's machine: 394.9 GiB, where 200 GiB is free).
#[test]
fn a_dots3_note_release_is_planned_from_its_header() {
    let name = "dots3-note-prev";
    let (text, table) = recorded_release(name);
    assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::GlmDsa);
    let c = mc(&text);
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    let of = |at: &[&str]| -> u64 { table.rows.iter().filter(|r| at.iter().any(|p| r.name.starts_with(p))).map(|r| r.bytes).sum() };
    let (unread, tower) = (of(&["audio_encoder.", "model.layers.46.", "model.mtp."]), of(&["vision_encoder."]));
    assert_eq!((table.total_bytes(), unread, tower, text_bf16(&d)), (576_886_825_984, 4_040_786_816, 13_742_557_056, 559_103_459_072));
    let low = crate::dynamic::split::lowered_of(&c, 8192).unwrap();
    let widths: Vec<usize> = low.rings.iter().map(|r| r.token_bytes() / 2).collect();
    assert_eq!((low.layers.len(), widths.iter().filter(|&&w| w == 576).count(), widths.iter().filter(|&&w| w == 1088).count()), (46, 13, 33), "{widths:?}");
    let plans = release_plans(name, &["8xh100", "h100", "a100-80g", "rtx4090"]);
    assert_eq!(plans[0].1, Ok(("penguin", None, vec![7, 13, 19, 25, 31, 37, 43], (0..8).collect())), "{plans:?}");
    for (m, p) in &plans[1..] {
        assert!(p.as_ref().is_err_and(|w| w.contains("keeps the experts its GPUs do not hold in the computer's memory: they take")), "{m}: {p:?}");
    }
}

/// ERNIE 5.5 as released, by its recorded header (bf16: no stored form), planned as `fit` plans it from its files' headers, its DSpark drafter left
/// (`sizes::Part::Mtp`: `model.mtp.`): the files hold 599.6 GB, the model without the drafter's 40.0 GB is 559.6 GB of bf16, and penguin holds it in
/// 403.2 GB (375.5 GiB, 11.5 bits a weight), its only level. `fit` plans it on a machine of eight H100s, its 43 layers cut into stages over seven of
/// them, every expert on the GPUs, at the row's 8,192 tokens of context; one GPU of 16, 24 or 80 GB holds no level (the row keeps no expert in the
/// computer's memory: its loader takes no expert cache).
#[test]
fn ernie_as_released_is_planned_from_its_header() {
    let name = "ERNIE-5.5-Flash-Preview-BF16";
    let (text, table) = recorded_release(name);
    let nl = mc(&text).num("num_hidden_layers").unwrap();
    let drafter = |r: &&crate::sizes::Row| crate::sizes::classify(&r.name, nl) == crate::sizes::Part::Mtp;
    assert!(table.rows.iter().filter(drafter).all(|r| r.name.starts_with("model.mtp.")));
    assert!(table.rows.iter().all(|r| matches!(r.dtype.as_str(), "BF16" | "F32")), "bf16 as released, its small tensors fp32");
    let files: u64 = table.rows.iter().map(|r| r.bytes).sum();
    let draft: u64 = table.rows.iter().filter(drafter).map(|r| r.bytes).sum();
    assert_eq!((nl, files, files - draft), (43, 599_573_371_912, 559_608_086_636));
    let dir = model_dir("ernie-release", name, &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    for (machine, free) in [("rtx4080s", "15.2"), ("rtx4090", "23.0"), ("a100-80g", "79.0"), ("h100", "79.0")] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        assert!(plan.chosen.is_none() && plan.options.len() == 1 && plan.options[0].level == "penguin", "{machine}: {plan:?}");
        let want = format!("{name} needs about 375.6 GiB of GPU memory at penguin, and the GPU here has {free} GiB free");
        assert_eq!(plan.options[0].why.as_deref(), Some(want.as_str()), "{machine}");
    }
    let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100"])).unwrap();
    let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
    let sp = lp.spread.as_ref().unwrap();
    assert_eq!((lp.kind, lp.family, lp.level, lp.context, lp.weights, lp.experts), (Kind::Dynamic, "ERNIE 5.5", "penguin", 8192, 403_158_778_464, None));
    assert_eq!((&sp.cuts[..], &sp.devices[..], sp.host_bytes, sp.across), (&[7, 13, 19, 25, 31, 37][..], &[0, 1, 2, 3, 4, 5, 6][..], 0, false));
    assert!(lp.gpu_total() <= lp.free, "{lp:?}");
    let t = super::text(name, &f.shape, &f.machine, &f.plan);
    assert!(t.contains("Plan: penguin (11.5 bits) · split over GPUs 0, 1, 2, 3, 4, 5, 6 · 8192 tokens of context"), "{t}");
    assert!(t.contains("375.5 GiB of weights on the GPU") && t.contains("stages from layer [0, 7, 13, 19, 25, 31, 37] on GPUs [0, 1, 2, 3, 4, 5, 6]"), "{t}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Hunyuan as released (Hy4 Flash, its recorded header: bf16, no stored form), planned as `fit` plans it from its files' headers: the files hold 440.5
/// GB, of which the n-gram memory's four tables are 126.7 GB, held on the host (the checkpoint's files mapped, 118.0 GiB), and 311.2 GB of bf16 the
/// text model's rest (the vision tower's and the drafter's layers, `vit.layers.` and `model.dfly_layers.`, 2.6 GB, are not counted as its layers).
/// Penguin, its only level, holds that on the GPUs in 307.3 GB (286.2 GiB): its routed experts, stacked a tensor a layer, are counted at their bf16
/// bytes, as no matrix the planner counts packed (the loader packs them lossless). `fit` plans it on a machine of eight H100s, its 42 layers cut into
/// stages over seven of them, every expert on the GPUs, at the row's 8,192 tokens of context; one GPU of 16, 24 or 80 GB holds no level.
#[test]
fn hunyuan_as_released_is_planned_from_its_header() {
    let name = "Hy4-flash";
    let (text, table) = recorded_release(name);
    let c = mc(&text);
    let nl = c.num("num_hidden_layers").unwrap();
    assert!(table.rows.iter().all(|r| matches!(r.dtype.as_str(), "BF16" | "F32" | "I32")), "bf16 as released, its small tensors fp32");
    let files: u64 = table.rows.iter().map(|r| r.bytes).sum();
    let (on_gpu, tables) = crate::dynamic::tables::off_gpu(&table, &c);
    let (per, base) = on_gpu.per_layer(nl, &|_| true, &|r| r.bytes);
    let left = |r: &&crate::sizes::Row| {
        (r.name.starts_with("vit.") || r.name.starts_with("model.dfly_layers."))
            && !matches!(crate::sizes::classify(&r.name, nl), crate::sizes::Part::Vision | crate::sizes::Part::Mtp)
    };
    let counted: u64 = table.rows.iter().filter(left).map(|r| r.bytes).sum();
    assert_eq!((nl, files, tables, per.iter().sum::<u64>() + base, counted), (42, 440_520_833_910, 126_721_231_872, 311_174_970_452, 0));
    let dir = model_dir("hunyuan-release", name, &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    for (machine, free) in [("rtx4080s", "15.2"), ("rtx4090", "23.0"), ("a100-80g", "79.0"), ("h100", "79.0")] {
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
        assert!(plan.chosen.is_none() && plan.options.len() == 1 && plan.options[0].level == "penguin", "{machine}: {plan:?}");
        let want = format!("{name} needs about 286.6 GiB of GPU memory at penguin, and the GPU here has {free} GiB free");
        assert_eq!(plan.options[0].why.as_deref(), Some(want.as_str()), "{machine}");
    }
    let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100"])).unwrap();
    let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
    let sp = lp.spread.as_ref().unwrap();
    assert_eq!((lp.kind, lp.family, lp.level, lp.context, lp.experts), (Kind::Dynamic, "Hunyuan", "penguin", 8192, None));
    assert_eq!((lp.weights, lp.weights_on_gpu(), lp.weights - lp.weights_on_gpu()), (433_985_212_870, 307_263_980_998, tables));
    assert_eq!((&sp.cuts[..], &sp.devices[..], sp.host_bytes, sp.across), (&[7, 13, 19, 25, 31, 37][..], &[0, 1, 2, 3, 4, 5, 6][..], 0, false));
    assert!(lp.gpu_total() <= lp.free, "{lp:?}");
    let t = super::text(name, &f.shape, &f.machine, &f.plan);
    assert!(t.contains("Plan: penguin (15.8 bits) · split over GPUs 0, 1, 2, 3, 4, 5, 6 · 8192 tokens of context"), "{t}");
    assert!(t.contains("286.2 GiB of weights on the GPU") && t.contains("its tables read by rows (118.0 GiB) from the checkpoint's files"), "{t}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// LongCat-Flash as released (LongCat-Flash-Chat, its recorded header: bf16, its routers fp32; its config names no model type and counts its layers
/// as `num_layers`, each five blocks), planned as `fit` plans it from its files' headers: the files hold 1,124.0 GB, of which the draft layer
/// (`model.mtp.`) is 2.4 GB, and the text model 1,121.3 GB of bf16, 560.7B parameters of which a token reads 32.2B. Its keys and values a token are
/// its description's, two latent attentions a layer: 56 rings of 576 values, in the planner's estimate (`Shape`) too. Penguin, its only level, needs
/// about 752.7 GiB of GPU memory: no machine of the presets holds it (eight H100s have 632.0 GiB free), and the row keeps no expert in the computer's
/// memory (the expert cache does not place its identity experts), so `fit` plans none and says so.
#[test]
fn longcat_as_released_is_sized_from_its_header() {
    let name = "LongCat-Flash-Chat";
    let (text, table) = recorded_release(name);
    let c = mc(&text);
    assert_eq!((crate::support::family(&text, name).unwrap(), c.layers(), c.num("num_hidden_layers")), (crate::support::Family::LongCat, Some(28), None));
    assert!(table.rows.iter().all(|r| matches!(r.dtype.as_str(), "BF16" | "F32")), "bf16 as released, its routers fp32");
    let files: u64 = table.rows.iter().map(|r| r.bytes).sum();
    let draft: u64 = table.rows.iter().filter(|r| r.name.starts_with("model.mtp.")).map(|r| r.bytes).sum();
    let d = crate::runtime::describe::describe_config(&c).unwrap();
    assert_eq!((files, draft, text_bf16(&d)), (1_123_990_044_672, 2_395_799_552, 1_121_329_960_960));
    // (its sequences' rings: the description's, a latent attention's each, twice a layer)
    let low = crate::dynamic::split::lowered_of(&c, 8192).unwrap();
    assert_eq!((low.layers.len(), low.rings.len()), (28, 56));
    assert!(low.rings.iter().all(|r| r.token_bytes() == 576 * 2 && r.window == 0), "{:?}", low.rings);
    let sh = Shape::from_config(&text).unwrap();
    assert_eq!((sh.layers, sh.experts, sh.topk, sh.moe_layers), (28, 512, 12, 28));
    // (the planner's estimate of a token's keys and values is the description's too: its 56 rings, not one a layer)
    let rings: usize = low.rings.iter().map(|r| r.token_bytes()).sum();
    assert_eq!((sh.kv_full, sh.kv_sliding, sh.kv12_rings.len()), (rings as f64, 0.0, 56));
    let dir = model_dir("longcat-release", name, &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    // (one GPU "has", several "have": the audit of 2026-12-09 read "the 1 GPU here have")
    for (machine, gpus, free) in [
        ("rtx4090", "the GPU here has", "23.0"),
        ("a100-80g", "the GPU here has", "79.0"),
        ("h100", "the GPU here has", "79.0"),
        ("8xh100", "the 8 GPUs here have", "632.0"),
    ] {
        let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap();
        let plan = &f.plan;
        assert!(plan.chosen.as_ref().is_none_or(|c| c.load.is_none()) && plan.options.len() == 1 && plan.options[0].level == "penguin", "{machine}: {plan:?}");
        let want = format!("{name} needs about 752.7 GiB of GPU memory at penguin, and {gpus} {free} GiB free");
        assert_eq!(plan.options[0].why.as_deref(), Some(want.as_str()), "{machine}");
        let t = super::text(name, &f.shape, &f.machine, &f.plan);
        assert!(
            t.contains("LongcatFlashForCausalLM (MoE, 560.7B parameters, 32.2B active; up to 131072 tokens of context)") && t.contains("Plan: none fits"),
            "{t}"
        );
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

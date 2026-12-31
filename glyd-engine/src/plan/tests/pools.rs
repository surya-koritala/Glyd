//! The keys and values a plan reserves against the pools the executor makes: bytes a token, 12-bit pages, compressed rings, a shared pool, the swap area.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// The rows a step's draws see fit the dynamic route's work many times over at 64 users and the largest vocabulary of the dynamic route's families (Gemma 4's 262,144): 64 MiB of the 1.5 GiB the work
/// holds. A server of more users has work for each of them (`dynamic_work_for`), of which its row is a small part too.
#[test]
fn the_draws_rows_are_a_part_of_the_work() {
    let rows = |users: usize| draw_rows_bytes(262_144, users);
    assert_eq!(rows(64), 64 << 20);
    assert!(rows(64) * 16 <= dynamic_work_of(0), "{} of {}", rows(64), dynamic_work_of(0));
    for users in [crate::sched::MAX_USERS, 2 * crate::sched::MAX_USERS] {
        assert!((rows(users) - rows(64)) * 16 <= dynamic_work_for(users, 0) - dynamic_work_for(64, 0), "{users} users");
    }
}

/// A server of more than 64 users is planned with a sequence and work for each: on a GPU that has the room it holds every one asked for, and on a smaller one it is refused in the plan's words, or its
/// plan says how many it holds.
#[test]
fn a_server_of_128_users_is_counted_whole() {
    let q35: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("many-users", "Qwen3.8-27B", &q35["Qwen/Qwen3.8-27B"].to_string());
    let tag = format!("{}:wren", dir.to_str().unwrap());
    for head in [&["--no-draft"][..], &[]] {
        let plan = |machine: &str, users: usize| {
            let users = users.to_string();
            let words = [&["serve", &tag, "--machine", machine, "--context", "4096", "--users", &users], head].concat();
            planned(&args(&words)).map(|p| p.plan.chosen.and_then(|c| c.load))
        };
        let of = |users: usize| plan("h100", users).ok().flatten().unwrap_or_else(|| panic!("no plan of {users} users"));
        let (half, most) = (of(64), of(128));
        assert_eq!([half.users, most.users], [64, 128], "{half:?} {most:?}");
        assert!(most.kv > half.kv && most.gpu_total() <= most.free, "{half:?} {most:?}");
        // (without a draft head, which is left out where so many contexts leave it no room, the engine's work grows with the users)
        assert!(!head.contains(&"--no-draft") || half.work < most.work, "{half:?} {most:?}");
        if let Ok(Some(small)) = plan("rtx4090", crate::sched::MAX_USERS) {
            assert!(small.gpu_total() <= small.free && small.users <= crate::sched::MAX_USERS, "{small:?}");
        }
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// #1081: the dynamic route's work is what the executor took at its peak (`dynamic_work_for`), not a share of the GPU's free memory: on an L4,
/// MiniCPM-V-4.7-1B at penguin held 451,931,420 bytes of it for 4 users of 32,768 tokens, 496,246,044 for 4 of 262,144 and 774,772,204 for 16 of
/// 262,144, the same after its users' prompts at once (an image took the tower's room, which the plan holds apart); the most of any model,
/// 1,423,060,216 for 4 users. Each is within the rule's figure for its users and context. Its plan on the L4's preset for 4 users holds the rule's figure
/// beside its tower's room (1,082,232,320 bytes), where it held 3 GiB less the reserve and a twentieth of the free memory (4,679,267,430 bytes with the room).
#[test]
fn the_dynamic_routes_work_is_the_executors_measured_peak() {
    assert!([0u64, 16 << 30, 80 << 30].iter().all(|&f| dynamic_work_of(f) == dynamic_work_for(1, 0)));
    for (users, ctx, held) in [(4usize, 32768usize, 451_931_420u64), (4, 262_144, 496_246_044), (16, 262_144, 774_772_204), (4, 32768, 1_423_060_216)] {
        assert!(dynamic_work_for(users, ctx) >= held, "{users} users of {ctx}: {} for {held}", dynamic_work_for(users, ctx));
    }
    let (config, table) = recorded_release("MiniCPM-V-4.7-1B");
    let c = mc(&config);
    let room = crate::runtime::describe::describe_config(&c).map_or(0, |d| sizing::tower_room(&d, &c));
    assert_eq!(room, 1_082_232_320);
    let dir = model_dir("minicpm-work", "MiniCPM-V-4.7-1B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let f = fit_report(&args(&["fit", &format!("{}:penguin", dir.display()), "--machine", "l4", "--users", "4"])).unwrap_or_else(|r| panic!("{}", r.what));
    let ctx = f.json["context"].as_u64().unwrap() as usize;
    assert_eq!((f.json["level"].as_str(), f.json["work_bytes"].as_u64()), (Some("penguin"), Some(dynamic_work_for(4, ctx) + room)), "{}", f.text);
    assert!(f.json["work_bytes"].as_u64().unwrap() < 4_679_267_430, "{}", f.text);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// What an engine holds beside its weights and what the plan gave its cache, measured (`/v1/glyd/info`'s `scratch_bytes`, less the copies of the states the plan counts with the cache) after as many replies at
/// once as it has users, against the count a plan is made by (`work_with`, the buffers' own rule `StepRoom`): never more than is counted, and the count no more than half a GiB above it, at a short context
/// and a long one, with tokens guessed by prompt lookup and without. With guesses it holds the room of a round of them too, which a plan counts apart (`dynamic::guess_room`). Of Qwen 3.8 27B at wren on an L40S, and Gemma 4 12B at wren and Granite 4.2 3B on an RTX 4080 SUPER.
#[test]
fn a_steps_buffers_are_counted_as_they_were_measured() {
    let of = |name: &str, text: &str, chunk: usize| {
        let low = sizing::lowered(name, &mc(text), 262_144).unwrap_or_else(|r| panic!("{name}: {}", r.what));
        (crate::dynamic::StepRoom::of(&low, chunk), crate::dynamic::guess_room(&low))
    };
    let qwen = of("Qwen3.8-27B", &recorded_release("Qwen3.8-27B").0, LOSSY_CHUNK);
    let gemma = of("gemma-4-12B-it", &fixture("gemma4_12b_config.json"), LOSSY_CHUNK);
    let granite = of("granite-4.2-3b", &recorded_release("granite-4.2-3b").0, LOSSY_CHUNK);
    for ((steps, room), name, users, ctx, lookup, held) in [
        (&qwen, "Qwen3.8-27B", 16, 8192, true, 902_369_304u64),
        (&qwen, "Qwen3.8-27B", 16, 8192, false, 692_485_384),
        (&qwen, "Qwen3.8-27B", 16, 262_144, true, 1_235_459_592),
        (&qwen, "Qwen3.8-27B", 16, 262_144, false, 878_013_048),
        (&gemma, "gemma-4-12B", 16, 8192, true, 318_114_316),
        (&gemma, "gemma-4-12B", 16, 8192, false, 183_812_492),
        (&gemma, "gemma-4-12B", 4, 131_072, true, 440_624_492),
        (&gemma, "gemma-4-12B", 4, 131_072, false, 260_613_628),
        (&granite, "granite-4.2-3b", 16, 8192, true, 226_741_644),
        (&granite, "granite-4.2-3b", 16, 8192, false, 226_741_644),
        (&granite, "granite-4.2-3b", 4, 131_072, true, 242_795_820),
        (&granite, "granite-4.2-3b", 4, 131_072, false, 233_142_780),
    ] {
        let counted = steps.bytes(users, lookup, ctx, false);
        let all = counted + if lookup { *room } else { 0 };
        assert!((held..held + (512 << 20)).contains(&all), "{name}, {users} users of {ctx} tokens, guesses {lookup}: {all} counted, {held} held");
        // (the plan holds the larger of its path's figure and the count, so a small model's plan stays what it was)
        assert_eq!(work_with(LOSSY_WORK, steps, users, lookup, ctx, false), counted.max(LOSSY_WORK), "{name}");
        // (a server's blocks go to the computer's memory through 176 MiB of the GPU's at most, which none of these runs had)
        assert_eq!(steps.clone().of_server(true).bytes(users, lookup, ctx, false), counted + (176 << 20), "{name}");
        assert_eq!(steps.clone().of_server(false).bytes(users, lookup, ctx, false), counted, "{name}");
    }
}

/// What a prompt's Mamba-2 scan keeps between its launches where a GPU scans the chunks beside one another (`kern::ScanParts`: a head's state before each 128 tokens, 32 KiB, and its sum) is in the plan of
/// such a GPU, on top of the figure its path was measured at: Nemotron 3 Super's 128 heads and a prompt's chunk of 2,048 tokens. None of it on another GPU, where replies are exact, or for a model with no such layers.
#[test]
fn a_prompts_scan_by_chunks_is_in_the_plan() {
    let scan = 16 * 128 * ((32 << 10) + 4);
    let of = |text: &str| crate::dynamic::StepRoom::of(&sizing::lowered("m", &mc(text), 32_768).unwrap_or_else(|r| panic!("{}", r.what)), LOSSY_CHUNK);
    let work = |text: &str, cc: (i32, i32), exact: bool| work_with(LOSSY_WORK, &of(text).on_gpus([cc].into_iter(), exact), 1, false, 4096, false);
    let nemotron = fixture("nemotron_h_config.json");
    let least = work_with(LOSSY_WORK, &of(&nemotron), 1, false, 4096, false);
    assert_eq!(work(&nemotron, (9, 0), false), least + scan);
    for (cc, exact) in [((9, 0), true), ((8, 0), false), ((8, 9), false), ((10, 0), false), ((12, 0), false)] {
        assert_eq!(work(&nemotron, cc, exact), least, "{cc:?} {exact}");
    }
    assert_eq!(of(&fixture("gemma4_12b_config.json")).on_gpus([(9, 0)].into_iter(), false).kept_bytes(), 0);
    let dir = model_dir("scan-parts", "Nemotron-H", &nemotron);
    let planned = |machine: &str, more: &[&str]| {
        let model = format!("{}:wren", dir.display());
        let words = [&["fit", &model, "--machine", machine, "--context", "4096"], more].concat();
        fit_report(&args(&words)).unwrap_or_else(|r| panic!("{}", r.what)).json["work_bytes"].as_u64().unwrap()
    };
    assert_eq!(planned("h100", &[]), planned("h100", &["--exact-replies"]) + scan);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The gated mixes' matrices in plain bf16 as a plan counts them: of 48 layers of four streams of 2,560 values at a rank of 320, two mixes a layer, the last one, which weighs no block, and as many as its draft head has.
/// None of a model without such mixes.
#[test]
fn a_models_mixes_in_bf16_are_counted() {
    let of = |f: &str| crate::dynamic::StepRoom::mixes(&sizing::lowered("m", &mc(&fixture(f)), 32_768).unwrap_or_else(|r| panic!("{}", r.what)));
    assert_eq!(of("qwen4x_config.json"), 99 * 13_189_120 + 13_107_200);
    assert_eq!(of("gemma4_12b_config.json"), 0);
}

/// The planner's keys and values a token (`Shape::kv_full`, `kv_sliding`) against what the executor's pools take a token (each ring's `token_bytes`, bf16), for a random case of each
/// attention kind: plain and sliding attention (Gemma 4's), the gated attention beside recurrent layers (Qwen3.5's layout), latent attention with its indexer's sparse keys
/// (GLM-5.3-Flash's toy case, as glmrandom makes it), compressed entries beside a window and an indexer (DeepSeek-V4's small random case). The same bytes, exactly.
#[cfg(feature = "dev")]
#[test]
fn the_planners_keys_and_values_a_token_are_the_pools() {
    use crate::dynamic::Stage;
    let fixture = |f: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
    let qwen35: serde_json::Value = serde_json::from_str(&fixture("qwen35_tiny_manifest.json")).unwrap();
    let q35 = qwen35["config"].as_str().unwrap().to_string();
    let glm = fixture("glm5_next_toy_config.json");
    // (a manifest's config: the text its `config` holds)
    let fixture_config = |f: &str| serde_json::from_str::<serde_json::Value>(&fixture(f)).unwrap()["config"].as_str().unwrap().to_string();
    let cases: Vec<(&str, String, crate::dynamic::ModelDesc)> = vec![
        ("plain and sliding attention", crate::logits::GEMMA4_RANDOM_CONFIG.to_string(), {
            crate::dynamic::gemma4::describe(&crate::gemma4::ConfigG4::parse(crate::logits::GEMMA4_RANDOM_CONFIG, None, false).unwrap())
        }),
        ("gated attention beside recurrent layers", q35.clone(), {
            let c = crate::qwen35::Config35::parse(&q35, "qwen35", None).unwrap();
            crate::dynamic::qwen35::describe(&c, &Stage::whole(c.layers)).unwrap()
        }),
        ("latent attention and its indexer's keys", glm.clone(), {
            let c = crate::glm::ConfigGlm::parse(&glm, "GLM-5.3-Flash", None).unwrap();
            crate::dynamic::glm::describe(&c, &Stage::whole(c.layers)).unwrap()
        }),
        ("plain attention in layers run twice (looped depth)", fixture_config("nanbeige_tiny_manifest.json"), {
            let text = fixture_config("nanbeige_tiny_manifest.json");
            let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
            crate::dynamic::lower::dense(&kinds, vec![2], 4096).unwrap()
        }),
        ("compressed entries, a window and an indexer", crate::dsv4_ref::SMALL_CONFIG.to_string(), {
            let c = crate::deepseek_v4::ConfigV4::parse(crate::dsv4_ref::SMALL_CONFIG, "random", None).unwrap();
            let vo = crate::dynamic::deepseek_v4::V4Opts::of(crate::weights::Layout::Tiered, 1024);
            let kinds = crate::runtime::describe::describe(&serde_json::from_str(crate::dsv4_ref::SMALL_CONFIG).unwrap()).unwrap();
            crate::dynamic::lower::deepseek_v4(&kinds, vec![1], 1 << 20, &Stage::whole(c.layers), &vo).unwrap()
        }),
    ];
    let mut bad = Vec::new();
    for (kind, text, d) in &cases {
        let sh = Shape::from_config(text).unwrap();
        let full: usize = d.rings.iter().filter(|r| r.window == 0).map(|r| r.token_bytes()).sum();
        let sliding: usize = d.rings.iter().filter(|r| r.window > 0).map(|r| r.token_bytes()).sum();
        eprintln!("{kind}: the pools {full} + {sliding} (sliding) bytes a token, the planner {} + {}", sh.kv_full, sh.kv_sliding);
        if (sh.kv_full, sh.kv_sliding) != (full as f64, sliding as f64) {
            bad.push(format!("{kind}: the pools {full} + {sliding}, the planner {} + {}", sh.kv_full, sh.kv_sliding));
        }
        // (in 12-bit pages: each ring the pages take (kv12::shapes) at the planner's bytes a token there, which kv12check holds to the pages' own; the others as bf16)
        let taken: Vec<Option<crate::dynamic::kv12::KvShape>> = (0..d.rings.len()).map(|r| crate::dynamic::kv12::pages_shape(d, r)).collect();
        let bytes = |i: usize| taken[i].as_ref().map_or(d.rings[i].token_bytes(), |k| sizing::kv12_token_bytes(k.heads, k.channels, k.one) as usize);
        let full12: usize = (0..d.rings.len()).filter(|&i| d.rings[i].window == 0).map(bytes).sum();
        let sliding12: usize = (0..d.rings.len()).filter(|&i| d.rings[i].window > 0).map(bytes).sum();
        eprintln!("{kind}: in 12-bit pages the pools {full12} + {sliding12}, the planner {} + {}", sh.kv12_full, sh.kv12_sliding);
        if (sh.kv12_full, sh.kv12_sliding) != (full12 as f64, sliding12 as f64) {
            bad.push(format!("{kind}: in 12-bit pages the pools {full12} + {sliding12}, the planner {} + {}", sh.kv12_full, sh.kv12_sliding));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// The rings of each family whose description the 12-bit pages take, as the planner reads them from the config and as the executor's pools take them
/// (`kv12::pages_shape`): a random case of Gemma 4 (sliding rings of 256 channels, K = V global ones of 512) and the gemma-4-12B release's config, the Qwen3.5
/// layout's gated attention (and its wide case), the plain dense kind, Kimi-K3's and GLM-5.3-Flash's latents: (heads, channels, one stream, window) each.
#[cfg(feature = "dev")]
fn twelve_bit_cases() -> Vec<(&'static str, String, Vec<(usize, usize, bool, usize)>)> {
    use crate::dynamic::Stage;
    let manifest = |f: &str| -> String {
        let v: serde_json::Value = serde_json::from_str(&fixture(f)).unwrap();
        v["config"].as_str().map(String::from).unwrap_or_else(|| v["config"].to_string())
    };
    let rings = |d: &crate::dynamic::ModelDesc| -> Vec<(usize, usize, bool, usize)> {
        let mut v: Vec<_> =
            (0..d.rings.len()).filter_map(|r| crate::dynamic::kv12::pages_shape(d, r)).map(|s| (s.heads, s.channels, s.one, s.window)).collect();
        v.sort_unstable();
        v
    };
    let gemma = |text: &str| rings(&crate::dynamic::gemma4::describe(&crate::gemma4::ConfigG4::parse(text, None, false).unwrap()));
    let q35 = |text: &str| {
        let c = crate::qwen35::Config35::parse(text, "qwen35", None).unwrap();
        rings(&crate::dynamic::qwen35::describe(&c, &Stage::whole(c.layers)).unwrap())
    };
    let dense = |text: &str| {
        let dir = std::env::temp_dir().join(format!("glyd-plan-twelve-dense-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), text).unwrap();
        let d = crate::dynamic::dense::lowered(&dir).unwrap_or_else(|e| panic!("{}", e.msg));
        let _ = std::fs::remove_dir_all(&dir);
        rings(&d)
    };
    let kimi: serde_json::Value = serde_json::from_str(&fixture("headers/Kimi-K3.json")).unwrap();
    let kimi = kimi["config"].as_str().unwrap().to_string();
    let kc = crate::kimi::ConfigKimi::parse(&kimi, "Kimi-K3", None).unwrap();
    let kd = crate::dynamic::kimi::describe(&kc, &Stage::whole(kc.layers), &vec![(true, true); kc.layers], false).unwrap();
    let glm = fixture("glm5_next_toy_config.json");
    let gc = crate::glm::ConfigGlm::parse(&glm, "GLM-5.3-Flash", None).unwrap();
    let gd = crate::dynamic::glm::describe(&gc, &Stage::whole(gc.layers)).unwrap();
    // (GLM-5.3's full-size layout, its random case's config: the latent attention on every layer, its indexer's ring bf16)
    let dsa = fixture("glm_moe_dsa_toy_config.json");
    let dk = crate::runtime::describe::describe(&serde_json::from_str(&dsa).unwrap()).unwrap();
    let dd = crate::dynamic::lower::latent_moe(&dk, Vec::new(), 4096, &Stage::whole(dk.desc.blocks.len() / 2)).unwrap_or_else(|e| panic!("{}", e.msg));
    let (g4, g12, q, qw, dn) = (
        crate::logits::GEMMA4_RANDOM_CONFIG.to_string(),
        fixture("gemma4_12b_config.json"),
        manifest("qwen35_tiny_manifest.json"),
        manifest("qwen35_wide_tiny_manifest.json"),
        manifest("dense_tiny_manifest.json"),
    );
    vec![
        ("gemma4 (random)", g4.clone(), gemma(&g4)),
        ("gemma-4-12B", g12.clone(), gemma(&g12)),
        ("qwen35 (random)", q.clone(), q35(&q)),
        ("qwen35-wide (random)", qw.clone(), q35(&qw)),
        ("dense (random)", dn.clone(), dense(&dn)),
        ("Kimi-K3", kimi, rings(&kd)),
        ("glm (random)", glm, rings(&gd)),
        ("glm-dsa (random)", dsa, rings(&dd)),
    ]
}

/// The planner's 12-bit rings from a config hold the executor's pools' (`twelve_bit_cases`), every family whose description the pages take, each at the pool's
/// bytes a token and once-only bytes (`kv12::token_bytes`, `kv12::once_bytes`, the pool's own functions): the load plans of the families whose runs put their
/// keys and values in the pages (Gemma 4's `ConfigG4::rings12`, the plain dense kind's `sizing::dense_rings`) are the pools' rings exactly; the general plan's
/// (`Shape::kv12_rings`) every pool ring at least (Kimi-K3's config names its delta-attention layers in its own key, which the general plan does not read: it
/// counts every layer a latent attention, more bytes and never fewer).
#[cfg(feature = "dev")]
#[test]
fn the_planners_twelve_bit_rings_are_the_pools() {
    let tuples = |v: &[crate::dynamic::kv12::KvShape]| {
        let mut t: Vec<_> = v.iter().map(|s| (s.heads, s.channels, s.one, s.window)).collect();
        t.sort_unstable();
        t
    };
    let cases = twelve_bit_cases();
    for (name, text, pools) in &cases {
        assert!(!pools.is_empty(), "{name}: no ring in 12-bit pages");
        let mut planned = tuples(&Shape::from_config(text).unwrap().kv12_rings);
        eprintln!("{name}: {} rings in 12-bit pages, the general plan counts {}", pools.len(), planned.len());
        for r in pools {
            let at = planned.iter().position(|x| x == r).unwrap_or_else(|| panic!("{name}: the general plan does not count a ring {r:?}"));
            planned.remove(at);
        }
        if name.contains("gemma") {
            assert_eq!(&tuples(&crate::gemma4::ConfigG4::parse(text, None, false).unwrap().rings12()), pools, "{name}: Gemma 4's load plan's rings");
        }
        if name.starts_with("dense") {
            assert_eq!(
                &tuples(&sizing::dense_rings(&crate::weights::Config::parse(text, "c", None).unwrap(), true)),
                pools,
                "{name}: the dense load plan's rings"
            );
        }
    }
    assert_eq!(cases.len(), 8);
}

/// The rule (R4b, #332): a plan never promises more tokens than the pool it sizes holds, in bf16 pages and in 12-bit pages. Gemma 4's load plan (the random case's
/// config and gemma-4-12B's: sliding rings of 256, K = V global ones of 512) and the plain dense kind's (the random case's config and the 36-layer shape), for one user
/// and eight, served, on GPUs whose memory binds the context: a pool made by the executor's rule (`Dyn::page` of a plan's bytes: what the 12-bit pages spend once
/// and each group's block 0 off the top, then `rows::pool_blocks` over each group's bytes a token, every sliding group a window and a chunk a sequence) from the
/// plan's keys and values holds one sequence's planned context (the plan's users share the pool: `fewer`), and the plan's reserve over the executor's
/// (`Dyn::page`'s 512 MiB) holds the block tables.
#[cfg(feature = "dev")]
#[test]
fn a_plan_never_promises_more_tokens_than_its_pool_holds() {
    use crate::dynamic::kv12;
    let gib = 1u64 << 30;
    // (the pool of a plan: groups (bytes a token, its sliding window or 0) of 12-bit rings where `twelve`, else bf16; what the pages spend once; one sequence's context
    // held, every group)
    let pool_holds = |p: &LoadPlan, groups: &[(u64, usize)], rings: &[kv12::KvShape], zero: u64| -> bool {
        // (the loader's budget: the plan's bytes less what the 12-bit pages spend once and each group's block 0, `rows::SeqRoom::pool_budget`)
        let (once, chunk) = (kv12::once_bytes(rings, p.context, p.chunk) + zero, p.chunk);
        let per: Vec<usize> = groups.iter().map(|g| g.0 as usize).collect();
        let keep: Vec<Option<usize>> = groups.iter().map(|g| (g.1 > 0).then_some(g.1 + chunk)).collect();
        let covers = vec![16; groups.len()];
        let most: Vec<usize> = keep.iter().map(|&k| p.users * crate::dynamic::seq_blocks(k, p.context, 16)).collect();
        let tables = (p.users * groups.len() * p.context.div_ceil(16) * 4) as u64;
        let budget = p.kv.saturating_sub(once);
        let least: Vec<usize> = keep.iter().map(|&k| crate::dynamic::seq_blocks(k, p.context, 16)).collect();
        let blocks = crate::dynamic::pool_blocks(budget, &per, &covers, &keep, &most, &least);
        tables <= reserve_of(0) - (512 << 20)
            && blocks.iter().zip(&keep).all(|(&b, k)| match k {
                Some(k) => b >= crate::dynamic::seq_blocks(Some(*k), p.context, 16),
                None => b * 16 >= p.context,
            })
    };
    let mut checked: Vec<(u32, bool, usize)> = Vec::new();
    for text in [crate::logits::GEMMA4_RANDOM_CONFIG.to_string(), fixture("gemma4_12b_config.json")] {
        let cfg = crate::gemma4::ConfigG4::parse(&text, None, false).unwrap();
        for (twelve, users) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
            for room in [2u64 << 20, 8 << 20, 32 << 20, 64 << 20, 256 << 20, gib, 6 * gib, 16 * gib] {
                let lv = sizing::level_of(&args(&["run", "g"]), "g", "g", crate::weights::Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap();
                let n = sizing::LevelOf { weights: 0, bf16: 0, ..lv }.needs(crate::weights::Layout::Tiered, users, twelve, true, 0);
                let free = reserve_of(0) + LOSSY_WORK + room;
                let Ok(p) = sizing::one_gpu(&n, free, None, "g") else { continue };
                let bytes = |k: crate::gemma4::KindG4| {
                    let (d, nk, _) = cfg.attn_of(k);
                    let s = kv12::ring_shape(nk, d, cfg.heads, 0, false).filter(|_| twelve);
                    s.map_or((nk * d * 4) as u64, |s| kv12::token_bytes(s.heads, s.channels, s.one))
                };
                let count = |k: crate::gemma4::KindG4| cfg.kinds.iter().filter(|&&x| x == k).count() as u64;
                let groups = [
                    (count(crate::gemma4::KindG4::Sliding) * bytes(crate::gemma4::KindG4::Sliding), cfg.window),
                    (count(crate::gemma4::KindG4::Global) * bytes(crate::gemma4::KindG4::Global), 0),
                ];
                let rings = if twelve { cfg.rings12() } else { Vec::new() };
                assert!(
                    pool_holds(&p, &groups, &rings, sizing::block_zero(&cfg.group_token_bytes())),
                    "Gemma 4 ({} layers), {} pages, {users} users, {room} bytes: {p:?}",
                    cfg.layers,
                    if twelve { "12-bit" } else { "bf16" }
                );
                checked.push((cfg.layers as u32, twelve, users));
            }
        }
    }
    let dense_case: serde_json::Value = serde_json::from_str(&fixture("dense_tiny_manifest.json")).unwrap();
    for text in [dense_case["config"].as_str().map(String::from).unwrap_or_else(|| dense_case["config"].to_string()), DENSE_36L.to_string()] {
        let cfg = crate::weights::Config::parse(&text, "c", None).unwrap_or_else(|e| panic!("{}", e.msg));
        for (twelve, users) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
            for room in [2u64 << 20, 8 << 20, 32 << 20, 64 << 20, 256 << 20, gib, 6 * gib, 16 * gib] {
                let n = sizing::dense_needs(&cfg, "dense", crate::weights::Layout::Tiered, users, false, twelve, true, (sizing::CTX_WANT, true));
                let free = n.weights + reserve_of(0) + n.chunks.last().unwrap().1 + room;
                let Ok(p) = sizing::one_gpu(&n, free, None, "g") else { continue };
                let groups = [(sizing::kv_per_token(&cfg, twelve), 0)];
                assert!(
                    pool_holds(&p, &groups, &sizing::dense_rings(&cfg, twelve), sizing::block_zero(&[sizing::kv_per_token(&cfg, false)])),
                    "dense ({} layers), {} pages, {users} users, {room} bytes: {p:?}",
                    cfg.layers,
                    if twelve { "12-bit" } else { "bf16" }
                );
                checked.push((1000 + cfg.layers as u32, twelve, users));
            }
        }
    }
    checked.dedup();
    // (every config, page format and user count: some plan of each checked)
    assert_eq!(checked.len(), 16, "{checked:?}");
}

/// Both formats of the keys and values are lossless, so a plan takes the 12-bit pages GLYD_KV=lossless asks for only where they reserve no more than bf16
/// (`sizing::one_gpu_pages`). One user at gemma-4-12B's whole context (262,144 tokens) reserves more in them than in bf16 (their worst case beside the tokens:
/// a raw slab for every page of the sequence and the rows a pass unpacks): on an L4 and an RTX 4080 SUPER the plan is bf16's, its level bf16's (penguin on
/// the L4, as the plan was before that worst case was counted; linnet on the 4080 SUPER, where the 12-bit pages were planned at kestrel in fewer bytes than
/// their pools take). Eight users share the worst case: on the L4 the 12-bit pages plan more tokens each than bf16, at the same level. The plan says which.
#[test]
fn the_twelve_bit_pages_are_planned_only_where_they_reserve_no_more_than_bf16() {
    let text = fixture("gemma4_12b_config.json");
    let cfg = crate::gemma4::ConfigG4::parse(&text, None, false).unwrap();
    let (w, bf16) = cfg.weight_bytes(crate::weights::Layout::Tiered);
    let kv = |twelve: bool, users: usize, ctx: usize| {
        let lv = sizing::level_of(&args(&["run", "g"]), "g", "g", crate::weights::Layout::Tiered, &mc(&text), None, None, Some(ctx)).unwrap();
        assert_eq!((lv.weights, lv.bf16), (w, bf16));
        lv.needs(crate::weights::Layout::Tiered, users, twelve, true, 0).kv(users as u64, ctx)
    };
    assert!(kv(true, 1, 262_144) > kv(false, 1, 262_144) && kv(true, 8, 19_680) < kv(false, 8, 19_680));
    let dir = model_dir("kvformat", "gemma-4-12B", &text);
    let m = dir.to_str().unwrap();
    let plan = |lossless: bool, words: &[&str]| -> LoadPlan {
        sizing::asking_lossless(lossless, || planned(&args(words))).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
    };
    for (preset, level) in [("l4", "penguin"), ("rtx4080s", "linnet")] {
        let words = ["serve", m, "--machine", preset, "--users", "1", "--no-draft", "--context", "262144"];
        let (b, t) = (plan(false, &words), plan(true, &words));
        assert_eq!(t, b, "{preset}: one user at the whole context is planned as in bf16");
        assert_eq!((t.level, t.context, t.kv_format()), (level, 262_144, "bf16"), "{preset}");
        assert!(t.json(m).contains(r#""kv_format":"bf16""#) && t.text().contains("keys and values in bf16"), "{}", t.text());
    }
    let words = ["serve", m, "--machine", "l4", "--users", "8", "--no-draft"];
    let (b, t) = (plan(false, &words), plan(true, &words));
    assert!(t.kv12 && !b.kv12 && t.level == b.level && t.context > b.context, "bf16 {b:?}, 12-bit {t:?}");
    assert!(t.json(m).contains(r#""kv_format":"12-bit""#) && t.text().contains("keys and values in 12-bit pages"), "{}", t.text());
}

/// `--kv lossless` asks for what GLYD_KV=lossless does, `--kv bf16` goes over the variable, the variable's older words are bf16, and another word is refused; the plan
/// says why it stays bf16's, and its command names the flag where it has the pages.
#[test]
fn the_kv_flag_is_the_variable_and_the_plan_says_why_not() {
    let text = fixture("gemma4_12b_config.json");
    let dir = model_dir("kvflag", "gemma-4-12B", &text);
    let m = dir.to_str().unwrap();
    let words = |users: &'static str, kv: &[&'static str]| -> crate::args::Args {
        args(&[&["fit", m, "--machine", "l4", "--no-draft", "--users", users][..], kv].concat())
    };
    let twelve = |variable: bool, kv: &[&'static str]| -> bool {
        sizing::asking_lossless(variable, || planned(&words("8", kv))).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan").kv12
    };
    assert!(twelve(true, &[]) && twelve(false, &["--kv", "lossless"]) && !twelve(true, &["--kv", "bf16"]) && !twelve(false, &[]));
    assert!(!twelve(false, &["--kv", "off"]) && !twelve(false, &["--kv", "auto"]));
    let e = planned(&words("8", &["--kv", "12"])).err().unwrap();
    assert!(e.what.contains("--kv 12") && e.fix.contains("lossless"), "{} {}", e.what, e.fix);
    let said = |a: &crate::args::Args| -> serde_json::Value { fit_report(a).unwrap().json };
    let v = said(&words("8", &["--kv", "lossless"]));
    assert_eq!((&v["kv_format"], &v["kv_lossless"]["taken"], &v["kv_lossless"]["why"]), (&"12-bit".into(), &true.into(), &serde_json::Value::Null));
    assert!(v["launch"]["serve"].as_str().unwrap().contains(" --kv lossless") && v["launch"]["helm"].as_str().unwrap().contains(r#""--kv","lossless""#), "{v}");
    let v = said(&words("1", &["--kv", "lossless", "--context", "32768"]));
    let why = v["kv_lossless"]["why"].as_str().unwrap();
    assert_eq!((&v["kv_format"], why), (&"bf16".into(), "with a chat length of 32,768 tokens and one request at a time it saves no memory"));
    assert!(said(&words("8", &[]))["kv_lossless"].is_null() && !said(&words("8", &[]))["launch"]["serve"].as_str().unwrap().contains("--kv"));
}

/// A check that runs the 12-bit pages where a server's plan is bf16's asks for the plan made for them (`sizing::twelve_always`): one user at 32,768 tokens of
/// gemma-4-12B on an L4 is planned in bf16 for a server (the pages' worst case beside the tokens reserves more), and in 12-bit pages of more bytes for the
/// check, which the loader's pools then take. Without the pages asked for (no GLYD_KV=lossless) the plan stays bf16's.
#[test]
fn a_check_asks_for_the_twelve_bit_plan_where_a_servers_is_bf16() {
    let text = fixture("gemma4_12b_config.json");
    let dir = model_dir("kvalways", "gemma-4-12B", &text);
    let m = dir.to_str().unwrap();
    let words = ["serve", m, "--machine", "l4", "--users", "1", "--no-draft", "--context", "32768"];
    let plan = |lossless: bool, always: bool| -> LoadPlan {
        sizing::always_twelve(always, || sizing::asking_lossless(lossless, || planned(&args(&words))))
            .unwrap()
            .plan
            .chosen
            .and_then(|c| c.load)
            .expect("a plan")
    };
    let (server, check, plain) = (plan(true, false), plan(true, true), plan(false, true));
    assert_eq!((server.kv_format(), server.context), ("bf16", 32_768), "{server:?}");
    assert_eq!((check.kv_format(), check.context, check.level), ("12-bit", 32_768, server.level), "{check:?}");
    assert!(check.kv > server.kv, "the 12-bit pages of one user reserve more: {} against {}", check.kv, server.kv);
    assert_eq!(plain, plan(false, false), "no pages asked for: bf16's plan whatever the check's switch");
    assert_eq!(plain.kv_format(), "bf16");
}

/// The swap area (R4d) is twice the GPU cache it backs, no more than the computer has free less its margin (what the expert store's host tier pinned is not free), and none
/// where that margin is all there is.
/// #247: the service plans a model before its load for the room its idle models would leave (`service::PLAN_ROOM`): the GPU with the most free is planned
/// with that much, never past its memory in all nor below what is free; the others as they are.
#[test]
fn a_plan_before_a_service_load_is_made_for_the_room_said() {
    let gib = 1u64 << 30;
    let mut d = vec![gpu("a", Vendor::Nvidia, (8, 9), 24.0, 2.0, 13000), gpu("b", Vendor::Nvidia, (8, 9), 24.0, 6.0, 13000)];
    with_room(&mut d, Some(20 * gib));
    assert_eq!((d[0].free, d[1].free), (2 * gib, 20 * gib));
    with_room(&mut d, Some(40 * gib));
    assert_eq!(d[1].free, 24 * gib, "no more than the GPU has");
    with_room(&mut d, Some(gib));
    assert_eq!(d[1].free, 24 * gib, "no less than is free");
    let mut e = vec![gpu("c", Vendor::Nvidia, (8, 9), 16.0, 3.0, 13000)];
    with_room(&mut e, None);
    assert_eq!(e[0].free, 3 * gib);
}

#[test]
fn the_swap_area_is_twice_the_cache_within_what_the_host_left() {
    let gib = 1u64 << 30;
    assert_eq!(swap_area(4 * gib, Some(64 * gib)), 8 * gib);
    assert_eq!(swap_area(4 * gib, Some(10 * gib)), 4 * gib, "10 GiB free, 6 kept");
    // (32 GiB free before 20 GiB of experts were pinned: 12 left, 6 kept)
    assert_eq!(swap_area(8 * gib, Some(12 * gib)), 6 * gib);
    assert_eq!(swap_area(4 * gib, Some(5 * gib)), 0);
    assert_eq!(swap_area(3 * gib, None), 6 * gib);
    // #569: the host tier of KV pages: what is asked, else 8 GiB, within what is free less the margin and the swap area (the experts' share spent already)
    assert_eq!(kv_host_tier(None, Some(64 * gib), 8 * gib), KV_HOST_DEFAULT);
    assert_eq!(kv_host_tier(Some(40 * gib), Some(64 * gib), 8 * gib), 40 * gib);
    assert_eq!(kv_host_tier(Some(60 * gib), Some(64 * gib), 8 * gib), 50 * gib, "64 free, 6 kept, 8 for the swap area");
    assert_eq!((kv_host_tier(Some(0), Some(64 * gib), 0), kv_host_tier(None, Some(5 * gib), 0), kv_host_tier(Some(gib), None, 0)), (0, 0, gib));
    // what `fit` counts of it where --kv-host-memory asks: with no weights in the computer's memory, the ask within what is free less the margin; the line says so
    assert_eq!(kv_host_of(8 * gib, 64 * gib, None), (8 * gib, 8 * gib));
    assert_eq!(kv_host_of(80 * gib, 64 * gib, None), (58 * gib, 58 * gib));
    let t = kv_host_text(80 * gib, 58 * gib, 58 * gib, 64 * gib);
    assert!(t.contains("58.0 GiB of the 80.0 GiB asked") && t.ends_with("58.0 GiB of it in all with the plan's weights there, of 64.0 GiB free."), "{t}");
    assert!(!kv_host_text(8 * gib, 8 * gib, 8 * gib, 64 * gib).contains("asked"));
}

/// A plan whose users share pools of blocks holds at most what the GPU has left for them (at least one's context): on an A10 (23 GB) a dense model of 8B parameters served to 8 at
/// 16,384 tokens was planned at 31,867 MiB, eight full contexts, where the server took 21,889. And its decode reads penguin's weights in the layout it loads
/// (the 12-bit one off Ada: 11.10 GB measured on the A10 and the A100, where the level's tiered 10.75 bits counted 10.17), at that layout's share.
#[test]
fn a_shared_pool_is_planned_within_the_gpu() {
    let dir = model_dir("pool", "dense-36l", DENSE_36L);
    let m = dir.to_str().unwrap();
    for machine in ["l4", "rtx4090", "a6000"] {
        let p = planned(&args(&["serve", m, "--users", "8", "--ctx", "16384", "--machine", machine])).unwrap().plan.chosen.and_then(|c| c.load).unwrap();
        let one = p.kv / 8;
        assert!(p.gpu_total() <= p.free && p.users == 8 && p.context == 16384, "{machine}: {}", p.text());
        assert!(p.kv >= 16384 * crate::plan::sizing::kv_per_token(&crate::weights::Config::parse(DENSE_36L, "c", None).unwrap(), false) && one > 0);
    }
    let sh = Shape::from_config(DENSE_36L).unwrap();
    let m = Machine::preset("a6000").unwrap();
    let mut lp = one_gpu_plan(Kind::Qwen3, "penguin");
    lp.layout = crate::weights::Layout::Twelve;
    let f = features(&sh, &m, 0, &lp, 1088.0, 1);
    assert_eq!((f["lossless"].as_bool(), f["twelve"].as_bool()), (Some(true), Some(true)));
    let (w12, _) = reads_of(&sh, 12.04, 12.04, 1088.0, 1.0);
    assert_eq!(f["weight_bytes"].as_f64(), Some(w12));
    lp.layout = crate::weights::Layout::Tiered;
    assert_eq!(features(&sh, &m, 0, &lp, 1088.0, 1)["twelve"].as_bool(), Some(false));
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A served lossy level's pools hold the context its plan gives where a ring is compressed (Qwen4's indexer: an entry every 4 tokens). The executor's
/// rule (`Dyn::page`: the plan's bytes less the sequence's states and each group's block 0, then `rows::pool_blocks` over each group's bytes a token)
/// holds one sequence's whole context in every group from the plan's keys and values. A group's block 0 is 16 of its rows, a compressed ring's row an
/// entry: the plan had counted it at a token's bytes, 30,720 bytes short, and `serve` of the release stopped at its pools a block short of the context.
#[test]
fn a_served_lossy_levels_pools_hold_a_compressed_rings_context() {
    let (config, _) = recorded_release("Qwen4-35B-A3B");
    let c = mc(&config);
    for (layout, ctx) in [(crate::weights::Layout::Int6, 8192usize), (crate::weights::Layout::Int4, 32768)] {
        let at = ctx.to_string();
        let a = args(&["serve", "Qwen/Qwen4-35B-A3B", "--context", &at, "--users", "1"]);
        let lv = sizing::level_of(&a, "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", layout, &c, None, None, Some(ctx)).unwrap_or_else(|r| panic!("{}", r.what));
        let kv = lv.needs(layout, 1, false, true, 0).kv(1, ctx);
        // (the sequence's rings and states as the loader lowers the model for the context: `qwen4x::stage_held`)
        let low = crate::dynamic::split::lowered_of(&c, ctx + lv.chunk + 16).unwrap();
        assert!(low.rings.iter().any(|r| r.ratio > 1) && low.rings.iter().all(|r| r.window == 0), "{:?}", low.rings);
        let sr = crate::dynamic::SeqRoom::of(&low, ctx, lv.chunk);
        let keep = vec![None; sr.per.len()];
        let blocks = crate::dynamic::pool_blocks(sr.pool_budget(1, kv, 0), &sr.per, &sr.covers, &keep, &sr.least, &sr.least);
        for (g, &b) in blocks.iter().enumerate() {
            assert!(b >= ctx.div_ceil(sr.covers[g]), "{layout:?} at {ctx}: group {g} ({} tokens a block) holds {b} blocks of {blocks:?}", sr.covers[g]);
        }
    }
}

/// A model with sliding and full layers at a context that lies inside a window and a prompt's part, and at longer ones: the pools made of the bytes a plan counts for its sequences hold
/// one sequence's window or context in every group, for one user and for more that share one context.
#[test]
fn a_served_plans_pools_hold_a_context_inside_a_sliding_window() {
    let case: serde_json::Value = serde_json::from_str(&fixture("mellum_tiny_manifest.json")).unwrap();
    let c = mc(&case["config"].as_str().map(String::from).unwrap_or_else(|| case["config"].to_string()));
    let mut inside = 0;
    for layout in [crate::weights::Layout::Tiered, crate::weights::Layout::Int4] {
        for (users, ctx) in [1usize, 2, 4].into_iter().flat_map(|u| [256usize, 512, 1024, 2048, 4096, 8192].map(|c| (u, c))) {
            let a = args(&["serve", "m", "--context", &ctx.to_string(), "--users", &users.to_string()]);
            let lv = sizing::level_of(&a, "m", "m", layout, &c, None, None, Some(ctx)).unwrap_or_else(|r| panic!("{}", r.what));
            let kv = lv.needs(layout, users, false, true, 0).kv_shared(users as u64, ctx);
            let low = crate::dynamic::split::lowered_of(&c, ctx + lv.chunk + 16).unwrap();
            let windows: Vec<usize> = low.rings.iter().map(|r| r.window).collect();
            assert!(windows.contains(&0) && windows.iter().any(|&w| w > 0), "{windows:?}");
            let sr = crate::dynamic::SeqRoom::of(&low, ctx, lv.chunk);
            let most: Vec<usize> = sr.least.iter().map(|l| l * users).collect();
            let blocks = crate::dynamic::pool_blocks(sr.pool_budget(users, kv, 0), &sr.per, &sr.covers, &sr.keep, &most, &sr.least);
            let need: Vec<usize> = (0..blocks.len()).map(|g| if sr.keep[g].is_some() { sr.least[g] } else { ctx.div_ceil(sr.covers[g]) }).collect();
            assert!(
                blocks.iter().zip(&need).all(|(b, n)| b >= n),
                "{layout:?}, {users} users of {ctx}: the pools hold {blocks:?} blocks, a sequence takes {need:?}"
            );
            inside += (ctx < lv.chunk) as usize;
        }
    }
    assert!(inside > 0);
}

/// The pools a served plan's keys, values and states make by the executor's rule (src/dynamic/rows.rs `page`: the plan's bytes less every user's states and
/// their copies, `SeqRoom::pool_budget`, then `rows::pool_blocks`), as the loader lowers the model for the context (`qwen4x::stage_held`): whether they hold
/// one sequence's `ctx` tokens in every group. None where a ring has a window of its own (the case below has none).
fn pools_hold(
    lows: &mut std::collections::HashMap<usize, crate::dynamic::ModelDesc>,
    c: &ModelConfig,
    users: usize,
    kv: u64,
    ctx: usize,
    chunk: usize,
) -> Option<bool> {
    let low = lows.entry(ctx + chunk + 16).or_insert_with(|| crate::dynamic::split::lowered_of(c, ctx + chunk + 16).unwrap());
    if low.rings.iter().any(|r| r.window > 0) {
        return None;
    }
    let sr = crate::dynamic::SeqRoom::of(low, ctx, chunk);
    let keep = vec![None; sr.per.len()];
    let most: Vec<usize> = sr.least.iter().map(|l| l * users).collect();
    let blocks = crate::dynamic::pool_blocks(sr.pool_budget(users, kv, 0), &sr.per, &sr.covers, &keep, &most, &sr.least);
    Some(blocks.iter().zip(&sr.covers).all(|(&b, &c)| b >= ctx.div_ceil(c)))
}

/// The same promise on the dynamic route (`size_dynamic`), which a lossless release takes: Qwen4's release for a server whose GPU has the weights and not every user's whole context.
/// Where its users did not fit, one was planned as a run holds it, without the copies of its states that a server makes, and `serve` refused after the load (a file of the family on an L4 at 32,768 tokens, 2026-12-30).
#[test]
fn the_dynamic_routes_pools_hold_the_context_of_the_users_it_plans() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let c = mc(&config);
    let mut lows = std::collections::HashMap::new();
    let (mut held, mut fewer, mut without, mut less) = (0, 0, 0, 0);
    for users in ["1", "4"] {
        for context in ["16384", "32768"] {
            let a = args(&["serve", "Qwen/Qwen4-35B-A3B", "--users", users, "--context", context]);
            for free in ((40u64 << 30)..(80 << 30)).step_by(128 << 20) {
                let gpu = Target { total: free, free, ..super::packs::free_gpu(0, 80, 200 << 30) };
                let plan = sizing::size_dynamic(&a, "Qwen4-35B-A3B", &table, None, &c, "Qwen4", &[gpu], Some(200 << 30), &|_| false);
                // (one whose experts are the computer's is no matter of these pools)
                let Some(p) = plan.ok().filter(|p| p.spread.as_ref().is_some_and(|s| s.host_bytes == 0)) else {
                    without += 1;
                    continue;
                };
                let what = format!("{users} users, {context} tokens, {free} bytes free: {}", p.text());
                assert_eq!(p.context.to_string(), context, "{what}");
                assert!(pools_hold(&mut lows, &c, p.users, p.kv, p.context, p.chunk).expect("no window"), "{what}");
                held += 1;
                fewer += usize::from(p.users.to_string() != users);
                // (a context comes before the copies of states that save reading a prompt again: fewer of them only where all leave no user a whole one)
                let sr = crate::dynamic::SeqRoom::of(&lows[&(p.context + p.chunk + 16)], p.context, p.chunk);
                let (copies, most) = (sr.copies(p.users, p.kv), sr.copies(1, u64::MAX));
                assert!(copies == most || copies < most && p.users == 1 && p.kv < sr.least_bytes(1), "{what}: {copies} copies of {most}");
                less += usize::from(copies < most);
            }
        }
    }
    assert!(held > 20 && fewer > 0 && without > 20 && less > 0, "{held} plans, {fewer} of them of fewer users, {less} with fewer copies, {without} without");
}

/// #1076: a server's users share pools of one context (`Needs::fewer`), and the engine holds every user's states beside them. Qwen4's release on an L4
/// (23,511,367,680 bytes free) at wren, every expert on the GPU, for 4 users at 4,096 tokens was planned at one user's states and a context, 1,049.6 MiB:
/// less the four users' states its pools held 178 of a context's 256 blocks, and `serve` refused after an 11-minute load. The one-GPU rule's least is
/// now every user's states and one context (`Needs::kv_shared`): at every level from the L4's free memory to a 24 GB card's, for 1 to 8 users, at the
/// context asked or the one the plan takes, a plan's pools hold its context by the executor's rule, or the rule refuses it (`Short`) before any load.
/// `fit` on the L4's preset plans 4 users at 4,096 tokens and refuses 8, saying the users.
#[test]
fn a_served_plans_pools_hold_a_context_beside_every_users_states() {
    use crate::weights::Layout;
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let c = mc(&config);
    let mut lows = std::collections::HashMap::new();
    let (mut held, mut short) = (0, 0);
    for layout in [Layout::Int6, Layout::Int5, Layout::Int4] {
        for users in [1usize, 2, 4, 8] {
            for asked in [None, Some(4096usize), Some(8192)] {
                let (u, at) = (users.to_string(), asked.map(|x| x.to_string()));
                let mut words = vec!["serve", "Qwen/Qwen4-35B-A3B", "--users", &u];
                if let Some(x) = &at {
                    words.extend(["--context", x]);
                }
                let a = args(&words);
                let lv = sizing::level_of(&a, "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", layout, &c, None, None, asked).unwrap_or_else(|r| panic!("{}", r.what));
                let n = lv.needs(layout, users, false, true, 0);
                // (the GPU's free memory from what holds the weights and the work alone to a 24 GB card's, in steps of 32 MiB)
                let floor = n.weights + n.chunks[0].1 + reserve_of(0);
                for free in (floor..(24u64 << 30)).step_by(32 << 20).chain([23_511_367_680]) {
                    let what = format!("{layout:?}, {users} users, context {asked:?}, {free} bytes free");
                    match sizing::one_gpu(&n, free, asked, "g") {
                        Ok(p) => {
                            assert!(pools_hold(&mut lows, &c, p.users, p.kv, p.context, p.chunk).expect("no window"), "{what}: {p:?}");
                            assert!(p.gpu_total() <= free, "{what}: {p:?}");
                            held += 1;
                        }
                        Err(s) => {
                            // (refused: what it needs is more than the GPU has)
                            assert!(s.need > free, "{what}: {s:?}");
                            short += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(held > 100 && short > 100, "{held} plans, {short} refused");
    // (the issue's case: on the L4 that refused it, wren for 4 users at 4,096 tokens holds its pools, or is refused before the load)
    let a = args(&["serve", "Qwen/Qwen4-35B-A3B", "--context", "4096", "--users", "4"]);
    let n =
        sizing::level_of(&a, "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", Layout::Int4, &c, None, None, Some(4096)).unwrap().needs(Layout::Int4, 4, false, true, 0);
    if let Ok(p) = sizing::one_gpu(&n, 23_511_367_680, Some(4096), "NVIDIA L4") {
        assert_eq!(pools_hold(&mut lows, &c, p.users, p.kv, p.context, p.chunk), Some(true), "{p:?}");
    }
    // (`fit` on the L4's preset: 4 users at 4,096 tokens at wren, every expert on the GPU; 8 refused, the refusal saying them)
    let dir = model_dir("qwen4-users", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let fit = |users: &str| {
        let words = ["fit", &format!("{}:wren", dir.to_str().unwrap()), "--machine", "l4", "--users", users, "--context", "4096"].map(String::from);
        fit_report(&crate::args::Args::from(words))
    };
    let f = fit("4").unwrap_or_else(|r| panic!("{}", r.what));
    let j = &f.json;
    assert!(f.refusal.is_none() && j["experts"].is_null(), "{}", f.text);
    let at = |k: &str| j[k].as_u64().unwrap_or_else(|| panic!("{k}: {}", f.text));
    assert_eq!(at("users"), 4, "{}", f.text);
    // (that GPU holds the model by the last of `parts::steps` alone: four bits but in what no kind names; one with 48 GB has everything but the experts in six, and each says so)
    let four = |t: &serde_json::Value| {
        t.as_str().is_some_and(|p| p.starts_with("the routed experts, the shared experts,") && p.ends_with("everything else in six bits"))
    };
    assert!(four(&j["parts"]), "{}", f.text);
    let roomy = fit_report(&crate::args::Args::from(["fit", &format!("{}:wren", dir.display()), "--machine", "a6000"].map(String::from)))
        .unwrap_or_else(|r| panic!("{}", r.what));
    let six = |t: &serde_json::Value| t.as_str() == Some("the routed experts and the feed-forwards in four bits, everything else in six bits");
    assert!(six(&roomy.json["parts"]), "{}", roomy.text);
    // (a 24 GB card for one user of a server: the first would leave less than a coding agent's first message takes, so it has the LM head in four bits too; the contexts at which it has the others are said and hold)
    let desk = |more: &[&str]| {
        let model = format!("{}:wren", dir.display());
        let words = [&["fit", &model, "--machine", "rtx4090", "--users", "1"], more].concat();
        fit_report(&args(&words)).unwrap_or_else(|r| panic!("{}", r.what))
    };
    let own = desk(&[]);
    let ctx = own.json["context"].as_u64().unwrap();
    assert!(ctx >= 16384 && !six(&own.json["parts"]) && !four(&own.json["parts"]), "{}", own.text);
    let others = own.json["parts_else"].as_array().cloned().unwrap_or_else(|| panic!("{}", own.text));
    // (the closest one has no room for the draft head beside 16,384 tokens, which this plan has: it is said by itself, with what brings it and what it costs)
    assert!(own.json["draft_head"]["bytes"].is_u64() && others.len() == 1 && four(&others[0]["parts"]), "{}", own.text);
    assert!(others[0]["context"].as_u64().unwrap() > ctx, "{}", own.text);
    let closest = &own.json["parts_without_draft_head"];
    let words = format!("--no-draft --context {}", closest["context"]);
    assert!(
        six(&closest["parts"]) && own.text.contains("note: without the draft head this GPU has the routed experts") && own.text.contains(&words),
        "{}",
        own.text
    );
    let said = desk(&["--no-draft", "--context", &closest["context"].to_string()]);
    assert_eq!((&said.json["context"], &said.json["parts"]), (&closest["context"], &closest["parts"]), "{}", said.text);
    for o in &others {
        let said = desk(&["--context", &o["context"].to_string()]);
        assert_eq!((&said.json["context"], &said.json["parts"]), (&o["context"], &o["parts"]), "{}", said.text);
        assert!(own.text.contains(&format!("with --context {} this GPU has the routed experts", o["context"])), "{}", own.text);
    }
    assert_eq!(pools_hold(&mut lows, &c, 4, at("kv_bytes"), at("context") as usize, at("chunk") as usize), Some(true), "{}", f.text);
    let said = match fit("8") {
        Ok(f) => f.refusal.map(|r| r.what).unwrap_or_else(|| panic!("8 users planned: {}", f.text)),
        Err(r) => r.what,
    };
    assert!(said.contains("for 8 users at 4096 tokens of context"), "{said}");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// The 12-bit pages by kind on the dynamic route, at the releases' shapes (#332: Qwen3.8-27B's heads of 256, Kimi-K3's latents of 512 + 64, GLM-5.3-Flash's
/// latents): every ring the pages take is fewer bytes a token in them than in bf16 (`SeqRoom::pages`; the latent's 576 values as 5 heads of 128, one stream),
/// so 32 users at 8,192 tokens each reserve less in them than in bf16 (`SeqRoom::most_bytes`, the rule's figure), and one user at the context more (what the
/// pages spend once: a raw slab for every page of the sequence and the rows a pass unpacks).
#[test]
fn the_releases_attention_kinds_reserve_less_in_twelve_bit_pages_for_many_users() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let kimi: serde_json::Value = serde_json::from_str(&fixture("headers/Kimi-K3.json")).unwrap();
    let cases = [
        ("Qwen3.8-27B", json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap())),
        ("Kimi-K3", kimi["config"].as_str().unwrap().to_string()),
        ("GLM-5.3-Flash", fixture("glm5_next_config.json")),
    ];
    let ctx = 8192;
    for (name, text) in cases {
        let c = crate::runtime::config::ModelConfig::parse(&text).unwrap();
        let low = crate::dynamic::split::lowered_of(&c, ctx + sizing::DYN_CHUNK + 16).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        let b = crate::dynamic::SeqRoom::of(&low, ctx, sizing::DYN_CHUNK);
        let t = crate::dynamic::SeqRoom::pages(&low, ctx, sizing::DYN_CHUNK).unwrap_or_else(|| panic!("{name}: no ring in 12-bit pages"));
        let taken = crate::dynamic::twelve_bit_rings(&low).into_iter().flatten().count();
        eprintln!(
            "{name}: {taken} rings in 12-bit pages, {:?} bytes a token against bf16's {:?}; once {} bytes; 32 users {} against {}, one {} against {}",
            t.per,
            b.per,
            t.once,
            t.most_bytes(32),
            b.most_bytes(32),
            t.most_bytes(1),
            b.most_bytes(1)
        );
        assert!(taken > 0 && t.once > 0 && t.per.iter().zip(&b.per).all(|(x, y)| x <= y) && t.per != b.per, "{name}");
        assert!(t.most_bytes(32) < b.most_bytes(32), "{name}: 32 users reserve less in 12-bit pages");
        assert!(t.most_bytes(1) > b.most_bytes(1), "{name}: one user reserves more in 12-bit pages");
    }
}

/// #174's fourth box, both of its claims in one place. The planner counts a vision tower's room: MiniCPM-V-4.7-1B's plan on an L4 for 4 users holds the
/// dynamic route's work and the room its tower takes for an image of the most pixels (`sizing::tower_room`: 1,082,232,320 bytes), and the same release
/// with no vision_config holds the work alone. And an image is part of a prompt's keys in the cache: a request with the same tokens and the same image
/// finds the first one's blocks, one with another image in their place finds none, and one of the same tokens with no image finds none.
#[test]
fn a_tower_is_planned_and_an_image_keys_its_prompts_blocks() {
    let (config, table) = recorded_release("MiniCPM-V-4.7-1B");
    let c = mc(&config);
    let room = crate::runtime::describe::describe_config(&c).map_or(0, |d| sizing::tower_room(&d, &c));
    assert_eq!(room, 1_082_232_320);
    let work = |text: &str, name: &str| {
        let dir = model_dir(name, "MiniCPM-V-4.7-1B", text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let f = fit_report(&args(&["fit", &format!("{}:penguin", dir.display()), "--machine", "l4", "--users", "4"])).unwrap_or_else(|r| panic!("{}", r.what));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        (f.json["work_bytes"].as_u64().unwrap(), f.json["context"].as_u64().unwrap() as usize)
    };
    let (seeing, ctx) = work(&config, "tower-planned");
    assert_eq!(seeing, dynamic_work_for(4, ctx) + room);
    let mut blind: serde_json::Value = serde_json::from_str(&config).unwrap();
    blind.as_object_mut().unwrap().remove("vision_config");
    let (alone, ctx) = work(&blind.to_string(), "tower-not-planned");
    assert_eq!(alone, dynamic_work_for(4, ctx));
    // (the cache: a model that takes images, its tokens its prompt's alone, so that only the cache's keys tell two images apart)
    use crate::sched::tests::{ask_seeing, Fake};
    let image = |key: u64| std::sync::Arc::new(crate::vision::Image::made_up(key, 4, 4));
    let prompt: Vec<u32> = (0..64u32).map(|i| if (20..24).contains(&i) { 9 } else { 1 + (i * 104_729) % 4000 }).collect();
    let mut fake = Fake::new(64, 32);
    fake.sees = true;
    let mut s = crate::sched::Sched::new(fake, 2);
    let (first, found) = ask_seeing(&mut s, &prompt, 4, vec![image(1)]);
    assert_eq!(found, 0);
    let (again, found) = ask_seeing(&mut s, &prompt, 4, vec![image(1)]);
    assert!(found >= 48 && again == first, "the same image: {found} tokens found");
    let (_, found) = ask_seeing(&mut s, &prompt, 4, vec![image(2)]);
    assert_eq!(found, 0, "another image in the same place");
    let (_, found) = ask_seeing(&mut s, &prompt, 4, Vec::new());
    assert_eq!(found, 0, "the same tokens with no image");
}

/// Where nobody named a context, the head and its places take their room before the context grows over the GPU: every user keeps 16,384 tokens at the least, and where that leaves the head no place
/// for each user the plan is the one without it. With experts one place a user comes first, and more only of what the contexts leave; guesses that ride beside held rows come first all of them. A
/// context that was named is held first, and the plan says which one makes room for the head.
#[test]
fn a_draft_head_takes_its_room_before_a_context_nobody_named() {
    let all: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let text = all["Qwen/Qwen3.8-27B"].to_string();
    let (level, users) = (crate::weights::Layout::Int4H, 4usize);
    let lv = sizing::level_of(&args(&["serve", "q"]), "q", "q", level, &mc(&text), None, None, None).unwrap();
    let h = lv.head.clone().expect("a model with a head").expect("its bytes");
    let n = lv.needs(level, users, false, true, 0);
    let places = |p: &LoadPlan| p.head.held().map_or(0, |h| h.places);
    for experts in [false, true] {
        let h = sizing::HeadOf { experts, ..h.clone() };
        let most = h.places(users);
        let own = if experts { users } else { most.min(users * HEAD_FIRST) };
        // (a guess beside held rows takes no states)
        let beside = |p: &LoadPlan| p.head.held().is_some_and(|x| x.place == 0);
        let named = |free: u64, ctx: usize| sizing::one_gpu(&n, free, Some(ctx), "g").map(|p| sizing::head_first(p, &n, &h, lv.state, true)).ok();
        let (mut seen, mut rows) = ([0; 4], 0);
        for free in (60..=200u64).map(|x| x << 28) {
            let Ok(p) = sizing::one_gpu(&n, free, None, "g") else { continue };
            let w = sizing::head_first(p.clone(), &n, &h, lv.state, false);
            assert!(w.gpu_total() <= free && w.context <= p.context && w.users == users, "{free}: {w:?}");
            let first = if beside(&w) { most } else { own };
            rows += (beside(&w) && places(&w) == most) as usize;
            match w.head.held().map(|x| x.instead_of) {
                // (left out: no context of 16,384 tokens has a place for each user beside it, or there is no more context than that to give way)
                None => {
                    assert_eq!(w.context, p.context);
                    assert!(p.context <= sizing::REST_CTX || named(free, sizing::REST_CTX).is_none_or(|x| places(&x) < users), "{free}: {w:?}");
                    seen[0] += 1;
                }
                Some(Some(without)) => {
                    assert!(without == p.context && w.context >= sizing::REST_CTX && places(&w) >= users, "{free}: {w:?}");
                    // (its places first, or as many as leave 16,384 tokens; then as much context as leaves those)
                    assert!(places(&w) >= first || places(&named(free, sizing::REST_CTX).unwrap()) == places(&w), "{free}: {w:?}");
                    assert!(places(&named(free, w.context + n.grain.max(n.page)).unwrap()) < places(&w).min(first), "{free}: {w:?}");
                    assert!(w.text().contains(&format!("each user has {} tokens and not {without}", w.context)), "{}", w.text());
                    seen[1] += (!beside(&w) && places(&w) < first) as usize;
                    // (the context without the head, named: held first, and the head is left out or has what is left; the plan says which one makes room for it)
                    let held = named(free, without).unwrap();
                    assert!(held.context == without && places(&held) < places(&w), "{free}: {held:?}");
                    if let Head::Left(why) = &held.head {
                        assert!(why.contains(&format!("(--context {} makes room for it)", w.context)), "{why}");
                        assert_eq!(places(&named(free, w.context).unwrap()), places(&w));
                        seen[2] += 1;
                    }
                }
                Some(None) => {
                    assert!(w.context == p.context && (first..=most).contains(&places(&w)), "{free}: {w:?}");
                    seen[3] += 1;
                }
            }
        }
        // (by finer steps, from the last GPU whose context gives way: where every user's context fits with some of the guesses beside held rows, the context gives way to the others too)
        let gives = |free: u64| {
            let p = sizing::one_gpu(&n, free, None, "g").unwrap();
            (sizing::head_first(p.clone(), &n, &h, lv.state, false), named(free, p.context).unwrap())
        };
        let last = (60..=200u64).map(|x| x << 28).rfind(|&free| gives(free).0.head.held().is_some_and(|x| x.instead_of.is_some())).unwrap();
        let some = (0..=64u64).map(|x| gives(last + (x << 22))).inspect(|(w, _)| assert!(!beside(w) || places(w) == most, "{w:?}"));
        assert!(some.filter(|(_, held)| beside(held) && (own..most).contains(&places(held))).count() > 0, "experts {experts}, from {last} bytes");
        // (one place a user is the fewest a head is loaded with: where no more come first there is no plan between)
        assert!(seen[0] > 0 && (seen[1] > 0) == (own > users) && seen[2] > 0 && seen[3] > 0 && rows > 0, "experts {experts}: {seen:?}, {rows}");
    }
    // (the whole way, of a machine: the level is the one chosen without the head, and `--no-draft` keeps the context)
    let dir = model_dir("headfirst", "Qwen3.8-27B", &text);
    let m = dir.to_str().unwrap();
    let plan = |words: &[&str]| planned(&args(words)).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
    let mut left = Vec::new();
    for machine in ["rtx4090", "l4", "a6000", "h100"] {
        let (with, without) =
            (plan(&["serve", m, "--machine", machine, "--users", "4"]), plan(&["serve", m, "--machine", machine, "--users", "4", "--no-draft"]));
        assert_eq!(with.level, without.level, "{machine}");
        let (with, without) =
            [vec![], vec!["--no-draft"]].map(|x| plan(&[&["serve", &format!("{m}:wren"), "--machine", machine, "--users", "4"][..], &x].concat())).into();
        // (a GPU that has not much more than those tokens a user: its context stays, and the plan says which one has the head)
        if let Head::Left(why) = &with.head {
            assert!(with.context >= sizing::REST_CTX && with.context * 8 >= without.context * 7 && with.users == users, "{machine}: {}", with.text());
            assert!(why.contains(" makes room for it)"), "{machine}: {}", with.text());
            left.push(machine);
            continue;
        }
        let head = with.head.held().unwrap_or_else(|| panic!("{machine}: {}", with.text()));
        assert!(head.places >= users && with.context >= sizing::REST_CTX, "{machine}: {}", with.text());
        // (the context it says every user has without the head is one that a server without it has, named: left to itself such a server may give a little of it to longer passes)
        let other = head.instead_of.unwrap_or(with.context);
        let words = ["serve", &format!("{m}:wren"), "--machine", machine, "--users", "4", "--no-draft", "--context", &other.to_string()].map(String::from);
        let named = plan(&words.each_ref().map(|w| w.as_str()));
        assert_eq!((named.context, named.users, named.level), (other, users, with.level), "{machine}: {}, and {}", with.text(), named.text());
        assert!(head.instead_of.is_some() || without.context == with.context, "{machine}: {}", with.text());
        // (its guesses ride beside held rows, and a card the model just fits gives up tokens of context that nobody asked for, not guesses)
        assert_eq!((head.place, head.places), (0, h.places(users)), "{machine}: {}", with.text());
    }
    assert_eq!(left, ["l4"], "one of the four has 16,512 tokens a user and no room for the head beside 16,384");
}

/// A server's plan of a model with a draft head of its own loads the head only where nothing is given up for it: the pools hold as many whole contexts as without it, for as many users. The places for
/// the states after a guess are of what those contexts leave, more on a larger GPU, up to as many as can ride in a step, and past one a user no more than an eighth of the room for conversations; a GPU with no room for one keeps the plan it had, and the plan says why.
#[test]
fn a_draft_head_is_planned_of_what_the_contexts_leave() {
    let all: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let text = all["Qwen/Qwen3.8-27B"].to_string();
    let (level, users, ctx) = (crate::weights::Layout::Int4H, 6usize, 8192usize);
    let lv = sizing::level_of(&args(&["serve", "q"]), "q", "q", level, &mc(&text), None, None, Some(ctx)).unwrap();
    let h = lv.head.clone().expect("a model with a head").expect("its bytes");
    let most = h.places(users);
    // (one layer of the model's 64, and the product of its front)
    assert!((lv.weights / 80..lv.weights / 50).contains(&h.weights), "{h:?} beside {}", lv.weights);
    let n = lv.needs(level, users, false, true, 0);
    // (the whole contexts a plan's pools hold beside every user's states and the places or the notes)
    let whole = |p: &LoadPlan, per: u64| {
        let places = p.head.held().map_or(0, |h| h.places as u64 * h.place) + p.notes;
        ((p.kv - places - users as u64 * n.per_user - n.once.at(ctx)) / (ctx as u64 * per)).min(users as u64)
    };
    // (its states held in rings beside its sequences', which take the same room whatever is guessed; and as a model whose places are copies of its states)
    for (h, rings) in [(h.clone(), true), (sizing::HeadOf { held: 0, ..h.clone() }, false)] {
        let (mut seen, mut before) = ([0; 3], 0);
        for free in (30..=160u64).map(|x| x << 29) {
            let Ok(p) = sizing::one_gpu(&n, free, Some(ctx), "g") else { continue };
            let w = sizing::with_head(p.clone(), &n, &h, lv.state);
            // (experts take as much time a row whatever the step's rows: a place for every user, or no head)
            let all = sizing::with_head(p.clone(), &n, &sizing::HeadOf { experts: true, ..h.clone() }, lv.state);
            assert!(
                all.head.held().is_none_or(|x| x.places >= users) && (all.head.held().is_some() || w.head.held().is_none_or(|x| x.places < users)),
                "{free}: {:?} and {:?}",
                all.head,
                w.head
            );
            assert_eq!((w.context, w.users, w.weights), (p.context, p.users, p.weights));
            match &w.head {
                Head::Held(x) => {
                    assert!(w.gpu_total() <= free, "{free}: {w:?}");
                    assert!(whole(&w, n.per_token + h.per_token) >= whole(&p, n.per_token), "{free}: {p:?} and with its head {w:?}");
                    assert!((1..=most).contains(&x.places) && x.places >= before, "{free}: {x:?} after {before} places");
                    // (past one a user the places take an eighth of the GPU's room for conversations at most, whatever the contexts leave)
                    let room = free - (w.weights + w.draft + w.work + w.reserve + x.bytes);
                    assert!(x.places <= users || x.places as u64 * x.place <= room / 8, "{free}: {x:?} of {room} bytes");
                    seen[2] += (x.places < most && lv.state <= free - w.gpu_total()) as usize;
                    (before, seen[0]) = (x.places, seen[0] + 1);
                }
                Head::Left(why) => {
                    assert!(LoadPlan { head: Head::None, ..w.clone() } == p && why.contains("more than the GPU has"), "{free}: {w:?}");
                    assert_eq!(before, 0, "{free}: left out where a smaller GPU loads it");
                    seen[1] += 1;
                }
                Head::None => panic!("{free}: nothing said of the head"),
            }
        }
        assert!(seen[0] > 0 && seen[1] > 0 && (seen[2] > 0) == !rings && before == most, "{seen:?}, {before} places on the largest, rings {rings}");
    }
    // (every guess of as many sequences as a step has rows for: all of them of few users, some of many)
    assert_eq!([1, 4, 8, 12, 16, 48, 64].map(|u| head_places(u, 64, 3)), [3, 12, 24, 36, 48, 48, 48]);
    assert_eq!([1, 4, 8, 12, 16, 48].map(|u| head_places(u, 48, 3)), [3, 12, 24, 36, 36, 36]);
    assert_eq!([1, 4, 8, 48].map(|u| head_places(u, 16, 3)), [3, 12, 12, 12]);
    // (one user's copies from its own text are more than the head's guesses, and never more than the step has rows for)
    assert_eq!([1, 2, 4, 16].map(|u| guess_places(u, 16, 3, 15)), [15, 7, 12, 12]);
    assert_eq!([guess_places(1, 4, 3, 15), guess_places(1, 1, 3, 15), guess_places(1, 64, 15, 7)], [3, 0, 15]);
    // (a block drafter's fifteen: one user's whole block, then the step's rows shared)
    assert_eq!([1, 2, 4, 8, 16, 64].map(|u| head_places(u, 64, 15)), [15, 30, 60, 60, 60, 60]);
    // (`--no-draft` leaves it out, and `run`, whose one reply the scheduler does not hold, is planned as it was)
    let off = sizing::level_of(&args(&["serve", "q", "--no-draft"]), "q", "q", level, &mc(&text), None, None, Some(ctx)).unwrap();
    assert!(off.head.is_none());
    let dir = model_dir("headplan", "Qwen3.8-27B", &text);
    let m = dir.to_str().unwrap();
    let plan = |words: &[&str]| planned(&args(words)).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
    let served = plan(&["serve", &format!("{m}:wren"), "--machine", "h100", "--users", "6", "--context", "8192"]);
    assert_eq!(served.head.held().map(|h| (h.guesses, h.places)), Some((HEAD_GUESSES, most)), "{served:?}");
    assert!(served.text().contains("its draft head") && served.json(m).contains("\"draft_head\""), "{}", served.text());
    assert_eq!(plan(&["run", &format!("{m}:wren"), "--machine", "h100", "--context", "8192"]).head, Head::None);
    // (exact replies are not drafted: such a server is planned as one with --no-draft is, and the plan says why it has no head. On a GPU whose passes hold one prompt's chunk whatever the replies: on a whole
    // Hopper GPU the one with --no-draft has room for longer ones, `a_servers_plan_on_hopper_has_room_for_several_whole_prompts_in_a_pass`)
    let six = |flag: &str| plan(&["serve", &format!("{m}:wren"), "--machine", "a100-80g", "--users", "6", "--context", "8192", flag]);
    let exact = six("--exact-replies");
    assert!(matches!(&exact.head, Head::Left(why) if why.contains("--exact-replies")), "{exact:?}");
    assert_eq!(LoadPlan { head: Head::None, ..exact }, six("--no-draft"));
}

/// A server on a whole Hopper GPU has room for passes of several whole prompts, and its conversations lose a small part of theirs for it at most; on a GPU of another class, for exact replies, for one
/// reply (`run`), and where the room would cost the conversations more, its passes are one prompt's chunk and its plan is what it was.
#[test]
fn a_servers_plan_on_hopper_has_room_for_several_whole_prompts_in_a_pass() {
    let all: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let text = all["Qwen/Qwen3.8-27B"].to_string();
    let dir = model_dir("several-prompts", "Qwen3.8-27B", &text);
    let m = format!("{}:wren", dir.to_str().unwrap());
    let plan = |words: &[&str]| planned(&args(words)).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
    let served =
        |machine: &str, users: &str, flags: &[&str]| plan(&[&["serve", &m, "--machine", machine, "--users", users, "--context", "8192"], flags].concat());
    let p = served("h100", "16", &[]);
    assert_eq!((p.pass, p.chunk), (PASS_ROWS, LOSSY_CHUNK), "{p:?}");
    assert!(p.gpu_total() <= p.free && p.head.held().is_some());
    for (other, what) in [
        (served("a100-80g", "16", &[]), "another class"),
        (served("h100", "16", &["--exact-replies"]), "exact replies"),
        (served("h100", "1", &[]), "one user"),
        (plan(&["run", &m, "--machine", "h100", "--context", "8192"]), "one reply"),
    ] {
        assert_eq!((other.pass, other.chunk), (0, LOSSY_CHUNK), "{what}: {other:?}");
    }
    // (what the longer pass takes is in the plan's work: the engine's buffers of so many rows, and its draft head's)
    let c = mc(&text);
    let lv = sizing::level_of(&args(&["serve", "q"]), "q", "q", crate::weights::Layout::Int4, &c, None, None, Some(8192)).unwrap();
    let [(model, head), half] = lv.longer.expect("no operation of it keeps a pass short");
    assert!(half.0 > 0 && half.0 < model && half.1 > 0 && half.1 < head, "{half:?} of {model} and {head}");
    assert!(model > 0 && head > 0 && model + head < 8 << 30, "{model} and {head}");
    assert_eq!(p.work, sizing::LevelOf { wider: 0, ..lv }.needs(crate::weights::Layout::Int4, 16, false, true, 0).chunks[0].1 + model + head);
}

/// Recurrent states, experts, an indexer's picks and a draft model of either form keep no pass short: the families served most, each with the draft its release has, have room for several whole prompts in a
/// pass at every number of users above one, and every user keeps the context asked for. A prompt's own part of a pass is the family's chunk, as before: Gemma's 512 tokens, the others' 2,048.
#[test]
fn the_families_served_most_read_several_whole_prompts_in_a_pass() {
    let plan = |name: &str, words: &[&str]| {
        let p = planned(&args(words)).unwrap();
        p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{name}, {words:?}: {:?}", p.refusal.map(|r| (r.what, r.fix))))
    };
    let cases = [
        ("Qwen4-35B-A3B", recorded_release("Qwen4-35B-A3B").0, None, LOSSY_CHUNK),
        ("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", recorded_release("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16").0, None, LOSSY_CHUNK),
        ("gemma-4-12B-it", fixture("gemma4_12b_config.json"), Some(assistant_config()), LOSSY_CHUNK),
        ("Muse-Glimmer-30B", recorded_release("Muse-Glimmer-30B").0, Some(crate::runtime::drafter::assistant_config().to_string()), LOSSY_CHUNK),
    ];
    for (name, text, draft, chunk) in cases {
        let dir = model_dir("served-most", name, &text);
        let own = dir.join("draft");
        if let Some(d) = &draft {
            std::fs::create_dir_all(&own).unwrap();
            std::fs::write(own.join("config.json"), d).unwrap();
            // (a block draft model's size is read from its file's header)
            if crate::cli::block_draft_kind(&own) {
                let of = crate::runtime::describe::describe_config(&mc(&text)).unwrap().desc;
                let target = crate::runtime::drafter::Target { hidden: of.hidden, vocab: of.vocab, layers: of.blocks.len() / 2 };
                let shapes = crate::runtime::drafter::describe_drafter(&mc(d), target, None).unwrap().shapes;
                let tensors: serde_json::Map<String, serde_json::Value> = shapes.iter().map(|(n, s)| (n.to_string(), serde_json::json!(["BF16", s]))).collect();
                header_only_checkpoint(&own, &serde_json::json!({ "tensors": tensors }).to_string());
            }
        }
        let m = format!("{}:wren", dir.display());
        for users in ["2", "4", "8", "16", "32"] {
            let mut words = vec!["serve", &m, "--machine", "h100", "--users", users, "--context", "8192"];
            words.extend(draft.iter().flat_map(|_| ["--draft", own.to_str().unwrap()]));
            let p = plan(name, &words);
            assert_eq!((p.pass, p.chunk, p.draft), (PASS_ROWS, chunk, 0), "{name}, {users} users: {p:?}");
            assert!(p.head.held().is_some() && p.gpu_total() <= p.free, "{name}, {users} users: {p:?}");
            assert_eq!((p.users.to_string().as_str(), p.context), (users, 8192), "{name}: {p:?}");
        }
        // (and with no context named, where the conversations have all the memory that is left: a pass of half the rows at least, for an eighth of theirs at most)
        for users in ["4", "8", "16"] {
            let mut words = vec!["serve", &m, "--machine", "h100", "--users", users];
            words.extend(draft.iter().flat_map(|_| ["--draft", own.to_str().unwrap()]));
            let p = plan(name, &words);
            assert!(PASSES.contains(&p.pass) && p.head.held().is_some() && p.gpu_total() <= p.free, "{name}, {users} users: {p:?}");
        }
    }
}

/// Where a pass holds several whole prompts, a prompt's part of it is as long as costs no user anything: the plan counts what a sliding layer then keeps for every user before the context is given out, and takes the
/// longest part that leaves the users, the guesses and the context as they are. On a GPU with less memory free that is a shorter one, or the family's own; on a GPU of another class the family's own.
#[test]
fn a_prompts_part_of_a_pass_is_as_long_as_costs_no_user_anything() {
    let text = fixture("gemma4_12b_config.json");
    let dir = model_dir("longer-part", "gemma-4-12B-it", &text);
    let own = dir.join("draft");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(own.join("config.json"), assistant_config()).unwrap();
    let m = dir.to_str().unwrap();
    let plan = |name: &str, cc: (i32, i32), free: u64, users: usize, context: Option<usize>| {
        let gpu = Target { ordinal: 0, name: name.into(), cc, total: 80 << 30, free: free << 30, host: None, cublas: Some(true), rate: 0.0, own_host: None };
        let (users, context) = (users.to_string(), context.map(|c| c.to_string()));
        let mut words = vec!["serve", m, "--users", &users, "--draft", own.to_str().unwrap()];
        words.extend(context.iter().flat_map(|c| ["--context", c.as_str()]));
        let level = crate::weights::Layout::Int4;
        sizing::lossy_plan_inner(&args(&words), m, level, &mc(&text), None, free << 30, name, None, None, std::slice::from_ref(&gpu))
            .unwrap_or_else(|e| panic!("{}", e.what))
    };
    // (the bytes a token has in the model's 40 sliding layers, each of which keeps its window and a part for every user)
    let token = 40 * 2 * 2048 * 2u64;
    for (free, users, context, part) in [
        (80, 32, Some(2048), 2048),
        (80, 32, Some(8192), 2048),
        (80, 32, None, 2048),
        (40, 32, Some(8192), 1024),
        (32, 32, Some(8192), GEMMA_CHUNK),
        (24, 16, Some(8192), 1024),
        (24, 16, None, GEMMA_CHUNK),
        (20, 16, Some(8192), GEMMA_CHUNK),
        (16, 4, Some(8192), 2048),
        (16, 4, None, 2048),
        (12, 4, Some(8192), GEMMA_CHUNK),
    ] {
        let (p, own) = (plan("NVIDIA H100 PCIe", (9, 0), free, users, context), plan("NVIDIA A100 80GB PCIe", (8, 0), free, users, context));
        let what = format!("{free} GiB, {users} users, context {context:?}: {p:?}");
        assert_eq!((p.chunk, own.chunk), (part, GEMMA_CHUNK), "{what}");
        assert!(p.users == users && context.is_none_or(|c| p.context == c) && p.gpu_total() <= p.free, "{what}");
        // (counted, where the context is the one asked for: the rings of every user are longer by what the part is)
        if context == Some(8192) {
            assert_eq!(p.kv - own.kv, users as u64 * (part - GEMMA_CHUNK) as u64 * token, "{what}, {own:?}");
        }
        // (and said by `glyd fit` and the server's start)
        assert!(p.text().contains(&format!("up to {part} tokens of each")), "{what}: {}", p.text());
    }
}

/// The same of the lossless level on the route that plans by the release's tensors: each prompt is read in that route's chunks as before, those of several users in one pass, and the plan's work has the
/// room of it. On a GPU of another class, for exact replies and for one user the plan is what it was.
#[test]
fn a_lossless_servers_plan_on_hopper_has_room_for_several_prompts_in_a_pass() {
    let all: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("several-lossless", "Qwen3.8-27B", &all["Qwen/Qwen3.8-27B"].to_string());
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
    let m = format!("{}:penguin", dir.to_str().unwrap());
    let served = |machine: &str, users: &str, flags: &[&str]| {
        let words = [&["serve", &m, "--machine", machine, "--users", users, "--context", "8192"], flags].concat();
        planned(&args(&words)).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
    };
    let (p, exact) = (served("h100", "16", &["--no-draft"]), served("h100", "16", &["--exact-replies"]));
    assert_eq!((p.kind, p.pass, p.chunk), (Kind::Dynamic, PASS_ROWS, sizing::DYN_CHUNK), "{p:?}");
    // (with the model's draft head beside it, whose passes are as long)
    let headed = served("h100", "16", &[]);
    assert_eq!((headed.pass, headed.users, headed.context, headed.weights), (p.pass, p.users, p.context, p.weights));
    assert!(headed.head.held().is_some() && headed.gpu_total() <= headed.free && headed.work > p.work && headed.kv > p.kv, "{headed:?} against {p:?}");
    assert!(p.gpu_total() <= p.free && p.work > exact.work, "{p:?} against {exact:?}");
    assert_eq!((p.users, p.context, p.weights), (exact.users, exact.context, exact.weights));
    assert!(exact.kv - p.kv <= exact.kv / crate::dynamic::GUESS_SHARE as u64, "{} and {} bytes for the conversations", p.kv, exact.kv);
    for (other, what) in [(exact, "exact replies"), (served("a100-80g", "16", &[]), "another class"), (served("h100", "1", &[]), "one user")] {
        assert_eq!((other.pass, other.chunk), (0, sizing::DYN_CHUNK), "{what}: {other:?}");
    }
}

/// The config of the 12B Gemma 4's draft model: 1,024 wide, four layers, the model's heads, window and vocabulary.
fn assistant_config() -> String {
    let mut small: serde_json::Value = serde_json::from_str(&fixture("gemma4_12b_config.json")).unwrap();
    let text = small["text_config"].as_object_mut().unwrap();
    let kinds = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"];
    text.extend([
        ("hidden_size".into(), 1024.into()),
        ("intermediate_size".into(), 8192.into()),
        ("num_hidden_layers".into(), 4.into()),
        ("layer_types".into(), kinds.as_slice().into()),
    ]);
    small["model_type"] = "gemma4_unified_assistant".into();
    small.to_string()
}

/// A draft model that reads the model's keys, for more users than one: planned as a draft head that follows them is, its weights at 6.5 bits a value and the room of its few rows, with no keys, no places and no
/// notes of its own, so every user keeps its context. For one user the plan is what it was, the drafting in rounds of its own; and where the replies are not guessed it says why.
#[test]
fn a_draft_model_that_reads_the_models_keys_is_planned_for_every_user() {
    let dir = model_dir("assistant-planned", "gemma-4-12B-it", &fixture("gemma4_12b_config.json"));
    let own = dir.join("draft");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(own.join("config.json"), assistant_config()).unwrap();
    let m = format!("{}:wren", dir.to_str().unwrap());
    let on = |machine: &str, words: &[&str]| {
        planned(&args(&[&["serve", &m, "--machine", machine], words].concat())).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
    };
    let plan = |words: &[&str]| on("h100", words);
    // (the rows of a step with guesses: as many as a model without experts takes as few, and on a GPU that takes every guess as many as have their logits read)
    let machines = [("a100-80g", crate::skinny::MOST_ROWS), ("h100", crate::dynamic::BLOCK_ROWS)];
    let cases = machines.iter().flat_map(|m| ["2", "4", "16"].map(|users| (*m, users))).chain([(machines[1], "32")]);
    for ((machine, rows), users) in cases {
        let named = on(machine, &["--users", users, "--context", "8192", "--draft", own.to_str().unwrap()]);
        let (with, without) = (named, on(machine, &["--users", users, "--context", "8192", "--no-draft"]));
        let h = with.head.held().unwrap_or_else(|| panic!("{with:?}"));
        assert_eq!((h.guesses, h.place, with.draft, with.notes), (HEAD_GUESSES, 0, 0, 0), "{with:?}");
        // (on Hopper its passes hold several whole prompts)
        let pass = if machine == "h100" { PASS_ROWS } else { 0 };
        assert_eq!((with.pass, without.pass), (pass, pass), "{machine}, {users} users: {with:?}");
        // (128 rows of a step of 32 users have twice the room of the 64 of 16)
        assert!(h.bytes > 300 << 20 && h.bytes < if users == "32" { 800 } else { 640 } << 20, "{machine}, {users} users: {} bytes", h.bytes);
        assert_eq!((with.context, with.kv, with.users), (without.context, without.kv, without.users), "{with:?} against {without:?}");
        assert!(with.text().contains("its draft model (") && !with.text().contains("draft head"), "{}", with.text());
        // (the guesses take no copies of states and no notes: the plan counts the ones its steps have rows for, and names no memory for them)
        assert_eq!(h.places, guess_places(with.users, rows, HEAD_GUESSES, COPY_GUESSES), "{with:?}");
        assert!(
            with.text().contains(&format!(", with room for up to {} guesses a step", h.places)) && !with.text().contains("in the notes"),
            "{}",
            with.text()
        );
        assert!(with.json(&m).contains("\"draft_model\"") && !with.json(&m).contains("draft_head"), "{}", with.json(&m));
    }
    let one = plan(&["--users", "1", "--context", "8192"]);
    assert_eq!((one.draft, &one.head, one.pass), (GEMMA_DRAFT_BYTES, &Head::None, 0), "{one:?}");
    // (the states that the rows of such a pass leave for the draft model are counted beside the model's own room)
    let a = args(&["serve", &m, "--users", "16", "--draft", own.to_str().unwrap()]);
    let lv = sizing::level_of(&a, &m, "gemma-4-12B-it", crate::weights::Layout::Int4, &mc(&fixture("gemma4_12b_config.json")), None, None, Some(8192)).unwrap();
    assert!(matches!(lv.longer, Some([(model, head), _]) if model > 0 && head > 0), "{:?}", lv.longer);
    // (one in the named folder is found there, though a level runs from a packed copy elsewhere; without it, the release comes as its saved level with one: planned at the most that can be)
    let named = plan(&["--users", "4", "--context", "8192", "--draft", own.to_str().unwrap()]);
    assert_eq!(plan(&["--users", "4", "--context", "8192"]), named);
    std::fs::rename(&own, dir.join("elsewhere")).unwrap();
    let comes = plan(&["--users", "4", "--context", "8192"]);
    assert_eq!(comes.head.held().map(|h| (h.bytes, h.place)), Some((GEMMA_DRAFT_BYTES, 0)), "{comes:?}");
    // (as many guesses as once it is there)
    let sixteen = |p: LoadPlan| p.head.held().map(|h| h.places);
    let come = sixteen(plan(&["--users", "16", "--context", "8192"]));
    std::fs::rename(dir.join("elsewhere"), &own).unwrap();
    assert_eq!((come, sixteen(plan(&["--users", "16", "--context", "8192"]))), (Some(48), Some(48)));
    let exact = plan(&["--users", "4", "--context", "8192", "--exact-replies"]);
    assert!(matches!(&exact.head, Head::Left(why) if why.contains("--exact-replies")) && exact.text().contains("without its draft model"), "{exact:?}");
    // (one that is still to come with the download is planned at the most it can be)
    let c = mc(&fixture("gemma4_12b_config.json"));
    let lv = sizing::level_of(
        &args(&["serve", "google/gemma-4-12B-it"]),
        "google/gemma-4-12B-it",
        "google/gemma-4-12B-it",
        crate::weights::Layout::Int4,
        &c,
        None,
        None,
        None,
    )
    .unwrap();
    let h = lv.beside.expect("a draft model").expect("its bytes");
    assert_eq!((h.weights, h.bytes(16, 8192, 16), h.per_token), (GEMMA_DRAFT_BYTES, GEMMA_DRAFT_BYTES, 0));
    assert_eq!(h.places(16), guess_places(16, crate::skinny::MOST_ROWS, HEAD_GUESSES, COPY_GUESSES));
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A server says that it leaves out the draft model of the model's own kind exactly where its plan holds none for as many users (`sizing::own_draft_for`), and names how it is loaded; a plan that
/// holds it, `run` and `--no-draft` say nothing.
#[test]
fn a_server_says_that_its_plan_leaves_the_draft_model_out() {
    let dir = model_dir("draftleft", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
    let m = format!("{}:wren", dir.display());
    let own = model_dir("draftleft", "assistant", &assistant_config());
    let own = own.to_str().unwrap();
    let on = |machine: &str, words: &[&str]| {
        let a = args(&[words, &["--machine", machine, "--context", "2048"][..]].concat());
        let p = planned(&a).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
        (p.users, p.draft > 0 || p.head.held().is_some(), crate::cli::draft_left(&a, &dir, machine == "h100"))
    };
    let of = |words: &[&str]| on("h100", words);
    // (with no number of users a server takes four; a GPU that takes every guess has them for as many users as its steps have rows for)
    for (machine, most) in [("a100-80g", DRAFT_USERS), ("h100", DRAFT_USERS_EVERY)] {
        for (users, n) in [(None, 4), (Some("1"), 1), (Some("2"), 2), (Some("16"), 16), (Some("17"), 17), (Some("64"), 64)] {
            let mut words = vec!["serve", &m, "--draft", own];
            words.extend(users.iter().flat_map(|u| ["--users", u]));
            let (planned, held, said) = on(machine, &words);
            assert_eq!((planned, held), (n, n <= most), "{machine}");
            assert_eq!(held, said.is_none(), "{machine}, {n} users: {said:?}");
            assert!(said.is_none_or(|s| s.contains(&format!("for {n} users")) && s.contains(&format!("--users {most} "))));
        }
    }
    // (three guesses for each of 16 and 32 users there)
    for (users, places) in [("16", 48), ("32", 96)] {
        let a = args(&["serve", &m, "--draft", own, "--machine", "h100", "--context", "2048", "--users", users]);
        let p = planned(&a).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
        assert_eq!(p.head.held().map(|h| (h.guesses, h.places)), Some((HEAD_GUESSES, places)), "{users} users");
    }
    assert_eq!(of(&["serve", &m, "--users", "32", "--no-draft"]), (32, false, None));
    // (one whose config describes no draft model, or that of a model of another width, is left out of a server's plan, and the plan says why)
    let mut other: serde_json::Value = serde_json::from_str(&assistant_config()).unwrap();
    other["backbone_hidden_size"] = 2560.into();
    for (config, why) in [(r#"{"model_type": "gemma4_unified_assistant"}"#.to_string(), "config.json"), (other.to_string(), "made for a model 2560 wide")] {
        let bad = model_dir("draftleft", "another", &config);
        let a = args(&["serve", &m, "--machine", "h100", "--context", "2048", "--users", "4", "--draft", bad.to_str().unwrap()]);
        let p = planned(&a).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
        assert!(matches!(&p.head, Head::Left(said) if said.starts_with("the one found does not fit this model") && said.contains(why)), "{p:?}");
    }
    let (_, held, said) = of(&["run", &m, "--draft", own]);
    assert!(held && said.is_none(), "{said:?}");
    // (the one packed with the model, by the repo beside the release the pack was made from, not by the pack's own name)
    let packed = model_dir("draftnamed", "gemma-4-12B-wren", &fixture("gemma4_12b_config.json"));
    std::fs::write(packed.join("glyd.json"), r#"{"format": "glyd-v7", "layout": "i4x", "source": {"repo": "google/gemma-4-12B-it-qat"}, "packs": {}}"#)
        .unwrap();
    std::fs::create_dir_all(packed.join("draft")).unwrap();
    std::fs::write(packed.join("draft/config.json"), r#"{"model_type": "gemma4_unified_assistant"}"#).unwrap();
    let said = crate::cli::draft_left(&args(&["serve", packed.to_str().unwrap(), "--users", "32"]), &packed, false).unwrap();
    assert!(said.contains(" google/gemma-4-12B-it-qat-assistant,"), "{said}");
}

/// A block draft model of its own checkpoint is planned as a draft head is where it guesses for every user of a server (`dynamic::follows_in`): its keys and values in the pools of each, and places
/// for a whole block of guesses of as many users as a step has rows for. `run`, and a server of exact replies for one user, hold it for their one sequence; such a server of more leaves it out and says so.
#[cfg(feature = "dev")]
#[test]
fn a_block_draft_model_is_planned_for_every_user() {
    let dir = std::env::temp_dir().join(format!("glyd-plan-blocks-{}", std::process::id()));
    crate::logits::muse_glimmer_random(&dir).unwrap();
    crate::logits::plain_block_drafter_random(&dir, &dir.join("drafter")).unwrap();
    let (m, own) = (format!("{}:wren", dir.display()), dir.join("drafter").display().to_string());
    let of = |words: &[&str]| {
        let a = args(&[words, &["--draft", &own, "--machine", "h100", "--context", "256"][..]].concat());
        let p = planned(&a).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
        let left = crate::cli::draft_left(&a, &dir, true);
        (p, left)
    };
    // (this one's blocks guess from the token chosen last too, 16 of 16; and a step has rows for all of a block's guesses for each of 15 sequences, whatever a pass takes as few)
    let rows = crate::dynamic::BLOCK_ROWS;
    for (users, n) in [("1", 1), ("4", 4), ("16", 16)] {
        let (p, left) = of(&["serve", &m, "--users", users]);
        let h = *p.head.held().unwrap_or_else(|| panic!("{users} users: {p:?}"));
        assert_eq!((h.block, h.guesses, h.places, h.place, p.draft, left), (true, 16, head_places(n, rows, 16), 0, 0, None), "{users} users");
        assert_eq!(p.pass, if n > 1 { PASS_ROWS } else { 0 }, "{users} users: {p:?}");
        let few = *of(&["serve", &m, "--users", users, "--draft-tokens", "2"]).0.head.held().unwrap();
        // (its copies from its own text are more than those)
        assert_eq!((few.guesses, few.places), (2, guess_places(n, rows, 2, crate::dynamic::EXACT_ROWS - 1)), "{users} users, two guesses");
        let plain = of(&["serve", &m, "--users", users, "--no-draft"]).0;
        assert!(plain.head == Head::None && plain.kv < p.kv, "{users} users: {} bytes of keys and values with it, {} without", p.kv, plain.kv);
    }
    let alone = of(&["run", &m]);
    assert!(alone.0.draft > 0 && alone.0.head == Head::None && alone.1.is_none(), "{alone:?}");
    let exact = |users: &str| of(&["serve", &m, "--users", users, "--exact-replies"]);
    let (one, four) = (exact("1"), exact("4"));
    assert!(one.0.draft > 0 && one.1.is_none(), "{one:?}");
    assert!(four.0.draft == 0 && four.1.is_none() && matches!(&four.0.head, Head::Left(why) if why.contains("--exact-replies")), "{:?}", four.0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The plan of the plain dense kind counts no draft model at any level: a block draft model named beside such a model, or lying in its folder, is left out by a plan that says so, `run`'s and a server's,
/// and is that of the model alone in everything else. With `--no-draft` nothing is said.
#[test]
fn a_plain_dense_models_plan_says_that_it_leaves_a_block_draft_model_out() {
    let dir = model_dir("dense-drafter", "dense-64l", &with_rope(DENSE_64L));
    let own = dir.join("elsewhere");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(own.join("config.json"), crate::runtime::drafter::assistant_config().to_string()).unwrap();
    let named = ["--draft", own.to_str().unwrap()];
    for level in ["penguin", "kestrel", "wren"] {
        let m = format!("{}:{level}", dir.display());
        for words in [&["run", &m][..], &["serve", &m, "--users", "1"], &["serve", &m, "--users", "4"]] {
            let plan = |more: &[&str]| {
                planned(&args(&[words, &["--machine", "h100", "--context", "8192"], more].concat())).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
            };
            let (with, alone) = (plan(&named), plan(&[]));
            assert!(matches!(&with.head, Head::Left(why) if why.contains("plain dense")), "{words:?}: {:?}", with.head);
            assert!(with.text().contains("without its draft model: a model of the plain dense kind"), "{}", with.text());
            assert!(with.json(&m).contains("\"draft_model\""), "{}", with.json(&m));
            assert_eq!(LoadPlan { head: Head::None, ..with }, alone, "{words:?}");
            assert_eq!(plan(&[&named[..], &["--no-draft"]].concat()).head, Head::None, "{words:?}");
        }
    }
    std::fs::rename(&own, dir.join("draft")).unwrap();
    let m = dir.display().to_string();
    let beside = planned(&args(&["serve", &m, "--machine", "h100"])).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
    assert!(matches!(beside.head, Head::Left(_)), "{beside:?}");
}

/// A block draft model named beside a model with recurrent states that has a draft head of its own: it is planned in that head's place, for one sequence of `run` and for every user of a server,
/// with as many guesses for each as the rows its states are held for; without it the model's own head is planned.
#[cfg(feature = "dev")]
#[test]
fn a_block_draft_model_takes_the_place_of_the_models_own_head() {
    let dir = std::env::temp_dir().join(format!("glyd-plan-block-head-{}", std::process::id()));
    crate::logits::qwen35_mtp_random(&dir).unwrap();
    crate::logits::plain_block_drafter_random(&dir, &dir.join("drafter")).unwrap();
    let (m, own) = (format!("{}:wren", dir.display()), dir.join("drafter").display().to_string());
    let of = |words: &[&str]| {
        let a = args(&[words, &["--machine", "h100", "--context", "256"][..]].concat());
        planned(&a).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
    };
    for users in ["1", "4", "16"] {
        let (with, without) = (of(&["serve", &m, "--users", users, "--draft", &own]), of(&["serve", &m, "--users", users]));
        let h = *with.head.held().unwrap_or_else(|| panic!("{users} users: {with:?}"));
        assert_eq!((h.block, h.guesses, with.draft), (true, crate::dynamic::VERIFY_ROWS - 1, 0), "{users} users");
        assert!(without.head.held().is_some_and(|h| !h.block), "{users} users: {without:?}");
    }
    let alone = of(&["run", &m, "--draft", &own]);
    assert!(alone.draft > 0 && alone.head == Head::None, "{alone:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The room of a round of guesses (`dynamic::guess_room`), which a model with recurrent states needs once for the whole engine: in the plan's work, the same whatever the users, and none where
/// guessing is turned off or the model's own draft head follows the sequences, whose guesses need places and no round. It takes little of what a reply needs more (`guessed_or_plain`): on a card that the plan fills, the level and the context stay what they are without it, and the
/// room comes out of what the plan keeps free.
#[test]
fn the_room_of_a_round_of_guesses_is_planned_once_and_lowers_nothing() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let text = json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap());
    let dir = model_dir("guess-room", "Qwen3.8-27B", &text);
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
    let q27 = dir.to_str().unwrap().to_string();
    let card = |name: &str, total: f64, free: f64| {
        let file = dir.join(format!("{name}.json"));
        let gpu = format!(r#"{{"name": "NVIDIA A10G", "cc": [8, 6], "total_gib": {total}, "free_gib": {free}}}"#);
        std::fs::write(&file, format!(r#"{{"name": "{name}", "gpus": [{gpu}], "ram_free_gib": 24, "ram_total_gib": 32}}"#)).unwrap();
        file.to_str().unwrap().to_string()
    };
    let load = |model: &str, machine: &str, more: &[&str]| {
        let f = planned(&args(&[&["fit", model, "--machine", machine], more].concat())).unwrap_or_else(|e| panic!("{model} on {machine}: {e:?}"));
        f.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{model} on {machine}: no plan"))
    };
    let low = sizing::lowered("Qwen3.8-27B", &mc(&text), 32_768).unwrap();
    let (room, steps) = (crate::dynamic::guess_room(&low), crate::dynamic::StepRoom::of(&low, LOSSY_CHUNK).of_server(true));
    // (its states' copy, 153,944,064 bytes, and the rows they are run again from)
    assert!(room > 153_944_064 && room < 180 << 20, "{room}");
    // (the steps' count with guesses, the memory a server's blocks leave through among it, may come to more than the measured work, which the plan without guesses has: that much more is the steps')
    let more = |users: usize, ctx: usize| {
        let work = |guessed: bool| work_with(LOSSY_WORK, &steps, users, guessed, ctx, false);
        work(true) - work(false)
    };
    let wren = format!("{q27}:wren");
    // (the same model released without its draft head: the replies are guessed from their own text)
    let headless = model_dir("guess-room-headless", "Qwen3.8-27B", &text.replace("\"mtp_num_hidden_layers\":1", "\"mtp_num_hidden_layers\":0"));
    let mut tensors: serde_json::Value = serde_json::from_str(&qwen35_tensors("Qwen3.8-27B").unwrap()).unwrap();
    tensors["tensors"].as_object_mut().unwrap().retain(|k, _| !k.starts_with("mtp."));
    header_only_checkpoint(&headless, &tensors.to_string());
    let alone = format!("{}:wren", headless.to_str().unwrap());
    let mut with = Vec::new();
    // (what the passes of several whole prompts take more of the draft head, on this GPU for more users than one)
    let lv = sizing::level_of(&args(&["serve", "q"]), "q", "q", crate::weights::Layout::Int4, &mc(&text), None, None, None).unwrap();
    let [(model_longer, head_longer), _] = lv.longer.expect("no operation of it keeps a pass short");
    for users in ["1", "4", "16"] {
        let (g, p) = (load(&alone, "h100", &["--users", users]), load(&alone, "h100", &["--users", users, "--no-draft"]));
        let n = users.parse::<usize>().unwrap();
        assert_eq!((&g.head, g.guesses, p.guesses, g.work - p.work), (&Head::None, room, 0, room + more(n, g.context)), "{users} users");
        // (several users have notes beside their states, which take room of their own: with guesses in the steps those of the guessed rows too, 16 rows a user in place of 9)
        assert_eq!((g.users, g.context, g.kv - g.notes), (p.users, p.context, p.kv - p.notes), "{users} users: the card has the room beside them");
        assert_eq!((g.notes * 9, p.notes > 0), (p.notes * 16, users != "1"), "{users} users");
        with.push(g.work - more(n, g.context) - if n > 1 { model_longer } else { 0 });
        // (its own draft head follows the sequences: a guess not kept is left with the place its states are in, or, where several sequences' rows are held beside their states, with the
        // sequence's length, so the plan has places or the rows' room and no room for a round. Never both)
        let (h, p) = (load(&wren, "h100", &["--users", users]), load(&wren, "h100", &["--users", users, "--no-draft"]));
        let head = h.head.held().unwrap_or_else(|| panic!("{users} users: {}", h.text()));
        assert_eq!((h.pass, p.pass), if n > 1 { (PASS_ROWS, PASS_ROWS) } else { (0, 0) }, "{users} users");
        let longer = if n > 1 { head_longer } else { 0 };
        assert_eq!((h.guesses, h.work, p.guesses), (0, p.work + more(n, h.context) + longer, 0), "{users} users");
        let (n, state) = (n as u64, 153_944_064);
        assert_eq!(head.place, if n == 1 { state } else { 0 }, "{users} users");
        assert_eq!(h.notes, g.notes, "{users} users: the same rows held, whoever guesses: {head:?}");
        assert!(h.notes < head.places as u64 * state / 2, "{users} users: the held rows take less than the places: {head:?}");
        assert!(head.places > 0 && h.gpu_total() <= h.free, "{users} users: {h:?}");
    }
    assert!(with.windows(2).all(|w| w[0] == w[1]), "one room, whatever the users: {with:?}");
    // (a server whose head has no room beside the contexts that were asked for has the room of a round, and says why there is no head)
    let left = (1..=16usize).filter_map(|k| {
        let ctx = (k * 8192).to_string();
        let of = |more: &[&str]| {
            planned(&args(&[&["fit", &wren, "--machine", "rtx4090", "--users", "1", "--context", &ctx], more].concat())).ok()?.plan.chosen?.load
        };
        Some((of(&[])?, of(&["--no-draft"])?))
    });
    let mut seen = [0; 2];
    for (g, p) in left {
        match &g.head {
            Head::Held(_) => assert_eq!(g.guesses, 0),
            Head::Left(_) => {
                assert!(g.guesses == room && g.work - p.work == room + more(1, g.context) && g.context == p.context && g.gpu_total() <= g.free, "{g:?}")
            }
            Head::None => panic!("nothing said of the head: {g:?}"),
        }
        seen[g.head.held().is_some() as usize] += 1;
    }
    assert!(seen[0] > 0 && seen[1] > 0, "{seen:?}");
    // (the lossless level's loader guesses for no reply: nothing is held for it)
    assert_eq!(load(&format!("{q27}:penguin"), "h100", &[]).guesses, 0);
    // (a card that the plan fills: beside the conversations the room would take the context below what a plan keeps before it takes a lower level)
    let kept = |g: &LoadPlan, p: &LoadPlan, room: u64| {
        assert_eq!((g.level, g.users, g.context, g.kv, g.gpu_total()), (p.level, p.users, p.context, p.kv, p.gpu_total()));
        assert_eq!((g.guesses, g.work - p.work, p.reserve - g.reserve), (room, room, room));
    };
    let a10g = card("a10g", 22.5, 20.0);
    let (g, p) = (load(&q27, &a10g, &[]), load(&q27, &a10g, &["--no-draft"]));
    kept(&g, &p, room);
    assert_eq!(g.level, "linnet");
    // (its last layers in the computer's memory: no more of them there)
    let (g, p) = (load(&q27, "rtx4080s", &[]), load(&q27, "rtx4080s", &["--no-draft"]));
    kept(&g, &p, room);
    assert_eq!(g.spread.as_ref().map(|s| s.dense), p.spread.as_ref().map(|s| s.dense));
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    // (one that would lose more than its share of the conversations' memory; a shorter context leaves it)
    let (config, table) = recorded_release("MiniCPM-V-4.7-35B-A3B");
    let dir = model_dir("guess-room-share", "MiniCPM-V-4.7-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let m35 = dir.to_str().unwrap();
    let (g, p) = (load(m35, "rtx4090", &[]), load(m35, "rtx4090", &["--no-draft"]));
    kept(&g, &p, g.guesses);
    assert!(g.guesses > 0 && g.context > crate::plan::PREFERRED_CTX, "{} at {}", g.guesses, g.context);
    let short = load(m35, "rtx4090", &["--context", "8192"]);
    assert_eq!((short.guesses, short.reserve), (g.guesses, p.reserve));
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A GPU with a little more memory never has a clearly shorter context: over every GPU that holds the model, by small steps of its free memory, the context that nobody named falls by no more than a third
/// from one to the next, unless every user keeps 16,384 tokens. For models with a draft head, at each of the levels, for one user and for several.
#[test]
fn a_little_more_memory_never_has_a_clearly_shorter_context() {
    use crate::weights::Layout::{Int4, Int5, Int6};
    let all: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let models = [
        ("Nemotron-3.5-Lightning", recorded_release("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16").0),
        ("Qwen3.8-27B", all["Qwen/Qwen3.8-27B"].to_string()),
        ("Qwen4-35B-A3B", recorded_release("Qwen4-35B-A3B").0),
    ];
    let mut wrong = Vec::new();
    for ((name, text), level) in models.iter().flat_map(|m| [Int4, Int5, Int6].map(|l| (m, l))) {
        let lv = sizing::level_of(&args(&["serve", "q"]), "q", "q", level, &mc(text), None, None, None).unwrap_or_else(|r| panic!("{name}: {}", r.what));
        let h = lv.head.clone().expect("a model with a head").expect("its bytes");
        for users in [1usize, 4] {
            let n = lv.needs(level, users, false, true, 0);
            let (mut last, mut with, mut without): (usize, usize, usize) = (0, 0, 0);
            for free in (12 * 32..48 * 32u64).map(|x| x << 25) {
                let Ok(p) = sizing::one_gpu(&n, free, None, "g") else { continue };
                let w = sizing::head_first(p, &n, &h, lv.state, false);
                if w.context < sizing::REST_CTX && w.context * 3 < last * 2 {
                    wrong.push(format!("{name} at {level:?}, {users} users, {} MiB free: {} tokens after {last}: {:?}", free >> 20, w.context, w.head));
                }
                last = w.context;
                *(if w.head.held().is_some() { &mut with } else { &mut without }) += 1;
            }
            assert!(with > 0 && without > 0, "{name} at {level:?}, {users} users: {with} with the head, {without} without");
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The same of a level whose tables come closer to the release as the GPU has more memory (`parts::steps`), as `glyd fit` plans it, whatever the tables are: from the least memory that holds the whole
/// model on, no GPU has more than a third less context than one with less memory, unless it has 16,384 tokens.
#[test]
fn a_little_more_memory_never_has_a_clearly_shorter_context_over_the_steps() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("more-memory", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let (machine, model) = (dir.parent().unwrap().join("card.json"), format!("{}:wren", dir.display()));
    let (mut most, mut said, mut wrong, mut tables) = (0u64, Vec::new(), 0, Vec::new());
    for mib in (21_800..25_000u64).step_by(100) {
        let gpu = format!(r#"{{"name": "NVIDIA GeForce RTX 4090", "cc": [8, 9], "total_gib": 28, "free_gib": {}}}"#, mib as f64 / 1024.0);
        std::fs::write(&machine, format!(r#"{{"name": "card", "gpus": [{gpu}], "ram_free_gib": 200}}"#)).unwrap();
        let f = fit_report(&args(&["fit", &model, "--machine", machine.to_str().unwrap(), "--users", "1"])).unwrap_or_else(|r| panic!("{mib}: {}", r.what));
        // (its experts in the computer's memory: another plan than the whole model's)
        if f.json["draft_head"]["left_out"].as_str().is_some_and(|w| w.starts_with("the whole model is not")) {
            continue;
        }
        let ctx = f.json["context"].as_u64().unwrap();
        let fell = ctx < sizing::REST_CTX as u64 && ctx * 3 < most * 2;
        wrong += fell as usize;
        said.push(format!("{mib} MiB: {ctx} tokens, head {}, {}{}", f.json["draft_head"], f.json["parts"], if fell { "  <- FELL" } else { "" }));
        most = most.max(ctx);
        if !tables.contains(&f.json["parts"]) {
            tables.push(f.json["parts"].clone());
        }
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    println!("{}", said.join("\n"));
    assert!(wrong == 0 && tables.len() == 3, "{} tables, {wrong} wrong:\n{}", tables.len(), said.join("\n"));
}

/// A model with experts is whole on the GPU by itself only where every user keeps 8,192 tokens: with less, its experts are in the computer's memory where they fit there, and the plan names the context at which
/// the GPU holds it all, which is that plan. Where they do not fit there, the whole model on the GPU stays, however short its context is.
#[test]
fn a_whole_model_on_the_gpu_leaves_a_conversation_its_room() {
    let (config, table) = recorded_release("Qwen4-35B-A3B");
    let dir = model_dir("whole-or-experts", "Qwen4-35B-A3B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let (machine, model) = (dir.parent().unwrap().join("card.json"), format!("{}:wren", dir.display()));
    let fit = |mib: u64, ram: u64, more: &[&str]| {
        let gpu = format!(r#"{{"name": "NVIDIA GeForce RTX 4090", "cc": [8, 9], "total_gib": 28, "free_gib": {}}}"#, mib as f64 / 1024.0);
        std::fs::write(&machine, format!(r#"{{"name": "card", "gpus": [{gpu}], "ram_free_gib": {ram}}}"#)).unwrap();
        let words = [&["fit", &model, "--machine", machine.to_str().unwrap(), "--users", "1"], more].concat();
        fit_report(&args(&words)).unwrap_or_else(|r| panic!("{mib}: {}", r.what))
    };
    let (mut named, mut whole) = (0, 0);
    for mib in (21_800..22_700u64).step_by(50) {
        let f = fit(mib, 200, &[]);
        let (ctx, in_ram) = (f.json["context"].as_u64().unwrap() as usize, f.json["experts"].is_object());
        assert!(ctx >= PREFERRED_CTX, "{mib}: {}", f.text);
        whole += !in_ram as usize;
        let Some(short) = f.json["whole_on_gpu_context"].as_u64() else { continue };
        named += 1;
        assert!(
            in_ram && (short as usize) < PREFERRED_CTX && f.text.contains(&format!("--context {short} has the whole model on the GPU, which is faster")),
            "{mib}: {}",
            f.text
        );
        // (a start of it, `serve`'s too, goes on unasked, as it does with the shorter context)
        assert!(f.text.contains("experts in the computer's memory: ") && !f.text.contains("asks first"), "{mib}: {}", f.text);
        let asked = fit(mib, 200, &["--context", &short.to_string()]);
        assert!(asked.json["experts"].is_null() && asked.json["context"] == short, "{mib}: {}", asked.text);
        // (a cache of experts that was asked for is no choice of the planner's: nothing is said of another form)
        let cached = fit(mib, 200, &["--expert-cache", "8"]);
        assert!(cached.json["experts"].is_object() && cached.json["whole_on_gpu_context"].is_null(), "{mib}: {}", cached.text);
        // (a computer whose memory has no room for them)
        let little = fit(mib, 6, &[]);
        assert!(little.json["experts"].is_null() && little.json["context"] == short, "{mib}: {}", little.text);
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    assert!(named > 0 && whole > 0, "{named} plans name the faster form, {whole} have the whole model on the GPU");
}

/// The guesses a step has room for past one a user take only memory that no conversation uses: with them a plan has the context, the users, the prompt chunk and the pools' bytes for keys and values (in
/// which finished conversations stay too) that it has with one a user, and the head where that has it. A context that nobody named is alone in giving way, to guesses that ride beside held rows, and by
/// no more than their part of a step's buffers. For models with places for the states after a guess and with rows held beside them, on GPUs of 16, 24 and 48 GB, with a context that was named and with
/// none.
#[test]
fn guesses_past_one_a_user_take_nothing_from_the_conversations() {
    use crate::weights::Layout::{Int4, Int5, Int6};
    let all: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let models = [
        ("Nemotron-3.5-Lightning", recorded_release("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16").0),
        ("Qwen3.8-27B", all["Qwen/Qwen3.8-27B"].to_string()),
        ("Qwen4-35B-A3B", recorded_release("Qwen4-35B-A3B").0),
    ];
    for (name, text) in &models {
        // (by the GPU: plans with a head, those with more than one guess a user, and those whose pools hold fewer whole contexts than users)
        let (mut seen, mut shorter) = ([[0; 3]; 3], 0);
        for (level, asked, users) in
            [Int4, Int5, Int6].into_iter().flat_map(|l| [None, Some(8192), Some(65536)].into_iter().flat_map(move |c| [4usize, 8, 16].map(|u| (l, c, u))))
        {
            let lv = sizing::level_of(&args(&["serve", "q"]), "q", "q", level, &mc(text), None, None, asked).unwrap_or_else(|r| panic!("{name}: {}", r.what));
            let h = lv.head.clone().expect("a model with a head").expect("its bytes");
            let rows = (1..=64).find(|&r| guess_places(users, r, HEAD_GUESSES, COPY_GUESSES) == users).expect("the rows of a step with one guess a user");
            let one = sizing::HeadOf { room: h.room.as_ref().map(|r| r.of_rows(rows)), ..h.clone() };
            let n = lv.needs(level, users, false, true, 0);
            for (gpu, free) in [(0, 56..=64u64), (1, 84..=96), (2, 168..=184)].into_iter().flat_map(|(g, r)| r.map(move |q| (g, q << 28))) {
                let Ok(p) = sizing::one_gpu(&n, free, asked, "g") else { continue };
                let of = |h: &sizing::HeadOf| sizing::head_first(p.clone(), &n, h, lv.state, asked.is_some());
                let (w, w1) = (of(&h), of(&one));
                let pools = |p: &LoadPlan| p.kv - p.notes - p.head.held().map_or(0, |x| x.places as u64 * x.place);
                let says = |p: &LoadPlan| (p.context, p.users, p.chunk, pools(p), p.notes, p.head.held().map(|x| (x.place, x.instead_of)));
                let said = format!("{name} at {level:?}, {users} users, a context of {asked:?}, {free} bytes free: {w:?} and {w1:?}");
                let beside = |p: &LoadPlan| p.head.held().is_some_and(|x| x.place == 0);
                if asked.is_none() && beside(&w) && beside(&w1) && w.context < w1.context {
                    // (all of them come first where they ride beside held rows, for they take no states: the context nobody named is shorter by their part of a step's buffers, and by no more)
                    let part = w.head.held().zip(w1.head.held()).map_or(0, |(x, x1)| x.bytes - x1.bytes);
                    let token = users as u64 * (n.per_token + h.per_token);
                    assert!(w.context >= PREFERRED_CTX && (w1.context - w.context) as u64 * token <= part + n.grain.max(n.page) as u64 * token, "{said}");
                    assert_eq!((w.users, w.chunk, w.notes), (w1.users, w1.chunk, w1.notes), "{said}");
                    shorter += 1;
                } else {
                    assert_eq!(says(&w), says(&w1), "{said}");
                }
                assert!(w.gpu_total() <= free, "{name}: {w:?}");
                if let (Some(x), Some(x1)) = (w.head.held(), w1.head.held()) {
                    assert!(x.places >= x1.places && x1.places <= users && x.places <= h.places(users), "{name}: {x:?} and {x1:?}");
                    let fewer = pools(&w) < n.kv_shared(users as u64, w.context) + (users as u64 - 1) * w.context as u64 * n.per_token;
                    seen[gpu].iter_mut().zip([true, x.places > users, fewer]).for_each(|(n, x)| *n += x as usize);
                    assert!(!fewer || x.places <= users, "{name}: {x:?} where the users share the pools");
                }
            }
        }
        println!("{name}: on 16, 24 and 48 GB, plans with a head, with more than one guess a user, with fewer whole contexts than users: {seen:?}; {shorter} of a shorter context");
        assert!(seen[2][0] > 0 && seen[2][1] > 0, "{name}: {seen:?}");
    }
}

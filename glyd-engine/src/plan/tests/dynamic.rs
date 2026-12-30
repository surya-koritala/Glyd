//! The dynamic route: planned from the files and the row's fields, its sequences, the matrices it counts in memory, its 12-bit pages by kind.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// A Qwen3.5 model served to --users N is planned with N sequences, each up to the context (the executor's pools hold up to that, src/dynamic/rows.rs `page`):
/// on an A100 40GB Qwen3.5-0.8B served to 8 took 5,054 MiB where its plan for one said 3,037. Each server's sequence holds its states twice (a copy at its mark)
/// and its context, and a server's pools take once the copies of states at block boundaries and a block 0 (`sizing::pools_of`); run's one sequence its states
/// and its context alone; a GPU too small for N at the full context gives each the context the room leaves them. `fit --users N` plans what `serve` does.
#[test]
fn a_qwen35_server_is_planned_for_its_users() {
    let q35: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("q35users", "Qwen3.5-0.8B", &q35["Qwen/Qwen3.5-0.8B"].to_string());
    let m = dir.to_str().unwrap();
    let plan_of = |words: &[&str]| planned(&args(words)).unwrap().plan.chosen.and_then(|c| c.load).unwrap();
    let tag = format!("{m}:kestrel");
    // (without the draft head the model has: `a_draft_head_is_planned_of_what_the_contexts_leave`)
    let one = plan_of(&["run", &tag, "--machine", "a100-80g"]);
    let eight = plan_of(&["serve", &tag, "--users", "8", "--no-draft", "--machine", "a100-80g"]);
    let (s1, s2) = (
        plan_of(&["serve", &tag, "--users", "1", "--no-draft", "--machine", "a100-80g"]),
        plan_of(&["serve", &tag, "--users", "2", "--no-draft", "--machine", "a100-80g"]),
    );
    assert_eq!((one.users, eight.users, eight.context, s1.context), (1, 8, one.context, one.context));
    // (and the notes that several users' steps keep beside the states: as much for each of them)
    let each = s2.kv - s2.notes - s1.kv;
    assert_eq!(eight.kv - eight.notes, s1.kv + 7 * each, "each of the eight's states and context");
    assert!(s1.notes == 0 && s2.notes > 0 && eight.notes == 4 * s2.notes, "{s1:?} {s2:?} {eight:?}");
    assert!(each > one.kv && s1.kv > each, "a server's sequence holds more than run's one (its mark), and its pools something once: {each} {one:?} {s1:?}");
    // (beside its sequences' and the room of a round of guesses, which run's one sequence has and a server without guesses has not)
    assert!(eight.guesses == 0 && one.guesses > 0, "{eight:?} {one:?}");
    assert_eq!(eight.gpu_total() - eight.kv, one.gpu_total() - one.kv - one.guesses);
    assert_eq!(plan_of(&["fit", &tag, "--users", "8", "--no-draft", "--machine", "a100-80g"]), eight, "fit --users plans the server");
    // (Qwen3.5-9B to 64 users on a 24 GB card: the context the room gives each, within what is free)
    let dir9 = model_dir("q35users", "Qwen3.5-9B", &q35["Qwen/Qwen3.5-9B"].to_string());
    let tag9 = format!("{}:wren", dir9.to_str().unwrap());
    let many = plan_of(&["serve", &tag9, "--users", "64", "--machine", "rtx4090"]);
    assert!(many.users == 64 && many.context < LOSSY_CTX && many.context >= LOSSY_MIN_CTX && many.gpu_total() <= many.free, "{}", many.text());
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// A model of the dynamic route whose files are here (GLM-5.3-Flash, from its real header): `fit` prints the plan `run` loads, with the layers cut over the
/// GPUs of each machine as their room holds them (each stage's bytes and the route's work and reserve inside its GPU's free memory, every layer in exactly
/// one stage), and refuses where `run` refuses, in its words.
#[test]
fn the_dynamic_route_is_planned_from_the_files() {
    let dir = model_dir("dyn", "GLM-5.3-Flash", &fixture("glm5_next_config.json"));
    header_only_checkpoint(&dir, &fixture("glm5_next_tensors.json"));
    let nl = crate::dynamic::split::config_num(&fixture("glm5_next_config.json"), "num_hidden_layers").unwrap();
    let mut planned_ok = 0;
    for preset in ["rtx4080s", "rtx4090", "2x3090", "a100-80g", "8xh100"] {
        let m = Machine::preset(preset).unwrap();
        let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", preset])).unwrap();
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        let table = crate::sizes::Table::from_dir(&dir).unwrap();
        let direct = sizing::size_dynamic(
            &args(&["run", dir.to_str().unwrap()]),
            &crate::cli::short_name(dir.to_str().unwrap()),
            &table,
            Some(&dir),
            &mc(&fixture("glm5_next_config.json")),
            "GLM-5.3-Flash",
            &devs,
            Some(m.ram_free),
            &|_| false,
        );
        match (f.plan.chosen.as_ref().and_then(|c| c.load.clone()), direct) {
            (Some(got), Ok(want)) => {
                assert_eq!(got, want, "{preset}");
                let sp = got.spread.as_ref().unwrap();
                assert_eq!(sp.devices.len(), sp.cuts.len() + 1, "{preset}: a GPU for each stage");
                assert!(sp.cuts.windows(2).all(|w| w[0] < w[1]) && sp.cuts.iter().all(|&c| 0 < c && c < nl), "{preset}: cuts {:?}", sp.cuts);
                // each stage's bytes (the layers' and its half of the rest) inside its GPU's room
                // (an HBM GPU's FP8 matrices are plain unless the plan codes them; elsewhere coded is their only layout)
                let hbm = m.devices.iter().any(|d| d.cc.1 == 0 && (8..=10).contains(&d.cc.0));
                let f8 = if sp.coded || !hbm { crate::dynamic::split::CODED_PCT } else { crate::dynamic::split::PLAIN_PCT };
                let bf16 = if sp.twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
                let (per, base) = crate::dynamic::split::layer_bytes_where(&dir, nl, f8, bf16, &|_| true).unwrap();
                let bounds: Vec<usize> = std::iter::once(0).chain(sp.cuts.iter().copied()).chain(std::iter::once(nl)).collect();
                let mut total = 0;
                for (k, w) in bounds.windows(2).enumerate() {
                    let held =
                        per[w[0]..w[1]].iter().sum::<u64>() + if k == 0 { base / 2 } else { 0 } + if k + 1 == sp.devices.len() { base - base / 2 } else { 0 };
                    let d = &m.devices[sp.devices[k] as usize];
                    assert!(
                        held <= crate::plan::dynamic_room_of(d.free),
                        "{preset}: stage {k} holds {held} of {} in room",
                        crate::plan::dynamic_room_of(d.free)
                    );
                    total += held;
                }
                assert_eq!(total, got.weights_on_gpu(), "{preset}: the stages hold what the plan says");
                assert!(got.gpu_total() <= got.free, "{preset}");
                planned_ok += 1;
            }
            (None, Err(want)) => {
                let r = f.refusal.as_ref().unwrap_or_else(|| panic!("{preset}: fit plans what run refuses"));
                assert_eq!((r.what.as_str(), r.code), (want.what.as_str(), want.code), "{preset}");
            }
            (a, b) => panic!("{preset}: fit {a:?}, run {:?}", b.map(|p| p.level)),
        }
    }
    assert!(planned_ok >= 3, "{planned_ok}");
}

/// The dynamic route reads a family's row, never its name: a row of another name with GLM-5.3-Flash's fields plans GLM-5.3-Flash's checkpoint as its own
/// row does, on every machine; a row that says no expert cache is refused where the cache was the plan; and a name the table has no row for is refused.
#[test]
fn the_dynamic_route_plans_by_the_rows_fields() {
    use crate::support::{Route, Support};
    let text = fixture("glm5_next_config.json");
    let dir = model_dir("dyn-row", "GLM-5.3-Flash", &text);
    header_only_checkpoint(&dir, &fixture("glm5_next_tensors.json"));
    let glm = crate::support::row_named("GLM-5.3-Flash").unwrap();
    let row = |name: &'static str, route: Route| -> &'static Support {
        Box::leak(Box::new(Support {
            family: glm.family,
            name,
            levels: glm.levels,
            hummingbird_packed_only: glm.hummingbird_packed_only,
            default_ctx: glm.default_ctx,
            max_ctx: glm.max_ctx,
            split_levels: glm.split_levels,
            experts_in_ram_levels: glm.experts_in_ram_levels,
            drafts: glm.drafts,
            route,
            saves: glm.saves,
            lossy: glm.lossy,
        }))
    };
    let another = row("Another", glm.route);
    let table = crate::sizes::Table::from_dir(&dir).unwrap();
    let a = args(&["run", dir.to_str().unwrap()]);
    let size = |r: &'static Support, m: &Machine| {
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        sizing::size_dynamic_row(&a, "m", &table, Some(&dir), &mc(&text), r, &devs, Some(m.ram_free), &|_| false)
    };
    for preset in ["rtx4080s", "rtx4090", "2x3090", "a100-80g", "8xh100"] {
        let m = Machine::preset(preset).unwrap();
        match (size(glm, &m), size(another, &m)) {
            (Ok(own), Ok(other)) => {
                assert_eq!((own.family, other.family), ("GLM-5.3-Flash", "Another"));
                assert_eq!(LoadPlan { family: "", ..own }, LoadPlan { family: "", ..other }, "{preset}");
            }
            (Err(own), Err(other)) => assert_eq!(own.what, other.what, "{preset}"),
            (own, other) => panic!("{preset}: {:?} against {:?}", own.map(|p| p.level), other.map(|p| p.level)),
        }
    }
    // (a small release with experts, on one GPU with room for its other weights and a third of its experts, in a computer with memory for every expert:
    // the expert cache is the plan under its family's row and under a row of another name with the same fields; a row whose field says no cache is refused.
    // The small DeepSeek-V4 of the release's formats at widths the kernels take (`dsv4_ref::random`): a release they do not lower is refused, not planned)
    #[cfg(feature = "dev")]
    {
        let tiny = std::env::temp_dir().join(format!("glyd-plan-rowcache-{}", std::process::id()));
        crate::dsv4_ref::random(&tiny, None).unwrap();
        let ttext = std::fs::read_to_string(tiny.join("config.json")).unwrap();
        let nl = crate::dynamic::split::config_num(&ttext, "num_hidden_layers").unwrap();
        let expert = |n: &str| n.contains(".experts.");
        let (per, _) = crate::dynamic::split::layer_bytes_where(&tiny, nl, 100, 100, &expert).unwrap();
        let (dense, base) =
            crate::dynamic::split::layer_bytes_where(&tiny, nl, crate::dynamic::split::CODED_PCT, crate::dynamic::split::TIERED_PCT, &|n| !expert(n)).unwrap();
        let all: u64 = per.iter().sum();
        // (one sequence's keys, values and states at 16 tokens, as the planner holds them: its lowered description's)
        let low = sizing::lowered("tiny", &mc(&ttext), 16 + sizing::DYN_CHUNK + 16).unwrap_or_else(|e| panic!("{e:?}"));
        let kv: u64 = crate::dynamic::layer_rooms(&low, 16, sizing::DYN_CHUNK).iter().sum();
        let want = dense.iter().sum::<u64>() + base + kv + all / 3;
        // (the least free memory whose room holds that)
        let (_, free) = (0..40).fold((0u64, 64u64 << 30), |(lo, hi), _| {
            let mid = lo + (hi - lo) / 2;
            if crate::plan::dynamic_room_of(mid) >= want {
                (lo, mid)
            } else {
                (mid + 1, hi)
            }
        });
        let gpu = Target {
            ordinal: 0,
            name: "NVIDIA GeForce RTX 4080 SUPER".into(),
            cc: (8, 9),
            total: free,
            free,
            host: None,
            cublas: Some(false),
            rate: 0.0,
            own_host: None,
        };
        let ttable = crate::sizes::Table::from_dir(&tiny).unwrap();
        let v4 = crate::support::row_named("DeepSeek-V4").unwrap();
        let (renamed, bare) = (row("Renamed", v4.route), row("Bare", Route { expert_cache: crate::support::ExpertCache::None, ..v4.route }));
        let cache = |r: &'static Support| {
            let a = args(&["run", "tiny", "--context", "16"]);
            sizing::size_dynamic_row(
                &a,
                "tiny",
                &ttable,
                Some(&tiny),
                &mc(&ttext),
                r,
                std::slice::from_ref(&gpu),
                Some(all + host_keep(all) + (1 << 30)),
                &|_| false,
            )
        };
        let (own, other) = (cache(v4).unwrap(), cache(renamed).unwrap());
        assert!(own.experts.is_some_and(|c| c.host_bytes() == all) && own.spread.as_ref().unwrap().places.iter().all(|&p| p > 0), "{own:?}");
        assert_eq!(LoadPlan { family: "", ..own }, LoadPlan { family: "", ..other });
        assert!(cache(bare).unwrap_err().what.contains("of GPU memory at penguin"));
        std::fs::remove_dir_all(&tiny).unwrap();
    }
    let r = sizing::size_dynamic(&a, "m", &table, Some(&dir), &mc(&text), sizing::static_family("No such family"), &[], None, &|_| false).unwrap_err();
    assert!(r.what.contains("no family named"), "{r}");
    for f in ["Kimi-K3", "GLM-5.3-Flash", "DeepSeek-V4", "Muse Spark", "Nemotron-H", "Qwen3.5", "Gemma 4"] {
        assert_eq!(sizing::static_family(f), f);
    }
}

/// The matrices the planner counts in the computer's memory for a layer there (its row's `ram_linears`) are the ones the executor's loader puts there: every
/// matrix of the layer's own products, as its family's lowered description names them (`dynamic::layer_tensors`), on Kimi-K3's released tensors (its
/// delta and latent attention layers and its dense MLP) and on the random models of Kimi's two shapes and Muse Spark; so a plan frees on the GPU, and
/// holds in the computer's memory, what the load does. A row that keeps none there counts none (GLM-5.3-Flash's, whose random models load by the same
/// loader, which keeps none there unless the plan asks; Nemotron-H's, whose loader keeps none there; the Qwen3.5 layout with experts' and GLM-5.3's, whose
/// loaders hold every expert on its GPU, at penguin, the one level their plans offer).
#[test]
fn the_matrices_counted_in_memory_are_the_loaders() {
    use crate::dynamic::{layer_tensors, Stage};
    use std::collections::BTreeSet;
    let by_layer = |table: &crate::sizes::Table, nl: usize, family: &str| -> Vec<BTreeSet<String>> {
        let mut v = vec![BTreeSet::new(); nl];
        for r in table.rows.iter().filter(|r| sizing::in_ram(family, &r.name)) {
            if let Some(l) = crate::sizes::layer_of(&r.name).filter(|&l| l < nl) {
                v[l].insert(r.name.clone());
            }
        }
        v
    };
    let loaders = |d: &crate::dynamic::ModelDesc| -> Vec<BTreeSet<String>> { (0..d.layers.len()).map(|l| layer_tensors(d, l).into_iter().collect()).collect() };
    let h: serde_json::Value = serde_json::from_str(&fixture("headers/Kimi-K3.json")).unwrap();
    let text = h["config"].as_str().unwrap();
    let c = crate::kimi::ConfigKimi::parse(text, "config.json", None).unwrap();
    let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
    let w32 = vec![(true, true); c.layers];
    let low = crate::dynamic::lower::kimi(&kinds, c.eos.clone(), c.max_pos, &Stage::whole(c.layers), &w32, false).unwrap();
    let table = crate::sizes::Table::expand(&header_groups(&h));
    let (got, want) = (by_layer(&table, c.layers, "Kimi-K3"), loaders(&low));
    assert_eq!(got, want);
    // (every layer keeps its attention there, a latent attention layer's too; the bytes are the table's of those tensors)
    let bytes = sizing::ram_bytes_table(&table, c.layers, "Kimi-K3", 90, 72);
    assert!(bytes.iter().all(|&b| b > 0) && c.kinds.iter().any(|&k| k == crate::glm::GlmKind::Mla), "{bytes:?}");
    assert!(sizing::ram_bytes_table(&table, c.layers, "DeepSeek-V4", 90, 72).iter().all(|&b| b == 0));
    #[cfg(feature = "dev")]
    {
        let dir = std::env::temp_dir().join(format!("glyd-plan-ram-{}", std::process::id()));
        for m in ["kimi", "kimi-dsa", "muse"] {
            let _ = std::fs::remove_dir_all(&dir);
            let (family, low) = match m {
                "muse" => {
                    crate::muse_ref::random(&dir).unwrap();
                    let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
                    let nl = crate::muse::ConfigMuse::load(&dir).unwrap().layers;
                    ("Muse Spark", crate::dynamic::muse::lowered(&dir, &kinds, &Stage::whole(nl)).unwrap())
                }
                _ => {
                    if m == "kimi" {
                        crate::kimi_ref::random(&dir, 1, true, 8).unwrap();
                    } else {
                        crate::kimi_ref::random_dsa(&dir).unwrap();
                    }
                    let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
                    let w32 = crate::dynamic::kimi::dtypes(&glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap(), &c).unwrap();
                    ("Kimi-K3", crate::dynamic::kimi::lowered(&dir, &c, &Stage::whole(c.layers), &w32, false).unwrap())
                }
            };
            let table = crate::sizes::Table::from_dir(&dir).unwrap();
            assert_eq!(by_layer(&table, low.layers.len(), family), loaders(&low), "{m}");
        }
        // (GLM-5.3-Flash loads by the same loader, which keeps a layer's matrices there only where the plan says (`Placing::ram`, the cache's `dense`); its
        // row keeps none there, so its plans ask for none and count none, both random models, bf16 and with FP8 experts)
        for fp8 in [false, true] {
            let _ = std::fs::remove_dir_all(&dir);
            crate::glm::random(&dir, fp8, None).unwrap();
            let c = crate::glm::ConfigGlm::load(&dir).unwrap();
            let low = crate::dynamic::glm::lowered(&dir, &c, &Stage::whole(c.layers)).unwrap();
            let table = crate::sizes::Table::from_dir(&dir).unwrap();
            assert!(loaders(&low).iter().all(|l| !l.is_empty()), "every layer multiplies by matrices of its own");
            assert_eq!(by_layer(&table, c.layers, "GLM-5.3-Flash"), vec![BTreeSet::new(); c.layers], "fp8 {fp8}");
            assert!(sizing::ram_bytes_table(&table, c.layers, "GLM-5.3-Flash", 90, 72).iter().all(|&b| b == 0), "fp8 {fp8}");
        }
        // (Nemotron-H loads by the same loader with no layer there (`Placing::default`): its row keeps none there and counts none; its Mamba-2 and
        // attention layers multiply by matrices of their own, a mixture-of-experts layer by its block's alone)
        let _ = std::fs::remove_dir_all(&dir);
        crate::kcheck_nh::random(&dir, 0, 16).unwrap();
        let c = crate::nemotron::ConfigNemotronH::load(&dir).unwrap();
        let low = crate::dynamic::nemotron::lowered(&dir, &c, &Stage::whole(c.layers)).unwrap();
        let own: Vec<bool> = c.kinds.iter().map(|&k| k != crate::nemotron::NhKind::Moe).collect();
        assert!(own.contains(&false) && own.contains(&true));
        assert_eq!(loaders(&low).iter().map(|l| !l.is_empty()).collect::<Vec<_>>(), own);
        let table = crate::sizes::Table::from_dir(&dir).unwrap();
        assert_eq!(by_layer(&table, c.layers, "Nemotron-H"), vec![BTreeSet::new(); c.layers]);
        assert!(sizing::ram_bytes_table(&table, c.layers, "Nemotron-H", 90, 72).iter().all(|&b| b == 0));
        // (the Qwen3.5 layout with experts (the random case qwen35moe) and GLM-5.3 (glm-dsa), each by its family's loader (`qwen35::stage`,
        // `glm::stage_plain`). Their rows keep none of a layer's matrices in the computer's memory and count none; at penguin a plan is the dynamic
        // route's, every expert on the GPU where it holds them (these small models, on each machine); the Qwen3.5 layout's lossy levels are the lossy
        // route's plans, by its description, the same for `fit` and `run`)
        type Lowering = fn(&crate::runtime::describe::Described, Vec<i64>, usize, &Stage) -> crate::ffi::Result<crate::dynamic::ModelDesc>;
        let held: [(&str, fn(&std::path::Path) -> crate::ffi::Result<()>, Lowering, &str); 2] = [
            ("qwen35moe", crate::logits::qwen35moe_random, crate::dynamic::lower::qwen35, "Qwen3.5"),
            ("glm-dsa", crate::logits::glm_dsa_random, crate::dynamic::lower::latent_moe, "GLM-5.3"),
        ];
        for (case, make, lower, family) in held {
            let _ = std::fs::remove_dir_all(&dir);
            make(&dir).unwrap();
            let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
            let nl = kinds.desc.blocks.len() / 2;
            let low = lower(&kinds, vec![2], 1024, &Stage::whole(nl)).unwrap();
            let table = crate::sizes::Table::from_dir(&dir).unwrap();
            assert!(loaders(&low).iter().all(|l| !l.is_empty()), "{case}: every layer multiplies by matrices of its own");
            assert_eq!(by_layer(&table, nl, family), vec![BTreeSet::new(); nl], "{case}");
            assert!(sizing::ram_bytes_table(&table, nl, family, 90, 72).iter().all(|&b| b == 0), "{case}");
            let (model, text) = (dir.to_str().unwrap().to_string(), std::fs::read_to_string(dir.join("config.json")).unwrap());
            for preset in ["rtx4080s", "rtx4090", "a100-80g"] {
                let f = planned(&args(&["fit", &model, "--machine", preset])).unwrap();
                assert_eq!(f.family.name, family, "{case}");
                let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{case} {preset}: {:?}", f.plan));
                let lp = c.load.as_ref().unwrap_or_else(|| panic!("{case} {preset}: no loader plan"));
                assert!(c.level == "penguin" && lp.kind == Kind::Dynamic && lp.experts.is_none() && lp.context > 0, "{case} {preset}: {lp:?}");
                assert!(matches!(c.placement, Some(Placement::Gpu(_))), "{case} {preset}: {:?}", c.placement);
                if case != "qwen35moe" {
                    assert!(f.plan.options.iter().all(|o| o.level == "penguin"), "{case} {preset}: a level its row does not offer");
                    continue;
                }
                let d = &Machine::preset(preset).unwrap().devices[0];
                for level in ["kestrel", "linnet", "wren"] {
                    let o = f.plan.options.iter().find(|o| o.level == level).unwrap_or_else(|| panic!("{preset} {level}: no option"));
                    let lp = o.load.as_ref().unwrap_or_else(|| panic!("{preset} {level}: {:?}", o.why));
                    let layout = crate::levels::layout_of(level).unwrap();
                    assert!(o.why.is_none() && lp.kind == Kind::Qwen35 && lp.layout == layout && lp.experts.is_none(), "{preset} {level}: {lp:?}");
                    let r = sizing::lossy_plan_with(&args(&["run", &model]), &model, layout, &mc(&text), None, d.free, &d.name, None, None).unwrap();
                    assert_eq!((r.weights, r.bf16, r.context), (lp.weights, lp.bf16, lp.context), "{preset} {level}: fit's plan is run's");
                }
            }
        }
        // (#239: the keys, values and states a plan counts are the loader's too, on every family's random case of the dynamic route: the config's description
        // lowered as the loader lowers it before a file is here (`split::lowered_of`) has the rings and states of the loader's own lowering of the directory,
        // each layer's one sequence's bytes the same (`rows::layer_rooms`) and the sequences' rule the same (`rows::SeqRoom`); and a plan's work holds at the
        // least the activations the executor makes for its chunk's rows (each slot's width a row, bf16) and the head's logits)
        for case in DYNAMIC_CASES {
            let _ = std::fs::remove_dir_all(&dir);
            crate::logits::random_model(case, &dir).unwrap();
            let c = crate::runtime::config::ModelConfig::load(&dir).unwrap();
            let (ctx, chunk) = (4096, sizing::DYN_CHUNK);
            let planned = crate::dynamic::split::lowered_of(&c, ctx + chunk + 16).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let loaded = loader_desc(case, &dir, ctx + chunk + 16);
            let rings = |d: &crate::dynamic::ModelDesc| d.rings.iter().map(|r| (r.d, r.nk, r.window, r.values, r.ratio)).collect::<Vec<_>>();
            assert_eq!((rings(&planned), &planned.states), (rings(&loaded), &loaded.states), "{case}: the rings and states");
            let rooms = crate::dynamic::layer_rooms(&loaded, ctx, chunk);
            assert_eq!(crate::dynamic::layer_rooms(&planned, ctx, chunk), rooms, "{case}: each layer's sequence");
            assert!(rooms.iter().sum::<u64>() > 0 && rooms.len() == c.num("num_hidden_layers").unwrap(), "{case}: {rooms:?}");
            let (p, l) = (crate::dynamic::SeqRoom::of(&planned, ctx, chunk), crate::dynamic::SeqRoom::of(&loaded, ctx, chunk));
            assert_eq!(format!("{p:?}"), format!("{l:?}"), "{case}: the sequences' rule");
            let f = planned_fit(&dir, "rtx4080s", &["--users", "8"]);
            let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{case}: {:?}", f.refusal));
            let acts = loaded.widths.iter().map(|&w| (w.max(1) * lp.chunk * 2) as u64).sum::<u64>() + (loaded.vocab * 2) as u64;
            assert!(lp.work >= acts, "{case}: the plan's work {} holds the executor's activations {acts}", lp.work);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The random cases of the families on the dynamic route (src/logits.rs `random_model`).
#[cfg(feature = "dev")]
const DYNAMIC_CASES: [&str; 11] = ["qwen35", "qwen35moe", "intern", "glm", "glm-dsa", "kimi", "kimi-dsa", "deepseek-v4", "muse", "qwen4x", "nemotron"];

/// The description each family's loader of the dynamic route runs the model in `dir` by (its stage loader's lowering, of the directory: `split::loader`), the
/// whole model, for sequences of up to `max_pos` positions.
#[cfg(feature = "dev")]
fn loader_desc(case: &str, dir: &std::path::Path, max_pos: usize) -> crate::dynamic::ModelDesc {
    use crate::dynamic::Stage;
    let (kinds, _) = crate::runtime::describe::describe_dir(dir).unwrap();
    let d = match case {
        // (the dense layout by its reader's config, the layout with experts by its kinds alone: `qwen35::load_stage`)
        "qwen35" | "qwen35-wide" | "qwen35moe" | "intern" => match crate::qwen35::Config35::load(dir) {
            Ok(c) => crate::dynamic::qwen35::lowered(dir, &c, &Stage::whole(c.layers)),
            Err(_) => crate::dynamic::lower::qwen35(&kinds, Vec::new(), max_pos, &Stage::whole(kinds.desc.blocks.len() / 2)),
        },
        "glm" => {
            let c = crate::glm::ConfigGlm::load(dir).unwrap();
            crate::dynamic::glm::lowered(dir, &c, &Stage::whole(c.layers))
        }
        "glm-dsa" => crate::dynamic::lower::latent_moe(&kinds, Vec::new(), max_pos, &Stage::whole(kinds.desc.blocks.len() / 2)),
        "kimi" | "kimi-dsa" => {
            let c = crate::kimi::ConfigKimi::load(dir).unwrap();
            let w32 = crate::dynamic::kimi::dtypes(&glyd_gpu::safetensors::Checkpoint::open(dir).unwrap(), &c).unwrap();
            crate::dynamic::kimi::lowered(dir, &c, &Stage::whole(c.layers), &w32, false)
        }
        "deepseek-v4" => {
            let (nl, eos, mp) = crate::dynamic::deepseek_v4::ends(dir).unwrap();
            let vo = crate::dynamic::deepseek_v4::V4Opts::of(crate::weights::Layout::Tiered, max_pos);
            crate::dynamic::lower::deepseek_v4(&kinds, eos, mp, &Stage::whole(nl), &vo)
        }
        "muse" => crate::dynamic::muse::lowered(dir, &kinds, &Stage::whole(crate::muse::ConfigMuse::load(dir).unwrap().layers)),
        "qwen4x" => crate::dynamic::qwen4x::lowered(dir, max_pos),
        "nemotron" => {
            let c = crate::nemotron::ConfigNemotronH::load(dir).unwrap();
            crate::dynamic::nemotron::lowered(dir, &c, &Stage::whole(c.layers))
        }
        other => panic!("{other}: no loader"),
    };
    d.unwrap_or_else(|e| panic!("{case}: {}", e.msg))
}

/// `fit` of the model in `dir` at penguin on the preset `machine`, with `more` words.
#[cfg(feature = "dev")]
fn planned_fit(dir: &std::path::Path, machine: &str, more: &[&str]) -> Planned {
    let tag = format!("{}:penguin", dir.display());
    let mut w = vec!["fit", tag.as_str(), "--machine", machine];
    w.extend(more);
    planned(&args(&w)).unwrap_or_else(|r| panic!("{}: {r:?}", dir.display()))
}

/// The dynamic route's plans count their sequences (#239, item 1): a server's `--users` held in the pools of what the GPU leaves them, by the executor's rule
/// (`rows::SeqRoom` of the loader's description: its bytes less their states, marks and block 0 hold one sequence's context at the least, every user's at
/// the most), and within what is free; a run's one sequence, its rings and states as loaded. On every family's random case of the route, on an RTX 4080
/// SUPER and an L4 (the M2 gate's GPUs) and an A10's room, for 64 users and one. Before, the route's plans counted no keys and no values, and one user.
#[cfg(feature = "dev")]
#[test]
fn the_dynamic_route_plans_its_sequences() {
    let dir = std::env::temp_dir().join(format!("glyd-plan-seqs-{}", std::process::id()));
    for case in DYNAMIC_CASES {
        let _ = std::fs::remove_dir_all(&dir);
        crate::logits::random_model(case, &dir).unwrap();
        for machine in ["rtx4080s", "l4", "a6000"] {
            for users in [64usize, 1] {
                let f = planned_fit(&dir, machine, &["--users", &users.to_string()]);
                let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{case} {machine}: {:?}", f.refusal));
                assert!(lp.kind == Kind::Dynamic && lp.kv > 0 && lp.users == users, "{case} {machine} {users}: {}", lp.text());
                assert!(lp.gpu_total() <= lp.free, "{case} {machine} {users}: {}", lp.text());
                let d = loader_desc(case, &dir, lp.context + lp.chunk + 16);
                let seq = crate::dynamic::SeqRoom::of(&d, lp.context, lp.chunk);
                match seq.hold {
                    crate::dynamic::Hold::Pooled => {
                        let budget = seq.pool_budget(lp.users, lp.kv, 0);
                        let most: Vec<usize> = seq.least.iter().map(|&b| b * lp.users).collect();
                        let keep: Vec<Option<usize>> = seq.least.iter().map(|_| None).collect();
                        let blocks = crate::dynamic::pool_blocks(budget, &seq.per, &seq.covers, &keep, &most, &seq.least);
                        assert!(blocks.iter().zip(&seq.least).all(|(b, l)| b >= l), "{case} {machine} {users}: {blocks:?} of {:?}", seq.least);
                    }
                    crate::dynamic::Hold::Own => assert_eq!(seq.own_seqs(lp.users, lp.kv), lp.users, "{case} {machine} {users}"),
                    crate::dynamic::Hold::One => assert_eq!(lp.users, 1, "{case} {machine} {users}"),
                }
            }
            // (run's one sequence: its rings and states as the engine loads them)
            let f = planned_fit(&dir, machine, &[]);
            let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap();
            let d = loader_desc(case, &dir, lp.context + lp.chunk + 16);
            let seq = crate::dynamic::SeqRoom::of(&d, lp.context, lp.chunk);
            assert_eq!((lp.users, lp.kv), (1, seq.rings + seq.state), "{case} {machine}: run's one sequence");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The 12-bit KV pages are planned by kind on every route of the executor (#332), never by family: a server's plan with GLYD_KV=lossless takes them where its
/// description has rings in pools the pages take (`rows::twelve_bit_rings`: heads of 128, 256 or 512 channels, latents) and they reserve no more than bf16 for its
/// users (`one_gpu_pages`' rule; a check's `twelve_always` takes them wherever they fit), and says so (`kv_format`). On the random cases of the dynamic route:
/// 32 users on an L4 and an RTX 4080 SUPER are planned in them where a token is fewer bytes in them than in bf16 (the Qwen3.5 layout's heads of 256, GLM-5.3's
/// latent of 128), in bf16 where it is more (Kimi-K3's random latent of 192 as 2 heads of 128 and GLM-5.3-Flash's of 64 as one: padded, more than bf16), and
/// for a check in them, every plan's bytes holding one sequence's context in each group's pool by the executor's rule (`Dyn::page`: the plan's bytes less the
/// states, block 0 and what the pages spend once, over each group's 12-bit bytes a token); one user at the context in bf16, a check's in 12-bit pages of more
/// bytes; `run`'s one sequence and plans with nothing asked in bf16; heads of 64 (muse) and the compressed attention (deepseek-v4) never in them. The Qwen3.5
/// layout's lossy route the same (kestrel). Before, the planner planned 12-bit pages for Gemma 4 and the plain dense kind alone.
#[cfg(feature = "dev")]
#[test]
fn the_twelve_bit_pages_are_planned_by_kind_on_every_route() {
    let dir = std::env::temp_dir().join(format!("glyd-plan-kv12-kinds-{}", std::process::id()));
    let plan = |machine: &str, more: &[&str], lossless: bool, always: bool| -> LoadPlan {
        let f = sizing::always_twelve(always, || sizing::asking_lossless(lossless, || planned_fit(&dir, machine, more)));
        f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{machine} {more:?}: {:?}", f.refusal))
    };
    let mut twelve = Vec::new();
    for case in ["qwen35", "qwen35-wide", "kimi", "kimi-dsa", "glm", "glm-dsa", "muse", "deepseek-v4"] {
        let _ = std::fs::remove_dir_all(&dir);
        crate::logits::random_model(case, &dir).unwrap();
        for machine in ["l4", "rtx4080s"] {
            let users = ["--users", "32"];
            let (b, t, check) = (plan(machine, &users, false, false), plan(machine, &users, true, false), plan(machine, &users, true, true));
            assert!(!b.kv12 && b.kind == Kind::Dynamic, "{case} {machine}: nothing asked, bf16: {}", b.text());
            let d = loader_desc(case, &dir, check.context + check.chunk + 16);
            let Some(pages) = crate::dynamic::SeqRoom::pages(&d, check.context, check.chunk) else {
                assert!(!t.kv12 && !check.kv12, "{case} {machine}: no ring the pages take, bf16: {}", check.text());
                assert!(matches!(case, "muse" | "deepseek-v4"), "{case}: no ring in 12-bit pages");
                continue;
            };
            let bf16 = crate::dynamic::SeqRoom::of(&d, check.context, check.chunk);
            let smaller = pages.per.iter().zip(&bf16.per).all(|(x, y)| x <= y);
            assert_eq!(t.kv12, smaller, "{case} {machine}: 12-bit pages where they reserve less ({:?} against {:?}): {}", pages.per, bf16.per, t.text());
            assert!(check.kv12 && check.kv_format() == "12-bit" && check.text().contains("keys and values in 12-bit pages"), "{case} {machine}");
            assert!(check.json("m").contains(r#""kv_format":"12-bit""#) && check.gpu_total() <= check.free, "{case} {machine}: {}", check.text());
            // (the executor's pools of the plan's bytes: its budget less the pages' once-only bytes, over each group's 12-bit bytes a token)
            let budget = bf16.pool_budget(check.users, check.kv, pages.once);
            let most: Vec<usize> = pages.least.iter().map(|&b| b * check.users).collect();
            let keep: Vec<Option<usize>> = pages.least.iter().map(|_| None).collect();
            let blocks = crate::dynamic::pool_blocks(budget, &pages.per, &pages.covers, &keep, &most, &pages.least);
            assert!(blocks.iter().zip(&pages.least).all(|(b, l)| b >= l), "{case} {machine}: {blocks:?} of {:?}", pages.least);
            // (one user at the context: bf16 for a server, the pages of more bytes for a check; run's one sequence bf16 whatever is asked)
            let (one, one_check) = (plan(machine, &["--users", "1", "--no-draft"], true, false), plan(machine, &["--users", "1"], true, true));
            assert!(!one.kv12 && one_check.kv12 && one_check.kv > one.kv, "{case} {machine}: {} / {}", one.text(), one_check.text());
            assert!(!plan(machine, &[], true, true).kv12, "{case} {machine}: run's one sequence");
            if t.kv12 {
                twelve.push(case);
            }
        }
        // (the Qwen3.5 layout's lossy route, by the same rule)
        if case == "qwen35" {
            let lossy = |lossless: bool| -> LoadPlan {
                let f =
                    sizing::asking_lossless(lossless, || planned(&args(&["fit", &format!("{}:kestrel", dir.display()), "--machine", "l4", "--users", "32"])));
                f.unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
            };
            let (b, t) = (lossy(false), lossy(true));
            assert!(b.kind == Kind::Qwen35 && !b.kv12 && t.kv12 && t.level == "kestrel", "{} / {}", b.text(), t.text());
        }
    }
    twelve.dedup();
    assert_eq!(twelve, ["qwen35", "qwen35-wide", "glm-dsa"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The Qwen3.5 layout's penguin is the dynamic route's (#331): Qwen3.8-27B, from its released tensors' headers, planned as `run` loads it: its layers cut
/// over two A100 40 GB cards (and two RTX 3090s), whole on one A100 80 GB (an A100's in the 12-bit layout), refused on one 24 GB card; `--ctx` read as
/// `--context`; and untagged, two A100
/// 40 GB cards load it at penguin, one 24 GB card at a lossy level.
#[test]
fn the_qwen35_layouts_penguin_is_planned_on_the_dynamic_route() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("q35-penguin", "Qwen3.8-27B", &json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap()));
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
    let a100s = dir.parent().unwrap().join("2xa100-40g.json");
    let a100 = r#"{"name": "NVIDIA A100-SXM4-40GB", "cc": [8, 0], "total_gib": 40, "free_gib": 39.4}"#;
    std::fs::write(&a100s, format!(r#"{{"name": "2xa100-40g", "gpus": [{a100}, {a100}], "ram_free_gib": 200}}"#)).unwrap();
    let (model, a100s) = (dir.to_str().unwrap(), a100s.to_str().unwrap());
    let fit = |model: &str, machine: &str, more: &[&str]| {
        let mut w = vec!["fit", model, "--machine", machine];
        w.extend(more);
        planned(&args(&w)).unwrap()
    };
    let penguin = format!("{model}:penguin");
    // (an A100's bf16 matrices in penguin's 12-bit layout, which its one-token product reads faster, as an RTX A6000's and two RTX 3090s' (Ampere, not
    // Ada: the one-GPU paths' choice; the 3090s' since the route's work is the executor's measured one, #1081, where it did not fit)
    for (machine, stages, twelve) in [(a100s, 2, true), ("2x3090", 2, true), ("a100-80g", 1, true), ("a6000", 1, true)] {
        let f = fit(&penguin, machine, &[]);
        let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{machine}: {:?}", f.refusal));
        let sp = p.spread.as_ref().unwrap();
        assert_eq!((p.family, p.level, sp.devices.len(), sp.cuts.len()), ("Qwen3.5", "penguin", stages, stages - 1), "{machine}");
        assert_eq!((sp.twelve, p.layout == crate::weights::Layout::Twelve), (twelve, twelve), "{machine}");
        assert!(p.gpu_total() <= p.free, "{machine}");
    }
    let r = fit(&penguin, "rtx4090", &[]).refusal.unwrap();
    assert!(r.what.contains("needs about") && r.what.contains("at penguin"), "{r:?}");
    let p = fit(&penguin, "a100-80g", &["--ctx", "4096"]).plan.chosen.and_then(|c| c.load).unwrap();
    assert_eq!(p.context, 4096, "--ctx is --context");
    assert_eq!(fit(model, a100s, &[]).plan.chosen.unwrap().level, "penguin", "lossless where it fits, over two GPUs");
    assert_ne!(fit(model, "rtx4090", &[]).plan.chosen.unwrap().level, "penguin");
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}
